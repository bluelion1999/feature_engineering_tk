"""
Statistical analysis mixin for TargetAnalyzer.

Contains methods for feature-target relationship analysis,
class-wise statistics, correlations, mutual information, and residual analysis.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency, f_oneway, pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import r2_score

from .. import statistical_utils
from .._columns import countable, is_complex, is_date, is_duration, is_infinite, is_numeric, to_floats
from ..constants import (
    ALPHA,
    BOOTSTRAP_SAMPLES,
    CONFIDENCE_LEVEL,
    CORRELATION_LIMITS,
    MAX_COMPARED_GROUPS,
    MIN_GROUP_SIZE,
    MIN_NORMALITY_ROWS,
    NONLINEAR_CORRELATION_GAP,
    RANDOM_STATE,
)
from ..exceptions import ColumnNotFoundError, DataTypeError, InsufficientDataError, InvalidMethodError, ValidationError
from ..results import GroupComparison
from ..utils import (
    effect_size_name,
    encode_categories,
    get_feature_columns,
    get_numeric_columns,
    require_finite,
    validate_columns,
)

# Configure logging
logger = logging.getLogger(__name__)

# How to compare pairs of groups after each test of all groups
FOLLOW_UPS = {'ANOVA F-test': 'tukey', "Welch's ANOVA": 'games_howell', 'Kruskal-Wallis H-test': 'dunn'}


def _select_group_test(groups: List[pd.Series]) -> Tuple[str, bool, List[str]]:
    """
    Check group-comparison assumptions and pick the test they support.

    Args:
        groups: Non-empty groups without missing values (at least 2)

    Returns:
        Tuple of (test, assumptions_met, warnings), where test is 'welch',
        'kruskal' or 'anova' and assumptions_met is True only if every group is
        large enough, looks normal, and variances are equal.
    """
    warnings_list = []

    sample_check = statistical_utils.validate_sample_size(groups, test_type='anova', min_size=MIN_GROUP_SIZE)
    all_large = sample_check['sufficient']
    if not all_large:
        sizes = sample_check['actual_sizes']
        if len(sizes) <= 10:
            warnings_list.append(f"Small sample size: {sizes}")
        else:
            small = sum(size < MIN_GROUP_SIZE for size in sizes)
            warnings_list.append(f"Small sample size: {small} of {len(sizes)} groups below n={MIN_GROUP_SIZE}")

    normality_results = [statistical_utils.check_normality(g)['is_normal'] for g in groups if len(g) >= 3]
    all_normal = bool(normality_results) and all(normality_results)

    # Single-row groups have no variance. Compare the others anyway, so that one
    # tiny group cannot hide unequal variances.
    testable = [g for g in groups if len(g) >= 2]
    unequal_variances = (
        len(testable) >= 2
        and any(g.nunique() > 1 for g in testable)  # undefined if no group varies
        and not statistical_utils.check_homogeneity_of_variance(testable)['equal_variances']
    )
    if unequal_variances:
        warnings_list.append("Unequal variances detected")

    if unequal_variances and (all_normal or all_large):
        test = 'welch'
        if not all_normal:
            warnings_list.append("Non-normal distribution")
    elif not all_normal:
        test = 'kruskal'
        warnings_list.append("Non-normal distribution; using Kruskal-Wallis")
    else:
        test = 'anova'

    variances_verified = len(testable) == len(groups) and not unequal_variances
    return test, bool(all_large and all_normal and variances_verified), warnings_list


def _compare_groups(groups: List[pd.Series],
                    check_assumptions: bool = False,
                    report_effect_sizes: bool = False) -> Dict[str, Any]:
    """
    Test whether groups differ, choosing the test from the data if requested.

    Without check_assumptions the standard ANOVA F-test is always used. With it:
    - Unequal variances, and groups normal or all n >= 30: Welch's ANOVA
    - Otherwise, non-normal groups: Kruskal-Wallis H-test
    - Otherwise: ANOVA F-test

    Where Welch's ANOVA is undefined (a single-row or zero-variance group),
    Kruskal-Wallis is used. Where that is undefined too (all values equal), the
    ANOVA F-test is used and yields a NaN p-value.

    Args:
        groups: Non-empty groups without missing values (at least 2)
        check_assumptions: Check assumptions and choose the test accordingly
        report_effect_sizes: Include the effect size (eta-squared for both
            ANOVAs, epsilon-squared for Kruskal-Wallis)

    Returns:
        Dictionary with test_type, statistic and pvalue, plus effect_size and
        effect_interpretation, and assumptions_met and warnings, if requested.
    """
    test, assumptions_met, warnings_list = 'anova', None, []
    if check_assumptions:
        test, assumptions_met, warnings_list = _select_group_test(groups)

    welch_undefined = False
    if test == 'welch':
        try:
            welch = statistical_utils.welch_anova(groups)
            test_name, statistic, pvalue = "Welch's ANOVA", welch['statistic'], welch['pvalue']
        except ValueError:
            welch_undefined = True
            test = 'kruskal'

    if test == 'kruskal':
        if np.unique(np.concatenate(groups)).size > 1:
            statistic, pvalue = stats.kruskal(*groups)
            test_name = 'Kruskal-Wallis H-test'
            if welch_undefined:
                warnings_list.append("Welch's ANOVA undefined; using Kruskal-Wallis")
        else:
            test = 'anova'

    if test == 'anova':
        statistic, pvalue = f_oneway(*groups)
        test_name = 'ANOVA F-test'

    result = {'test_type': test_name, 'statistic': statistic, 'pvalue': pvalue}

    if report_effect_sizes:
        if test == 'kruskal':
            effect = statistical_utils.epsilon_squared(statistic, n=sum(len(g) for g in groups))
            result['effect_size'] = effect['epsilon_squared']
        else:
            effect = statistical_utils.eta_squared(groups)
            result['effect_size'] = effect['eta_squared']
        result['effect_interpretation'] = effect['interpretation']

    if check_assumptions:
        result['assumptions_met'] = assumptions_met
        result['warnings'] = '; '.join(warnings_list) if warnings_list else None

    return result


class StatisticalMixin:
    """
    Mixin providing statistical analysis methods for TargetAnalyzer.

    Requires: self.df, self.target_column, self.task
    """

    def _known_groups(self, column: str, by: str) -> List[pd.Series]:
        """Return the known values of a numeric column, one Series per group."""
        # Grouping by values also works if the index has the name of a column. scipy can't subtract booleans
        values = self.df[column]
        kept = is_date(values) or is_duration(values) or is_complex(values)
        groups = [group.dropna() for _, group in values.groupby(self.df[by])]
        return groups if kept else [to_floats(group) for group in groups]

    def _existing_columns(self, columns: Any) -> List[str]:
        """Return the given columns that exist, with a warning about the others."""
        return validate_columns(self.df, columns if isinstance(columns, str) else list(columns))

    def analyze_feature_target_relationship(self,
                                           feature_columns: Optional[List[str]] = None,
                                           correct_multiple_tests: bool = False,
                                           alpha: float = ALPHA,
                                           report_effect_sizes: bool = False,
                                           check_assumptions: bool = False) -> pd.DataFrame:
        """
        Analyze relationship between features and target using appropriate statistical tests.

        For classification:
        - Chi-square test for categorical features
        - Group comparison for numeric features (values grouped by class)

        For regression:
        - Pearson correlation for numeric features
        - Group comparison for categorical features (target grouped by category)

        The group comparison is an ANOVA F-test by default. With
        check_assumptions=True the test is chosen per feature:
        - Unequal variances (Levene), and groups normal or all n >= 30: Welch's ANOVA
        - Otherwise, non-normal groups (Shapiro-Wilk): Kruskal-Wallis H-test
        - Otherwise: ANOVA F-test

        If Welch's ANOVA is undefined (a single-row or zero-variance group),
        Kruskal-Wallis is used instead. A constant feature or target gives an
        ANOVA F-test row with a NaN p-value.

        Args:
            feature_columns: List of feature columns to analyze. If None, uses all columns except target.
            correct_multiple_tests: Apply Benjamini-Hochberg FDR correction (default False for backward compatibility).
                NaN p-values are left out of the correction and are never significant.
            alpha: Significance level (default 0.05)
            report_effect_sizes: Include effect sizes in results (default False for backward compatibility)
            check_assumptions: Validate test assumptions and use robust alternatives if violated, as
                described above (default False for backward compatibility)

        Returns:
            DataFrame with columns:
            - feature, test_type, statistic, pvalue
            - significant (if correct_multiple_tests=False) OR significant_raw, significant_corrected, pvalue_corrected (if True)
            - effect_size, effect_interpretation (if report_effect_sizes=True): eta-squared for both
              ANOVAs, epsilon-squared for Kruskal-Wallis, Cramer's V for chi-square, r for Pearson
            - assumptions_met, warnings (if check_assumptions=True): assumptions_met is only set for
              group comparisons; warnings is None where there is nothing to report
        """
        if feature_columns is None:
            feature_columns = get_feature_columns(self.df, exclude_columns=[self.target_column], numeric_only=False)
        else:
            feature_columns = self._existing_columns(feature_columns)

        results = []
        for feature in feature_columns:
            if feature == self.target_column:
                continue

            feature_data = self.df[feature].dropna()

            # Skip if too many missing values
            if len(feature_data) < 10:
                logger.warning(f"Skipping feature '{feature}' due to insufficient data")
                continue

            try:
                if self.task == 'classification':
                    # Check for minimum number of groups before processing
                    if self.df[self.target_column].nunique() < 2:
                        logger.warning(f"Target column '{self.target_column}' has less than 2 unique values, skipping statistical tests")
                        return pd.DataFrame()

                    if is_numeric(self.df[feature]):
                        # Group comparison for numeric feature vs categorical target
                        groups = self._known_groups(feature, by=self.target_column)
                        groups = [g for g in groups if len(g) > 0]

                        if len(groups) < 2:
                            continue

                        results.append({
                            'feature': feature,
                            **_compare_groups(groups, check_assumptions, report_effect_sizes)
                        })

                    else:
                        # Chi-square test for categorical feature vs categorical target
                        # crosstab() can't handle repeated index labels
                        rows = self.df[[feature, self.target_column]].reset_index(drop=True)
                        contingency_table = pd.crosstab(countable(rows[feature]), rows[self.target_column])

                        result_dict = {'feature': feature}
                        warnings_list = []

                        # Undefined for a constant feature, as in the other tests
                        defined = min(contingency_table.shape) > 1

                        if check_assumptions and defined:
                            chi2_check = statistical_utils.check_chi2_expected_frequencies(contingency_table)
                            if not chi2_check['valid']:
                                warnings_list.append(f"{chi2_check['percent_cells_below_threshold']:.1f}% cells below expected frequency threshold")

                        chi2, pvalue = chi2_contingency(contingency_table)[:2] if defined else (np.nan, np.nan)
                        result_dict.update({
                            'test_type': 'Chi-square test',
                            'statistic': chi2,
                            'pvalue': pvalue
                        })

                        if report_effect_sizes:
                            cramers_result = statistical_utils.cramers_v(contingency_table)
                            result_dict['effect_size'] = cramers_result['cramers_v']
                            result_dict['effect_interpretation'] = cramers_result['interpretation']

                        if check_assumptions and warnings_list:
                            result_dict['warnings'] = '; '.join(warnings_list)

                        results.append(result_dict)

                elif self.task == 'regression':
                    if is_numeric(self.df[feature]):
                        known = self.df[[feature, self.target_column]].dropna()
                        if len(known) <= 2:
                            continue

                        corr, pvalue = pearsonr(known[feature], known[self.target_column])

                        result_dict = {
                            'feature': feature,
                            'test_type': 'Pearson correlation',
                            'statistic': corr,
                            'pvalue': pvalue
                        }

                        if report_effect_sizes:
                            result_dict['effect_size'] = corr
                            result_dict['effect_interpretation'] = effect_size_name(abs(corr), CORRELATION_LIMITS)

                        results.append(result_dict)
                    else:
                        groups = self._known_groups(self.target_column, by=feature)
                        groups = [g for g in groups if len(g) > 0]

                        if len(groups) < 2:
                            continue

                        results.append({
                            'feature': feature,
                            **_compare_groups(groups, check_assumptions, report_effect_sizes)
                        })

            except Exception as e:
                logger.warning(f"Could not analyze feature '{feature}': {e}")
                continue

        df_results = pd.DataFrame(results)

        if df_results.empty:
            return df_results

        if 'warnings' in df_results.columns:
            # pandas fills rows without warnings with NaN, which is truthy and
            # would be reported as a warning; keep the documented None instead.
            warnings_column = df_results['warnings'].astype(object)
            df_results['warnings'] = warnings_column.where(warnings_column.notna(), None)

        if correct_multiple_tests:
            correction_result = statistical_utils.apply_multiple_testing_correction(
                df_results['pvalue'].values,
                method='fdr_bh',
                alpha=alpha
            )

            df_results['pvalue_corrected'] = correction_result['corrected_pvalues']
            df_results['significant_raw'] = df_results['pvalue'] < alpha
            df_results['significant_corrected'] = correction_result['reject']

            logger.info(f"Multiple testing correction: {correction_result['num_significant_raw']} "
                       f"→ {correction_result['num_significant_corrected']} significant features")
        else:
            df_results['significant'] = df_results['pvalue'] < alpha

        df_results = df_results.sort_values('pvalue')

        return df_results

    def compare_groups(self, column: str, confidence: float = CONFIDENCE_LEVEL) -> GroupComparison:
        """
        Find out which groups differ in a numeric column, and by how much.

        For classification, the groups are the classes of the target and column is a
        numeric feature. For regression, the groups are the categories of column, and
        the target is compared.

        The test for any difference is chosen from the data, as in
        analyze_feature_target_relationship(check_assumptions=True). The pairs are
        compared with the method that belongs to it: Tukey after ANOVA, Games-Howell
        after Welch's ANOVA, and Dunn after Kruskal-Wallis. Their p-values already
        account for the number of pairs.

        Args:
            column: The feature
            confidence: Confidence level of the intervals for the differences

        Returns:
            GroupComparison with the attributes test_type, pvalue, effect_size, groups and pairs, among others

        Raises:
            ColumnNotFoundError: If column doesn't exist
            DataTypeError: If the target has classes and column isn't numeric
            ValidationError: If the feature is numeric for regression, or there are too many groups
            InsufficientDataError: If fewer than two groups have values

        Example:
            >>> result = TargetAnalyzer(df, 'plan').compare_groups('income')
            >>> print(result.pairs)
        """
        if column not in self.df.columns:
            raise ColumnNotFoundError(column, list(self.df.columns))
        if column == self.target_column:
            raise ValidationError(f"'{column}' is the target. Choose a feature")
        if self.task == 'classification':
            values, by = column, self.target_column
            if not is_numeric(self.df[column]):
                raise DataTypeError(column, 'numeric', str(self.df[column].dtype))
        else:
            values, by = self.target_column, column
            if is_numeric(self.df[column]):
                raise ValidationError(f"The target and '{column}' are both numeric, so there are no groups. Bin "
                                      "the feature first, or use analyze_feature_correlations()")

        numbers = to_floats(self.df[values])
        require_finite(numbers, values)
        known = {label: group.dropna() for label, group in numbers.groupby(countable(self.df[by]))}
        known = {label: group for label, group in known.items() if len(group)}
        if len(known) < 2:
            raise InsufficientDataError(f"comparing groups of '{by}'", required=2, actual=len(known))
        if len(known) > MAX_COMPARED_GROUPS:
            raise ValidationError(f"'{by}' has {len(known)} groups, and at most {MAX_COMPARED_GROUPS} can be compared in "
                                  "pairs. Combine rare ones first, for example with transformers.GroupRare")

        groups = list(known.values())
        overall = _compare_groups(groups, check_assumptions=True, report_effect_sizes=True)
        method = FOLLOW_UPS[overall['test_type']]
        summary = pd.DataFrame([{'group': label, 'rows': len(group), 'mean': group.mean(), 'median': group.median(),
                                 'std': group.std()} for label, group in known.items()])
        return GroupComparison(
            values=values, by=by, groups=summary, pairs_method=method, **overall,
            detectable_effect=statistical_utils.detectable_effect([len(group) for group in groups])['eta_squared'],
            pairs=statistical_utils.compare_pairs(groups, method, labels=list(known), confidence=confidence))

    def analyze_class_wise_statistics(self,
                                      feature_columns: Optional[List[str]] = None,
                                      confidence_level: float = CONFIDENCE_LEVEL,
                                      include_ci: bool = False) -> Dict[str, pd.DataFrame]:
        """
        Compute statistics for each feature broken down by target class (classification only).

        Args:
            feature_columns: List of numeric feature columns. If None, uses all numeric columns.
            confidence_level: Confidence level for CIs (default 0.95)
            include_ci: Include confidence intervals for mean and median (default False for backward compatibility)

        Returns:
            Dict mapping feature names to DataFrames with class-wise statistics.
        """
        if self.task != 'classification':
            logger.warning("analyze_class_wise_statistics() is only available for classification tasks")
            return {}

        if feature_columns is None:
            feature_columns = get_feature_columns(self.df, exclude_columns=[self.target_column], numeric_only=True)
        else:
            feature_columns = self._existing_columns(feature_columns)

        results = {}

        for feature in feature_columns:
            if feature == self.target_column:
                continue

            stats_df = self.df[feature].groupby(self.df[self.target_column]).agg([
                ('count', 'count'),
                ('mean', 'mean'),
                ('median', lambda x: x.quantile(0.5)),
                ('std', 'std'),
                ('min', 'min'),
                ('max', 'max')
            ])

            if include_ci:
                mean_ci_lower = []
                mean_ci_upper = []
                median_ci_lower = []
                median_ci_upper = []

                for cls in stats_df.index:
                    class_data = self.df[self.df[self.target_column] == cls][feature].dropna()

                    mean_ci = statistical_utils.calculate_mean_ci(class_data, confidence=confidence_level)
                    mean_ci_lower.append(mean_ci['ci_lower'])
                    mean_ci_upper.append(mean_ci['ci_upper'])

                    median_ci = statistical_utils.bootstrap_ci(
                        class_data.values,
                        statistic_func=np.median,
                        n_bootstrap=BOOTSTRAP_SAMPLES,
                        confidence=confidence_level,
                        random_state=RANDOM_STATE
                    )
                    median_ci_lower.append(median_ci['ci_lower'])
                    median_ci_upper.append(median_ci['ci_upper'])

                stats_df['mean_ci_lower'] = mean_ci_lower
                stats_df['mean_ci_upper'] = mean_ci_upper
                stats_df['median_ci_lower'] = median_ci_lower
                stats_df['median_ci_upper'] = median_ci_upper

            class_stats = []
            for cls, row in stats_df.iterrows():
                if row['count'] > 0:
                    stat_dict = {
                        'class': cls,
                        'count': int(row['count']),
                        'mean': row['mean'],
                        'median': row['median'],
                        'std': row['std'],
                        'min': row['min'],
                        'max': row['max']
                    }

                    if include_ci:
                        stat_dict['mean_ci_lower'] = row['mean_ci_lower']
                        stat_dict['mean_ci_upper'] = row['mean_ci_upper']
                        stat_dict['median_ci_lower'] = row['median_ci_lower']
                        stat_dict['median_ci_upper'] = row['median_ci_upper']

                    class_stats.append(stat_dict)

            if class_stats:
                results[feature] = pd.DataFrame(class_stats)

        return results

    def analyze_feature_correlations(self,
                                     feature_columns: Optional[List[str]] = None,
                                     method: str = 'pearson',
                                     include_ci: bool = False,
                                     check_linearity: bool = False,
                                     confidence_level: float = CONFIDENCE_LEVEL) -> pd.DataFrame:
        """
        Analyze correlations between numeric features and target (regression only).

        Args:
            feature_columns: List of numeric features. If None, uses all numeric columns.
            method: Correlation method ('pearson' or 'spearman')
            include_ci: Include confidence intervals for correlations, using the standard
                error that matches the method (see statistical_utils.calculate_correlation_ci)
            check_linearity: Compare Pearson vs Spearman to detect non-linearity
            confidence_level: Confidence level for CIs (default 0.95)

        Returns:
            DataFrame with correlation results sorted by absolute correlation.

        Raises:
            InvalidMethodError: If method is not recognized
        """
        methods = ['pearson', 'spearman']
        if method not in methods:
            raise InvalidMethodError(method, methods)

        if self.task != 'regression':
            logger.warning("analyze_feature_correlations() is only available for regression tasks")
            return pd.DataFrame()

        if feature_columns is None:
            feature_columns = get_feature_columns(self.df, exclude_columns=[self.target_column], numeric_only=True)
        else:
            feature_columns = self._existing_columns(feature_columns)

        results = []
        for feature in feature_columns:
            if feature == self.target_column:
                continue

            known = self.df[[feature, self.target_column]].dropna()
            if len(known) < 3:
                continue

            try:
                if method == 'pearson':
                    corr, pvalue = pearsonr(known[feature], known[self.target_column])
                else:
                    corr, pvalue = spearmanr(known[feature], known[self.target_column])

                result_dict = {
                    'feature': feature,
                    'correlation': corr,
                    'abs_correlation': abs(corr),
                    'pvalue': pvalue,
                    'significant': pvalue < ALPHA
                }

                if include_ci:
                    ci = statistical_utils.calculate_correlation_ci(
                        corr,
                        n=len(known),
                        confidence=confidence_level,
                        method=method
                    )
                    result_dict['ci_lower'] = ci['ci_lower']
                    result_dict['ci_upper'] = ci['ci_upper']

                if check_linearity and method == 'pearson':
                    spearman_corr, _ = spearmanr(known[feature], known[self.target_column])
                    diff = abs(corr - spearman_corr)

                    if diff > NONLINEAR_CORRELATION_GAP:
                        result_dict['linearity_warning'] = f"Non-linear relationship detected (Spearman={spearman_corr:.3f}, diff={diff:.3f})"
                    else:
                        result_dict['linearity_warning'] = None

                results.append(result_dict)

            except Exception as e:
                logger.warning(f"Could not compute correlation for '{feature}': {e}")
                continue

        df_results = pd.DataFrame(results)
        if not df_results.empty:
            df_results = df_results.sort_values('abs_correlation', ascending=False)

        return df_results

    def analyze_mutual_information(self, feature_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Calculate mutual information between features and target.

        String, categorical and boolean features are treated as discrete, with
        missing values as a category of their own. Constant, datetime and
        identifier-like categorical columns are left out.

        Args:
            feature_columns: List of features. If None, uses all columns except target.

        Returns:
            DataFrame with columns 'feature' and 'mutual_info' (raw MI score) always
            present, plus one task-dependent normalization column:

            - classification: 'normalized_mi' -- mutual_info divided by
              log(n_classes), the theoretical maximum entropy of the target.
              Since MI(X;Y) <= H(Y) <= log(n_classes), this is a fixed,
              dataset/feature-independent upper bound: a genuine [0, 1] score
              that does NOT depend on what other features happen to be in the
              analysis, and is comparable across runs.

            - regression: 'relative_mi' -- mutual_info divided by the
              strongest feature's mutual_info *within this analysis only*.
              Continuous (differential) mutual information has no natural
              fixed upper bound the way discrete entropy does, so there is no
              defensible [0, 1] absolute score to compute here. relative_mi
              is intentionally NOT called "normalized_mi": a value of 1.0
              means "the best feature among those analyzed here," not "a
              strong predictor in absolute terms" -- if every feature is pure
              noise, the noisiest-by-chance feature still scores 1.0. Use the
              raw 'mutual_info' column for any absolute-magnitude judgment or
              cross-run comparison.
        """
        if feature_columns is None:
            feature_columns = get_feature_columns(self.df, exclude_columns=[self.target_column], numeric_only=False)
        else:
            feature_columns = self._existing_columns(feature_columns)

        numeric_features = get_numeric_columns(self.df, columns=feature_columns)
        infinite = [col for col in numeric_features if is_infinite(self.df[col]).any()]
        if infinite:
            logger.warning(f"Leaving out features with infinite values: {infinite}")
            numeric_features = [col for col in numeric_features if col not in infinite]
            feature_columns = [col for col in feature_columns if col not in infinite]

        categorical = encode_categories(
            self.df[[col for col in feature_columns if col not in numeric_features]])
        features = numeric_features + categorical.columns.tolist()

        if not features:
            logger.warning("No usable features found for mutual information analysis")
            return pd.DataFrame()

        # fillna(0) is required by sklearn's MI estimators (they don't accept NaN),
        # but silently treating missing values as 0 fabricates a fake mode if 0 is
        # also a real, in-range observed value for a feature -- warn so callers can
        # judge whether that's appropriate, matching the imputation warnings used
        # elsewhere in the toolkit (e.g. DataPreprocessor's mode-imputation warning).
        nan_counts = self.df[numeric_features].isna().sum()
        cols_with_nan = nan_counts[nan_counts > 0]
        if len(cols_with_nan) > 0:
            preview = ', '.join(map(str, cols_with_nan.index[:5]))
            more = ', ...' if len(cols_with_nan) > 5 else ''
            logger.warning(
                f"Filling {int(cols_with_nan.sum())} missing value(s) with 0 across "
                f"{len(cols_with_nan)} feature(s) before computing mutual information: "
                f"{preview}{more}. If 0 is a meaningful, in-range value for these "
                "features (not just 'missing'), this imputation can bias the mutual "
                "information estimate unpredictably. Consider imputing missing values "
                "explicitly (e.g. via DataPreprocessor.handle_missing_values()) before "
                "calling analyze_mutual_information()."
            )

        X = pd.concat([self.df[numeric_features].fillna(0), categorical], axis=1)
        discrete = np.array([col in categorical.columns for col in features])
        y = self.df[self.target_column].dropna()

        X = X[self.df[self.target_column].notna()]

        if len(y) < 10:
            logger.warning("Insufficient data for mutual information analysis")
            return pd.DataFrame()

        try:
            if self.task == 'classification':
                y = pd.factorize(y)[0]  # scikit-learn rejects some types of label
                mi_scores = mutual_info_classif(X, y, discrete_features=discrete, random_state=RANDOM_STATE)

                # Fixed absolute bound (see docstring): does not depend on other
                # features' scores, so a feature can only approach 1.0 by genuinely
                # nearing full determination of the target.
                max_mi = np.log(len(np.unique(y)))
                normalized_mi = mi_scores / max_mi if max_mi > 0 else np.zeros_like(mi_scores)

                results = pd.DataFrame({
                    'feature': features,
                    'mutual_info': mi_scores,
                    'normalized_mi': normalized_mi
                })
            else:
                mi_scores = mutual_info_regression(X, y, discrete_features=discrete, random_state=RANDOM_STATE)

                # Relative-rank aid only -- see docstring for why regression has no
                # defensible absolute [0, 1] normalization the way classification does.
                max_mi = np.max(mi_scores)
                relative_mi = mi_scores / max_mi if max_mi > 0 else np.zeros_like(mi_scores)

                results = pd.DataFrame({
                    'feature': features,
                    'mutual_info': mi_scores,
                    'relative_mi': relative_mi
                })

            results = results.sort_values('mutual_info', ascending=False)
            return results

        except Exception as e:
            logger.warning(f"Could not compute mutual information: {e}")
            return pd.DataFrame()

    def analyze_residuals(self, predictions: pd.Series) -> Dict[str, Any]:
        """
        Analyze residuals for regression tasks.

        Normality is tested with Shapiro-Wilk, on a fixed-seed random subsample
        of 5000 residuals when there are more, so results are reproducible.

        Args:
            predictions: Predicted target values. A Series is matched by index, and may
                cover some of the rows. An array or list needs one value per row, or
                per row with a known target, in the same order.

        Returns:
            Dict containing residual statistics and test results

        Raises:
            ValidationError: If the predictions can't be matched to the rows
        """
        if self.task != 'regression':
            logger.warning("analyze_residuals() is only available for regression tasks")
            return {}

        actual, pred = self._match_predictions(predictions)

        if len(actual) == 0:
            logger.warning("No valid data for residual analysis")
            return {}

        residuals = actual - pred

        results = {
            'residual_mean': residuals.mean(),
            'residual_std': residuals.std(),
            'residual_min': residuals.min(),
            'residual_max': residuals.max(),
            'mae': np.abs(residuals).mean(),
            'rmse': np.sqrt((residuals ** 2).mean()),
            'r2_score': r2_score(actual, pred)
        }

        if len(residuals) >= MIN_NORMALITY_ROWS:
            try:
                shapiro_stat, shapiro_p = statistical_utils._shapiro(residuals)
                results['shapiro_stat'] = shapiro_stat
                results['shapiro_pvalue'] = shapiro_p
                results['residuals_normal'] = shapiro_p > ALPHA
            except Exception as e:
                logger.warning(f"Could not compute normality test on residuals: {e}")

        return results
