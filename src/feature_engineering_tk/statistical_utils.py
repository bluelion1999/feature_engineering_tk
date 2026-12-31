"""
Statistical utilities for robust statistical analysis.

This module provides utility functions for validating statistical assumptions,
calculating effect sizes, applying multiple testing corrections, and computing
confidence intervals. Designed to enhance the statistical rigor of the
Feature Engineering Toolkit.

Key Functions:
    - check_normality: Test normality assumption
    - check_homogeneity_of_variance: Test equal variance assumption
    - validate_sample_size: Validate sample size requirements
    - check_chi2_expected_frequencies: Validate chi-square assumptions
    - cohens_d: Calculate Cohen's d effect size
    - welch_anova: Compare group means without assuming equal variances
    - compare_pairs: Find out which groups differ (Tukey, Games-Howell, Dunn)
    - eta_squared: Calculate eta-squared effect size for ANOVA
    - epsilon_squared: Calculate epsilon-squared effect size for Kruskal-Wallis
    - cramers_v: Calculate Cramér's V effect size for chi-square
    - cohens_d_ci, eta_squared_ci, cramers_v_ci: Confidence intervals for effect sizes
    - detectable_effect, detectable_correlation: Smallest effect that a number of rows can find
    - apply_multiple_testing_correction: Apply FDR or Bonferroni correction
    - calculate_mean_ci: Calculate confidence interval for mean
    - calculate_correlation_ci: Calculate CI for correlation
    - bootstrap_ci: Bootstrap confidence interval for any statistic
"""

import logging
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

from ._columns import known_values
from .constants import (
    ALPHA,
    BOOTSTRAP_SAMPLES,
    CLIFFS_DELTA_LIMITS,
    COHENS_D_LIMITS,
    CONFIDENCE_LEVEL,
    CRAMERS_V_LIMITS,
    MAX_PERCENT_LOW_EXPECTED,
    MAX_SHAPIRO_ROWS,
    MIN_EXPECTED_FREQUENCY,
    MIN_GROUP_SIZE,
    MIN_NORMALITY_ROWS,
    PAIR_METHODS,
    POWER,
    RANDOM_STATE,
    RANGE_POINTS,
    VARIANCE_EXPLAINED_LIMITS,
)
from .exceptions import DataTypeError, InsufficientDataError, InvalidMethodError, ValidationError
from .utils import effect_size_name, warn_about_4_0

logger = logging.getLogger(__name__)


def _known_numbers(data: Any, durations: bool = False) -> np.ndarray:
    """Return the values that are not missing. Raise DataTypeError if they can't be averaged as numbers."""
    try:
        values = known_values(data)
    except (TypeError, ValueError) as error:
        raise DataTypeError(getattr(data, 'name', None), 'numbers', _type_name(data)) from error
    if values.dtype.kind == 'M' or (values.dtype.kind == 'm' and not durations):
        raise DataTypeError(getattr(data, 'name', None), 'numbers', _type_name(data))
    return values


def _type_name(data: Any) -> str:
    return str(getattr(data, 'dtype', type(data).__name__))


def _is_constant(values: np.ndarray) -> bool:
    # Rounding can leave constant values with a tiny variance
    return len(values) > 1 and values.min() == values.max()


def _shapiro(values: pd.Series) -> Tuple[float, float]:
    """Return the statistic and p-value of the Shapiro-Wilk test, on a random sample of long columns."""
    return stats.shapiro(values.sample(min(MAX_SHAPIRO_ROWS, len(values)), random_state=RANDOM_STATE))


# =====================================================
# ASSUMPTION VALIDATION FUNCTIONS
# =====================================================

def check_normality(data: Union[np.ndarray, pd.Series],
                    method: str = 'shapiro',
                    alpha: float = ALPHA) -> Dict[str, Any]:
    """
    Test normality assumption using Shapiro-Wilk or other tests.

    For large samples (n > 5000), uses a random subsample to avoid
    computational issues and overly sensitive results.

    Args:
        data: Data to test for normality
        method: Test to use ('shapiro', 'normaltest', 'anderson')
        alpha: Significance level (default 0.05). For method='anderson' on
            scipy >= 1.17, the p-value is interpolated from scipy's
            Anderson-Darling critical value table for the normal
            distribution, which only covers significance levels from 1% to
            15% (i.e. alpha in [0.01, 0.15]). Requesting an alpha outside
            that range still returns a usable result, but the interpolated
            p-value saturates at the nearest boundary (0.01 or 0.15) and a
            warning is logged. On scipy < 1.17 (no `method=` support in
            `scipy.stats.anderson`), alpha is instead matched to the
            closest of scipy's fixed significance levels (15%, 10%, 5%,
            2.5%, 1%) against the legacy critical-value table, with a
            warning if the match isn't exact.

    Returns:
        Dictionary containing:
        - test_name: Name of test performed
        - statistic: Test statistic
        - pvalue: P-value (interpolated for 'anderson'; see above)
        - is_normal: Boolean indicating if data appears normal
        - recommendation: Suggested course of action
        - sample_size: Actual sample size tested

    Example:
        >>> data = np.random.normal(0, 1, 1000)
        >>> result = check_normality(data)
        >>> print(result['is_normal'])
        True
    """
    # Convert to numpy array and remove NaN
    data_clean = known_values(data)

    n = len(data_clean)

    if n < MIN_NORMALITY_ROWS:
        logger.warning(f"Sample size too small for normality test (n={n})")
        return {
            'test_name': method,
            'statistic': None,
            'pvalue': None,
            'is_normal': False,
            'recommendation': 'Use non-parametric methods (insufficient data)',
            'sample_size': n
        }

    # For large samples, use subsample to avoid computational issues
    if n > MAX_SHAPIRO_ROWS and method == 'shapiro':
        logger.info(f"Large sample (n={n}), using random subsample of {MAX_SHAPIRO_ROWS} for Shapiro-Wilk test")
        # Use a local Generator instead of np.random.seed()/np.random.choice() so
        # this read-only analysis function does not mutate the caller's global
        # numpy random state as a side effect.
        rng = np.random.default_rng(RANDOM_STATE)
        data_clean = rng.choice(data_clean, size=MAX_SHAPIRO_ROWS, replace=False)
        n = MAX_SHAPIRO_ROWS

    # Perform normality test
    if method == 'shapiro':
        statistic, pvalue = stats.shapiro(data_clean)
        test_name = 'Shapiro-Wilk'
    elif method == 'normaltest':
        statistic, pvalue = stats.normaltest(data_clean)
        test_name = "D'Agostino-Pearson"
    elif method == 'anderson':
        # scipy >= 1.17 requires an explicit `method` to compute a p-value;
        # without it, `anderson()` emits a FutureWarning and, as of scipy
        # 1.19, drops `critical_values`/`significance_level`/`fit_result`
        # entirely. Using method='interpolate' opts into the non-deprecated
        # code path and returns a p-value interpolated from the same
        # critical-value table, which lets us honor an arbitrary `alpha`
        # the same way the shapiro/normaltest branches do. That table only
        # spans significance levels 1%-15% for the normal distribution, so
        # the interpolated p-value saturates at 0.01 or 0.15 for alpha
        # requested outside that range.
        #
        # scipy < 1.17 doesn't accept `method=` at all (raises TypeError),
        # so we fall back to the legacy critical_values/significance_level
        # table there and match `alpha` to the closest of scipy's fixed
        # significance levels instead of silently ignoring it.
        anderson_alpha_range = (0.01, 0.15)
        try:
            result = stats.anderson(data_clean, dist='norm', method='interpolate')
            statistic = result.statistic
            pvalue = result.pvalue
            critical_value = None
            if not (anderson_alpha_range[0] <= alpha <= anderson_alpha_range[1]):
                logger.warning(
                    f"alpha={alpha} is outside the range scipy's Anderson-Darling "
                    f"p-value table supports for the normal distribution "
                    f"({anderson_alpha_range[0]}-{anderson_alpha_range[1]}). The "
                    f"interpolated p-value will saturate at the nearest boundary, "
                    f"so the is_normal result may be imprecise."
                )
            is_normal = pvalue > alpha
        except TypeError:
            result = stats.anderson(data_clean, dist='norm')
            statistic = result.statistic
            pvalue = None
            significance_levels = np.asarray(result.significance_level) / 100.0
            idx = int(np.argmin(np.abs(significance_levels - alpha)))
            critical_value = result.critical_values[idx]
            matched_alpha = significance_levels[idx]
            if not np.isclose(matched_alpha, alpha, atol=1e-9):
                logger.warning(
                    f"This scipy version's Anderson-Darling API only supports a "
                    f"fixed set of significance levels ({significance_levels.tolist()}); "
                    f"alpha={alpha} was mapped to the closest one, {matched_alpha}."
                )
            is_normal = statistic < critical_value

        return {
            'test_name': 'Anderson-Darling',
            'statistic': statistic,
            'pvalue': pvalue,
            'critical_value': critical_value,
            'is_normal': is_normal,
            'recommendation': 'Use parametric methods' if is_normal else 'Use non-parametric methods',
            'sample_size': n
        }
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'shapiro', 'normaltest', or 'anderson'")

    is_normal = pvalue > alpha

    return {
        'test_name': test_name,
        'statistic': statistic,
        'pvalue': pvalue,
        'is_normal': is_normal,
        'recommendation': 'Use parametric methods' if is_normal else 'Use non-parametric methods',
        'sample_size': n
    }


def check_homogeneity_of_variance(groups: List[Union[np.ndarray, pd.Series]],
                                   method: str = 'levene',
                                   alpha: float = ALPHA) -> Dict[str, Any]:
    """
    Test equal variance assumption using Levene's test or Bartlett's test.

    Levene's test is more robust to non-normality than Bartlett's test.

    Args:
        groups: List of arrays/series representing different groups
        method: Test to use ('levene' or 'bartlett')
        alpha: Significance level (default 0.05)

    Returns:
        Dictionary containing:
        - test_name: Name of test performed
        - statistic: Test statistic
        - pvalue: P-value
        - equal_variances: Boolean indicating if variances are equal
        - recommendation: Suggested course of action
        - group_sizes: Sample sizes per group
        - group_variances: Variance of each group

    Example:
        >>> group1 = np.random.normal(0, 1, 100)
        >>> group2 = np.random.normal(0, 1, 100)
        >>> result = check_homogeneity_of_variance([group1, group2])
        >>> print(result['equal_variances'])
        True
    """
    # Clean groups (remove NaN)
    groups_clean = [known_values(g) for g in groups]

    # Check if we have at least 2 groups
    if len(groups_clean) < 2:
        raise ValueError("Need at least 2 groups to test homogeneity of variance")

    # Check if all groups have sufficient data
    group_sizes = [len(g) for g in groups_clean]
    if any(size < 2 for size in group_sizes):
        logger.warning(f"Some groups have insufficient data: {group_sizes}")
        return {
            'test_name': method,
            'statistic': None,
            'pvalue': None,
            'equal_variances': False,
            'recommendation': 'Use robust methods (insufficient data in some groups)',
            'group_sizes': group_sizes,
            'group_variances': None
        }

    # Perform homogeneity test
    if method == 'levene':
        statistic, pvalue = stats.levene(*groups_clean)
        test_name = "Levene's test"
    elif method == 'bartlett':
        statistic, pvalue = stats.bartlett(*groups_clean)
        test_name = "Bartlett's test"
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'levene' or 'bartlett'")

    equal_variances = pvalue > alpha
    group_variances = [np.var(g, ddof=1) for g in groups_clean]

    return {
        'test_name': test_name,
        'statistic': statistic,
        'pvalue': pvalue,
        'equal_variances': equal_variances,
        'recommendation': 'Use standard ANOVA' if equal_variances else "Use Welch's ANOVA or non-parametric methods",
        'group_sizes': group_sizes,
        'group_variances': group_variances
    }


def validate_sample_size(groups: Union[List[Union[np.ndarray, pd.Series]], np.ndarray, pd.Series],
                        test_type: str = 'anova',
                        min_size: int = MIN_GROUP_SIZE) -> Dict[str, Any]:
    """
    Validate sample size requirements for statistical tests.

    Recommended minimum sizes:
    - ANOVA: 30 per group for CLT to apply
    - t-test: 30 per group (or 20 if normality holds)
    - Chi-square: 5 expected counts per cell
    - Correlation: 20+ for reliable estimates

    Args:
        groups: Single array or list of arrays representing groups
        test_type: Type of test ('anova', 'ttest', 'chi2', 'correlation')
        min_size: Minimum recommended sample size

    Returns:
        Dictionary containing:
        - sufficient: Boolean indicating if sample size is adequate
        - actual_sizes: List of actual sample sizes
        - recommended_min: Recommended minimum size
        - warning: Warning message if insufficient (None otherwise)

    Example:
        >>> group1 = np.random.normal(0, 1, 50)
        >>> group2 = np.random.normal(0, 1, 50)
        >>> result = validate_sample_size([group1, group2], test_type='anova')
        >>> print(result['sufficient'])
        True
    """
    # Handle single array case
    if not isinstance(groups, list):
        groups = [groups]

    # Get sizes (after removing NaN)
    actual_sizes = [len(known_values(g)) for g in groups]

    # Determine recommended minimum based on test type
    if test_type in ['anova', 'ttest']:
        recommended_min = min_size
        sufficient = all(size >= recommended_min for size in actual_sizes)
        warning_msg = f"Some groups below recommended n={recommended_min}: {actual_sizes}" if not sufficient else None
    elif test_type == 'chi2':
        # For chi-square, min_size refers to expected cell frequency
        recommended_min = min_size
        total_n = sum(actual_sizes)
        sufficient = total_n >= recommended_min * len(groups)
        warning_msg = f"Total sample size {total_n} may be insufficient for chi-square" if not sufficient else None
    elif test_type == 'correlation':
        recommended_min = min_size
        n = actual_sizes[0] if actual_sizes else 0
        sufficient = n >= recommended_min
        warning_msg = f"Sample size {n} below recommended n={recommended_min}" if not sufficient else None
    else:
        recommended_min = min_size
        sufficient = all(size >= recommended_min for size in actual_sizes)
        warning_msg = f"Some groups below recommended n={recommended_min}" if not sufficient else None

    return {
        'sufficient': sufficient,
        'actual_sizes': actual_sizes,
        'recommended_min': recommended_min,
        'warning': warning_msg
    }


def check_chi2_expected_frequencies(contingency_table: Union[np.ndarray, pd.DataFrame],
                                    min_expected: float = float(MIN_EXPECTED_FREQUENCY)) -> Dict[str, Any]:
    """
    Check if chi-square test is valid based on expected cell frequencies.

    Chi-square test requires expected frequencies ≥5 in at least 80% of cells.
    For 2x2 tables with small samples, Fisher's exact test is recommended.

    Args:
        contingency_table: Contingency table (2D array or DataFrame)
        min_expected: Minimum expected frequency (default 5.0)

    Returns:
        Dictionary containing:
        - valid: Boolean indicating if chi-square is valid
        - min_expected_freq: Minimum expected frequency found
        - percent_cells_below_threshold: Percentage of cells below min_expected
        - recommendation: Suggested test to use
        - expected_frequencies: Full table of expected frequencies

    Example:
        >>> table = np.array([[10, 15], [20, 25]])
        >>> result = check_chi2_expected_frequencies(table)
        >>> print(result['valid'])
        True
    """
    # As floats, because the products below can be too large for small integer types
    table = np.asarray(contingency_table, dtype=float)

    if table.ndim != 2:
        raise ValueError("Contingency table must be 2-dimensional")

    # Calculate expected frequencies
    row_totals = table.sum(axis=1, keepdims=True)
    col_totals = table.sum(axis=0, keepdims=True)
    total = table.sum()

    expected = (row_totals @ col_totals) / total

    # Check validity
    below_threshold = expected < min_expected
    percent_below = 100 * below_threshold.sum() / expected.size
    min_expected_freq = expected.min()

    # Chi-square is valid if <20% of cells have expected frequency <5
    valid = percent_below < MAX_PERCENT_LOW_EXPECTED

    # Special case: 2x2 table with small samples
    is_2x2 = table.shape == (2, 2)
    if is_2x2 and min_expected_freq < MIN_EXPECTED_FREQUENCY:
        recommendation = "Use Fisher's exact test (2x2 table with low expected frequencies)"
    elif valid:
        recommendation = "Chi-square test is appropriate"
    else:
        recommendation = f"Chi-square may be invalid ({percent_below:.1f}% of cells below {min_expected}); consider Fisher's exact test or combining categories"

    return {
        'valid': valid,
        'min_expected_freq': min_expected_freq,
        'percent_cells_below_threshold': percent_below,
        'recommendation': recommendation,
        'expected_frequencies': expected
    }


# =====================================================
# GROUP COMPARISON
# =====================================================

def welch_anova(groups: List[Union[np.ndarray, pd.Series]]) -> Dict[str, float]:
    """
    Compare group means with Welch's ANOVA, which does not assume equal variances.

    For two groups this is equivalent to Welch's t-test (F = t^2, same p-value).

    Args:
        groups: List of arrays/series, one per group. NaN values are ignored.

    Returns:
        Dictionary containing:
        - statistic: Welch's F-statistic
        - pvalue: P-value
        - df_between: Numerator degrees of freedom (number of groups - 1)
        - df_within: Welch-adjusted denominator degrees of freedom

    Raises:
        ValueError: If there are fewer than 2 groups, or any group has fewer
            than 2 values or zero variance (the test is undefined there)

    Example:
        >>> result = welch_anova([[1.0, 2.0, 3.0], [2.0, 6.0, 10.0]])
        >>> print(result['df_between'])
        1.0
    """
    groups_clean = [known_values(g).astype(float) for g in groups]

    if len(groups_clean) < 2:
        raise ValueError("Welch's ANOVA needs at least 2 groups")
    if any(len(g) < 2 for g in groups_clean):
        raise ValueError("Welch's ANOVA needs at least 2 values in every group")
    # Compare values rather than np.var(): rounding can leave a constant group
    # with a tiny non-zero variance, which would dominate the weights.
    if any(np.all(g == g[0]) for g in groups_clean):
        raise ValueError("Welch's ANOVA is undefined when a group has zero variance")

    result = anova_oneway(groups_clean, use_var='unequal')
    df_between, df_within = result.df

    return {
        'statistic': float(result.statistic),
        'pvalue': float(result.pvalue),
        'df_between': float(df_between),
        'df_within': float(df_within)
    }


def _mean_differences(groups: List[np.ndarray], first: np.ndarray, second: np.ndarray,
                      equal_variances: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the difference in means, its scale, the degrees of freedom and Cohen's d for each pair of groups.

    The difference divided by its scale follows the studentized range distribution
    if the groups don't differ. The scale is NaN where the test is undefined.
    """
    sizes = np.array([len(group) for group in groups])
    means = np.array([group.mean() for group in groups])
    variances = np.array([group.var(ddof=1) if len(group) > 1 and not _is_constant(group) else np.nan
                          for group in groups])
    if equal_variances:  # Tukey-Kramer: one variance for all groups
        constant = np.array([_is_constant(group) or len(group) == 1 for group in groups])
        within = np.where(constant, 0, variances)
        freedom = sizes.sum() - len(groups)
        pooled = ((sizes - 1) * within).sum() / freedom if freedom and not constant.all() else np.nan
        spread, deviation = pooled / sizes, np.sqrt(pooled)
        freedoms = np.full(len(first), float(freedom))
    else:  # Games-Howell: Welch's degrees of freedom for each pair
        with np.errstate(divide='ignore', invalid='ignore'):
            spread, deviation = variances / sizes, np.sqrt((variances[first] + variances[second]) / 2)
            freedoms = (spread[first] + spread[second]) ** 2 / (
                spread[first] ** 2 / (sizes[first] - 1) + spread[second] ** 2 / (sizes[second] - 1))
    difference = means[first] - means[second]
    return difference, np.sqrt((spread[first] + spread[second]) / 2), freedoms, difference / deviation


def _critical_ranges(n_groups: int, freedoms: np.ndarray, confidence: float) -> np.ndarray:
    """
    Return the studentized range that is exceeded by chance with probability 1 - confidence.

    Each takes about 0.3 seconds to compute. For many different degrees of freedom, a few
    are computed and the others interpolated, because the values are smooth in 1 / freedoms.
    """
    known = np.isfinite(freedoms)
    ranges = np.full(len(freedoms), np.nan)
    inverse = 1 / freedoms[known]
    points = np.unique(inverse)
    if len(points) > RANGE_POINTS:
        points = np.linspace(points[0], points[-1], RANGE_POINTS)
    if len(points):
        exact = [stats.studentized_range.ppf(confidence, n_groups, 1 / point) for point in points]
        ranges[known] = CubicSpline(points, exact)(inverse) if len(points) == RANGE_POINTS else np.interp(
            inverse, points, exact)
    return ranges


def _rank_differences(groups: List[np.ndarray], first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return Dunn's z statistic for each pair of groups, corrected for ties."""
    sizes = np.array([len(group) for group in groups])
    total = sizes.sum()
    ranks = stats.rankdata(np.concatenate(groups))
    counts = np.unique(ranks, return_counts=True)[1].astype(float)
    variance = total * (total + 1) / 12 - (counts ** 3 - counts).sum() / (12 * (total - 1))
    if len(counts) == 1:
        variance = np.nan  # all values are equal
    means = np.array([part.mean() for part in np.split(ranks, np.cumsum(sizes)[:-1])])
    return (means[first] - means[second]) / np.sqrt(variance * (1 / sizes[first] + 1 / sizes[second]))


def compare_pairs(groups: List[Union[np.ndarray, pd.Series]],
                  method: str = 'tukey',
                  labels: Optional[List[Any]] = None,
                  confidence: float = CONFIDENCE_LEVEL) -> pd.DataFrame:
    """
    Compare every pair of groups, to find out which ones differ.

    The p-values already account for the number of pairs, so compare them with
    your significance level directly.

    Args:
        groups: List of arrays/series, one per group. NaN values are ignored.
        method: Match it with the test that compared all groups at once:
            - 'tukey': After ANOVA. Assumes equal variances (Tukey-Kramer)
            - 'games_howell': After Welch's ANOVA. Allows unequal variances
            - 'dunn': After Kruskal-Wallis. Compares ranks, corrected with Holm's method
        labels: Names of the groups. The default is their position
        confidence: Confidence level of the intervals

    Returns:
        DataFrame with one row per pair:
        - group1, group2: The groups
        - difference: Mean of group1 minus mean of group2. For 'dunn', the medians
        - ci_lower, ci_upper: Interval for the difference, which allows for all pairs. Not for 'dunn'
        - statistic: The test statistic
        - pvalue: Corrected p-value. NaN if undefined, for example without any variance
        - effect_size: Cohen's d, from the standard deviation within all groups, or for
          'games_howell' within the two. For 'dunn', Cliff's delta: how much more often a value of
          group1 is higher than one of group2 than the reverse, from -1 to 1
        - effect_interpretation: 'negligible', 'small', 'medium', 'large' or 'undefined'

    Raises:
        InvalidMethodError: If method is unknown
        InsufficientDataError: If there are fewer than two groups, or a group has no values
        ValidationError: If there isn't one label per group

    Example:
        >>> compare_pairs([[1, 2, 3], [2, 3, 4], [7, 8, 9]], labels=['a', 'b', 'c'])
    """
    if method not in PAIR_METHODS:
        raise InvalidMethodError(method, PAIR_METHODS)
    values = [_known_numbers(group).astype(float) for group in groups]
    if len(values) < 2:
        raise InsufficientDataError('comparing pairs of groups', required=2, actual=len(values))
    if any(len(group) == 0 for group in values):
        raise InsufficientDataError('comparing pairs of groups', required=1, actual=0)
    labels = list(range(len(values))) if labels is None else list(labels)
    if len(labels) != len(values):
        raise ValidationError(f"There are {len(values)} groups, but {len(labels)} labels")

    first, second = np.array(list(combinations(range(len(values)), 2))).T
    pairs: Dict[str, Any] = {'group1': [labels[i] for i in first], 'group2': [labels[i] for i in second]}
    if method == 'dunn':
        medians = np.array([np.median(group) for group in values])
        pairs['difference'] = medians[first] - medians[second]
        pairs['statistic'] = _rank_differences(values, first, second)
        pvalues = 2 * stats.norm.sf(np.abs(pairs['statistic']))
        pairs['pvalue'] = apply_multiple_testing_correction(pvalues, method='holm')['corrected_pvalues']
        # Only the statistic is needed, and the exact p-value is slow
        wins = [stats.mannwhitneyu(values[i], values[j], method='asymptotic').statistic for i, j in zip(first, second)]
        effects = [2 * won / (len(values[i]) * len(values[j])) - 1 for won, i, j in zip(wins, first, second)]
        limits = CLIFFS_DELTA_LIMITS
    else:
        difference, scale, freedoms, effects = _mean_differences(values, first, second, method == 'tukey')
        margin = _critical_ranges(len(values), np.where(np.isnan(scale), np.nan, freedoms), confidence) * scale
        pairs.update(difference=difference, ci_lower=difference - margin, ci_upper=difference + margin,
                     statistic=difference / scale)
        pairs['pvalue'] = stats.studentized_range.sf(np.abs(pairs['statistic']), len(values), freedoms)
        limits = COHENS_D_LIMITS
    pairs['effect_size'] = effects
    pairs['effect_interpretation'] = [effect_size_name(abs(effect), limits) for effect in effects]
    return pd.DataFrame(pairs)


# =====================================================
# EFFECT SIZE CALCULATIONS
# =====================================================

def _describe_effect_size(value: float, limits: Sequence[float], symbol: str) -> Dict[str, str]:
    """Return an effect size's name and a sentence with the limits it lies between."""
    name = effect_size_name(value, limits)
    small, medium, large = limits
    ranges = {
        'negligible': f"{symbol} < {small}",
        'small': f"{small} ≤ {symbol} < {medium}",
        'medium': f"{medium} ≤ {symbol} < {large}",
        'large': f"{symbol} ≥ {large}",
    }
    description = f"{name.capitalize()} effect size ({ranges[name]})" if name in ranges \
        else "Cannot interpret (zero variance)"
    return {'interpretation': name, 'description': description}


def _interpret_variance_explained(value: float, symbol: str) -> Dict[str, Any]:
    """
    Interpret a proportion-of-variance effect size.

    Args:
        value: Effect size; NaN is reported as 'undefined'
        symbol: Symbol to show in the description (e.g. 'η²')

    Returns:
        Dictionary with interpretation, percent_variance_explained, description
    """
    effect = _describe_effect_size(value, VARIANCE_EXPLAINED_LIMITS, symbol)

    return {
        'interpretation': effect['interpretation'],
        'percent_variance_explained': 0.0 if np.isnan(value) else value * 100,
        'description': effect['description']
    }


def cohens_d(group1: Union[np.ndarray, pd.Series],
             group2: Union[np.ndarray, pd.Series],
             pooled: bool = True) -> Dict[str, Any]:
    """
    Calculate Cohen's d effect size for difference between two groups.

    Cohen's d interpretation:
    - Small: d = 0.2
    - Medium: d = 0.5
    - Large: d = 0.8

    Args:
        group1: First group data
        group2: Second group data
        pooled: Use pooled standard deviation (default True)

    Returns:
        Dictionary containing:
        - cohens_d: Cohen's d value
        - interpretation: Effect size interpretation ('negligible', 'small', 'medium', 'large')
        - description: Detailed interpretation
        - mean_diff: Mean difference between groups
        - pooled_std: Pooled standard deviation (if pooled=True)

    Example:
        >>> group1 = np.random.normal(0, 1, 100)
        >>> group2 = np.random.normal(0.5, 1, 100)
        >>> result = cohens_d(group1, group2)
        >>> print(result['interpretation'])
        'medium'
    """
    # Clean data
    g1_clean = _known_numbers(group1)
    g2_clean = _known_numbers(group2)

    # Calculate means
    mean1 = np.mean(g1_clean)
    mean2 = np.mean(g2_clean)
    mean_diff = mean1 - mean2

    # Calculate standard deviation
    if pooled:
        n1 = len(g1_clean)
        n2 = len(g2_clean)
        var1 = np.var(g1_clean, ddof=1)
        var2 = np.var(g2_clean, ddof=1)
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        denominator = pooled_std
    else:
        # Use SD of group 1 (control group)
        denominator = np.std(g1_clean, ddof=1)

    if _is_constant(g1_clean) and (not pooled or _is_constant(g2_clean)):
        denominator = 0.0

    # Calculate Cohen's d
    if denominator == 0:
        logger.warning("Zero standard deviation, cannot calculate Cohen's d")
        d = np.nan
    else:
        d = mean_diff / denominator

    # Interpret effect size
    effect = _describe_effect_size(abs(d), COHENS_D_LIMITS, 'd')

    return {
        'cohens_d': d,
        'interpretation': effect['interpretation'],
        'description': effect['description'],
        'mean_diff': mean_diff,
        'pooled_std': denominator if pooled else None
    }


def eta_squared(groups: List[Union[np.ndarray, pd.Series]],
                f_statistic: Optional[float] = None,
                df_between: Optional[int] = None,
                df_within: Optional[int] = None) -> Dict[str, Any]:
    """
    Calculate eta-squared (η²) effect size for ANOVA.

    Eta-squared represents the proportion of variance explained by group membership.

    Interpretation:
    - Small: η² = 0.01 (1% of variance)
    - Medium: η² = 0.06 (6% of variance)
    - Large: η² = 0.14 (14% of variance)

    Args:
        groups: List of group data (alternative to providing F-statistic)
        f_statistic: F-statistic from ANOVA (optional)
        df_between: Between-groups degrees of freedom (optional)
        df_within: Within-groups degrees of freedom (optional)

    Returns:
        Dictionary containing:
        - eta_squared: η² value
        - interpretation: Effect size interpretation
        - percent_variance_explained: Percentage of variance explained
        - description: Detailed interpretation

    Example:
        >>> group1 = np.random.normal(0, 1, 100)
        >>> group2 = np.random.normal(0.5, 1, 100)
        >>> result = eta_squared([group1, group2])
        >>> print(result['percent_variance_explained'])
        6.2
    """
    # Calculate from raw data if groups provided
    if groups is not None:
        groups_clean = [_known_numbers(g, durations=True) for g in groups]
        all_data = np.concatenate(groups_clean)

        # Calculate SS_between and SS_total
        grand_mean = np.mean(all_data)
        ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups_clean)
        ss_total = np.sum((all_data - grand_mean) ** 2)

        # Calculate eta-squared
        if ss_total == 0 or _is_constant(all_data):
            eta_sq = np.nan
        else:
            eta_sq = ss_between / ss_total
    elif f_statistic is not None and df_between is not None and df_within is not None:
        # Calculate from F-statistic
        eta_sq = (df_between * f_statistic) / (df_between * f_statistic + df_within)
    else:
        raise ValueError("Must provide either 'groups' or all of (f_statistic, df_between, df_within)")

    return {
        'eta_squared': eta_sq,
        **_interpret_variance_explained(eta_sq, 'η²')
    }


def epsilon_squared(h_statistic: float, n: int) -> Dict[str, Any]:
    """
    Calculate epsilon-squared (ε²) effect size for the Kruskal-Wallis H-test.

    Computed as H / (n - 1): the proportion of variance in the ranks explained
    by group membership. Interpreted with the eta-squared cutoffs:
    - Small: ε² = 0.01
    - Medium: ε² = 0.06
    - Large: ε² = 0.14

    Args:
        h_statistic: H-statistic from the Kruskal-Wallis test
        n: Total number of observations across all groups

    Returns:
        Dictionary containing:
        - epsilon_squared: ε² value (NaN if n < 2 or h_statistic is NaN)
        - interpretation: Effect size interpretation ('undefined' if NaN)
        - percent_variance_explained: Percentage of rank variance explained
        - description: Detailed interpretation

    Example:
        >>> result = epsilon_squared(h_statistic=10.0, n=101)
        >>> print(result['interpretation'])
        medium
    """
    epsilon_sq = h_statistic / (n - 1) if n > 1 else np.nan

    return {
        'epsilon_squared': epsilon_sq,
        **_interpret_variance_explained(epsilon_sq, 'ε²')
    }


def cramers_v(contingency_table: Union[np.ndarray, pd.DataFrame],
              correction: Optional[bool] = None,
              bias_correction: bool = False) -> Dict[str, Any]:
    """
    Calculate Cramér's V effect size for chi-square test.

    Cramér's V is a measure of association between two categorical variables.

    Interpretation (for df* = min(rows-1, cols-1)):
    - df* = 1: Small (0.10), Medium (0.30), Large (0.50)
    - df* = 2: Small (0.07), Medium (0.21), Large (0.35)
    - df* = 3+: Small (0.06), Medium (0.17), Large (0.29)

    Args:
        contingency_table: Contingency table (2D array or DataFrame)
        correction: Passed straight through to `scipy.stats.chi2_contingency`
            as its `correction` argument, which applies Yates' continuity
            correction. The default is True, and False from version 4.0 on. Yates' correction is only applied by
            scipy for 2x2 tables and adjusts the underlying chi-square
            *test statistic* to better approximate the discrete data with
            the continuous chi-square distribution -- it is a
            continuity/test-accuracy adjustment, NOT a "bias correction for
            small samples" for Cramér's V itself. Despite the name overlap,
            this is a different concept from `bias_correction` below.
        bias_correction: If True, also compute the sample-size bias-corrected
            Cramér's V (Bergsma & Wicher, 2013), which corrects for the
            well-documented upward bias of the standard Cramér's V estimator
            in small samples. When True, the returned 'cramers_v' value is
            this bias-corrected estimate, and the uncorrected estimate is
            additionally available as 'cramers_v_uncorrected'. Default False
            (preserves prior behavior/output shape).

    Returns:
        Dictionary containing:
        - cramers_v: Cramér's V value (bias-corrected if bias_correction=True)
        - cramers_v_uncorrected: Uncorrected Cramér's V (only present if
          bias_correction=True)
        - bias_correction_applied: Whether bias_correction was used
        - interpretation: Effect size interpretation
        - description: Detailed interpretation
        - chi2_statistic: Chi-square statistic
        - pvalue: P-value from chi-square test

    Example:
        >>> table = np.array([[10, 15], [20, 25]])
        >>> result = cramers_v(table)
        >>> print(result['interpretation'])
        'small'
    """
    # Convert to numpy array
    table = np.asarray(contingency_table)

    if table.ndim != 2:
        raise ValueError("Contingency table must be 2-dimensional")

    if correction is None:
        correction = True
        if table.shape == (2, 2):
            warn_about_4_0("cramers_v() will not use Yates' correction for 2x2 tables, which makes the effect look "
                           "smaller. Pass correction=True to keep it, or correction=False for the new result")

    # Perform chi-square test
    chi2_stat, pvalue, dof, expected = stats.chi2_contingency(table, correction=correction)

    # Calculate Cramér's V
    n = table.sum()
    min_dim = min(table.shape[0], table.shape[1]) - 1

    if n == 0 or min_dim == 0:
        v = np.nan
    else:
        v = np.sqrt(chi2_stat / (n * min_dim))

    v_uncorrected = v
    if bias_correction and n > 1 and not np.isnan(v):
        # Bergsma & Wicher (2013) bias-corrected Cramér's V.
        rows, cols = table.shape
        phi2 = chi2_stat / n
        phi2_tilde = max(0.0, phi2 - ((cols - 1) * (rows - 1)) / (n - 1))
        rows_tilde = rows - ((rows - 1) ** 2) / (n - 1)
        cols_tilde = cols - ((cols - 1) ** 2) / (n - 1)
        denom = min(rows_tilde - 1, cols_tilde - 1)
        if denom <= 0:
            logger.warning("Bias-corrected Cramér's V denominator <= 0, returning NaN")
            v = np.nan
        else:
            v = np.sqrt(phi2_tilde / denom)

    # The limits depend on the smaller dimension of the table
    interpretation = effect_size_name(v, CRAMERS_V_LIMITS.get(min_dim, CRAMERS_V_LIMITS[3]))
    if np.isnan(v):
        description = "Cannot interpret (invalid table)"
    else:
        table_name = {1: '2x2 table', 2: '3xK table'}.get(min_dim, 'large table')
        description = f"{interpretation.capitalize()} effect size for {table_name} (V = {v:.3f})"

    result = {
        'cramers_v': v,
        'interpretation': interpretation,
        'description': description,
        'chi2_statistic': chi2_stat,
        'pvalue': pvalue,
        'bias_correction_applied': bias_correction
    }
    if bias_correction:
        result['cramers_v_uncorrected'] = v_uncorrected
    return result


def pearson_r_to_d(r: float) -> float:
    """
    Convert Pearson correlation r to Cohen's d for effect size comparison.

    Args:
        r: Pearson correlation coefficient

    Returns:
        Cohen's d equivalent

    Example:
        >>> r = 0.5
        >>> d = pearson_r_to_d(r)
        >>> print(f"r={r} is approximately d={d:.2f}")
        r=0.5 is approximately d=1.15
    """
    if abs(r) >= 1:
        return np.inf if r > 0 else -np.inf
    return 2 * r / np.sqrt(1 - r ** 2)


# =====================================================
# MULTIPLE TESTING CORRECTION
# =====================================================

def apply_multiple_testing_correction(pvalues: Union[List[float], np.ndarray],
                                      method: str = 'fdr_bh',
                                      alpha: float = ALPHA) -> Dict[str, Any]:
    """
    Apply multiple testing correction to p-values.

    Available methods:
    - 'bonferroni': Bonferroni correction (most conservative)
    - 'holm': Holm-Bonferroni (less conservative)
    - 'fdr_bh': Benjamini-Hochberg FDR control (recommended for exploratory analysis)
    - 'fdr_by': Benjamini-Yekutieli FDR control (for dependent tests)

    NaN p-values (undefined tests) are left out of the family, so they do not
    affect the correction of the others. They stay NaN and are never rejected.

    Args:
        pvalues: Array of p-values to correct; may contain NaN
        method: Correction method (default 'fdr_bh')
        alpha: Family-wise error rate (default 0.05)

    Returns:
        Dictionary containing:
        - corrected_pvalues: Corrected p-values (NaN where the input is NaN)
        - reject: Boolean array indicating significance after correction
        - method: Correction method used
        - alpha: Significance level used
        - num_significant_raw: Number significant before correction
        - num_significant_corrected: Number significant after correction

    Raises:
        InsufficientDataError: If pvalues is empty. statsmodels'
            multipletests() has no defined behavior for zero p-values and
            crashes with a low-level, confusing ZeroDivisionError rather
            than a clean, catchable error.
        ValueError: If any non-NaN p-value is outside [0, 1]

    Example:
        >>> pvalues = [0.01, 0.04, 0.03, 0.50]
        >>> result = apply_multiple_testing_correction(pvalues)
        >>> print(result['reject'])
        [True True True False]
    """
    pvalues_array = np.asarray(pvalues, dtype=float)

    if pvalues_array.size == 0:
        raise InsufficientDataError(
            operation='multiple testing correction',
            required=1,
            actual=0
        )

    # Validate p-values
    if np.any((pvalues_array < 0) | (pvalues_array > 1)):
        raise ValueError("All p-values must be between 0 and 1")

    # Apply correction using statsmodels, to the defined p-values only
    defined = ~np.isnan(pvalues_array)
    corrected_pvals = np.full(pvalues_array.shape, np.nan)
    reject = np.zeros(pvalues_array.shape, dtype=bool)
    if defined.any():
        reject[defined], corrected_pvals[defined], _, _ = multipletests(
            pvalues_array[defined],
            alpha=alpha,
            method=method,
            is_sorted=False,
            returnsorted=False
        )

    # Count significant tests
    num_sig_raw = np.sum(pvalues_array < alpha)
    num_sig_corrected = np.sum(reject)

    return {
        'corrected_pvalues': corrected_pvals,
        'reject': reject,
        'method': method,
        'alpha': alpha,
        'num_significant_raw': int(num_sig_raw),
        'num_significant_corrected': int(num_sig_corrected)
    }


# =====================================================
# CONFIDENCE INTERVAL UTILITIES
# =====================================================

def calculate_mean_ci(data: Union[np.ndarray, pd.Series],
                     confidence: float = CONFIDENCE_LEVEL) -> Dict[str, Any]:
    """
    Calculate confidence interval for the mean using t-distribution.

    Args:
        data: Data array
        confidence: Confidence level (default 0.95)

    Returns:
        Dictionary containing:
        - mean: Sample mean
        - ci_lower: Lower confidence bound
        - ci_upper: Upper confidence bound
        - confidence_level: Confidence level used
        - margin_of_error: Margin of error
        - standard_error: Standard error of the mean

    Example:
        >>> data = np.random.normal(100, 15, 50)
        >>> result = calculate_mean_ci(data, confidence=0.95)
        >>> print(f"Mean: {result['mean']:.2f} [{result['ci_lower']:.2f}, {result['ci_upper']:.2f}]")
        Mean: 99.23 [95.12, 103.34]
    """
    # Clean data
    data_clean = _known_numbers(data)

    n = len(data_clean)
    if n < 2:
        return {
            'mean': np.mean(data_clean) if n == 1 else np.nan,
            'ci_lower': np.nan,
            'ci_upper': np.nan,
            'confidence_level': confidence,
            'margin_of_error': np.nan,
            'standard_error': np.nan
        }

    # Calculate statistics
    mean = np.mean(data_clean)
    se = stats.sem(data_clean)  # Standard error
    margin = se * stats.t.ppf((1 + confidence) / 2, n - 1)

    ci_lower = mean - margin
    ci_upper = mean + margin

    return {
        'mean': mean,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'confidence_level': confidence,
        'margin_of_error': margin,
        'standard_error': se
    }


def calculate_correlation_ci(r: float,
                             n: int,
                             confidence: float = CONFIDENCE_LEVEL,
                             method: str = 'pearson') -> Dict[str, Any]:
    """
    Calculate confidence interval for a correlation using Fisher Z-transformation.

    The standard error in Z-space depends on the correlation type:
    - 'pearson': 1 / sqrt(n - 3)
    - 'spearman': sqrt((1 + r^2 / 2) / (n - 3)) (Bonett & Wright, 2000)

    Args:
        r: Correlation coefficient
        n: Sample size
        confidence: Confidence level (default 0.95)
        method: Type of correlation r is, 'pearson' (default) or 'spearman'

    Returns:
        Dictionary containing:
        - r: Correlation coefficient
        - ci_lower: Lower confidence bound (NaN if |r| >= 1 or n < 4)
        - ci_upper: Upper confidence bound (NaN if |r| >= 1 or n < 4)
        - confidence_level: Confidence level used

    Raises:
        ValueError: If method is not 'pearson' or 'spearman'

    Example:
        >>> result = calculate_correlation_ci(r=0.5, n=100)
        >>> print(f"r = {result['r']:.2f} [{result['ci_lower']:.2f}, {result['ci_upper']:.2f}]")
        r = 0.50 [0.33, 0.64]
    """
    if method not in ('pearson', 'spearman'):
        raise ValueError(f"Unknown method '{method}'. Use 'pearson' or 'spearman'")

    if abs(r) >= 1:
        # The Fisher Z-transformation is undefined at r = +-1 (arctanh(+-1) is
        # +-inf). Because np.tanh saturates at +-1 for infinite input rather
        # than raising, naively continuing through the math below would
        # silently produce a zero-width CI of [r, r] -- which reads as
        # perfect certainty rather than "this cannot be computed". Return
        # NaN bounds instead, matching the n < 4 branch below.
        logger.warning(f"Correlation |r| >= 1 (r={r}), CI cannot be computed via Fisher Z-transformation")
        return {
            'r': r,
            'ci_lower': np.nan,
            'ci_upper': np.nan,
            'confidence_level': confidence
        }

    if n < 4:
        return {
            'r': r,
            'ci_lower': np.nan,
            'ci_upper': np.nan,
            'confidence_level': confidence
        }

    # Fisher Z-transformation
    z = np.arctanh(r)
    variance_factor = 1 + r ** 2 / 2 if method == 'spearman' else 1
    se = np.sqrt(variance_factor / (n - 3))
    z_crit = stats.norm.ppf((1 + confidence) / 2)

    # CI in Z-space
    z_lower = z - z_crit * se
    z_upper = z + z_crit * se

    # Transform back to r-space
    ci_lower = np.tanh(z_lower)
    ci_upper = np.tanh(z_upper)

    return {
        'r': r,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'confidence_level': confidence
    }


def bootstrap_ci(data: Union[np.ndarray, pd.Series],
                statistic_func: Callable[[np.ndarray], float],
                n_bootstrap: int = BOOTSTRAP_SAMPLES,
                confidence: float = CONFIDENCE_LEVEL,
                random_state: Optional[int] = None) -> Dict[str, Any]:
    """
    Calculate bootstrap confidence interval for any statistic.

    Uses the percentile method: CI is the (alpha/2, 1-alpha/2) percentiles
    of the bootstrap distribution.

    Args:
        data: Data array
        statistic_func: Function that takes an array and returns a scalar statistic
                       (e.g., np.median, np.std, custom function)
        n_bootstrap: Number of bootstrap samples (default 1000)
        confidence: Confidence level (default 0.95)
        random_state: Random seed for reproducibility (optional)

    Returns:
        Dictionary containing:
        - statistic: Observed statistic value
        - ci_lower: Lower confidence bound
        - ci_upper: Upper confidence bound
        - confidence_level: Confidence level used
        - bootstrap_distribution: Array of bootstrap statistics

    Example:
        >>> data = np.random.normal(100, 15, 50)
        >>> result = bootstrap_ci(data, statistic_func=np.median, n_bootstrap=1000)
        >>> print(f"Median: {result['statistic']:.2f} [{result['ci_lower']:.2f}, {result['ci_upper']:.2f}]")
        Median: 99.50 [95.20, 103.80]
    """
    # Clean data
    data_clean = known_values(data)

    if len(data_clean) < 2:
        stat_value = statistic_func(data_clean) if len(data_clean) == 1 else np.nan
        return {
            'statistic': stat_value,
            'ci_lower': np.nan,
            'ci_upper': np.nan,
            'confidence_level': confidence,
            'bootstrap_distribution': np.array([])
        }

    # Use a local Generator instead of np.random.seed() so this function does
    # not mutate the caller's global numpy random state as a side effect.
    # Falls back to an unseeded (non-reproducible) Generator when random_state
    # is not provided.
    rng = np.random.default_rng(random_state)

    # Calculate observed statistic
    observed_stat = statistic_func(data_clean)

    # Bootstrap
    n = len(data_clean)
    bootstrap_stats = np.zeros(n_bootstrap)

    for i in range(n_bootstrap):
        # Resample with replacement
        sample = rng.choice(data_clean, size=n, replace=True)
        bootstrap_stats[i] = statistic_func(sample)

    # Calculate percentile CI
    alpha = 1 - confidence
    ci_lower = np.percentile(bootstrap_stats, 100 * alpha / 2)
    ci_upper = np.percentile(bootstrap_stats, 100 * (1 - alpha / 2))

    return {
        'statistic': observed_stat,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'confidence_level': confidence,
        'bootstrap_distribution': bootstrap_stats
    }


def _noncentrality(distribution: Any, freedoms: Tuple[float, ...], value: float, level: float) -> float:
    """Return how strong an effect must be for a statistic to stay below value with probability level, or 0."""
    central, noncentral = distribution

    def excess(strength):
        return (noncentral.cdf(value, *freedoms, strength) if strength else central.cdf(value, *freedoms)) - level

    if excess(0) <= 0:
        return 0.0
    upper = 10.0
    while excess(upper) > 0:
        upper *= 2
    return float(brentq(excess, 0, upper))


_F = (stats.f, stats.ncf)
_CHI2 = (stats.chi2, stats.ncx2)


def _interval(name: str, value: float, lower: float, upper: float, confidence: float) -> Dict[str, float]:
    return {name: float(value), 'ci_lower': float(lower), 'ci_upper': float(upper), 'confidence_level': confidence}


def cohens_d_ci(group1: Union[np.ndarray, pd.Series], group2: Union[np.ndarray, pd.Series],
                confidence: float = CONFIDENCE_LEVEL) -> Dict[str, float]:
    """
    Calculate a confidence interval for Cohen's d.

    Uses the large-sample formula of Hedges and Olkin (1985). Like Cohen's d itself,
    it assumes that both groups have a similar variance.

    Args:
        group1: First group data
        group2: Second group data
        confidence: Confidence level (default 0.95)

    Returns:
        Dictionary with cohens_d, ci_lower, ci_upper and confidence_level. NaN if undefined

    Example:
        >>> result = cohens_d_ci(treated, control)
        >>> print(f"{result['cohens_d']:.2f} [{result['ci_lower']:.2f}, {result['ci_upper']:.2f}]")
    """
    sizes = [len(_known_numbers(group)) for group in (group1, group2)]
    if min(sizes) < 2:
        return _interval('cohens_d', np.nan, np.nan, np.nan, confidence)
    d = cohens_d(group1, group2)['cohens_d']
    error = np.sqrt(1 / sizes[0] + 1 / sizes[1] + d ** 2 / (2 * sum(sizes)))
    margin = stats.norm.ppf((1 + confidence) / 2) * error
    return _interval('cohens_d', d, d - margin, d + margin, confidence)


def eta_squared_ci(groups: List[Union[np.ndarray, pd.Series]], confidence: float = CONFIDENCE_LEVEL) -> Dict[str, float]:
    """
    Calculate a confidence interval for eta-squared, from the noncentral F distribution.

    Eta-squared is never negative, and in small samples it is above 0 even for noise.
    If the interval starts at 0, the groups may not differ at all. Assumes similar
    variances, as ANOVA does.

    Args:
        groups: List of arrays/series, one per group. NaN values are ignored.
        confidence: Confidence level (default 0.95)

    Returns:
        Dictionary with eta_squared, ci_lower, ci_upper and confidence_level. NaN if undefined

    Example:
        >>> eta_squared_ci([basic, plus, pro])['ci_lower']
    """
    values = [_known_numbers(group).astype(float) for group in groups]
    values = [group for group in values if len(group)]
    rows = sum(map(len, values))
    between, within = len(values) - 1, rows - len(values)
    eta = eta_squared(values)['eta_squared'] if between > 0 and within > 0 else np.nan
    if np.isnan(eta):
        return _interval('eta_squared', np.nan, np.nan, np.nan, confidence)
    if all(_is_constant(group) or len(group) == 1 for group in values):  # the groups explain everything
        return _interval('eta_squared', 1.0, 1.0, 1.0, confidence)
    f = eta / between / ((1 - eta) / within)
    strengths = [_noncentrality(_F, (between, within), f, level) for level in ((1 + confidence) / 2, (1 - confidence) / 2)]
    return _interval('eta_squared', eta, *(strength / (strength + rows) for strength in strengths), confidence)


def cramers_v_ci(contingency_table: Union[np.ndarray, pd.DataFrame],
                 confidence: float = CONFIDENCE_LEVEL) -> Dict[str, float]:
    """
    Calculate a confidence interval for Cramer's V, from the noncentral chi-square distribution.

    If the interval starts at 0, there may be no association at all. V is calculated
    without Yates' correction, so for 2x2 tables it can differ from cramers_v().

    Args:
        contingency_table: Contingency table (2D array or DataFrame)
        confidence: Confidence level (default 0.95)

    Returns:
        Dictionary with cramers_v, ci_lower, ci_upper and confidence_level. NaN if undefined

    Example:
        >>> cramers_v_ci(pd.crosstab(df['plan'], df['churned']))
    """
    table = np.asarray(contingency_table, dtype=float)
    if table.ndim != 2:
        raise ValueError("Contingency table must be 2-dimensional")
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    if min(table.shape) < 2:
        return _interval('cramers_v', np.nan, np.nan, np.nan, confidence)
    chi2, _, freedom, _ = stats.chi2_contingency(table, correction=False)
    scale = table.sum() * (min(table.shape) - 1)
    strengths = [_noncentrality(_CHI2, (freedom,), chi2, level) for level in ((1 + confidence) / 2, (1 - confidence) / 2)]
    return _interval('cramers_v', np.sqrt(chi2 / scale), *(min(np.sqrt(value / scale), 1.0) for value in strengths), confidence)


def _check_share(name: str, value: float) -> None:
    if not 0 < value < 1:
        raise ValidationError(f"{name} must be between 0 and 1, got {value!r}")


def detectable_effect(group_sizes: Sequence[int], power: float = POWER, alpha: float = ALPHA) -> Dict[str, Any]:
    """
    Find the smallest difference between group means that your number of rows would probably find.

    A result that isn't significant doesn't show that there is no difference. It only
    makes differences larger than this one unlikely.

    Args:
        group_sizes: Number of rows in each group
        power: Chance of finding the difference (default 0.8)
        alpha: Significance level

    Returns:
        Dictionary containing:
        - eta_squared: The share of variance that the groups would have to explain
        - cohens_d: For two groups, the difference in standard deviations. Otherwise None
        - interpretation: The size in words, from Cohen's d for two groups and else from eta-squared

    Raises:
        InsufficientDataError: If there are fewer than two groups, or not more rows than groups
        ValidationError: If a group is empty, or power or alpha is not between 0 and 1

    Example:
        >>> detectable_effect([40, 60])['cohens_d']  # about 0.58
    """
    sizes = [int(size) for size in group_sizes]
    _check_share('power', power)
    _check_share('alpha', alpha)
    if len(sizes) < 2:
        raise InsufficientDataError('comparing groups', required=2, actual=len(sizes))
    if min(sizes) < 1:
        raise ValidationError("Every group needs at least one row")
    freedoms = len(sizes) - 1, sum(sizes) - len(sizes)
    if freedoms[1] < 1:
        raise InsufficientDataError('comparing groups', required=len(sizes) + 1, actual=sum(sizes))
    strength = _noncentrality(_F, freedoms, stats.f.ppf(1 - alpha, *freedoms), 1 - power)
    eta = strength / (strength + sum(sizes))
    d = float(np.sqrt(strength * (1 / sizes[0] + 1 / sizes[1]))) if len(sizes) == 2 else None
    name = effect_size_name(eta, VARIANCE_EXPLAINED_LIMITS) if d is None else effect_size_name(d, COHENS_D_LIMITS)
    return {'eta_squared': float(eta), 'cohens_d': d, 'interpretation': name}


def detectable_correlation(n: int, power: float = POWER, alpha: float = ALPHA) -> float:
    """
    Find the smallest Pearson correlation that your number of rows would probably find.

    Args:
        n: Number of rows
        power: Chance of finding the correlation (default 0.8)
        alpha: Significance level

    Returns:
        The correlation, from 0 to 1

    Raises:
        InsufficientDataError: If there are fewer than 4 rows
        ValidationError: If power or alpha is not between 0 and 1

    Example:
        >>> detectable_correlation(100)  # about 0.28
    """
    _check_share('power', power)
    _check_share('alpha', alpha)
    if n < 4:
        raise InsufficientDataError('finding a correlation', required=4, actual=n)
    return float(np.tanh((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) / np.sqrt(n - 3)))
