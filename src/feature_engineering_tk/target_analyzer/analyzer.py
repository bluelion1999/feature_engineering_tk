"""TargetAnalyzer: every public method, with the work done by the functions of this package's other modules."""

import logging
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from matplotlib.figure import Figure

from .._columns import is_numeric
from ..base import FeatureEngineeringBase
from ..constants import (
    ALPHA,
    BINNING_ALPHA,
    CONFIDENCE_LEVEL,
    CROSS_VALIDATION_FOLDS,
    CURVATURE_ALPHA,
    LEAKAGE_CORRELATION,
    LOW_UNIQUE_RATIO,
    MAX_NUMERIC_CLASSES,
    NONLINEAR_IMPROVEMENT,
    PLOT_FEATURES,
    TASK_OPTIONS,
)
from ..exceptions import ColumnNotFoundError
from ..pipeline import FeaturePipeline
from ..results import GroupComparison
from . import distribution, reporting, statistical, suggestions, visualization
from . import quality as data_quality  # methods have an argument called quality

logger = logging.getLogger(__name__)


class TargetAnalyzer(FeatureEngineeringBase):
    """
    Target-aware analysis for classification and regression tasks.

    Finds the task from the target, or takes it as given, and picks tests, metrics and
    plots to suit it.

    Example:
        >>> analyzer = TargetAnalyzer(df, target_column='price', task='regression')
        >>> dist = analyzer.analyze_target_distribution()
        >>> relationships = analyzer.analyze_feature_target_relationship()
        >>> report = analyzer.generate_full_report()
        >>> analyzer.export_report('analysis.html', format='html')
    """

    # Thresholds that a subclass can change. constants.py explains them
    MAX_NUMERIC_CLASSES = MAX_NUMERIC_CLASSES
    NONLINEAR_IMPROVEMENT_THRESHOLD = NONLINEAR_IMPROVEMENT
    CURVATURE_ALPHA = CURVATURE_ALPHA
    LEAKAGE_CORRELATION_THRESHOLD = LEAKAGE_CORRELATION
    BINNING_ALPHA = BINNING_ALPHA

    def __init__(self, df: pd.DataFrame, target_column: str, task: str = 'auto'):
        """
        Initialize TargetAnalyzer with a dataframe and target column.

        Args:
            df: Input pandas DataFrame
            target_column: Name of the target variable column
            task: Task type ('classification', 'regression', or 'auto').
                  Default 'auto' will detect based on target characteristics.

        Raises:
            TypeError: If df is not a pandas DataFrame
            ColumnNotFoundError: If target_column not in dataframe
            ValueError: If an invalid task is specified
        """
        super().__init__(df)

        if target_column not in self.df.columns:
            raise ColumnNotFoundError(target_column, available_columns=list(self.df.columns))
        if task not in TASK_OPTIONS:
            raise ValueError("task must be 'auto', 'classification', or 'regression'")

        self.target_column = target_column
        self._analysis_cache: Dict[str, Any] = {}

        # Detect or set task type
        if task == 'auto':
            self.task = self._detect_task()
            logger.info(f"Auto-detected task type: {self.task}")
        else:
            self.task = task
            logger.info(f"Task type set to: {self.task}")

    def _detect_task(self) -> str:
        """
        Automatically detect whether this is a classification or regression task.

        Non-numeric targets, and numeric targets with at most MAX_NUMERIC_CLASSES
        distinct values, are classification. All other numeric targets are regression.

        Returns:
            str: 'classification' or 'regression'
        """
        target = self.df[self.target_column].dropna()

        if len(target) == 0:
            logger.warning("Target column is empty, defaulting to classification")
            return 'classification'

        # Check if numeric
        if is_numeric(target):
            unique_count = target.nunique()
            unique_ratio = unique_count / len(target)

            if unique_count <= self.MAX_NUMERIC_CLASSES:
                return 'classification'

            # A low unique ratio alone does not imply classes: rounded continuous
            # targets (prices, counts) reach it at any large sample size. Integer
            # targets are ambiguous, so say how to override.
            if unique_ratio < LOW_UNIQUE_RATIO and (target % 1 == 0).all():
                logger.warning(
                    f"Target '{self.target_column}' has {unique_count} distinct integer values; "
                    "treating it as regression. If these are class labels, pass task='classification'."
                )
            return 'regression'
        else:
            return 'classification'

    def get_task_info(self) -> Dict[str, Any]:
        """
        Get information about the detected/specified task.

        Returns:
            Dict containing task type, target column info, and class information
            for classification tasks
        """
        return distribution.get_task_info(self)

    def analyze_class_distribution(self) -> pd.DataFrame:
        """
        Analyze class distribution for classification tasks.

        Returns:
            DataFrame with columns: class, count, percentage, imbalance_ratio
            Empty DataFrame if task is not classification
        """
        return distribution.analyze_class_distribution(self)

    def get_class_imbalance_info(self) -> Dict[str, Any]:
        """
        Get detailed class imbalance information for classification tasks.

        Returns:
            Dict containing imbalance metrics, severity, and recommendations
            Empty dict if task is not classification
        """
        return distribution.get_class_imbalance_info(self)

    def analyze_target_distribution(self) -> Dict[str, Any]:
        """
        Analyze target distribution for regression tasks.

        Returns:
            Dict containing comprehensive statistics including mean, median, std,
            skewness, kurtosis, and normality test results
            Empty dict if task is not regression
        """
        return distribution.analyze_target_distribution(self)

    def generate_summary_report(self) -> str:
        """
        Generate a comprehensive text summary report with executive summary.

        Returns:
            str: Formatted text report with task-specific statistics
        """
        return distribution.generate_summary_report(self)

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
        return statistical.analyze_feature_target_relationship(self, feature_columns, correct_multiple_tests, alpha,
                                                               report_effect_sizes, check_assumptions)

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
        return statistical.compare_groups(self, column, confidence)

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
        return statistical.analyze_class_wise_statistics(self, feature_columns, confidence_level, include_ci)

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
        return statistical.analyze_feature_correlations(self, feature_columns, method, include_ci, check_linearity,
                                                        confidence_level)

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
        return statistical.analyze_mutual_information(self, feature_columns)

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
        return statistical.analyze_residuals(self, predictions)

    def analyze_data_quality(self) -> Dict[str, Any]:
        """
        Analyze data quality issues including missing values, outliers, and potential leakage.

        Returns:
            Dict containing data quality metrics
        """
        return data_quality.analyze_data_quality(self)

    def calculate_vif(self, feature_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Calculate Variance Inflation Factor for multicollinearity detection.

        Wrapper around DataAnalyzer.calculate_vif() that automatically excludes the target column.

        Args:
            feature_columns: List of numeric features. If None, uses all numeric columns
                           (excluding target).

        Returns:
            DataFrame with columns: feature, VIF (sorted by VIF descending)

        Note:
            This delegates to DataAnalyzer.calculate_vif() but excludes the target column.
            For general VIF calculation without a target, use DataAnalyzer directly.
        """
        return data_quality.calculate_vif(self, feature_columns)

    def generate_recommendations(self,
                                  quality: Optional[Dict[str, Any]] = None,
                                  mi_df: Optional[pd.DataFrame] = None,
                                  vif_df: Optional[pd.DataFrame] = None) -> List[str]:
        """
        Generate actionable recommendations based on analysis.

        Args:
            quality: Pre-computed result of analyze_data_quality(). If None, computed
                internally. Callers that already have this (e.g. generate_full_report())
                can pass it in to avoid recomputing it.
            mi_df: Pre-computed result of analyze_mutual_information(). If None, computed
                internally.
            vif_df: Pre-computed result of calculate_vif(). If None, computed internally.

        Returns:
            List of recommendation strings
        """
        return data_quality.generate_recommendations(self, quality, mi_df, vif_df)

    def suggest_feature_engineering(self, grouped: bool = False) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Analyze features and generate intelligent feature engineering suggestions.

        Provides actionable recommendations for:
        - Transformations (log, sqrt, polynomial)
        - Scaling strategies
        - Encoding approaches for categorical features
        - Interaction terms
        - Binning strategies
        - Dates and identifiers

        Args:
            grouped: If True, returns structured dict with suggestions grouped by category.
                    If False (default), returns flat list for backward compatibility.

        Returns:
            If grouped=False: List of dicts with 'feature', 'suggestion', 'reason',
                             'priority', 'effort', 'category' and 'step' keys. 'step' is
                             the FeaturePipeline step that does it, or None
            If grouped=True: Dict with 'summary', 'quick_wins', 'by_category', and
                            'all_suggestions' keys
        """
        return suggestions.suggest_feature_engineering(self, grouped)

    def suggest_pipeline(self, check: bool = False, folds: int = CROSS_VALIDATION_FOLDS) -> FeaturePipeline:
        """
        Turn the suggestions into a FeaturePipeline that you can edit and fit.

        The result has only numbers and no missing values, so any model can use it. Besides
        the suggestions, it fills missing numbers and drops columns with only one value.

        Args:
            check: If True, keep missing value flags, transformations, polynomials, interactions
                and bins only if they improve a linear model's predictions in cross-validation.
                Other models, such as random forests, may benefit from other steps
            folds: Number of cross-validation folds for check

        Returns:
            FeaturePipeline that isn't fitted yet. Its steps attribute is a list to change as you like

        Raises:
            ValidationError: If there are no features, or too few rows for check

        Example:
            >>> pipeline = TargetAnalyzer(train, 'churned').suggest_pipeline()
            >>> X_train = pipeline.fit_transform(train.drop(columns='churned'), train['churned'])
        """
        return suggestions.suggest_pipeline(self, check, folds)

    def recommend_models(self, detailed: bool = False) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Recommend ML algorithms based on data characteristics and task type.

        Analyzes:
        - Task type (classification/regression)
        - Dataset size and dimensionality
        - Class imbalance (classification)
        - Feature relationships (linear/non-linear)
        - Target distribution (regression)

        Args:
            detailed: If True, returns structured dict with summary and comparison.
                     If False (default), returns flat list for backward compatibility.

        Returns:
            If detailed=False: List of dicts with 'model', 'reason', 'priority',
                              'considerations', 'speed', 'memory', 'interpretability' keys
            If detailed=True: Dict with 'summary', 'comparison', and 'recommendations' keys
        """
        return suggestions.recommend_models(self, detailed)

    def plot_class_distribution(self, figsize: tuple = (10, 6), show: bool = True) -> Optional[Figure]:
        """
        Plot class distribution for classification tasks.

        Args:
            figsize: Figure size as (width, height)
            show: If True, display the plot. Default True.

        Returns:
            matplotlib.figure.Figure: The figure object, or None if not classification
        """
        return visualization.plot_class_distribution(self, figsize, show)

    def plot_target_distribution(self, figsize: tuple = (12, 5), show: bool = True) -> Optional[Figure]:
        """
        Plot target distribution for regression tasks. Infinite values are left out, with a warning.

        Args:
            figsize: Figure size as (width, height)
            show: If True, display the plot. Default True.

        Returns:
            matplotlib.figure.Figure: The figure object, or None if not regression
        """
        return visualization.plot_target_distribution(self, figsize, show)

    def plot_feature_by_class(self, feature: str, plot_type: str = 'box',
                             figsize: tuple = (10, 6), show: bool = True) -> Optional[Figure]:
        """
        Plot feature distribution by class (classification only).

        Infinite values are left out, with a warning.

        Args:
            feature: Feature column name
            plot_type: Type of plot ('box', 'violin', 'hist'). A box plot needs numbers.
            figsize: Figure size as (width, height)
            show: If True, display the plot. Default True.

        Returns:
            matplotlib.figure.Figure: The figure object, or None if not classification
            or there is nothing to plot

        Raises:
            InvalidMethodError: If plot_type is not recognized
            DataTypeError: If plot_type is 'box' and the feature doesn't hold numbers
        """
        return visualization.plot_feature_by_class(self, feature, plot_type, figsize, show)

    def plot_feature_vs_target(self, features: Optional[List[str]] = None,
                               max_features: int = PLOT_FEATURES, figsize: tuple = (15, 10), show: bool = True) -> Optional[Figure]:
        """
        Create scatter plots of features vs target (regression only).

        Infinite values are left out, with a warning.

        Args:
            features: List of features to plot. If None, uses top correlated features.
            max_features: Maximum number of features to plot
            figsize: Figure size as (width, height)
            show: If True, display the plot. Default True.

        Returns:
            matplotlib.figure.Figure: The figure object, or None if not regression
        """
        return visualization.plot_feature_vs_target(self, features, max_features, figsize, show)

    def plot_residuals(self, predictions: 'pd.Series', figsize: tuple = (12, 5), show: bool = True) -> Optional[Figure]:
        """
        Plot residual analysis (regression only). Infinite values are left out, with a warning.

        Args:
            predictions: Predicted target values. A Series is matched by index, and may
                cover some of the rows. An array or list needs one value per row, or
                per row with a known target, in the same order.
            figsize: Figure size as (width, height)
            show: If True, display the plot. Default True.

        Returns:
            matplotlib.figure.Figure: The figure object, or None if not regression

        Raises:
            ValidationError: If the predictions can't be matched to the rows
        """
        return visualization.plot_residuals(self, predictions, figsize, show)

    def generate_full_report(self,
                              check_assumptions: bool = True,
                              report_effect_sizes: bool = True,
                              correct_multiple_tests: bool = True,
                              alpha: float = ALPHA) -> Dict[str, Any]:
        """
        Generate complete analysis report with all metrics in structured format.

        Args:
            check_assumptions: Validate statistical test assumptions (e.g. normality,
                homogeneity of variance) and fall back to robust alternatives where
                appropriate. Forwarded to analyze_feature_target_relationship().
                Default True -- a "full" report should include the fullest available
                analysis.
            report_effect_sizes: Include effect sizes (eta-squared / epsilon-squared /
                Cramer's V / Pearson r) alongside p-values. Forwarded to
                analyze_feature_target_relationship(). Default True.
            correct_multiple_tests: Apply Benjamini-Hochberg FDR correction across all
                feature-target tests. Forwarded to analyze_feature_target_relationship().
                Default True. Note: when True, the per-feature 'significant' column is
                replaced by 'significant_raw' / 'significant_corrected' / 'pvalue_corrected'
                (see analyze_feature_target_relationship() docstring) -- the export
                methods handle both shapes.
            alpha: Significance level used for the relationship tests and multiple
                testing correction. Default 0.05.

        Returns:
            Dict containing all analysis results:
            - task_info: Basic task information
            - distribution: Class or target distribution
            - imbalance: Class imbalance info (classification only)
            - relationships: Feature-target relationships (columns depend on the
              check_assumptions/report_effect_sizes/correct_multiple_tests flags above)
            - class_stats: Class-wise statistics (classification only)
            - correlations: Feature correlations (regression only)
            - mutual_info: Mutual information scores
            - data_quality: Data quality metrics
            - vif: Variance Inflation Factors
            - recommendations: List of actionable recommendations
        """
        return reporting.generate_full_report(self, check_assumptions, report_effect_sizes, correct_multiple_tests,
                                              alpha)

    def export_report(self, filepath: str, format: str = 'html', plots: bool = True, **report_kwargs) -> None:
        """
        Export comprehensive analysis report to file.

        Args:
            filepath: Path to save the report
            format: Export format ('html', 'markdown', 'json')
            plots: If True, an HTML report shows the target's distribution and the features
                most related to it. The plots are part of the file. Other formats have none.
            **report_kwargs: Forwarded to generate_full_report() (e.g.
                check_assumptions, report_effect_sizes, correct_multiple_tests, alpha).

        Raises:
            ValueError: If format is not supported
        """
        return reporting.export_report(self, filepath, format, plots, **report_kwargs)
