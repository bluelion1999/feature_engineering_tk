"""
Core infrastructure for TargetAnalyzer.

This module contains the base class with initialization, task detection,
and distribution analysis methods.
"""

import logging
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from .. import statistical_utils
from .._columns import is_numeric
from ..base import FeatureEngineeringBase
from ..constants import (
    ALPHA,
    BINNING_ALPHA,
    CURVATURE_ALPHA,
    LEAKAGE_CORRELATION,
    LOW_UNIQUE_RATIO,
    MAX_NUMERIC_CLASSES,
    MIN_NORMALITY_ROWS,
    MODERATE_IMBALANCE_RATIO,
    NONLINEAR_IMPROVEMENT,
    REPORT_WIDTH,
    SEVERE_IMBALANCE_RATIO,
    TASK_OPTIONS,
)
from ..data_analysis import DataAnalyzer
from ..exceptions import ColumnNotFoundError, ValidationError

# Configure logging
logger = logging.getLogger(__name__)


class TargetAnalyzerCore(FeatureEngineeringBase):
    """
    Core infrastructure for target-aware analysis.

    Provides initialization, task detection, and distribution analysis
    for both classification and regression tasks.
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
        target = self.df[self.target_column]

        info = {
            'task': self.task,
            'target_column': self.target_column,
            'target_dtype': str(target.dtype),
            'unique_values': target.nunique(),
            'missing_count': target.isnull().sum(),
            'missing_percent': (target.isnull().sum() / len(target) * 100)
        }

        if self.task == 'classification':
            classes = target.dropna().unique().tolist()
            try:
                info['classes'] = sorted(classes)
            except TypeError:  # text and numbers can't be compared
                info['classes'] = sorted(classes, key=lambda value: (type(value).__name__, str(value)))
            info['class_count'] = len(info['classes'])

        return info

    def analyze_class_distribution(self) -> pd.DataFrame:
        """
        Analyze class distribution for classification tasks.

        Returns:
            DataFrame with columns: class, count, percentage, imbalance_ratio
            Empty DataFrame if task is not classification
        """
        if self.task != 'classification':
            logger.warning("analyze_class_distribution() is only available for classification tasks")
            return pd.DataFrame()

        if 'class_distribution' in self._analysis_cache:
            return self._analysis_cache['class_distribution']

        target = self.df[self.target_column].dropna()
        value_counts = target.value_counts()
        value_counts = value_counts[value_counts > 0]  # categories that don't occur

        distribution = pd.DataFrame({
            'class': value_counts.index,
            'count': value_counts.values,
            'percentage': (value_counts.values / len(target) * 100)
        }).reset_index(drop=True)

        majority_count = distribution['count'].max()
        distribution['imbalance_ratio'] = majority_count / distribution['count']

        self._analysis_cache['class_distribution'] = distribution
        return distribution

    def get_class_imbalance_info(self) -> Dict[str, Any]:
        """
        Get detailed class imbalance information for classification tasks.

        Returns:
            Dict containing imbalance metrics, severity, and recommendations
            Empty dict if task is not classification
        """
        if self.task != 'classification':
            logger.warning("get_class_imbalance_info() is only available for classification tasks")
            return {}

        dist = self.analyze_class_distribution()

        if dist.empty:
            return {}

        majority_class = dist.loc[dist['count'].idxmax(), 'class']
        minority_class = dist.loc[dist['count'].idxmin(), 'class']

        # Check for division by zero
        min_count = dist['count'].min()
        if min_count == 0:
            logger.warning("One or more classes have 0 samples, cannot compute imbalance ratio")
            imbalance_ratio = float('inf')
        else:
            imbalance_ratio = dist['count'].max() / min_count

        info = {
            'is_balanced': imbalance_ratio <= MODERATE_IMBALANCE_RATIO,
            'imbalance_ratio': imbalance_ratio,
            'majority_class': majority_class,
            'majority_count': int(dist['count'].max()),
            'minority_class': minority_class,
            'minority_count': int(min_count),
        }

        # Severity and recommendations
        if imbalance_ratio > SEVERE_IMBALANCE_RATIO:
            info['severity'] = 'severe'
            info['recommendation'] = 'Consider using SMOTE, class weights, or stratified sampling'
        elif imbalance_ratio > MODERATE_IMBALANCE_RATIO:
            info['severity'] = 'moderate'
            info['recommendation'] = 'Consider using class weights or stratified sampling'
        else:
            info['severity'] = 'none'
            info['recommendation'] = 'Classes are well balanced'

        return info

    def analyze_target_distribution(self) -> Dict[str, Any]:
        """
        Analyze target distribution for regression tasks.

        Returns:
            Dict containing comprehensive statistics including mean, median, std,
            skewness, kurtosis, and normality test results
            Empty dict if task is not regression
        """
        if self.task != 'regression':
            logger.warning("analyze_target_distribution() is only available for regression tasks")
            return {}

        if 'target_distribution' in self._analysis_cache:
            return self._analysis_cache['target_distribution']

        target = self.df[self.target_column].dropna()

        distribution = {
            'count': len(target),
            'mean': target.mean(),
            'median': target.median(),
            'std': target.std(),
            'min': target.min(),
            'max': target.max(),
            'range': target.max() - target.min(),
            'q25': target.quantile(0.25),
            'q75': target.quantile(0.75),
            'iqr': target.quantile(0.75) - target.quantile(0.25),
            'skewness': target.skew(),
            'kurtosis': target.kurtosis()
        }

        # Outlier detection (delegates to DataAnalyzer's existing IQR-based detection,
        # consistent with the project's pattern of reusing DataAnalyzer for outlier logic)
        analyzer = DataAnalyzer(pd.DataFrame({self.target_column: target}))
        outlier_result = analyzer.detect_outliers_iqr(columns=[self.target_column])
        outlier_mask = outlier_result.get(self.target_column)
        distribution['has_outliers'] = bool(outlier_mask is not None and outlier_mask.any())
        distribution['outlier_count'] = int(outlier_mask.sum()) if outlier_mask is not None else 0

        # Normality test (sample if dataset is large)
        if len(target) >= MIN_NORMALITY_ROWS:
            try:
                shapiro_stat, shapiro_p = statistical_utils._shapiro(target)
                distribution['shapiro_stat'] = shapiro_stat
                distribution['shapiro_pvalue'] = shapiro_p
                distribution['is_normal'] = shapiro_p > ALPHA
            except Exception as e:
                logger.warning(f"Could not compute normality test: {e}")

        self._analysis_cache['target_distribution'] = distribution
        return distribution

    def _make_bar(self, value: float, max_value: float, width: int = 20) -> str:
        """Create a simple ASCII bar chart."""
        filled = int((value / max_value) * width) if max_value > 0 else 0
        return "#" * filled + "-" * (width - filled)

    def generate_summary_report(self) -> str:
        """
        Generate a comprehensive text summary report with executive summary.

        Returns:
            str: Formatted text report with task-specific statistics
        """
        lines = []
        info = self.get_task_info()

        # Header
        lines.append("=" * REPORT_WIDTH)
        lines.append("                         TARGET ANALYSIS REPORT")
        lines.append("=" * REPORT_WIDTH)
        lines.append("")

        # Executive Summary
        lines.append("EXECUTIVE SUMMARY")
        task_type = info['task'].capitalize()
        n_classes = info.get('class_count', info['unique_values'])

        if self.task == 'classification':
            class_desc = "binary" if n_classes == 2 else f"{n_classes}-class"
            lines.append(f"  Task:      {task_type} ({class_desc})")
            lines.append(f"  Target:    '{info['target_column']}' ({n_classes} classes)")

            imbalance = self.get_class_imbalance_info()
            if imbalance:
                severity = imbalance['severity']
                if severity == 'severe':
                    status = f"Severe class imbalance (ratio: {imbalance['imbalance_ratio']:.1f}:1)"
                    action = "Use SMOTE, class weights, or undersampling"
                elif severity == 'moderate':
                    status = f"Moderate class imbalance (ratio: {imbalance['imbalance_ratio']:.1f}:1)"
                    action = "Consider class weights or stratified sampling"
                else:
                    status = "Classes are well balanced"
                    action = "No rebalancing needed"
                lines.append(f"  Status:    {status}")
                lines.append(f"  Action:    {action}")
        else:
            lines.append(f"  Task:      {task_type} (continuous)")
            lines.append(f"  Target:    '{info['target_column']}'")

            dist = self.analyze_target_distribution()
            if dist:
                skew = dist.get('skewness', 0)
                if abs(skew) > 2:
                    status = f"Highly skewed distribution (skewness: {skew:.2f})"
                    action = "Consider log transformation"
                elif abs(skew) > 1:
                    status = f"Moderately skewed distribution (skewness: {skew:.2f})"
                    action = "May benefit from transformation"
                else:
                    status = "Distribution is approximately symmetric"
                    action = "No transformation needed"
                lines.append(f"  Status:    {status}")
                lines.append(f"  Action:    {action}")

        lines.append("")
        lines.append("-" * REPORT_WIDTH)

        # Task Information
        lines.append("")
        lines.append(">>> TASK INFORMATION")
        lines.append(f"  Target Column:  {info['target_column']}")
        lines.append(f"  Data Type:      {info['target_dtype']}")
        if self.task == 'classification':
            lines.append(f"  Classes:        {n_classes} ({', '.join(str(c) for c in info.get('classes', [])[:5])}{'...' if n_classes > 5 else ''})")
        else:
            lines.append(f"  Unique Values:  {info['unique_values']}")
        lines.append(f"  Missing:        {info['missing_count']} ({info['missing_percent']:.2f}%)")
        lines.append("")

        if self.task == 'classification':
            lines.append(">>> CLASS DISTRIBUTION")
            dist = self.analyze_class_distribution()
            max_count = dist['count'].max()

            for _, row in dist.iterrows():
                bar = self._make_bar(row['count'], max_count, 25)
                lines.append(f"  {str(row['class']):>10}:  {int(row['count']):>6} ({row['percentage']:>5.1f}%)  {bar}")

            imbalance = self.get_class_imbalance_info()
            if imbalance:
                lines.append("")
                lines.append(f"  Imbalance Ratio: {imbalance['imbalance_ratio']:.2f}:1")
                lines.append(f"  Severity: {imbalance['severity'].upper()}")

        elif self.task == 'regression':
            lines.append(">>> TARGET STATISTICS")
            dist = self.analyze_target_distribution()
            if dist:
                lines.append(f"  Count:     {dist['count']:,}")
                lines.append(f"  Mean:      {dist['mean']:.4f}")
                lines.append(f"  Median:    {dist['median']:.4f}")
                lines.append(f"  Std Dev:   {dist['std']:.4f}")
                lines.append(f"  Range:     [{dist['min']:.4f}, {dist['max']:.4f}]")
                lines.append(f"  IQR:       {dist['iqr']:.4f}")
                lines.append("")
                lines.append(f"  Skewness:  {dist['skewness']:.4f}")
                lines.append(f"  Kurtosis:  {dist['kurtosis']:.4f}")

                if 'is_normal' in dist:
                    normality = "Yes" if dist['is_normal'] else "No"
                    lines.append(f"  Normal:    {normality} (p={dist['shapiro_pvalue']:.4f})")

        lines.append("")
        lines.append("=" * REPORT_WIDTH)
        return "\n".join(lines)

    def _match_predictions(self, predictions: Any) -> Tuple[pd.Series, pd.Series]:
        """Return the target and the predictions for the rows where both are known, in the same order."""
        actual = self.df[self.target_column]
        if isinstance(predictions, pd.Series):
            if not predictions.index.equals(actual.index):
                if not (predictions.index.is_unique and actual.index.is_unique):
                    raise ValidationError("Predictions can't be matched to the rows, because index labels are repeated "
                                          "and the two indexes differ")
                unknown = int((~predictions.index.isin(actual.index)).sum())
                if unknown:
                    raise ValidationError(f"{unknown} of {len(predictions)} predictions have an index label that isn't "
                                          "in the data. Give them the index of the data, or pass an array")
                actual = actual.loc[predictions.index]
            values = predictions
        else:
            values = pd.Series(np.asarray(predictions).squeeze().reshape(-1))
            if len(values) != len(actual):
                actual = actual.dropna()
            if len(values) != len(actual):
                raise ValidationError(f"Got {len(values)} predictions for {len(self.df)} rows")

        actual = actual.astype('Float64').to_numpy(dtype=float, na_value=np.nan)
        values = values.astype('Float64').to_numpy(dtype=float, na_value=np.nan)
        missing = int((np.isnan(values) & ~np.isnan(actual)).sum())
        if missing:
            logger.warning(f"Leaving out {missing} rows with a missing prediction")
        known = ~np.isnan(actual) & ~np.isnan(values)
        return pd.Series(actual[known]), pd.Series(values[known])
