"""The task and the distribution of the target."""

import logging
from typing import TYPE_CHECKING, Any, Dict, Tuple

import numpy as np
import pandas as pd

from .. import statistical_utils
from ..constants import (
    ALPHA,
    MIN_NORMALITY_ROWS,
    MODERATE_IMBALANCE_RATIO,
    REPORT_WIDTH,
    SEVERE_IMBALANCE_RATIO,
)
from ..data_analysis import DataAnalyzer
from ..exceptions import ValidationError

if TYPE_CHECKING:
    from .analyzer import TargetAnalyzer

# Configure logging
logger = logging.getLogger(__name__)


def get_task_info(analyzer: 'TargetAnalyzer') -> Dict[str, Any]:
    """Get information about the detected/specified task."""
    target = analyzer.df[analyzer.target_column]

    info = {
        'task': analyzer.task,
        'target_column': analyzer.target_column,
        'target_dtype': str(target.dtype),
        'unique_values': target.nunique(),
        'missing_count': target.isnull().sum(),
        'missing_percent': (target.isnull().sum() / len(target) * 100)
    }

    if analyzer.task == 'classification':
        classes = target.dropna().unique().tolist()
        try:
            info['classes'] = sorted(classes)
        except TypeError:  # text and numbers can't be compared
            info['classes'] = sorted(classes, key=lambda value: (type(value).__name__, str(value)))
        info['class_count'] = len(info['classes'])

    return info


def analyze_class_distribution(analyzer: 'TargetAnalyzer') -> pd.DataFrame:
    """Analyze class distribution for classification tasks."""
    if analyzer.task != 'classification':
        logger.warning("analyze_class_distribution() is only available for classification tasks")
        return pd.DataFrame()

    if 'class_distribution' in analyzer._analysis_cache:
        return analyzer._analysis_cache['class_distribution']

    target = analyzer.df[analyzer.target_column].dropna()
    value_counts = target.value_counts()
    value_counts = value_counts[value_counts > 0]  # categories that don't occur

    distribution = pd.DataFrame({
        'class': value_counts.index,
        'count': value_counts.values,
        'percentage': (value_counts.values / len(target) * 100)
    }).reset_index(drop=True)

    majority_count = distribution['count'].max()
    distribution['imbalance_ratio'] = majority_count / distribution['count']

    analyzer._analysis_cache['class_distribution'] = distribution
    return distribution


def get_class_imbalance_info(analyzer: 'TargetAnalyzer') -> Dict[str, Any]:
    """Get detailed class imbalance information for classification tasks."""
    if analyzer.task != 'classification':
        logger.warning("get_class_imbalance_info() is only available for classification tasks")
        return {}

    dist = analyzer.analyze_class_distribution()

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


def analyze_target_distribution(analyzer: 'TargetAnalyzer') -> Dict[str, Any]:
    """Analyze target distribution for regression tasks."""
    if analyzer.task != 'regression':
        logger.warning("analyze_target_distribution() is only available for regression tasks")
        return {}

    if 'target_distribution' in analyzer._analysis_cache:
        return analyzer._analysis_cache['target_distribution']

    target = analyzer.df[analyzer.target_column].dropna()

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
    overview = DataAnalyzer(pd.DataFrame({analyzer.target_column: target}))
    outlier_result = overview.detect_outliers_iqr(columns=[analyzer.target_column])
    outlier_mask = outlier_result.get(analyzer.target_column)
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

    analyzer._analysis_cache['target_distribution'] = distribution
    return distribution


def _make_bar(value: float, max_value: float, width: int) -> str:
    """Create a simple ASCII bar chart."""
    filled = int((value / max_value) * width) if max_value > 0 else 0
    return "#" * filled + "-" * (width - filled)


def generate_summary_report(analyzer: 'TargetAnalyzer') -> str:
    """Generate a comprehensive text summary report with executive summary."""
    lines = []
    info = analyzer.get_task_info()

    # Header
    lines.append("=" * REPORT_WIDTH)
    lines.append("                         TARGET ANALYSIS REPORT")
    lines.append("=" * REPORT_WIDTH)
    lines.append("")

    # Executive Summary
    lines.append("EXECUTIVE SUMMARY")
    task_type = info['task'].capitalize()
    n_classes = info.get('class_count', info['unique_values'])

    if analyzer.task == 'classification':
        class_desc = "binary" if n_classes == 2 else f"{n_classes}-class"
        lines.append(f"  Task:      {task_type} ({class_desc})")
        lines.append(f"  Target:    '{info['target_column']}' ({n_classes} classes)")

        imbalance = analyzer.get_class_imbalance_info()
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

        dist = analyzer.analyze_target_distribution()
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
    if analyzer.task == 'classification':
        lines.append(f"  Classes:        {n_classes} ({', '.join(str(c) for c in info.get('classes', [])[:5])}{'...' if n_classes > 5 else ''})")
    else:
        lines.append(f"  Unique Values:  {info['unique_values']}")
    lines.append(f"  Missing:        {info['missing_count']} ({info['missing_percent']:.2f}%)")
    lines.append("")

    if analyzer.task == 'classification':
        lines.append(">>> CLASS DISTRIBUTION")
        dist = analyzer.analyze_class_distribution()
        max_count = dist['count'].max()

        for _, row in dist.iterrows():
            bar = _make_bar(row['count'], max_count, 25)
            lines.append(f"  {str(row['class']):>10}:  {int(row['count']):>6} ({row['percentage']:>5.1f}%)  {bar}")

        imbalance = analyzer.get_class_imbalance_info()
        if imbalance:
            lines.append("")
            lines.append(f"  Imbalance Ratio: {imbalance['imbalance_ratio']:.2f}:1")
            lines.append(f"  Severity: {imbalance['severity'].upper()}")

    elif analyzer.task == 'regression':
        lines.append(">>> TARGET STATISTICS")
        dist = analyzer.analyze_target_distribution()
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


def match_predictions(analyzer: 'TargetAnalyzer', predictions: Any) -> Tuple[pd.Series, pd.Series]:
    """Return the target and the predictions for the rows where both are known, in the same order."""
    actual = analyzer.df[analyzer.target_column]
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
            raise ValidationError(f"Got {len(values)} predictions for {len(analyzer.df)} rows")

    actual = actual.astype('Float64').to_numpy(dtype=float, na_value=np.nan)
    values = values.astype('Float64').to_numpy(dtype=float, na_value=np.nan)
    missing = int((np.isnan(values) & ~np.isnan(actual)).sum())
    if missing:
        logger.warning(f"Leaving out {missing} rows with a missing prediction")
    known = ~np.isnan(actual) & ~np.isnan(values)
    return pd.Series(actual[known]), pd.Series(values[known])
