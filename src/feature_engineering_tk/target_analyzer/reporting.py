"""Collecting all results, and exporting them to a file."""

import json
import logging
from io import BytesIO
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from .._columns import countable, is_numeric, value_kind
from ..constants import MEDIUM_CARDINALITY, PLOT_DPI, PLOT_FEATURES
from ..utils import to_json_types
from .report import describe, to_html, to_markdown
from .visualization import BOX_PLOT_KINDS

if TYPE_CHECKING:
    from .analyzer import TargetAnalyzer

# Configure logging
logger = logging.getLogger(__name__)


def _to_png(figures: List[Optional[Figure]]) -> List[bytes]:
    """Return figures as PNG files, and close them. None means that there was nothing to plot."""
    images = []
    for figure in figures:
        if figure is not None:
            image = BytesIO()
            figure.savefig(image, format='png', dpi=PLOT_DPI)
            plt.close(figure)
            images.append(image.getvalue())
    return images


def generate_full_report(analyzer: 'TargetAnalyzer', check_assumptions: bool, report_effect_sizes: bool,
                         correct_multiple_tests: bool, alpha: float) -> Dict[str, Any]:
    """Generate complete analysis report with all metrics in structured format."""
    report = {
        'task': analyzer.task,
        'task_info': analyzer.get_task_info(),
        'timestamp': pd.Timestamp.now().isoformat()
    }

    # Task-specific distributions
    if analyzer.task == 'classification':
        report['distribution'] = analyzer.analyze_class_distribution().to_dict('records')
        report['imbalance'] = analyzer.get_class_imbalance_info()
        report['class_stats'] = {
            feature: df.to_dict('records')
            for feature, df in analyzer.analyze_class_wise_statistics().items()
        }
    else:
        report['distribution'] = analyzer.analyze_target_distribution()
        report['imbalance'] = None
        report['class_stats'] = None

        # Regression-specific
        corr_df = analyzer.analyze_feature_correlations()
        report['correlations'] = corr_df.to_dict('records') if not corr_df.empty else []

    # Common analyses. Each of these is computed exactly once here and, where
    # generate_recommendations() would otherwise recompute the same analysis
    # internally, the already-computed result is passed in below.
    rel_df = analyzer.analyze_feature_target_relationship(
        check_assumptions=check_assumptions,
        report_effect_sizes=report_effect_sizes,
        correct_multiple_tests=correct_multiple_tests,
        alpha=alpha
    )
    report['relationships'] = rel_df.to_dict('records') if not rel_df.empty else []

    mi_df = analyzer.analyze_mutual_information()
    report['mutual_info'] = mi_df.to_dict('records') if not mi_df.empty else []

    quality = analyzer.analyze_data_quality()
    report['data_quality'] = quality

    vif_df = analyzer.calculate_vif()
    report['vif'] = vif_df.to_dict('records') if not vif_df.empty else []

    report['recommendations'] = analyzer.generate_recommendations(
        quality=quality, mi_df=mi_df, vif_df=vif_df
    )

    return report


def export_report(analyzer: 'TargetAnalyzer', filepath: str, format: str, plots: bool, **report_kwargs) -> None:
    """Export comprehensive analysis report to file."""
    if format not in ['html', 'markdown', 'json']:
        raise ValueError(f"Format must be 'html', 'markdown', or 'json', got '{format}'")

    report = analyzer.generate_full_report(**report_kwargs)
    if format == 'json':
        content = json.dumps(to_json_types(report), indent=2)
    elif format == 'markdown':
        content = to_markdown(report, describe(report, plots={}))
    else:
        content = to_html(report, describe(report, _report_plots(analyzer, report) if plots else {}))
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)

    logger.info(f"Report exported to: {filepath}")


def _report_plots(analyzer: 'TargetAnalyzer', report: Dict[str, Any]) -> Dict[str, List[bytes]]:
    """Return PNG pictures of the target and of the features most related to it."""
    features = [item['feature'] for item in report['relationships']]
    if analyzer.task == 'regression':
        numeric = [feature for feature in features if is_numeric(analyzer.df[feature], booleans=False)]
        numeric = numeric[:PLOT_FEATURES]
        size = (15, 5 if len(numeric) <= 3 else 10)  # three plots in a row
        related = [analyzer.plot_feature_vs_target(numeric, figsize=size, show=False)] if numeric else []
        return {'distribution': _to_png([analyzer.plot_target_distribution(show=False)]), 'relationships': _to_png(related)}

    related = []
    for feature in features:
        if len(related) == PLOT_FEATURES:
            break
        if value_kind(analyzer.df[feature]) in BOX_PLOT_KINDS:
            related.append(analyzer.plot_feature_by_class(feature, figsize=(7, 5), show=False))
        elif countable(analyzer.df[feature].dropna()).nunique() <= MEDIUM_CARDINALITY:
            related.append(analyzer.plot_feature_by_class(feature, 'hist', figsize=(7, 5), show=False))
    return {'distribution': _to_png([analyzer.plot_class_distribution(show=False)]), 'relationships': _to_png(related)}
