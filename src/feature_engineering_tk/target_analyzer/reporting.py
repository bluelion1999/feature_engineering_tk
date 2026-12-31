"""
Reporting mixin for TargetAnalyzer.

Contains report generation and export methods.
"""

import json
import logging
from io import BytesIO
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from .._columns import countable, is_numeric, value_kind
from ..constants import ALPHA, MEDIUM_CARDINALITY, PLOT_DPI, PLOT_FEATURES
from ..utils import to_json_types
from .report import describe, to_html, to_markdown
from .visualization import BOX_PLOT_KINDS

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


class ReportingMixin:
    """
    Mixin providing report generation and export for TargetAnalyzer.

    Requires: self.df, self.target_column, self.task,
              self.get_task_info, self.analyze_class_distribution, self.get_class_imbalance_info,
              self.analyze_class_wise_statistics, self.analyze_target_distribution,
              self.analyze_feature_correlations, self.analyze_feature_target_relationship,
              self.analyze_mutual_information, self.analyze_data_quality, self.calculate_vif,
              self.generate_recommendations
    """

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
        report = {
            'task': self.task,
            'task_info': self.get_task_info(),
            'timestamp': pd.Timestamp.now().isoformat()
        }

        # Task-specific distributions
        if self.task == 'classification':
            report['distribution'] = self.analyze_class_distribution().to_dict('records')
            report['imbalance'] = self.get_class_imbalance_info()
            report['class_stats'] = {
                feature: df.to_dict('records')
                for feature, df in self.analyze_class_wise_statistics().items()
            }
        else:
            report['distribution'] = self.analyze_target_distribution()
            report['imbalance'] = None
            report['class_stats'] = None

            # Regression-specific
            corr_df = self.analyze_feature_correlations()
            report['correlations'] = corr_df.to_dict('records') if not corr_df.empty else []

        # Common analyses. Each of these is computed exactly once here and, where
        # generate_recommendations() would otherwise recompute the same analysis
        # internally, the already-computed result is passed in below.
        rel_df = self.analyze_feature_target_relationship(
            check_assumptions=check_assumptions,
            report_effect_sizes=report_effect_sizes,
            correct_multiple_tests=correct_multiple_tests,
            alpha=alpha
        )
        report['relationships'] = rel_df.to_dict('records') if not rel_df.empty else []

        mi_df = self.analyze_mutual_information()
        report['mutual_info'] = mi_df.to_dict('records') if not mi_df.empty else []

        quality = self.analyze_data_quality()
        report['data_quality'] = quality

        vif_df = self.calculate_vif()
        report['vif'] = vif_df.to_dict('records') if not vif_df.empty else []

        report['recommendations'] = self.generate_recommendations(
            quality=quality, mi_df=mi_df, vif_df=vif_df
        )

        return report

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
        if format not in ['html', 'markdown', 'json']:
            raise ValueError(f"Format must be 'html', 'markdown', or 'json', got '{format}'")

        report = self.generate_full_report(**report_kwargs)
        if format == 'json':
            content = json.dumps(to_json_types(report), indent=2)
        elif format == 'markdown':
            content = to_markdown(report, describe(report, plots={}))
        else:
            content = to_html(report, describe(report, self._report_plots(report) if plots else {}))
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)

        logger.info(f"Report exported to: {filepath}")

    def _report_plots(self, report: Dict[str, Any]) -> Dict[str, List[bytes]]:
        """Return PNG pictures of the target and of the features most related to it."""
        features = [item['feature'] for item in report['relationships']]
        if self.task == 'regression':
            numeric = [feature for feature in features if is_numeric(self.df[feature], booleans=False)]
            numeric = numeric[:PLOT_FEATURES]
            size = (15, 5 if len(numeric) <= 3 else 10)  # three plots in a row
            related = [self.plot_feature_vs_target(numeric, figsize=size, show=False)] if numeric else []
            return {'distribution': _to_png([self.plot_target_distribution(show=False)]), 'relationships': _to_png(related)}

        related = []
        for feature in features:
            if len(related) == PLOT_FEATURES:
                break
            if value_kind(self.df[feature]) in BOX_PLOT_KINDS:
                related.append(self.plot_feature_by_class(feature, figsize=(7, 5), show=False))
            elif countable(self.df[feature].dropna()).nunique() <= MEDIUM_CARDINALITY:
                related.append(self.plot_feature_by_class(feature, 'hist', figsize=(7, 5), show=False))
        return {'distribution': _to_png([self.plot_class_distribution(show=False)]), 'relationships': _to_png(related)}
