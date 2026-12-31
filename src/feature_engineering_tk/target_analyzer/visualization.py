"""
Visualization mixin for TargetAnalyzer.

Contains all plotting methods for classification and regression tasks.
"""

import logging
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from scipy import stats

from .._columns import NUMBER_KINDS, is_extension, is_numeric, is_object, to_floats, value_kind, without_infinite
from ..constants import PLOT_FEATURES
from ..exceptions import DataTypeError, InvalidMethodError
from ..utils import validate_columns

# Configure logging
logger = logging.getLogger(__name__)

# What value_kind() returns for columns that a box plot can show. True and False are drawn as 1 and 0
BOX_PLOT_KINDS = NUMBER_KINDS + ('boolean', 'timedelta', 'timedelta64', 'empty')


class VisualizationMixin:
    """
    Mixin providing visualization methods for TargetAnalyzer.

    Requires: self.df, self.target_column, self.task,
              self.analyze_class_distribution, self.analyze_target_distribution,
              self.analyze_feature_correlations
    """

    def plot_class_distribution(self, figsize: tuple = (10, 6), show: bool = True) -> Optional[Figure]:
        """
        Plot class distribution for classification tasks.

        Args:
            figsize: Figure size as (width, height)
            show: If True, display the plot. Default True.

        Returns:
            matplotlib.figure.Figure: The figure object, or None if not classification
        """
        if self.task != 'classification':
            logger.warning("plot_class_distribution() is only available for classification tasks")
            return None

        dist = self.analyze_class_distribution()

        if dist.empty:
            logger.warning("No data available for plotting")
            return None

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Bar chart
        ax1.bar(dist['class'].astype(str), dist['count'], edgecolor='black')
        ax1.set_xlabel('Class')
        ax1.set_ylabel('Count')
        ax1.set_title('Class Distribution (Counts)')
        ax1.tick_params(axis='x', rotation=45)

        # Pie chart
        colors = plt.cm.Set3(range(len(dist)))
        ax2.pie(dist['percentage'], labels=dist['class'], autopct='%1.1f%%',
                colors=colors, startangle=90)
        ax2.set_title('Class Distribution (Percentage)')

        plt.tight_layout()

        if show:
            plt.show()

        return fig

    def plot_target_distribution(self, figsize: tuple = (12, 5), show: bool = True) -> Optional[Figure]:
        """
        Plot target distribution for regression tasks. Infinite values are left out, with a warning.

        Args:
            figsize: Figure size as (width, height)
            show: If True, display the plot. Default True.

        Returns:
            matplotlib.figure.Figure: The figure object, or None if not regression
        """
        if self.task != 'regression':
            logger.warning("plot_target_distribution() is only available for regression tasks")
            return None

        target = without_infinite(self.df[[self.target_column]], [self.target_column])[self.target_column].dropna()

        if len(target) == 0:
            logger.warning("No data available for plotting")
            return None

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Histogram with mean/median lines
        axes[0].hist(target, bins=30, edgecolor='black', alpha=0.7)
        axes[0].axvline(target.mean(), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {target.mean():.2f}')
        axes[0].axvline(target.median(), color='green', linestyle='--', linewidth=2,
                       label=f'Median: {target.median():.2f}')
        axes[0].set_xlabel(self.target_column)
        axes[0].set_ylabel('Frequency')
        axes[0].set_title(f'Distribution of {self.target_column}')
        axes[0].legend()

        # Q-Q plot
        stats.probplot(target, dist="norm", plot=axes[1])
        axes[1].set_title('Q-Q Plot')

        plt.tight_layout()

        if show:
            plt.show()

        return fig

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
        plot_types = ['box', 'violin', 'hist']
        if plot_type not in plot_types:
            raise InvalidMethodError(plot_type, plot_types)

        if self.task != 'classification':
            logger.warning("plot_feature_by_class() is only available for classification tasks")
            return None

        if feature not in self.df.columns:
            logger.warning(f"Feature '{feature}' not found in dataframe")
            return None

        kind = value_kind(self.df[feature])
        if plot_type == 'box' and kind not in BOX_PLOT_KINDS:
            raise DataTypeError(feature, "numbers, or use plot_type='hist'", str(self.df[feature].dtype))

        # seaborn and pandas can't handle repeated index labels, or an index with the name of a column
        data = without_infinite(self.df, [feature]).reset_index(drop=True)
        if data[feature].isna().all():
            logger.warning("No data available for plotting")
            return None

        plain = not is_extension(data[feature]) and not is_object(data[feature])
        if (kind in NUMBER_KINDS and not plain) or (kind == 'boolean' and plot_type == 'box'):
            # Older versions of seaborn can't plot nullable and object columns, and booleans have no quartiles
            data = data.copy()
            data[feature] = to_floats(data[feature])

        fig, ax = plt.subplots(figsize=figsize)

        if plot_type == 'box':
            data.boxplot(column=[feature], by=[self.target_column], ax=ax)  # lists also work for numbers as names
            fig.suptitle('')  # pandas adds a second title
            ax.set_title(f'Box Plot: {feature} by {self.target_column}')
        elif plot_type == 'violin':
            sns.violinplot(data=data, x=self.target_column, y=feature, ax=ax)
            ax.set_title(f'Violin Plot: {feature} by {self.target_column}')
        elif plot_type == 'hist':
            known = data[[feature, self.target_column]].dropna()
            bins = 20
            if is_numeric(known[feature]) and len(known):
                # The same bins for every class, so that bar heights can be compared
                known[feature] = to_floats(known[feature])
                bins = np.histogram_bin_edges(known[feature], bins=bins)
            for cls, class_data in known.groupby(self.target_column, observed=True)[feature]:
                ax.hist(class_data, alpha=0.5, label=f'Class {cls}', bins=bins)
            ax.set_xlabel(feature)
            ax.set_ylabel('Frequency')
            ax.set_title(f'Histogram: {feature} by {self.target_column}')
            ax.legend()

        plt.tight_layout()

        if show:
            plt.show()

        return fig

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
        if self.task != 'regression':
            logger.warning("plot_feature_vs_target() is only available for regression tasks")
            return None

        if features is None:
            # Use top correlated features
            corr_df = self.analyze_feature_correlations()
            if corr_df.empty:
                logger.warning("No features available for plotting")
                return None
            features = corr_df.head(max_features)['feature'].tolist()

        else:
            features = validate_columns(self.df, features)

        features = features[:max_features]
        n_features = len(features)

        if n_features == 0:
            logger.warning("No features to plot")
            return None

        n_cols = min(3, n_features)
        n_rows = (n_features + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_rows * n_cols == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        for idx, feature in enumerate(features):
            ax = axes[idx]
            pair = [feature, self.target_column]
            known = without_infinite(self.df, pair)[pair].dropna()
            if len(known) > 0:
                ax.scatter(known[feature], known[self.target_column],
                          alpha=0.5)
                ax.set_xlabel(feature)
                ax.set_ylabel(self.target_column)

                # Add regression line
                try:
                    z = np.polyfit(known[feature], known[self.target_column], 1)
                    p = np.poly1d(z)
                    x_line = np.linspace(known[feature].min(), known[feature].max(), 100)
                    ax.plot(x_line, p(x_line), "r--", alpha=0.8)
                except Exception as e:
                    logger.debug(f"Could not fit regression line for feature '{feature}': {e}")

                ax.set_title(f'{feature} vs {self.target_column}')

        # Remove empty subplots
        for idx in range(len(features), len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()

        if show:
            plt.show()

        return fig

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
        if self.task != 'regression':
            logger.warning("plot_residuals() is only available for regression tasks")
            return None

        actual, pred = self._match_predictions(predictions)
        points = without_infinite(pd.DataFrame({'prediction': pred, 'residual': actual - pred}), ['prediction', 'residual'])
        if points.empty:
            logger.warning("No data available for plotting")
            return None
        pred, residuals = points['prediction'], points['residual']

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Residuals vs Predicted
        axes[0].scatter(pred, residuals, alpha=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--')
        axes[0].set_xlabel('Predicted Values')
        axes[0].set_ylabel('Residuals')
        axes[0].set_title('Residual Plot')

        # Q-Q plot of residuals
        stats.probplot(residuals, dist="norm", plot=axes[1])
        axes[1].set_title('Q-Q Plot of Residuals')

        plt.tight_layout()

        if show:
            plt.show()

        return fig
