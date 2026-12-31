"""
Feature engineering and model suggestion mixins for TargetAnalyzer.

Contains methods for suggesting feature transformations and ML models.
"""

import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from scipy import stats

from .. import statistical_utils
from ..constants import (
    ALPHA,
    LARGE_DATASET_ROWS,
    LOW_CARDINALITY,
    MANY_FEATURES,
    MEDIUM_CARDINALITY,
    SMALL_DATASET_ROWS,
)
from ..utils import countable, get_feature_columns, get_numeric_columns

# Configure logging
logger = logging.getLogger(__name__)


def _curvature(x: pd.Series, y: pd.Series) -> Optional[Dict[str, float]]:
    """
    Compare a straight line with a line plus a squared term.

    The p-value for the squared term uses HC3 standard errors, because the usual
    ones report curvature far too often when the spread of y changes with x.

    Returns:
        Dict with linear_r2, quadratic_r2 and pvalue, or None if a squared term
        can't be estimated: too few distinct values, or one row decides the fit.
    """
    pairs = pd.DataFrame({'x': x, 'y': y}).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    x_values, y_values = pairs['x'].to_numpy(), pairs['y'].to_numpy()
    n = len(pairs)
    if n <= 20 or len(np.unique(x_values)) < 3 or y_values.min() == y_values.max():
        return None

    x_values = (x_values - x_values.mean()) / x_values.std()
    y_values = (y_values - y_values.mean()) / y_values.std()
    design = np.column_stack([np.ones(n), x_values, x_values ** 2])
    if np.linalg.matrix_rank(design) < 3:
        return None

    inverse = np.linalg.pinv(design)
    leverage = np.einsum('ij,ji->i', design, inverse)
    if leverage.max() > 0.999:
        return None

    coefficients = inverse @ y_values
    residuals = y_values - design @ coefficients
    standard_error = np.sqrt(np.sum((inverse[2] * residuals / (1 - leverage)) ** 2))
    if standard_error == 0:
        pvalue = 0.0 if coefficients[2] != 0 else 1.0
    else:
        pvalue = 2 * stats.t.sf(abs(coefficients[2]) / standard_error, n - 3)

    return {
        'linear_r2': np.mean(x_values * y_values) ** 2,
        'quadratic_r2': 1 - np.mean(residuals ** 2),
        'pvalue': pvalue,
    }


def _binned_pvalue(x: pd.Series, y: pd.Series) -> float:
    """
    Test whether the classes in y are spread differently across the ranges of x.

    This is a chi-square test on quantile bins. It uses as many bins, from 5 down
    to 3, as leave an expected count of at least 5 in every cell.

    Returns:
        The p-value, or NaN if the data can't support 3 bins
    """
    values = x.astype(float).to_numpy(dtype=float, na_value=np.nan)
    known = np.isfinite(values) & y.notna().to_numpy()
    values = values[known]
    classes, names = pd.factorize(y[known])
    if len(values) == 0 or len(names) < 2:
        return np.nan
    for bins in (5, 4, 3):
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
        rows = np.searchsorted(edges[1:-1], values, side='left')
        counts = np.zeros((len(edges) - 1, len(names)))
        np.add.at(counts, (rows, classes), 1)
        counts = counts[counts.any(axis=1)]
        if len(counts) < 3:  # repeated values can leave fewer bins
            continue
        _, pvalue, _, expected = stats.chi2_contingency(counts)
        if expected.min() >= 5:
            return float(pvalue)
    return np.nan


class SuggestionsMixin:
    """
    Mixin providing feature engineering and model suggestions for TargetAnalyzer.

    Requires: self.df, self.target_column, self.task,
              self.NONLINEAR_IMPROVEMENT_THRESHOLD, self.CURVATURE_ALPHA,
              self.analyze_feature_correlations, self.analyze_feature_target_relationship,
              self.get_task_info, self.get_class_imbalance_info, self.analyze_target_distribution
    """

    def _categorize_suggestion(self, suggestion: Dict[str, Any]) -> str:
        """Categorize a suggestion by its type."""
        sugg_text = suggestion['suggestion'].lower()
        if any(x in sugg_text for x in ['log', 'sqrt', 'polynomial', 'square', 'exponential']):
            return 'transformations'
        elif any(x in sugg_text for x in ['encode', 'one-hot', 'ordinal', 'target encode']):
            return 'encoding'
        elif any(x in sugg_text for x in ['scaler', 'scale', 'standardscaler', 'minmax']):
            return 'scaling'
        elif any(x in sugg_text for x in ['interaction', 'ratio']):
            return 'interactions'
        elif any(x in sugg_text for x in ['bin', 'categorical groups']):
            return 'binning'
        elif any(x in sugg_text for x in ['missing', 'indicator']):
            return 'missing_values'
        else:
            return 'other'

    def _get_effort(self, suggestion: Dict[str, Any]) -> str:
        """Estimate effort level for a suggestion."""
        sugg_text = suggestion['suggestion'].lower()
        # Minimal effort operations
        if any(x in sugg_text for x in ['one-hot', 'indicator']):
            return 'minimal'
        # Low effort operations
        elif any(x in sugg_text for x in ['log', 'sqrt', 'scaler', 'standardscaler', 'minmax']):
            return 'low'
        # Medium effort operations
        elif any(x in sugg_text for x in ['polynomial', 'bin', 'ordinal']):
            return 'medium'
        # Higher effort operations
        elif any(x in sugg_text for x in ['target encode', 'interaction', 'group rare']):
            return 'medium'
        else:
            return 'low'

    def suggest_feature_engineering(self, grouped: bool = False) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Analyze features and generate intelligent feature engineering suggestions.

        Provides actionable recommendations for:
        - Transformations (log, sqrt, polynomial)
        - Scaling strategies
        - Encoding approaches for categorical features
        - Interaction terms
        - Binning strategies

        Args:
            grouped: If True, returns structured dict with suggestions grouped by category.
                    If False (default), returns flat list for backward compatibility.

        Returns:
            If grouped=False: List of dicts with 'feature', 'suggestion', 'reason',
                             'priority', and 'effort' keys
            If grouped=True: Dict with 'summary', 'quick_wins', 'by_category', and
                            'all_suggestions' keys
        """
        suggestions = []
        features = get_feature_columns(self.df, exclude_columns=[self.target_column], numeric_only=False)
        numeric_features = get_numeric_columns(self.df, columns=features)
        categorical_features = [col for col in features if col not in numeric_features]

        # 1. Analyze numeric features for transformations
        for feature in numeric_features:
            col_data = self.df[feature].dropna()
            if len(col_data) < 10:
                continue

            # Check skewness
            skewness = col_data.skew()
            if abs(skewness) > 1.0:
                direction = "right" if skewness > 0 else "left"
                transform = "log or sqrt" if skewness > 0 else "square or exponential"
                suggestions.append({
                    'feature': feature,
                    'suggestion': f'Apply {transform} transformation',
                    'reason': f'Feature is {direction}-skewed (skewness={skewness:.2f})',
                    'priority': 'high' if abs(skewness) > 2 else 'medium'
                })

            # Check for non-linear relationships with target (regression only)
            if self.task == 'regression':
                fit = _curvature(self.df[feature], self.df[self.target_column])
                if (fit is not None and fit['pvalue'] < self.CURVATURE_ALPHA and
                        fit['quadratic_r2'] > fit['linear_r2'] * self.NONLINEAR_IMPROVEMENT_THRESHOLD):
                    suggestions.append({
                        'feature': feature,
                        'suggestion': 'Create polynomial features (squared, cubed)',
                        'reason': (f"Non-linear relationship detected (R² {fit['quadratic_r2']:.3f} with a squared "
                                   f"term, {fit['linear_r2']:.3f} without)"),
                        'priority': 'high'
                    })

            # Check range for scaling recommendation
            min_val, max_val = col_data.min(), col_data.max()
            value_range = max_val - min_val

            if value_range > 100:
                suggestions.append({
                    'feature': feature,
                    'suggestion': 'Apply StandardScaler or MinMaxScaler',
                    'reason': f'Large value range ({min_val:.1f} to {max_val:.1f})',
                    'priority': 'medium'
                })

        # 2. Analyze categorical features
        for feature in categorical_features:
            col_data = self.df[feature].dropna()
            if len(col_data) == 0:
                continue

            cardinality = countable(col_data).nunique()

            if cardinality <= LOW_CARDINALITY:
                suggestions.append({
                    'feature': feature,
                    'suggestion': 'One-hot encode',
                    'reason': f'Low cardinality ({cardinality} unique values)',
                    'priority': 'high'
                })
            elif cardinality <= MEDIUM_CARDINALITY:
                suggestions.append({
                    'feature': feature,
                    'suggestion': 'Target encode or ordinal encode',
                    'reason': f'Medium cardinality ({cardinality} unique values)',
                    'priority': 'medium'
                })
            else:
                suggestions.append({
                    'feature': feature,
                    'suggestion': 'Target encode or group rare categories',
                    'reason': f'High cardinality ({cardinality} unique values)',
                    'priority': 'high'
                })

        # 3. Interaction terms (top correlated features)
        if len(numeric_features) >= 2 and self.task == 'regression':
            corr_df = self.analyze_feature_correlations(method='pearson')
            if not corr_df.empty:
                related = statistical_utils.apply_multiple_testing_correction(corr_df['pvalue'].to_numpy())['reject']
                top_features = corr_df[related].head(2)['feature'].tolist()
                if len(top_features) >= 2:
                    suggestions.append({
                        'feature': ', '.join(map(str, top_features)),
                        'suggestion': 'Create interaction terms (multiplication, ratios)',
                        'reason': 'Both features are significantly correlated with the target',
                        'priority': 'medium'
                    })

        # 4. Binning, for features whose ranges separate the classes although their averages don't
        if self.task == 'classification' and len(numeric_features) > 0:
            relationships = self.analyze_feature_target_relationship(feature_columns=numeric_features)
            if not relationships.empty:
                same_average = relationships[relationships['pvalue'] > ALPHA]['feature'].tolist()
                pvalues = pd.Series({feature: _binned_pvalue(self.df[feature], self.df[self.target_column])
                                     for feature in same_average}, dtype=float).dropna()
                if len(pvalues):
                    useful = statistical_utils.apply_multiple_testing_correction(
                        pvalues.to_numpy(), alpha=self.BINNING_ALPHA)['reject']
                    for feature in pvalues[useful].sort_values(kind='stable').index[:3]:
                        suggestions.append({
                            'feature': feature,
                            'suggestion': 'Bin into categorical groups',
                            'reason': 'The classes have similar averages but are spread differently across its range',
                            'priority': 'low'
                        })

        # 5. Missing value patterns
        missing_info = self.df[features].isnull().sum()
        features_with_missing = missing_info[missing_info > 0].index.tolist()

        for feature in features_with_missing:
            missing_pct = (missing_info[feature] / len(self.df)) * 100
            if missing_pct > 5:
                suggestions.append({
                    'feature': feature,
                    'suggestion': 'Create missing indicator flag',
                    'reason': f'{missing_pct:.1f}% missing - missingness may be informative',
                    'priority': 'medium' if missing_pct > 20 else 'low'
                })

        # Add effort and category to each suggestion
        for sugg in suggestions:
            sugg['effort'] = self._get_effort(sugg)
            sugg['category'] = self._categorize_suggestion(sugg)

        # Sort by priority
        priority_order = {'high': 0, 'medium': 1, 'low': 2}
        suggestions.sort(key=lambda x: priority_order[x['priority']])

        logger.info(f"Generated {len(suggestions)} feature engineering suggestions")

        # Return flat list for backward compatibility
        if not grouped:
            return suggestions

        # Build grouped response
        quick_wins = [s for s in suggestions
                      if s['effort'] in ['minimal', 'low'] and s['priority'] in ['high', 'medium']]

        by_category = {}
        for sugg in suggestions:
            cat = sugg['category']
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(sugg)

        return {
            'summary': {
                'total_suggestions': len(suggestions),
                'high_priority': len([s for s in suggestions if s['priority'] == 'high']),
                'medium_priority': len([s for s in suggestions if s['priority'] == 'medium']),
                'low_priority': len([s for s in suggestions if s['priority'] == 'low']),
                'quick_wins': len(quick_wins)
            },
            'quick_wins': quick_wins[:5],  # Top 5 quick wins
            'by_category': by_category,
            'all_suggestions': suggestions
        }

    def _get_model_attributes(self, model_name: str) -> Dict[str, str]:
        """Get training speed, memory, and interpretability for a model."""
        attributes = {
            'Random Forest': {'speed': 'fast', 'memory': 'moderate', 'interpretability': 'medium'},
            'XGBoost': {'speed': 'moderate', 'memory': 'moderate', 'interpretability': 'low'},
            'LightGBM': {'speed': 'fast', 'memory': 'low', 'interpretability': 'low'},
            'Logistic Regression': {'speed': 'fast', 'memory': 'low', 'interpretability': 'high'},
            'Linear Regression': {'speed': 'fast', 'memory': 'low', 'interpretability': 'high'},
            'Ridge': {'speed': 'fast', 'memory': 'low', 'interpretability': 'high'},
            'Lasso': {'speed': 'fast', 'memory': 'low', 'interpretability': 'high'},
            'SVM': {'speed': 'slow', 'memory': 'high', 'interpretability': 'low'},
            'Neural Network': {'speed': 'slow', 'memory': 'high', 'interpretability': 'low'},
            'Huber': {'speed': 'fast', 'memory': 'low', 'interpretability': 'high'},
        }
        for key, attrs in attributes.items():
            if key in model_name:
                return attrs
        return {'speed': 'moderate', 'memory': 'moderate', 'interpretability': 'medium'}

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
        recommendations = []
        n_samples, n_features = len(self.df), len(self.df.columns) - 1
        task_info = self.get_task_info()

        # Dataset size categories
        is_small = n_samples < SMALL_DATASET_ROWS
        is_large = n_samples > LARGE_DATASET_ROWS
        is_high_dim = n_features > MANY_FEATURES

        # Determine dataset size label
        if is_small:
            dataset_size = 'small'
        elif is_large:
            dataset_size = 'large'
        else:
            dataset_size = 'medium'

        if self.task == 'classification':
            imbalance_info = self.get_class_imbalance_info()
            is_imbalanced = not imbalance_info.get('is_balanced', True)  # empty if no target value is known
            is_binary = task_info.get('class_count', 0) == 2

            # Tree-based models
            if is_imbalanced:
                recommendations.append({
                    'model': 'Random Forest with class_weight="balanced"',
                    'reason': 'Handles class imbalance well, robust to outliers, good baseline',
                    'priority': 'high',
                    'considerations': 'May overfit on small datasets. Tune max_depth and min_samples_split.'
                })

                recommendations.append({
                    'model': 'XGBoost with scale_pos_weight',
                    'reason': f'Excellent for imbalanced data (ratio: {imbalance_info["imbalance_ratio"]:.1f}:1), high performance',
                    'priority': 'high',
                    'considerations': 'Tune learning_rate, max_depth. Can be slower to train.'
                })
            else:
                recommendations.append({
                    'model': 'Random Forest',
                    'reason': 'Balanced classes, robust ensemble method, good feature importance',
                    'priority': 'high',
                    'considerations': 'Fast training, handles non-linear relationships well.'
                })

            # Logistic Regression
            if not is_high_dim or n_samples > n_features * 10:
                penalty = 'l1 or l2' if is_high_dim else 'l2'
                recommendations.append({
                    'model': f'Logistic Regression (penalty={penalty})',
                    'reason': 'Fast, interpretable, good for linear relationships',
                    'priority': 'medium',
                    'considerations': f'Requires feature scaling. Good baseline for {"binary" if is_binary else "multiclass"} classification.'
                })

            # SVM (for small-medium datasets)
            if is_small:
                recommendations.append({
                    'model': 'Support Vector Machine (SVM)',
                    'reason': 'Effective for small datasets with clear margin of separation',
                    'priority': 'medium',
                    'considerations': 'Sensitive to scaling. Try RBF kernel for non-linear boundaries.'
                })

            # Neural Networks (for large datasets)
            if is_large and not is_high_dim:
                recommendations.append({
                    'model': 'Neural Network (MLP)',
                    'reason': f'Large dataset ({n_samples} samples) can leverage deep learning',
                    'priority': 'medium',
                    'considerations': 'Requires careful tuning, feature scaling, and regularization.'
                })

            # Gradient Boosting
            recommendations.append({
                'model': 'LightGBM',
                'reason': 'Fast, memory efficient, handles categorical features natively',
                'priority': 'high' if is_large else 'medium',
                'considerations': 'Excellent speed/performance trade-off. Good default parameters.'
            })

        else:  # Regression
            target_dist = self.analyze_target_distribution()
            has_outliers = target_dist.get('has_outliers', False)

            # Tree-based models
            recommendations.append({
                'model': 'Random Forest Regressor',
                'reason': 'Robust baseline, handles non-linear relationships, feature importance',
                'priority': 'high',
                'considerations': 'Good starting point. Tune n_estimators and max_depth.'
            })

            recommendations.append({
                'model': 'XGBoost Regressor',
                'reason': 'High performance, handles complex patterns',
                'priority': 'high',
                'considerations': 'Often wins competitions. Tune learning_rate, max_depth, subsample.'
            })

            # Linear models
            if has_outliers:
                recommendations.append({
                    'model': 'Huber Regressor',
                    'reason': 'Target has outliers (IQR method), robust to outliers',
                    'priority': 'medium',
                    'considerations': 'More robust than Linear Regression for noisy data.'
                })
            else:
                if is_high_dim:
                    recommendations.append({
                        'model': 'Ridge or Lasso Regression',
                        'reason': f'High dimensional ({n_features} features), regularization prevents overfitting',
                        'priority': 'medium',
                        'considerations': 'Use Ridge for correlated features, Lasso for feature selection.'
                    })
                else:
                    recommendations.append({
                        'model': 'Linear Regression',
                        'reason': 'Simple, interpretable, good baseline',
                        'priority': 'medium',
                        'considerations': 'Fast training. Check residuals for linearity assumption.'
                    })

            # Gradient Boosting
            recommendations.append({
                'model': 'LightGBM Regressor',
                'reason': 'Fast training, excellent performance',
                'priority': 'high' if is_large else 'medium',
                'considerations': 'Great speed/accuracy balance. Handle categorical features automatically.'
            })

            # Neural Networks (for large datasets)
            if is_large:
                recommendations.append({
                    'model': 'Neural Network (MLP Regressor)',
                    'reason': f'Large dataset ({n_samples} samples) suitable for deep learning',
                    'priority': 'low',
                    'considerations': 'Requires scaling, tuning, and more training time.'
                })

        # General recommendations
        if is_small:
            recommendations.append({
                'model': 'Cross-Validation with multiple models',
                'reason': f'Small dataset ({n_samples} samples) - compare multiple approaches',
                'priority': 'high',
                'considerations': 'Use stratified k-fold. Avoid complex models that may overfit.'
            })

        # Add speed, memory, interpretability to each recommendation
        for rec in recommendations:
            attrs = self._get_model_attributes(rec['model'])
            rec['speed'] = attrs['speed']
            rec['memory'] = attrs['memory']
            rec['interpretability'] = attrs['interpretability']

        # Sort by priority
        priority_order = {'high': 0, 'medium': 1, 'low': 2}
        recommendations.sort(key=lambda x: priority_order[x['priority']])

        logger.info(f"Generated {len(recommendations)} model recommendations for {self.task}")

        # Return flat list for backward compatibility
        if not detailed:
            return recommendations

        # Build detailed response
        # Get top recommendation
        top_rec = recommendations[0] if recommendations else None

        return {
            'summary': {
                'task': self.task,
                'dataset_size': dataset_size,
                'n_samples': n_samples,
                'n_features': n_features,
                'recommended': top_rec['model'] if top_rec else None,
                'total_recommendations': len(recommendations)
            },
            'comparison': [
                {
                    'model': rec['model'].split(' with ')[0].split(' (')[0],  # Short name
                    'speed': rec['speed'],
                    'memory': rec['memory'],
                    'interpretability': rec['interpretability'],
                    'priority': rec['priority']
                }
                for rec in recommendations[:5]  # Top 5 for comparison
            ],
            'recommendations': recommendations
        }
