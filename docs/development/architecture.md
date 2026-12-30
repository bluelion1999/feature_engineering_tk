# Architecture

| Module | Responsibility |
|---|---|
| `base.py` | `FeatureEngineeringBase`: validates and copies the DataFrame, `get_dataframe()` |
| `utils.py` | Shared column validation and selection, category encoding for scoring |
| `exceptions.py` | Exceptions, all under `MLToolkitError` |
| `statistical_utils.py` | Statistical functions that don't depend on the classes |
| `data_analysis.py` | `DataAnalyzer`, `quick_analysis()` |
| `target_analyzer/` | `TargetAnalyzer`, assembled from one mixin per file |
| `preprocessing.py` | `DataPreprocessor`, with its operation history |
| `feature_engineering.py` | `FeatureEngineer`, with fitted `encoders` and `scalers` |
| `feature_selection.py` | `FeatureSelector`, `select_features_auto()` |

`target_analyzer/` contains `core.py` (setup, task detection, distributions), `statistical.py` (tests, correlations, mutual information), `quality.py` (data quality, VIF, recommendations), `suggestions.py` (features and models), `visualization.py` and `reporting.py`.

## Where logic belongs

- The five main classes inherit from `FeatureEngineeringBase`. Don't write another `__init__` check or `get_dataframe()`.
- Column checks go through `utils.py`, so that every class treats dtypes the same way.
- Outlier detection and VIF live in `DataAnalyzer`. `DataPreprocessor` and `TargetAnalyzer` delegate to it.
- Group comparisons go through `_compare_groups()` in `target_analyzer/statistical.py`, which chooses the test. [Statistics](../guides/statistics.md) describes the rules.

## State

- Analyzers are read-only.
- `FeatureEngineer.encoders` keys are `{column}_label`, `{column}_onehot` and `{column}_ordinal`.
- `FeatureEngineer.scalers` keys are `{method}_scaler`, then `{method}_scaler_2` and so on for further sets of columns.
- `FeatureSelector` keeps the latest `selected_features`, and `feature_scores` per method.

## Performance

Group with a single `groupby` rather than filtering the DataFrame once per class or category. `benchmarks/benchmark_suite.py` measures the main operations, and [the optimization plan](../planning/OPTIMIZATION_PLAN.md) has past results.
