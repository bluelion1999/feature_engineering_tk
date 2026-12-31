# Architecture

The [code map](code-map.md) shows how the modules depend on each other and which functions they share.

| Module | Responsibility |
|---|---|
| `base.py` | `FeatureEngineeringBase`: validates and copies the DataFrame, `get_dataframe()` |
| `_columns.py` | What a column's values are, whatever their type: checks, and conversion to floats |
| `utils.py` | Shared column validation and selection, category encoding for scoring |
| `constants.py` | Every threshold, default and list of choices |
| `exceptions.py` | Exceptions, all under `MLToolkitError` |
| `results.py` | What newer analyses return: objects with `to_frame()` and `to_dict()`. New analyses add a class here instead of returning a dictionary |
| `statistical_utils.py` | Statistical functions that don't depend on the classes |
| `comparison.py` | `compare_datasets()`, `summarize_dataset()`, `find_overlap()`, and the comparison of rows with and without missing values |
| `data_analysis.py` | `DataAnalyzer`, `quick_analysis()` |
| `target_analyzer/` | `TargetAnalyzer`, with one module of functions per subject |
| `preprocessing.py` | `DataPreprocessor`, with its operation history |
| `time_features.py` | `create_time_features()`: features from earlier rows |
| `feature_engineering.py` | `FeatureEngineer`, with fitted `encoders` and `scalers` |
| `feature_selection.py` | `FeatureSelector`, `select_features_auto()` |
| `transformers.py` | Operations as scikit-learn transformers, their base classes and input checks |
| `pipeline.py` | `FeaturePipeline`: running the steps in order |
| `_operations.py` | Calculations that both the classes and the pipeline steps use, such as outlier limits |
| `_mutual_information.py` | Mutual information with a numeric target, by sorting instead of scikit-learn's search per category |
| `_encoders.py` | The scikit-learn encoders that `FeatureEngineer` stores |
| `_pipeline_steps.py` | `STEPS`, the list of all steps, and those that use the other classes, which `transformers.py` can't import |

In `target_analyzer/`, `analyzer.py` holds the class and the documentation of every public method. Each method calls the function with the same name in the module for its subject: `distribution.py`, `statistical.py` (tests, correlations, mutual information), `quality.py` (data quality, VIF, recommendations), `suggestions.py` (features and models), `visualization.py` or `reporting.py`. Those functions get the analyzer as their first argument. `report.py` describes a report once and writes it as Markdown and HTML. `suggested_pipeline.py` turns suggestions into pipeline steps.

## Where logic belongs

- **Everything is written once.** If two modules need a calculation, put it in `_operations.py` if it transforms data, in `statistical_utils.py` if it is a statistic, and in `utils.py` otherwise. `tests/test_structure.py` fails for copied code.
- A number that is a decision goes in `constants.py`. Class attributes such as `TargetAnalyzer.MAX_NUMERIC_CLASSES` take their value from there, so that users can change them.
- Every pipeline step is a subclass of `Operation`, a scikit-learn transformer. `FeatureEngineer` and `DataPreprocessor` use the same class or the same calculation from `_operations.py`. `ColumnFunction` is the base class for functions that add one column per column.
- As scikit-learn requires, `__init__` only stores options, and `_check_options()` and `_check_columns()` check them in `fit()`. `_fit_columns()` learns, in attributes whose names end with an underscore, and `_changes()` only reads them. A new step needs a class, an entry in `STEPS`, a row in the [guide](../guides/pipelines.md) and a line in `ALL_STEPS` in `tests/test_pipeline.py`. That and `tests/test_all_transformers.py` check it against the whole contract. A step that learns from the target overrides `_fit_changes()` instead of `_fit_columns()` and needs its own tests, as in `tests/test_target_encoding.py`.
- The other five main classes inherit from `FeatureEngineeringBase`. Don't write another `__init__` check, `get_dataframe()` or `_finish()`.
- Only `_columns.py` inspects types, so that every class treats a column the same way. `tests/test_structure.py` checks this. Choosing and validating columns by name goes through `utils.py`.
- Outlier detection and VIF live in `DataAnalyzer`. `DataPreprocessor` and `TargetAnalyzer` delegate to it.
- Group comparisons go through `_compare_groups()` in `target_analyzer/statistical.py`, which chooses the test. [Statistics](../guides/statistics.md) describes the rules.

## State

- Analyzers are read-only.
- `FeatureEngineer.encoders` keys are `{column}_label`, `{column}_onehot` and `{column}_ordinal`.
- `FeatureEngineer.scalers` keys are `{method}_scaler`, then `{method}_scaler_2` and so on for further sets of columns.
- `FeatureSelector` keeps the latest `selected_features`, and `feature_scores` per method.

## Performance

Group with a single `groupby` rather than filtering the DataFrame once per class or category. Try a new calculation with a text column that has thousands of different values, because anything that runs once per value becomes slow there. `benchmarks/benchmark_suite.py` measures the main operations, and [the optimization plan](../planning/OPTIMIZATION_PLAN.md) has past results.
