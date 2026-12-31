# Upgrading

## Preparing for 4.0

Version 4.0 is possible, not certain. From 3.5 on, code that it would change gives a `FutureWarning`. Each warning says how to write the code so that it works in both versions. To find all of them, turn them into errors in your tests:

```python
import warnings
warnings.filterwarnings('error', message='In version 4.0', category=FutureWarning)
```

| If you... | Then... |
|---|---|
| Use Python before 3.11, or pandas before 2.2 | Upgrade them, or stay on 3.x |
| Call `select_features_auto()` without `task` for a numeric target | Pass `task` |
| Get text columns from `select_features_auto()` | Encode them first, or pass `include_categorical=False` |
| Use `save_transformers()` or `load_transformers()` | Save a [`FeaturePipeline`](guides/feature-engineering.md#the-same-steps-on-new-data) |
| Call `cramers_v()` with a 2x2 table | Pass `correction` |
| One-hot encode whole numbers with missing values and `dummy_na=True` | Convert them with `astype('Int64')`, and expect names such as `n_1` instead of `n_1.0` |
| Call `create_polynomial_features()` when a result's name is taken | Rename or drop that column |
| Call `create_binning()` without `labels` | Pass `labels='intervals'` or `labels='numbers'` |
| Import `TargetAnalyzer` from `data_analysis` | Import it from `feature_engineering_tk` |

**These changes give no warning**, because the code can't tell whether they affect you:

- Analyses return objects instead of dictionaries, as `compare_groups()` does today. Code that reads results by key, such as `report['task_info']`, may need changes.
- Results are no longer shared between calls to `TargetAnalyzer`. Today, changing a returned result also changes what the next call returns.
- `analyze_feature_target_relationship()` reports a larger Cramér's V for 2x2 tables, for the same reason as `cramers_v()`. Its p-values stay the same.

## From 2.x to 3.x

| If you... | Then... |
|---|---|
| Read the text of Markdown reports with code (3.4 and earlier) | Use the JSON report, because sections and titles changed |
| Expect `suggest_feature_engineering()` to suggest encoding dates or identifiers (3.4 and earlier) | Expect parts of dates, and dropping text with a different value in almost every row |
| Compare mutual information with earlier results for a numeric target (3.4 and earlier) | Calculate it again if a text column has values with fewer than 8 rows, because their scores changed slightly |
| Use Python 3.8 (3.2.1 and earlier) | Upgrade Python to 3.9 or later. On 3.8, pip keeps installing 3.2.1 |
| Have a DataFrame with repeated column names (3.2.1 and earlier) | Rename them, because every class now raises `ValidationError` |
| Scale, bin, take the logarithm or root of, or fill columns with infinite values (3.2.1 and earlier) | Replace or limit those values first, because it now raises `InfiniteValuesError` |
| Scale or transform columns without any values (3.2.1 and earlier) | Leave them out, because it now raises `ValidationError` |
| Saved a `FeaturePipeline` (3.2.1 and earlier) | Fit and save it again |
| Use attributes of a pipeline's `fitted_steps_` (3.2.1 and earlier) | Read `describe()`, or the attributes in the [API reference](api.md), such as `limits_` |
| Fit a model directly on `select_features_auto()` output | Encode the categorical columns first, or pass `include_categorical=False` |
| Have more than 20 integer class labels | Pass `task='classification'` to `TargetAnalyzer` |
| Check `test_type` for exact names | Also handle `"Welch's ANOVA"` |
| Read `normalized_mi` for regression targets | Read `relative_mi` instead |
| Catch `ValueError` for a missing target column | Catch `ColumnNotFoundError` |
| Check for an empty list when a selection method fails | Catch the exception instead |
| Pass `[]` to `apply_selection()` to get all columns back | Pass nothing, before any selection |
| Saved one-hot encoders before 3.0.1 | Fit and save them again, so that they match the encoded columns |
| Saved one-hot encoders of numeric columns (3.1.1 and earlier) | Fit and save them again, so that 1 and 1.0 match |
| Expect -1 for missing values from `encode_categorical_ordinal()` (3.1.1 and earlier) | Handle `NaN`, or fill the missing values first |
| Saved label encoders of numeric columns (3.1.2 and earlier) | Fit and save them again to pass them numbers directly |
| Use codes from `encode_categorical_label()` on numeric columns (3.1.2 and earlier) | Encode the training data and retrain, because codes now follow numeric order. Saved encoders keep the old codes |
| Read `"True"`, `"False"`, `"0"` or `NaN` from a JSON report (3.1.2 and earlier) | Expect `true`, `false`, `0` and `null` |
| Use `remove_high_cardinality_columns()` to drop decimal columns (3.1.2 and earlier) | Drop them with `drop_columns()` |
| Convert text to `bool` with `convert_dtypes()` (3.1.2 and earlier) | Map the text to `True` and `False` first |
| Have p-values from `TargetAnalyzer` for regression data with repeated index labels (3.1.2 and earlier) | Run the analysis again, because they were far too small |
| Pass predictions with another index to `analyze_residuals()` or `plot_residuals()` (3.1.2 and earlier) | Pass an array in row order, or give them the index of the data |
| Pass a misspelled `task`, `method` or `plot_type`, or a negative `k` (3.1.2 and earlier) | Correct it, because it now raises `InvalidMethodError` or `ValidationError` |
| Selected features by VIF next to a column of very large numbers, such as timestamps (3.2.0 and earlier) | Run `calculate_vif()` again, because related columns could look unrelated |
| Pass 0 and 1 as the condition of `filter_rows()` (3.2.0 and earlier) | Pass `True` and `False`, because it now raises `TypeError` |
| One-hot encode into a column name that already exists (3.2.0 and earlier) | Rename that column or pass another `prefix`, because it now raises `ValidationError` |
| Test for `pd.NA` in a function for `create_flag_features()` or the `flag` step (3.2.0 and earlier) | Use `pd.isna()`, because missing values are now passed as `NaN` |
| Saved label encoders of dates (3.2.0 and earlier) | Fit and save them again, so that they accept the dates they were fitted on |
| Rely on `convert_dtypes()`, `create_datetime_features()` or `create_aggregations()` skipping what fails (3.1.0 and earlier) | Catch `ValidationError`, or fix the input |

VIF values change, because they are now computed with an intercept. Earlier values were wrong for most data.

## From 1.x to 2.x

Methods that change data now default to `inplace=False`, as in pandas. Either keep the returned DataFrame or pass `inplace=True`:

```python
df = preprocessor.handle_missing_values(strategy='mean')
preprocessor.handle_missing_values(strategy='mean', inplace=True)
```

Since 2.2, methods called with `inplace=True` return the object itself, so calls can be chained. Use `get_dataframe()` to get the data.
