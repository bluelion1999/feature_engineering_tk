# 3.1.0 `FeaturePipeline`: design

**Status:** approach picked by the maintainer 2026-12-30; design approved the same day.

**Why:** `FeatureEngineer` and `DataPreprocessor` learn from whatever data each call is given, so new
data is scaled, binned and encoded differently from training data. Cross-validating after
preprocessing the full dataset also leaks the test folds. `FeaturePipeline` learns once from training
data and applies the same values everywhere.

## Goals

- Every value a step uses is learned in `fit` and only read in `transform`.
- `transform` always returns the columns seen at the end of `fit`, in the same order, one
  row per input row, with the input's index.
- Dtypes don't depend on whether new data has missing values: `impute` on numbers, `cap_outliers`,
  `ordinal`, `scale`, `log`, `sqrt`, `aggregate` and unlabelled `bin` always give floats. Columns that
  no step changes keep the dtype they arrive with.
- It works inside scikit-learn's `Pipeline`, `cross_val_score` and `GridSearchCV`, and with `joblib`.

**Non-goals:** steps that add or drop rows (scikit-learn transformers can't), fills that use
neighbouring rows (forward, backward, interpolate), feature selection, target encoding (it needs
out-of-fold fitting), and converting a `FeatureEngineer` session into a pipeline.

**Must not happen:** existing classes change behaviour, or a declared step is silently skipped.

## Approaches considered

1. **New pipeline class (picked).** Steps are declared before fitting, so each fold can refit them.
   It adds a second way to write steps.
2. Replay on `FeatureEngineer`: nothing new to learn, but it can't refit per fold, so
   cross-validation would still leak.

## Interface

```python
from feature_engineering_tk import FeaturePipeline

features = FeaturePipeline([
    ('impute', ['age', 'income'], {'strategy': 'median'}),
    ('log', ['income']),
    ('onehot', ['plan']),
    ('scale', ['age', 'income_log']),       # a column made by an earlier step
])
features.fit(X_train)                       # X_train doesn't contain the target
X_new = features.transform(X_new_raw)

model = make_pipeline(features, LogisticRegression())
cross_val_score(model, X, y)                # refits every step in each fold
```

- A step is `(name, columns)` or `(name, columns, options)`. Steps run in order.
- Columns that no step uses pass through unchanged.
- Methods: `fit`, `transform`, `fit_transform`, `get_feature_names_out`, plus scikit-learn's
  `get_params`, `set_params` and `set_output`. `y` is accepted and ignored.
- Save with `joblib.dump`. There is no separate save method.

## Steps

Option names and new column names match the existing methods, except where noted.

| Step | Options (default) | Learned in `fit` |
|---|---|---|
| `impute` | `strategy`: mean, median, mode, fill_value (median); `fill_value` | Fill value per column |
| `indicate_missing` | `suffix` (`_was_missing`) | Nothing |
| `cap_outliers` | `method`: iqr, zscore (iqr); `multiplier` (1.5); `threshold` (3.0) | Lower and upper limit |
| `onehot` | `drop_first` (False); `dummy_na` (False); `prefix` | Categories |
| `ordinal` | `categories`: dict of column to ordered list (sorted training values) | Categories |
| `scale` | `method`: standard, minmax, robust (standard) | Fitted scaler |
| `log` | none | Offset |
| `sqrt` | none | Nothing |
| `bin` | `bins` (5); `strategy`: quantile, uniform (quantile); `labels` | Edges |
| `polynomial` | `degree` (2); `interaction_only` (False) | Nothing |
| `ratio` | columns are `[numerator, denominator]`; `name`; `epsilon` (1e-8) | Nothing |
| `aggregate` | columns are the values to summarize; `group_by`; `agg_funcs` (mean, std) | Statistic per group |
| `datetime` | `features`; `format` of text dates | Nothing |
| `flag` | `condition` (required); `flag_name` | Nothing |
| `drop` | none | Nothing |

## New data that differs from training

| Situation in `transform` | Result |
|---|---|
| Column seen in `fit` is missing | `ColumnNotFoundError` |
| Extra columns | Left out, with a warning |
| Columns in another order | Put back in training order |
| Unknown category, `onehot` | All zeros, with a warning |
| Unknown category, `ordinal` | -1, with a warning; missing stays NaN |
| Missing category, `onehot` | All zeros, or the missing column with `dummy_na=True` |
| Integer categories arrive as floats (`1` and `1.0`) | Same category. Match by value, not by text |
| Value beyond the outer edge, `bin` with a number of bins | The first or last bin |
| Value beyond the outer edge, `bin` with explicit edges | NaN, as in `create_binning()` |
| Value too low for the learned `log` offset, or negative for `sqrt` | NaN, with a warning |
| Unseen group, `aggregate` | NaN, with a warning. A later `impute` step can fill it |
| Zero rows | An empty DataFrame with the right columns |

The integer case is a real trap: one missing value turns an integer column into floats. The encoders
that `FeatureEngineer` saves compare text, so in a check every row came back as all zeros.

## Errors

- Checked in `fit`, because scikit-learn expects `__init__` only to store its arguments: unknown step
  or option (`ValidationError`, listing the valid ones), unknown column (`ColumnNotFoundError`), text in
  a numeric step (`DataTypeError`), zero rows (`EmptyDataFrameError`).
- `ValidationError` in `fit` for: a column with no values to learn from, negative values in `sqrt`,
  duplicate column names, and a new column whose name is already taken.
- `ValidationError` in `fit` and `transform` for a `datetime` column that can't be read as dates.
- `transform` before `fit`: `TransformerNotFittedError`.
- Input that isn't a DataFrame: `TypeError`. After a step that outputs arrays, the message suggests
  `set_output(transform='pandas')`.

## Deliberate differences from the existing methods

- Unknown columns raise instead of being logged and skipped, because the output columns must not vary.
- `bin` returns the bin number, ready for a model, unless `labels` are given. Labels give a
  categorical column that a later `onehot` step can use.
- `cap_outliers` leaves a column alone, with a warning, when its IQR or standard deviation is zero.
  `handle_outliers()` would flatten a column that is mostly one value.

## Proof that it works

- **No leakage:** changing the test rows never changes a learned value; inside `cross_val_score`, each
  fold's learned values come only from its own training rows.
- **Consistency:** for every step, `fit_transform(X)` equals `fit(X).transform(X)`, and transforming
  rows one at a time equals transforming them together.
- **Parity:** on training data, each step matches the existing method, apart from the differences above.
- **Round trip:** a pipeline saved and loaded with `joblib` gives identical output.
- Every row of the new-data table has a test. All of it passes on Python 3.8 with minimum versions.

A quick prototype already passed cloning, cross-validation, grid search, pickling and
`ColumnTransformer` on scikit-learn 1.2.0 and 1.9.0.

## Known limits, to document

- A `flag` condition written as a `lambda` works but can't be saved. Use a named function or a value.
- NumPy arrays aren't accepted, so scikit-learn's `check_estimator` suite won't pass.
- `aggregate` with `count` or `sum` describes the training set, not the new data.

## Documentation

A new guide, `docs/guides/pipelines.md`; a pointer from the feature engineering guide; and the
in-depth notebook's hand-written `InsurancePreprocessingPipeline`, which refits on test data, replaced
with `FeaturePipeline`.

**Left to the builder:** file layout and internal step classes. Existing calculations should be reused
rather than copied where the existing method doesn't hide failures.

**Version:** 3.1.0. It only adds to the public API.
