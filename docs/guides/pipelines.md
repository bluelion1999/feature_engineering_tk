# Pipelines for new data

`FeaturePipeline` learns from your training data, then applies exactly the same steps to anything you give it later. Use it when you will score new data, hold out a test set or cross-validate.

```python
import numpy as np
import pandas as pd
from feature_engineering_tk import FeaturePipeline

rng = np.random.default_rng(0)
n = 400
X = pd.DataFrame({
    'age': rng.integers(18, 80, n).astype(float),
    'income': rng.lognormal(10, 0.6, n),
    'plan': rng.choice(['basic', 'plus', 'pro'], n),
    'city': rng.choice(['Lima', 'Oslo'], n),
})
y = (X['age'] + rng.normal(0, 10, n) > 50).astype(int)
X.loc[:20, 'age'] = np.nan
X_train, X_test, y_train, y_test = X[:300], X[300:], y[:300], y[300:]
```

## Fit once, apply anywhere

List the steps as `(name, columns)` or `(name, columns, options)`. They run in order, so a step can use a column that an earlier one made. Leave the target out of the data.

```python
features = FeaturePipeline([
    ('impute', ['age'], {'strategy': 'median'}),
    ('log', ['income']),
    ('onehot', ['plan']),
    ('aggregate', ['income'], {'group_by': 'city', 'agg_funcs': ['mean']}),
    ('scale', ['age', 'income_log', 'income_city_mean']),
    ('drop', ['city', 'income']),
])

train_features = features.fit_transform(X_train)
test_features = features.transform(X_test)  # same columns, using values from training
```

### Choose columns by kind

Instead of a list, write `'numeric'`, `'text'`, `'datetime'` or `'all'`. The step uses the columns of that kind that reach it in training, and the same ones for new data. `'numeric'` includes one-hot columns if they come from an earlier step, so scale before you encode.

## Cross-validate a whole model

Inside a scikit-learn pipeline, every fold learns its own values, so the held-out rows never influence the features.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

model = make_pipeline(features, LogisticRegression())
print(cross_val_score(model, X_train, y_train).mean())

model.fit(X_train, y_train)
print(model.score(X_test, y_test))
```

## Select features and tune options

The `select` step keeps the most useful columns. Because it runs inside each fold, cross-validation gives an honest score. Choosing features on all the data first can make pure noise look predictive.

```python
from sklearn.model_selection import GridSearchCV

selecting = FeaturePipeline([
    ('clean_text', 'text'),
    ('impute', 'numeric'),
    ('scale', 'numeric'),
    ('onehot', 'text'),
    ('select', 'all', {'k': 5}),
])
search = GridSearchCV(
    make_pipeline(selecting, LogisticRegression()),
    {'featurepipeline__select__k': [2, 5], 'featurepipeline__impute__strategy': ['mean', 'median']},
    cv=3,
)
search.fit(X_train, y_train)
print(search.best_params_)
```

Every option is a parameter named `step__option`. If a step occurs more than once, the second is `scale_2`, the third `scale_3`.

| `method` | Keeps | Judges |
|---|---|---|
| `permutation` | The `k` whose shuffling hurts predictions for held-out rows most. Fairer than `importance`, but slower. Takes `groups`, as [below](#several-rows-per-customer) | As `importance` |
| `importance` | The `k` best by random forest. Needs the target | Every column. Dates, identifiers and constant columns can't be scored and are dropped |
| `correlation` | One of each group of numeric columns that correlate above `threshold` | Numeric columns, the rest stay |
| `variance` | Columns that vary more than `threshold` | Numeric columns, the rest stay |

## Columns with many categories

One-hot encoding a column with hundreds of values gives hundreds of columns. There are two alternatives:

```python
many = X_train.assign(shop=rng.integers(0, 60, len(X_train)).astype(str))

shops = FeaturePipeline([
    ('group_rare', ['plan'], {'min_share': 0.05}),  # rarer values become 'other'
    ('onehot', ['plan']),
    ('target_encode', ['shop']),  # shop_target: the average of y for that shop
    ('drop', ['city']),
])
encoded = shops.fit_transform(many, y_train)  # needs the target
```

**Use `fit_transform()` for the training rows.** It encodes each row from other rows only. Calling `transform()` on the training rows includes each row's own target, and a model trained on that looks far better than it is. Inside a scikit-learn pipeline this is handled for you.

- Categories with few rows are pulled towards the overall average. Raise `smoothing` to pull harder.
- For a target with three or more classes, you get one column per class. If the classes are numbers, pass `task='classification'`.
- Missing values count as a category.
- Use the result for prediction, not for significance tests: p-values of an encoded column are too small.

### Several rows per customer

If a customer has several rows with the same target, the other rows give the answer away, even with `fit_transform()`. Name the column that marks rows which belong together:

```python
visits = many.assign(customer=np.arange(len(many)) // 4)

grouped = FeaturePipeline([
    ('target_encode', ['shop'], {'groups': 'customer'}),  # all rows of a customer stay in one fold
    ('drop', ['customer', 'city', 'plan']),
])
grouped.fit_transform(visits, y_train)
```

The column is only used in training. Split training and test data by customer as well, for example with scikit-learn's `GroupKFold`.

## Save and load

```python
import joblib

joblib.dump(model, 'model.joblib')
joblib.load('model.joblib').predict(X_test)
```

Only load files you trust, and load them with the same package versions that saved them. You get a warning if they differ. A `flag` condition written as a `lambda` can't be saved; use a named function or a plain value.

To notice later when new data stops looking like the training data, save a [summary of the training data](data-analysis.md#without-the-training-data) next to the model.

## From exploring to a pipeline

[`TargetAnalyzer.suggest_pipeline()`](target-analysis.md#from-suggestions-to-a-pipeline) writes a first version for your data. Or try operations yourself, as here.

Try operations with [`FeatureEngineer`](feature-engineering.md) first. `to_pipeline()` returns those you called with `inplace=True` as a pipeline that isn't fitted yet:

```python
from feature_engineering_tk import FeatureEngineer

engineer = FeatureEngineer(X_train)
engineer.create_log_transform(['income'], inplace=True)
engineer.scale_features(['age', 'income_log'], method='robust', inplace=True)

explored = engineer.to_pipeline()
print(explored.steps)
features_train = explored.fit_transform(X_train)
```

Without `labels`, the `bin` step returns numbers where `create_binning()` returns intervals. Pass `labels='numbers'` to `create_binning()` for the same result. Changes made to `engineer.df` directly aren't included. To add steps, such as `impute` at the start, build a new pipeline: `FeaturePipeline([('impute', ['age']), *explored.steps])`.

## Your own steps

A step can be any scikit-learn transformer instead of a name. Columns in its result replace those with the same name, and its other inputs are removed:

```python
from sklearn.decomposition import PCA

own_steps = FeaturePipeline([
    ('impute', ['age', 'income'], {'strategy': 'median'}),
    ('scale', ['age', 'income']),
    (PCA(1), ['age', 'income']),
])
print(own_steps.fit_transform(X_train).columns.tolist())
```

The transformer must return a DataFrame with the same rows, or have scikit-learn's `set_output()`. The pipeline fits a copy of it. Its options can be tuned under the name of its class, such as `pca__n_components`.

## What the steps learned

`describe()` lists it in a table, with one row per step and column:

```python
print(own_steps.describe())
```

## One operation on its own

The steps that learn from data are also scikit-learn transformers. Use them directly if you don't need a whole `FeaturePipeline`:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from feature_engineering_tk.transformers import Scale

small_model = make_pipeline(Scale(['income'], method='robust'), LogisticRegression())
small_model.fit(X_train[['income']].fillna(0), y_train)
```

There are `Impute`, `IndicateMissing`, `CapOutliers`, `Scale`, `Log`, `Sqrt`, `Power`, `Bin`, `OneHot`, `Ordinal`, `GroupRare`, `TargetEncode`, `FrequencyEncode`, `Aggregate` and `Drop`. They have the options of the steps below. After `fit()` you can read what they learned, such as `limits_` and `categories_`; the [API reference](../api.md) lists it.

## Steps

| Step | Does | Options (default) |
|---|---|---|
| `impute` | Fill missing values | `strategy`: median, mean, mode, fill_value (median); `fill_value`; `group_by`: columns that define groups with their own median or mean |
| `indicate_missing` | Mark missing values in a new column | `suffix` (`_was_missing`) |
| `cap_outliers` | Limit extreme values | `method`: iqr, zscore (iqr); `multiplier` (1.5); `threshold` (3.0) |
| `onehot` | One column per category | `drop_first` (False); `dummy_na` (False); `prefix`: names by column; `compact` (False): one byte per value |
| `ordinal` | Number the categories | `categories`: ordered list by column (sorted) |
| `group_rare` | Replace uncommon categories | `min_share` of the rows (0.01); `other`: their new name (`'other'`) |
| `target_encode` | Average target of the category | `smoothing` (10); `folds` (5); `task`: auto, classification, regression (auto); `random_state` (42); `groups` (none) |
| `frequency_encode` | Share of the training rows with the category | None |
| `clean_text` | Make spelling consistent, so `'NYC '` and `'nyc'` are one category | `operations`: strip, lower, upper, title, remove_punctuation, remove_digits, remove_extra_spaces (strip, lower) |
| `scale` | Put columns on a common scale | `method`: standard, minmax, robust (standard) |
| `log`, `sqrt` | Transform into a new column | None |
| `power` | Make a skewed column more symmetric, in a new column. Accepts negative values | None |
| `bin` | Group numbers into bins | `bins`: count or edges (5); `strategy`: quantile, uniform (quantile); `labels` |
| `polynomial` | Powers and products | `degree`: 2 or 3 (2); `interaction_only` (False) |
| `ratio` | Divide the first column by the second | `name`; `epsilon` (1e-8) |
| `aggregate` | Statistics of each row's group | `group_by` (required); `agg_funcs` (mean, std) |
| `datetime` | Parts of a date | `features`; `format`; `cyclical` (False): sine and cosine of parts that repeat |
| `flag` | 1 where a condition holds | `condition`: value or function (required); `flag_name` |
| `select` | Keep the most useful columns | `method`: importance, permutation, correlation, variance (importance); `k` (10); `threshold` (0.7 for correlation, 0 for variance); `task`: auto, classification, regression (auto); `random_state` (42); `groups` (none), for permutation |
| `drop` | Remove columns | None |

- `power` uses the Yeo-Johnson transformation. Put a `scale` step before it for columns far from 0, such as years.
- `bin` returns bin numbers, unless you pass `labels`.
- Text dates need a `format`, such as `'%d/%m/%Y'`. Otherwise pandas guesses it from each batch, and `01/02` could change meaning.
- `aggregate` with `sum` or `count` describes the training data, not the new data.

## When new data looks different

| New data has | Result |
|---|---|
| A missing column | `ColumnNotFoundError` |
| Extra columns | Left out, with a warning |
| A category not seen in training | All zeros for `onehot`, -1 for `ordinal`, 0 for `frequency_encode`, the overall average for `target_encode`, with a warning. `'other'` for `group_rare` |
| A group not seen in training | Missing for `aggregate`, the value of all rows for `impute`, with a warning |
| Values below what `log` or `sqrt` can handle | Missing, with a warning |
| Infinite numbers | `InfiniteValuesError` from `scale`. In training, from every step that learns from numbers, except `cap_outliers` with `iqr` |
| Numbers beyond the training range | The first or last bin, or missing if you gave the edges |

Add an `impute` step after `aggregate`, `log` or `sqrt` if your model can't handle missing values.

Steps that remove rows, such as dropping duplicates, belong in [`DataPreprocessor`](preprocessing.md), before you split the features from the target. Create [features from earlier rows](feature-engineering.md#data-that-is-ordered-in-time) before that split too, because no pipeline step looks at other rows of new data.
