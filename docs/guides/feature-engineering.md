# Feature engineering

```python
import numpy as np
import pandas as pd
from feature_engineering_tk import FeatureEngineer

rng = np.random.default_rng(0)
n = 200
df = pd.DataFrame({
    'age': rng.integers(18, 80, n),
    'salary': rng.lognormal(11, 0.5, n),
    'revenue': rng.uniform(100, 1000, n),
    'city': rng.choice(['Oslo', 'Lima'], n),
    'education': rng.choice(['High School', 'Bachelor', 'Master'], n),
    'date': pd.date_range('2025-01-01', periods=n),
})
engineer = FeatureEngineer(df)
```

By default a method returns a changed copy and leaves the engineer as it was. Pass `inplace=True` to change the engineer and chain calls:

```python
features = (
    engineer
    .create_ratio_features('salary', 'revenue', name='salary_ratio', inplace=True)
    .create_log_transform(['salary'], inplace=True)
    .get_dataframe()
)
```

The remaining examples each return a new DataFrame.

## Encoding

```python
engineer.encode_categorical_onehot(['city'], drop_first=True, prefix={'city': 'c'})
engineer.encode_categorical_label(['city'])
engineer.encode_categorical_ordinal('education', categories=['High School', 'Bachelor', 'Master'])
```

Label and ordinal encoding leave missing values missing. In ordinal encoding, a value that isn't in `categories` becomes -1, with a warning.

## Scaling and transforms

```python
engineer.scale_features(['age', 'salary'], method='standard')  # or 'minmax', 'robust'
engineer.create_log_transform(['salary'])  # shifts columns that contain values <= 0
engineer.create_sqrt_transform(['revenue'])  # skips columns with negative values
engineer.create_power_transform(['revenue'])  # Yeo-Johnson: finds the best power, accepts negative values
```

All four raise an error for a column with infinite values or without any values.

## New features

```python
engineer.create_polynomial_features(['age', 'revenue'], degree=2)
engineer.create_binning('age', bins=4, labels='intervals', strategy='quantile')
engineer.create_binning('salary', bins=[0, 50_000, 100_000, np.inf], labels=['low', 'medium', 'high'])
engineer.create_datetime_features('date', features=['month', 'dayofweek', 'is_weekend'])
engineer.create_datetime_features('date', features=['month'], cyclical=True)  # date_month_sin, date_month_cos
engineer.create_aggregations(group_by='city', agg_column='salary', agg_funcs=['mean', 'std'])
engineer.create_flag_features('age', condition=lambda age: age >= 65, flag_name='is_senior')
```

`create_binning()` returns the range of each bin with `labels='intervals'`, and 0, 1, 2 and so on with `labels='numbers'`. Models need numbers.

`cyclical=True` places parts that repeat on a circle, so that December is next to January. This helps linear models and models based on distance. Tree models usually do as well with plain numbers.

Bin edges you list yourself include the upper edge of each bin but not the lower one. Values outside the edges become missing, with a warning.

A ratio with a zero denominator is extremely large, because a tiny `epsilon` is added to the denominator. You get a warning when this happens.

`create_flag_features()` takes one value or a function. To match several values, use a function: `lambda city: city in ('Oslo', 'Bergen')`.

## Data that is ordered in time

`create_time_features()` describes what happened before each row. Here, one row is a store on a day:

```python
import numpy as np
import pandas as pd
from feature_engineering_tk import create_time_features

rng = np.random.default_rng(0)
sales = pd.DataFrame({
    'date': list(pd.date_range('2024-01-01', periods=60)) * 2,
    'store': ['north'] * 60 + ['south'] * 60,
    'sales': rng.normal(100, 15, 120),
    'promo': rng.random(120) < 0.1,
})

features = create_time_features(
    sales, ['sales'], time='date', group='store',
    lags=[1, '7D'],               # sales_lag_1, sales_lag_7D
    windows=['28D'],              # sales_mean_28D, sales_std_28D
    functions=['mean', 'std'],
    events=['promo'],             # promo_since_last, in days
)
```

- **Only earlier rows count.** A row's own value and later rows are never used, not even for averages. So you can create the features first and split the data by time afterwards.
- **Numbers count rows, text is a duration.** `lags=[1]` is the previous row, even if it is a month old. `lags=['7D']` is the row exactly 7 days earlier, and missing if there is none.
- **Rows without history have missing values**, such as the first row of each store. Fill or remove them before fitting a model.
- **Two rows of a group with the same time are an error**, because it isn't clear which is earlier. Combine them first, or add a column to `group`.

**Predicting further ahead:** if you predict sales a week in advance, yesterday's sales aren't known yet. Then use only lags of 7 days or more, and no windows, because they include the last days.

For new data, include enough earlier rows to fill the longest window, and keep only the new rows afterwards.

## The same steps on new data

`to_pipeline()` turns the steps you ran with `inplace=True` into a [`FeaturePipeline`](pipelines.md), which learns from training data and applies the same values to new data. You can save it with joblib:

```python
import joblib

engineer = FeatureEngineer(df)
engineer.encode_categorical_onehot(['city'], inplace=True)
engineer.scale_features(['age'], inplace=True)

pipeline = engineer.to_pipeline().fit(df)
joblib.dump(pipeline, 'pipeline.joblib')

new = pd.DataFrame({'age': [30, 60], 'city': ['Lima', 'Paris'], 'salary': 1, 'revenue': 1,
                    'education': 'Master', 'date': pd.Timestamp('2025-06-01')})
joblib.load('pipeline.joblib').transform(new)  # 'Paris' was never seen, so it is all zeros
```

`save_transformers()` and `load_transformers()` store only the encoders and scalers, and don't apply them. Version 4.0 [removes them](../upgrading.md#preparing-for-40). Until then, the stored scikit-learn objects are in the attributes `encoders` and `scalers`.
