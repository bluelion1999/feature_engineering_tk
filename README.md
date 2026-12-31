# Feature Engineering Toolkit

[![PyPI version](https://badge.fury.io/py/feature-engineering-tk.svg)](https://badge.fury.io/py/feature-engineering-tk)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Go from a raw pandas DataFrame to features ready for machine learning. The toolkit explores your data, tests which features matter, cleans and transforms columns, and selects the ones worth keeping.

```bash
pip install feature-engineering-tk
```

## What it does

| Class or function | Use it to |
|---|---|
| `DataAnalyzer` | Explore any dataset: missing values, outliers, correlations, column type suggestions |
| `TargetAnalyzer` | Relate features to a target with suitable statistical tests, get feature and model suggestions, turn them into a pipeline, export reports with plots |
| `DataPreprocessor` | Clean data with chainable steps and keep a record of each one |
| `FeatureEngineer` | Encode, scale and create features, and turn the steps into a pipeline for new data |
| `FeatureSelector` | Choose features by correlation, statistical test or importance, and check how stable the choice is |
| `FeaturePipeline` | Learn steps from training data and apply them to new data, in scikit-learn pipelines too |
| `create_time_features()` | Past values and rolling averages for data over time, without looking ahead |
| `compare_datasets()`, `summarize_dataset()`, `find_overlap()` | Find columns that changed in new data, and test rows that are also in the training data |

## Quick start

```python
import numpy as np
import pandas as pd
from feature_engineering_tk import DataPreprocessor, FeatureEngineer, TargetAnalyzer, select_features_auto

# Example data; use your own DataFrame here
rng = np.random.default_rng(0)
df = pd.DataFrame({
    'customer_id': range(500),
    'age': rng.integers(18, 80, 500).astype(float),
    'income': rng.lognormal(10, 0.6, 500),
    'plan': rng.choice(['basic', 'plus', 'pro'], 500),
})
df['churned'] = (df['age'] + rng.normal(0, 10, 500) > 50).astype(int)
df.loc[:20, 'age'] = np.nan

# 1. See which features relate to the target
analyzer = TargetAnalyzer(df.drop(columns='customer_id'), target_column='churned')
print(analyzer.analyze_feature_target_relationship(check_assumptions=True, report_effect_sizes=True))

# 2. Clean
clean = (
    DataPreprocessor(df)
    .drop_columns(['customer_id'], inplace=True)
    .handle_missing_values(strategy='median', columns=['age'], inplace=True)
    .get_dataframe()
)

# 3. Create features
features = (
    FeatureEngineer(clean)
    .create_log_transform(['income'], inplace=True)
    .encode_categorical_onehot(['plan'], inplace=True)
    .get_dataframe()
)

# 4. Select
selected, selector = select_features_auto(features, target_column='churned', task='classification', max_features=5)
print(selector.selected_features)
```

Methods that change data return a new DataFrame by default. Pass `inplace=True` to change the object and chain calls, as above.

### New data

The classes above learn from all the data you give them. For a test set or new data, use a [`FeaturePipeline`](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/guides/pipelines.md), which applies the values learned in training. You can write one yourself, or start from the suggestions for your data:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

data = df.drop(columns='customer_id')
train, test = data[:400], data[400:]

pipeline = TargetAnalyzer(train, target_column='churned').suggest_pipeline()
print(pipeline.steps)  # a list that you can change

model = make_pipeline(pipeline, LogisticRegression(max_iter=1000))
model.fit(train.drop(columns='churned'), train['churned'])
print(model.score(test.drop(columns='churned'), test['churned']))
```

## Learn more

- **Guides:** [data analysis](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/guides/data-analysis.md), [target analysis](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/guides/target-analysis.md), [statistics](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/guides/statistics.md), [preprocessing](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/guides/preprocessing.md), [feature engineering](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/guides/feature-engineering.md), [feature selection](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/guides/feature-selection.md), [pipelines for new data](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/guides/pipelines.md)
- **Notebooks:** a [15-minute quickstart](https://github.com/bluelion1999/feature_engineering_tk/blob/master/examples/quickstart.ipynb) and an [in-depth tutorial](https://github.com/bluelion1999/feature_engineering_tk/blob/master/examples/tutorial_indepth.ipynb), both with built-in data
- **Reference:** [every method](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/api.md)
- **Releases:** [changelog](https://github.com/bluelion1999/feature_engineering_tk/blob/master/CHANGELOG.md), [upgrading](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/upgrading.md), and the [roadmap](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/roadmap.md)

## Help and contributing

Report problems in [GitHub Issues](https://github.com/bluelion1999/feature_engineering_tk/issues). Pull requests are welcome; see the [contributing guide](https://github.com/bluelion1999/feature_engineering_tk/blob/master/CONTRIBUTING.md).

MIT License. See [LICENSE](https://github.com/bluelion1999/feature_engineering_tk/blob/master/LICENSE).
