# Data analysis

`DataAnalyzer` explores a dataset without needing a target column. It never changes your data. This page also shows how to compare datasets, such as training data and new data.

```python
import numpy as np
import pandas as pd
from feature_engineering_tk import DataAnalyzer, quick_analysis

rng = np.random.default_rng(0)
df = pd.DataFrame({
    'age': rng.integers(18, 80, 500),
    'salary': rng.lognormal(11, 0.5, 500),
    'plan': rng.integers(1, 4, 500),
    'city': rng.choice(['Oslo', 'Lima', None], 500),
})

quick_analysis(df)  # prints an overview
analyzer = DataAnalyzer(df)
```

## Summaries

```python
info = analyzer.get_basic_info()
print(info['shape'][0], info['memory_usage_mb'][0])  # a one-row DataFrame

analyzer.get_missing_summary()
analyzer.get_numeric_summary()
analyzer.get_categorical_summary()
analyzer.get_cardinality_info()
```

## Outliers and correlations

```python
# Both return {column: boolean mask}, for columns that have outliers
analyzer.detect_outliers_iqr(columns=['age', 'salary'], multiplier=1.5)
analyzer.detect_outliers_zscore(columns=['age', 'salary'], threshold=3.0)

analyzer.get_correlation_matrix(method='spearman')
analyzer.get_high_correlations(threshold=0.7)
analyzer.calculate_vif()  # above 10 means high multicollinearity
```

The IQR method skips columns that are mostly one value, with a warning. Use the z-score method for those.

## Column type suggestions

```python
# Numeric columns that look categorical, such as 'plan' here
categorical = analyzer.detect_misclassified_categorical(max_unique=10)
print(categorical[['column', 'unique_count', 'suggestion']])

# Binning strategy per column, based on skew and outliers
bins = analyzer.suggest_binning(max_bins=10, min_unique=20)
print(bins[['column', 'strategy', 'num_bins', 'reason']])
```

## Why are values missing?

```python
patterns = analyzer.analyze_missing_patterns()
print(patterns.related)  # columns whose values differ between rows with and without a value
```

If income is missing mostly for young people, dropping those rows or filling in the overall median distorts the data. Then consider the [`indicate_missing` step, or `impute` with `group_by`](pipelines.md#steps). Include the target column to see whether a missing value says something about it.

Values can also be missing because of what they would have been, such as high incomes that people don't report. No test can find that.

## Is test data also in the training data?

```python
from feature_engineering_tk import find_overlap

train, test = df.iloc[:400], df.iloc[380:]
overlap = find_overlap(train, test)
print(overlap)
clean_test = test[~overlap.mask]
```

Pass `by='customer_id'` to find customers that are in both, even if their rows differ.

## Did the data change?

A model works on new data only if that data looks like the training data. `compare_datasets()` finds the columns that changed:

```python
from feature_engineering_tk import compare_datasets

train, new = df.iloc[:250], df.iloc[250:]
changes = compare_datasets(train, new)
print(changes.changed)         # only the changes that matter, the largest first
print(changes.to_frame())      # every comparison
print(changes.new_categories)  # categories that the training data doesn't have
```

For each column it compares the known values, and how many are missing. `missing_columns` and `added_columns` list columns that only one of the datasets has.

The effect size is the share of rows that would have to change to make both datasets look the same:

| Effect size | Verdict |
|---|---|
| Below 0.08, or not significant | `stable` |
| 0.08 to 0.2 | `minor change` |
| 0.2 and above | `major change` |

With 500,000 rows, a shift of 0.01 standard deviations is highly significant, but only 0.4% of rows differ, so the verdict is `stable`. `different type` means, for example, text where there were numbers. `unknown` means that almost every value is different, as in an identifier.

`stable` doesn't prove that nothing changed. With few rows, only large changes can be found.

### Without the training data

`summarize_dataset()` keeps what is needed to compare new data later, usually in less than 100 KB. Save it next to the model:

```python
import joblib
from feature_engineering_tk import summarize_dataset

joblib.dump(summarize_dataset(train), 'training_data.joblib')

summary = joblib.load('training_data.joblib')
print(compare_datasets(summary, new).changed)
```

With more than 1,000 rows, effect sizes of numbers can differ from a comparison with the data itself by about 0.001.

The summary contains values from your data: up to 1,000 numbers per column, and every different text with its number of rows. Text columns that look like an identifier, such as names or email addresses, are left out. Drop other sensitive columns first.

## Plots

Plot methods return a matplotlib `Figure`, or `None` when there is nothing to plot. Pass `show=False` to save a figure without displaying it.

```python
import matplotlib.pyplot as plt

fig = analyzer.plot_missing_values(show=False)
if fig:
    fig.savefig('missing.png')
    plt.close(fig)

analyzer.plot_correlation_heatmap(show=False)
analyzer.plot_distributions(columns=['age', 'salary'], show=False)
```
