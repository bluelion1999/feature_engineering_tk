# Data analysis

`DataAnalyzer` explores a dataset without needing a target column. It never changes your data.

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
