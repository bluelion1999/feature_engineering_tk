# Feature selection

```python
import numpy as np
import pandas as pd
from feature_engineering_tk import FeatureSelector, select_features_auto

rng = np.random.default_rng(0)
n = 300
y = rng.integers(0, 2, n)
df = pd.DataFrame({
    'rate': 0.05 * y + rng.normal(0, 0.02, n),
    'noise': rng.normal(size=n),
    'plan': np.where(rng.random(n) < 0.8, y, 1 - y).astype(str),
    'target': y,
})
df['rate_copy'] = df['rate'] * 100
```

## Automatic selection

```python
selected_df, selector = select_features_auto(
    df, target_column='target', task='classification', max_features=20, include_categorical=False)
print(selector.selected_features)
print(selector.get_feature_importance_df())
```

It works in three steps:

1. Drop constant numeric columns.
2. From each group of highly correlated numeric columns, keep the ones most related to the target.
3. Rank what is left by random forest importance.

**Encode categorical columns first**, or leave them out as above. Without `include_categorical=False` they take part in step 3, but come back as text, which most models can't use. Always pass `task` as well, because the default is classification even for a numeric target. Dates, and text columns that look like identifiers, are skipped with a warning.

Choose features on training data only. Selecting on the full dataset leaks information about the test set.

## Individual methods

Each returns a list of column names and stores it in `selected_features`.

```python
selector = FeatureSelector(df, target_column='target')

selector.select_by_missing_values(threshold=0.3)
selector.select_by_variance()
selector.select_by_correlation(threshold=0.9, task='classification')
selector.select_by_target_correlation(k=10, method='spearman')
selector.select_by_statistical_test(k=10, task='classification', score_func='f_classif')
selector.select_by_importance(k=10, task='classification', include_categorical=True)
selector.select_by_permutation(k=10, task='classification', include_categorical=True)

final = selector.apply_selection()  # last selection, plus the target
```

- **Forest importance overrates columns with many different values.** In a test with a weak yes/no feature and pure noise, it ranked noise first in 20 of 20 runs. `select_by_permutation()` measures how much worse predictions for held-out rows become when a column is shuffled, so noise scores about 0. It is slower.
- **Copies share their permutation importance,** and can all look useless. Remove them first with `select_by_correlation()`.
- **Several rows per customer?** Pass `groups='customer_id'` to `select_by_permutation()`. Otherwise it can reward columns that only recognize the customer.
- **Would other rows give the same features?** `selector.check_stability('importance', k=10)` repeats the selection on random halves of the rows and returns how often each feature is chosen. Trust those near 1.0. Similar features can replace each other, which lowers both.
- **Variance depends on units.** A threshold above 0 can drop useful features measured on a small scale.
- **Missing data:** rows without a target are ignored, and missing numeric values are filled with the median, for scoring only.
