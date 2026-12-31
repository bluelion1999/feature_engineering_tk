# Statistics

```python
import numpy as np
import pandas as pd
from feature_engineering_tk import TargetAnalyzer, statistical_utils

rng = np.random.default_rng(0)
df = pd.DataFrame({
    'x': np.concatenate([rng.normal(0, 1, 150), rng.normal(1, 4, 50)]),
    'group': rng.choice(['a', 'b'], 200),
    'target': [0] * 150 + [1] * 50,
})
analyzer = TargetAnalyzer(df, target_column='target')
```

## Feature and target relationships

```python
result = analyzer.analyze_feature_target_relationship(
    check_assumptions=True,       # choose the test from the data
    report_effect_sizes=True,     # how large, not just how significant
    correct_multiple_tests=True,  # control false discoveries across features
)
print(result[['feature', 'test_type', 'pvalue_corrected', 'effect_size', 'warnings']])
```

All three options are off by default here, and on by default in `generate_full_report()`.

### Which test is used

| Feature | Target | Test | Effect size |
|---|---|---|---|
| Categorical | Classification | Chi-square | Cramér's V |
| Numeric | Regression | Pearson correlation | r |
| Numeric | Classification | Group comparison | See below |
| Categorical | Regression | Group comparison | See below |

Group comparisons use the standard ANOVA F-test, unless `check_assumptions=True` finds a reason not to:

| The data has | Test | Effect size |
|---|---|---|
| Unequal variances, and groups that are normal or all have at least 30 rows | Welch's ANOVA | Eta-squared |
| Otherwise, non-normal groups | Kruskal-Wallis | Epsilon-squared |
| Neither | ANOVA F-test | Eta-squared |

Turn this on when group sizes differ. Standard ANOVA can report far too many false positives when a small group has a large variance.

### Which groups differ

A group comparison only says that some group differs. `compare_groups()` says which ones, and by how much:

```python
result = analyzer.compare_groups('x')
print(result.pairs)  # difference, interval, p-value and effect size for each pair of groups
print(result.groups)  # rows, mean, median and standard deviation of each group
result.to_dict()  # everything, for example for JSON
```

It chooses the test as above with `check_assumptions=True`, and compares the pairs with the method that belongs to it:

| Test | Pairs | Difference | Effect size |
|---|---|---|---|
| ANOVA F-test | Tukey | Means, with intervals | Cohen's d |
| Welch's ANOVA | Games-Howell | Means, with intervals | Cohen's d |
| Kruskal-Wallis | Dunn, with Holm's correction | Medians | Cliff's delta |

The p-values and intervals already account for the number of pairs, so don't correct them again. For classification, the groups are the classes of the target. For regression, they are the categories of the column you name. At most 20 groups are compared.

Cliff's delta is the chance that a value from the first group is higher, minus the chance that it is lower. Dunn's test compares ranks, so it can find a difference between groups with equal medians.

### Reading the result

- `significant` becomes `significant_raw` and `significant_corrected` when you correct for multiple tests.
- With many rows, tiny effects become significant. Check `effect_size` before acting on a p-value.
- Constant features have a missing p-value and don't affect the correction.

## Confidence intervals

```python
analyzer.analyze_class_wise_statistics(include_ci=True, confidence_level=0.95)

statistical_utils.calculate_mean_ci(df['x'])
statistical_utils.calculate_correlation_ci(r=0.5, n=100, method='spearman')
statistical_utils.bootstrap_ci(df['x'], np.median, n_bootstrap=1000, random_state=42)
```

Effect sizes have intervals too:

```python
a, b = df['x'][:150], df['x'][150:]

statistical_utils.cohens_d_ci(a, b)
statistical_utils.eta_squared_ci([a, b])
statistical_utils.cramers_v_ci(pd.crosstab(df['group'], df['target']))
```

For 2x2 tables, `cramers_v()` uses Yates' correction by default, which makes the effect look smaller. Pass `correction=False` for the usual definition, which `cramers_v_ci()` also uses.

The first two assume similar variances. An interval for eta-squared or Cramér's V that starts at 0 means that there may be no effect at all.

`analyze_feature_correlations(include_ci=True)` adds intervals for regression targets.

## Not significant is not "no effect"

With few rows, even large effects go unnoticed. These functions return the smallest effect that your number of rows would find with 80% probability:

```python
statistical_utils.detectable_effect([40, 60])['cohens_d']  # 0.58: only larger differences are unlikely
statistical_utils.detectable_effect([30, 30, 30])['eta_squared']
statistical_utils.detectable_correlation(100)
```

`compare_groups()` reports it as `detectable_effect`.

## Using the tests directly

Each function returns a dictionary, except where noted. They are all listed in the [API reference](../api.md#statistical_utils).

```python
statistical_utils.check_normality(a)['is_normal']
statistical_utils.check_homogeneity_of_variance([a, b])['equal_variances']
statistical_utils.welch_anova([a, b])['pvalue']
statistical_utils.cohens_d(a, b)['interpretation']
statistical_utils.compare_pairs([a, b], method='games_howell')  # a DataFrame
statistical_utils.apply_multiple_testing_correction([0.01, 0.04, 0.3], method='fdr_bh')['reject']
```
