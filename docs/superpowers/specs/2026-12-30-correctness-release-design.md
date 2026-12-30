# 3.0.0 correctness release: design

**Why:** make the package's answers trustworthy on real data. All 426 existing tests pass
while the defects below give wrong answers. Approved by the maintainer 2026-12-30.

**Goals:** fix the reproduced statistics and selection defects and the scaler overwrite; add
simulation tests so error rates and interval coverage cannot regress unnoticed; ship the
already-merged unreleased fixes.

**Non-goals:** applying fitted transformers to new data (3.1.0), new analyses, a performance
pass. Tagging and publishing stay with the maintainer.

## Approaches considered

1. **Correctness release first, pipeline second (picked).** Existing users get right answers soonest.
2. Fit/transform pipeline first: bigger draw for new users, but builds on wrong statistics.
3. One large release: delays the fixes and is harder to review.

## Behaviour

| Area | New behaviour |
|---|---|
| Group comparison, `check_assumptions=True` | Unequal variances: Welch's ANOVA if groups are normal or all n >= 30. Otherwise non-normal: Kruskal-Wallis. Otherwise ANOVA. Also applies to categorical features with a regression target. |
| Kruskal-Wallis effect size | Epsilon-squared, H / (n - 1), using the eta-squared cutoffs. |
| Multiple testing | NaN p-values are left out of the family; they stay NaN and are never rejected. Correction columns are present even for one feature. |
| Spearman CI | Bonett-Wright standard error, sqrt((1 + r^2/2) / (n - 3)). |
| Residual normality | Deterministic subsample. |
| Task detection | Numeric target with more than 20 distinct values is regression. Integer targets with under 5% distinct values log a hint to pass `task='classification'`. |
| Auto selection | Default variance threshold is 0 (drops constants only), so units don't matter. Categorical and boolean columns compete, unless `include_categorical=False`. |
| Selection with missing data | Rows with a missing target are dropped; missing feature values are median-imputed for scoring only, with a warning. Failures raise instead of returning `[]`. |
| Correlated features | Keep the feature more strongly related to the target; without a target, keep the earlier column. |
| Scalers | A second `scale_features` call on different columns is stored as `{method}_scaler_2`, and so on. |

**Version:** 3.0.0, because unreleased changes and several rows above alter existing behaviour.

**Left to the builder:** helper names and internal structure.
