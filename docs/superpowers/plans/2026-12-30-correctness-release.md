# 3.0.0 Correctness Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Fix the reproduced statistics, selection and scaler defects and guard them with simulation tests.

**Architecture:** Tasks 1-3 touch disjoint files and run in parallel; Tasks 4-5 integrate them.

**Tech Stack:** pandas, numpy, scipy, scikit-learn, statsmodels, pytest

**Spec:** docs/superpowers/specs/2026-12-30-correctness-release-design.md

## Global Constraints

- Python 3.8 syntax; pandas>=1.5, scikit-learn>=1.2, scipy>=1.9, statsmodels>=0.14. No new dependencies.
- Log with `logger`, never `print`. Never mutate caller data or global RNG state.
- For each fix, write the failing test first and see it fail for the expected reason.
- No testing information in README.

## Review Focus

- Zero-variance or single-row group with `check_assumptions=True`: no crash, no NaN from Welch (Task 1).
- Every p-value NaN: correction returns NaN and rejects nothing (Task 1).
- String ID column (nearly all distinct): must not win auto selection (Task 2).
- NaN inside a categorical feature: scored, not a crash (Task 2).
- Same columns scaled twice: replaces the stored scaler rather than accumulating (Task 3).

### Task 1: Statistics

**Files:** Modify `feature_engineering_tk/statistical_utils.py`, `feature_engineering_tk/target_analyzer/statistical.py`. Test: `tests/test_statistical_correctness.py` (new).

**Interfaces - Produces:**
- `welch_anova(groups) -> Dict` with `statistic, pvalue, df_between, df_within`; ValueError if any group has n < 2 or zero variance
- `epsilon_squared(h_statistic: float, n: int) -> Dict` with `epsilon_squared, interpretation, percent_variance_explained, description`
- `calculate_correlation_ci(r, n, confidence=0.95, method='pearson')`; `method` in pearson/spearman, else ValueError
- `test_type` values: `"Welch's ANOVA"`, `'Kruskal-Wallis H-test'`, `'ANOVA F-test'`

- [ ] Group-comparison routing as in the spec, shared by classification/numeric and regression/categorical. If Welch is undefined, use Kruskal-Wallis; if that is undefined too (all values equal), fall back to ANOVA as today.
- [ ] Kruskal-Wallis rows get an effect size; `welch_anova` agrees with `scipy.stats.ttest_ind(equal_var=False)` for two groups (F = t^2, same p).
- [ ] FDR: `[0.01, nan, 0.04]` corrects identically to `[0.01, 0.04]` in the non-NaN slots.
- [ ] Correction columns present with a single feature.
- [ ] Spearman CI used by `analyze_feature_correlations(method='spearman', include_ci=True)`.
- [ ] `analyze_residuals` returns the same p-value on repeated calls at n = 9000.

### Task 2: Feature selection

**Files:** Modify `feature_engineering_tk/feature_selection.py`. Test: `tests/test_feature_selection.py`.

**Interfaces - Produces:**
- `select_by_correlation(threshold=0.7, method='pearson', exclude_columns=None, task: Optional[str] = None)`
- `select_by_importance(..., include_categorical: bool = False)`
- `select_features_auto(..., variance_threshold=0.0, correlation_threshold=0.9, include_categorical: bool = True)`

- [ ] Correlation filter: rank by target strength (absolute correlation for a numeric target; eta-squared when `task='classification'` or the target is non-numeric), then greedily keep a feature if it is not above `threshold` with any kept feature. Ties and no target: column order. Return in column order.
- [ ] Missing target rows dropped and features median-imputed for scoring in the statistical-test and importance methods; estimator errors propagate.
- [ ] `apply_selection([])` returns only the target (or no columns); `apply_selection()` with nothing selected still returns the original.
- [ ] Categoricals ordinal-coded for scoring only, original columns returned. Skip, with a warning, datetime columns and string/categorical columns whose distinct ratio exceeds 0.5 with more than 20 distinct values.
- [ ] A 0.05-scale strong predictor and a perfect categorical predictor both survive `select_features_auto`.

### Task 3: Scalers and task detection

**Files:** Modify `feature_engineering_tk/feature_engineering.py`, `feature_engineering_tk/target_analyzer/core.py`. Test: `tests/test_feature_engineering.py`, `tests/test_target_analyzer.py`.

- [ ] Scaling `a` then `b` stores `standard_scaler` (a) and `standard_scaler_2` (b); both survive save/load; rescaling `a` replaces its entry.
- [ ] Rounded prices (50,000 rows) detect as regression; 20 integer classes stay classification; the hint is logged.

### Task 4: Calibration tests

**Files:** Create `tests/test_calibration.py`. Fixed seeds, under 30 seconds in total.

- [ ] False positive rate at nominal 5% within 2-8% for: equal variances; unequal variances with unequal n; non-normal data.
- [ ] 95% CI coverage within 93-97% for the mean, Pearson and Spearman.
- [ ] Average false discovery proportion at most 7% under FDR correction with mixed true and null features.

### Task 5: Release preparation

**Files:** `CHANGELOG.md`, `README.md`, `CLAUDE.md`, `pyproject.toml`, `setup.py`, `feature_engineering_tk/__init__.py`.

- [ ] Changelog and docs describe every behaviour change; all five version locations read 3.0.0, in a commit of its own.
- [ ] Full suite passes, package builds, tutorial notebooks still run.
