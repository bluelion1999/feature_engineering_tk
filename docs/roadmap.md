# Roadmap

The aim: the safe route from exploring a DataFrame to features for a model. Analysis suggests steps, the steps are leak-safe, and the statistics are checked by simulation.

This is what is planned after 3.5. Plans can change, and nothing here has a date. What has shipped is in the [changelog](../CHANGELOG.md).

| Version | Theme | Breaks existing code |
|---|---|---|
| [4.0](#40-cleaner-defaults) | Fix defaults that surprise people | Yes |

Each version has a **core**, which must be finished before it ships, and **extras**, which move to the next version if they aren't ready. Size compares the work: S is one method or option, M touches several parts, and L is a new area. Bug fixes don't wait: they go into patch releases such as 3.5.1.

The structural changes and their reasons are in the [architecture design](superpowers/specs/2026-12-31-architecture-direction-design.md).

## 4.0: cleaner defaults

Possible, not certain. It only makes sense if these together are worth one round of changes for users.

Version 3.5 warns about most of these. The [upgrade guide](upgrading.md#preparing-for-40) says how to prepare.

| Today | In 4.0 | Why |
|---|---|---|
| Python 3.9 and pandas 1.5 or later | Python 3.11 and pandas 2.2 or later | Older Python versions no longer get security fixes, and many workarounds could go |
| `select_features_auto()` can return text columns, and assumes classification | It returns columns a model can use, and detects the task | Fitting a model on the result fails today |
| `encode_` and `scale_` methods store encoders that `load_transformers()` doesn't apply | A pipeline is the only thing you save and reuse | The stored objects look ready to use, but calling the methods again refits them |
| `cramers_v()` uses Yates' correction for 2x2 tables | It uses the uncorrected statistic | The correction is meant for p-values, and makes the effect look smaller |
| With `dummy_na=True`, one-hot columns of whole numbers are named `n_1.0` by the method and `n_1` by its stored encoder | Both use `n_1` | New data gets other names than the training data. Saved models rely on today's names |
| `create_polynomial_features()` can overwrite a column | It raises an error, as one-hot encoding does | Lost data |
| Results are shared between calls to `TargetAnalyzer`, so changing one changes the next | Each call returns its own copy | Surprising results |
| Analyses return dictionaries with text keys | They return result objects | Editors and type checkers can help, and a wrong name fails at once |
| `create_binning()` returns categories and the `bin` step returns numbers | One default for both | Same operation, different result |
| `TargetAnalyzer` can be imported from `data_analysis` | Import it from the package | Already deprecated |

**Done when** the upgrade guide covers every row, and both notebooks run on 4.0.

## Alongside every version

- **Stability:** something public is only removed in a major version, after a minor version that warned and named the replacement.
- **Type hints for users:** the code has type hints, but without a `py.typed` file, type checkers ignore them. It is added once `mypy` passes.
- **Speed:** compare `benchmarks/benchmark_suite.py` with the last release before each new one.
- **Compare with the last release:** run the same inputs through both versions and explain every difference. For 3.2.1 this found side effects that the tests had missed.

## Not planned

- **A rewrite:** the tests hold hundreds of fixed cases that new code would have to rediscover.
- **Training or tuning models:** scikit-learn does this. The toolkit stops at features and advice.
- **Other table libraries**, such as Polars or Spark: it would mean a second version of nearly everything.
- **Dashboards:** reports stay files that you can share.
- **Fisher's exact test for small tables:** in our check, chi-square without Yates' correction gave 3.6% false alarms at the 5% level, so it wasn't the problem we expected.

## Suggest a change

[Open an issue](https://github.com/bluelion1999/feature_engineering_tk/issues) that describes what you are trying to do. A real use case moves an item up more than anything else.
