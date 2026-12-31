# Architecture direction for 3.3 to 4.0

Status: approved. Decisions 2 and 3 are built, together with one home for constants and shared calculations. So is decision 6, except that `mypy` only informs and `ruff` checks code but doesn't format it. The rest is not. The [roadmap](../../roadmap.md) says which version each part belongs to.

## Goal

Make the toolkit the safe route from exploring a DataFrame to features for a model: analysis suggests steps, the steps are leak-safe, and the statistics behind them are checked by simulation. The structure should make the safe way the easy way, and each fix should be needed only once.

## What the code looks like at 3.2.1

| Measured | Result |
|---|---|
| Operations written twice, in `FeatureEngineer` or `DataPreprocessor` and again as pipeline steps | At least 11. With default options, binning and aggregation already give different output |
| Findings of the 3.2.0 bug hunt caused by how values or column names are represented (missing, nullable, boolean, infinite, dates, integer names) | About 36 of 52, sorted by hand |
| Type checker errors (mypy) | 163, of which 145 come from the `TargetAnalyzer` mixins using attributes they don't define |
| Largest class | `DataPreprocessor`, 1,525 lines |
| Longest function | `_export_html()`, 347 lines |
| Places that hold the version, and the dependency list | 5, and 2 |

The base is sound: about 1,370 tests, simulations for the statistics, and `FeaturePipeline` is a real scikit-learn estimator. This is a reason to move in steps, not to rewrite.

## Decisions

### 1. Every operation is one scikit-learn transformer

Each step becomes a public class such as `Scale(columns, method='standard')` with `fit`, `transform` and `get_feature_names_out`. `FeaturePipeline` runs them, and `FeatureEngineer` and `DataPreprocessor` call them.

```python
make_pipeline(TargetEncode(['city']), Scale(['income']), LogisticRegression())   # plain scikit-learn
FeaturePipeline([('scale', ['income'], {})])                                     # today's form still works
engineer.to_pipeline()                                                           # exploring becomes reusable
```

The last line is only an idea: see the open questions.

A prototype of two steps gave the same output as 3.2.1 in training and on new data, and `GridSearchCV` could tune `smoothing` and `method` without further code. On 200,000 rows and 20 columns, `scale_features()` took 0.15 s instead of 0.08 s.

- **Gains:** one place to fix, tuning of single options, custom steps (any transformer), and saved work from interactive use.
- **Costs:** checks must move from `__init__` to `fit`, as scikit-learn requires, so some errors appear later.
- **Limit:** operations that remove rows can't be transformers. They stay in `DataPreprocessor`.

*Rejected:* keeping both and testing that they agree. It finds differences but still doubles every change.

### 2. One module understands columns

`_columns.py` answers all questions about a column: is it numeric, which values are missing or infinite, give me floats, find this name. It replaces `_floats()`, `_known_floats()`, `_known_values()`, `value_kind()`, `is_infinite()` and scattered `.astype(float)` calls. Other modules don't inspect dtypes.

*Rejected:* converting the whole DataFrame when it is loaded. It would change people's data.

### 3. A contract every public method must pass

One test runs every method on about 25 kinds of column (nullable, pyarrow, dates, sparse, all missing, integer names, repeated index labels) and checks the same rules: input unchanged, `inplace` consistent, rows kept in order, a documented exception or a result, no figure left open. A saved copy of the last release's output shows every unintended change.

This comes first, because it is what makes the other changes safe. It matters even more when AI writes much of the code: a rule that a test enforces doesn't depend on who remembers it.

### 4. Results are objects, and presenting them is separate

Analyses return small dataclasses, for example `GroupComparison(test, statistic, pvalue, effect_size, groups)`, with `to_frame()` and `to_dict()`. HTML, Markdown and JSON reports only format results and calculate nothing. New analyses in 3.4 start this way. Existing methods keep returning what they return today until 4.0.

*Rejected:* more dictionaries with string keys. Typing errors in keys show up late, and editors can't help.

### 5. `TargetAnalyzer` is built from parts, not mixins

The mixins become separate objects or functions that receive the data and target they need. `TargetAnalyzer` keeps its methods and passes the work on. That removes most type errors, and each part can be tested alone.

### 6. One source for project settings

- `pyproject.toml` only. `setup.py` goes, and the version is read from `__init__.py`.
- Code moves to `src/feature_engineering_tk`, so tests run against the installed package. Imports don't change.
- `ruff` replaces `flake8` and `black`. `mypy` runs in CI: first on new modules, later on everything. `py.typed` is added when that is true.
- CI adds a job with the oldest supported libraries, and Python 3.13.

### 7. A promise about stability

- Public means exported from `__init__.py` and listed in the [API reference](../../api.md). Everything else can change.
- Something public is removed only in a major version, after at least one minor version with a `FutureWarning` that names the replacement.
- A result that changes because it was wrong is a bug fix, and is listed in the upgrade guide.

## Order of work

1. Contract test and saved 3.2.1 output (decision 3).
2. Project settings (6), so later changes are checked by the new tools.
3. Column module (2).
4. Steps as transformers (1), one operation per pull request. Move the logic, compare with the saved output, delete the old copy.
5. New 3.3 features on top.
6. Result objects with the new 3.4 tests (4). Reports and `TargetAnalyzer` parts in 3.5 (4, 5).
7. Removals in 4.0 (7).

Every pull request leaves `master` releasable. If the work stops after any step, the finished part is still worth having.

## Not doing

- **A rewrite.** The tests record hundreds of fixed cases that a new version would have to rediscover.
- **A plugin system.** Accepting any scikit-learn transformer does the same without new rules.
- **Separate packages** for statistics, plots and pipelines. There's no evidence that users want only one part. Plotting libraries could become optional later.
- **Support for other table libraries** behind an abstraction. It would weaken the pandas behavior that users rely on.

## Open questions

- Should binning return categories, as `create_binning()` does, or numbers, as the `bin` step does? Until 4.0, each keeps its behavior through an option.
- How does interactive work become a pipeline when methods return a DataFrame? One option is a method on `FeatureEngineer` that returns the steps used so far with `inplace=True`.
