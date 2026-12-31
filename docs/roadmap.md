# Roadmap

The aim: the safe route from exploring a DataFrame to features for a model. Analysis suggests steps, the steps are leak-safe, and the statistics are checked by simulation.

This is what is planned after 3.2, in order. Plans can change, and nothing here has a date. What has shipped is in the [changelog](../CHANGELOG.md).

| Version | Theme | Breaks existing code |
|---|---|---|
| [3.3](#33-complete-the-pipeline) | One foundation, and everything in one pipeline | No |
| [3.4](#34-trustworthy-comparisons) | Trust results on new data and between groups | No |
| [3.5](#35-from-analysis-to-features) | Turn analysis into features | No, but it warns about 4.0 |
| [4.0](#40-cleaner-defaults) | Fix defaults that surprise people | Yes |

Each version has a **core**, which must be finished before it ships, and **extras**, which move to the next version if they aren't ready. Size compares the work: S is one method or option, M touches several parts, and L is a new area. Bug fixes don't wait: they go into patch releases such as 3.2.2.

The structural changes and their reasons are in the [architecture design](superpowers/specs/2026-12-31-architecture-direction-design.md).

The code below shows the intended use. None of it works yet, and names can change.

## Why these first

Measured with `python -m benchmarks.roadmap_evidence`, on made-up data where the right answer is known:

| Problem | Result | Planned |
|---|---|---|
| Choosing features before splitting the data | Pure noise predicts with 83% accuracy. Chosen inside each fold, it's 52% | `select` step, 3.3 |
| Months as numbers in a linear model | Explain 1% of a yearly pattern. Sine and cosine explain 66% | Cyclical dates, 3.3 |
| 1,000 one-hot columns for 20,000 rows | 160 MB, where 20 MB is enough | Compact columns, 3.3 |
| Forest importance | Ranks noise above a real yes/no feature in 20 of 20 runs. Permutation importance does in 2 | Permutation importance, 3.4 |
| Target encoding with several rows per customer | 100% accuracy in training, 50% for new customers | Groups, 3.4 |
| Significance in 500,000 rows | A shift of 0.01 standard deviations has p = 0.00000003 | Effect sizes for changes, 3.4 |

## 3.3: complete the pipeline

`FeaturePipeline` is the only safe way to treat new data like the training data, but some work still has to happen outside it. Operations also still have two versions, one for the pipeline and one for the other classes. They now share their calculations, but handle columns and options separately.

**Foundation**, built first and in this order. The tests that make it safe already exist. It adds nothing visible, but makes the rest smaller:

| Foundation | What it does | Size |
|---|---|---|
| Project settings | One `pyproject.toml`, a `src` folder, `ruff` and `mypy`. CI tests the oldest libraries and Python 3.13 | S |
| Column module | One place that handles missing, infinite, nullable and pyarrow values | M |
| Steps as scikit-learn transformers | One class per operation, used by the pipeline, `FeatureEngineer` and `DataPreprocessor` | L |

Then the features:

```python
pipeline = FeaturePipeline([
    ('clean_text', ['city'], {'operations': ['strip', 'lower']}),
    ('impute', ['income'], {'strategy': 'median'}),
    ('datetime', ['signup'], {'features': ['month'], 'cyclical': True}),
    ('scale', 'numeric', {}),
    ('select', 'all', {'method': 'importance', 'k': 20}),
])
GridSearchCV(make_pipeline(pipeline, model), {'featurepipeline__select__k': [10, 20, 40]})
```

| Core | What it does | Size |
|---|---|---|
| `select` step | Chooses columns in training by variance, correlation or importance, and keeps the same ones for new data | M |
| Column groups | `'numeric'`, `'text'`, `'datetime'` or `'all'` instead of a list, decided in training | S |
| Tuning one option | `GridSearchCV` can change `select__k`. Today it can only swap the whole list of steps. Repeated steps need a rule for their names | S, with the foundation |
| `clean_text` step | The `clean_string_columns()` operations, so `'NYC '` and `'nyc'` are one category in new data too | S |
| More data quality checks | `validate_data_quality()` also finds placeholder codes such as -999, numbers stored as text, and categories that differ only in case or spaces. It reports them and changes nothing | S |
| Cyclical dates | Sine and cosine of hour, weekday and month, so December is next to January | S |

| Extras | What it does | Size |
|---|---|---|
| Impute by group | For example, the median income of each city, and the overall median for new cities | S |
| Your own steps | Any scikit-learn transformer that returns a DataFrame, inside a `FeaturePipeline` | S, with the foundation |
| Explore, then reuse | Get the steps used in `FeatureEngineer` as a pipeline | M |
| `power` step | Yeo-Johnson, which handles the negative numbers that `log` and `sqrt` can't | S |
| `frequency_encode` step | How common a category is. Needs no target | S |
| Compact one-hot columns | An option to use one byte per value | S |
| `describe()` | A readable list of what each step learned | S |
| Version check | A saved pipeline remembers its library versions, and warns when loaded with others | S |

Small corrections: replacing outliers with the median ignores infinite values, and the `datetime` step rejects whole numbers in object columns, as it does for number columns.

**Main risk:** moving the operations could change results. Each moves in its own pull request, compared with the output of 3.2.1.

**Done when** the tutorial notebook goes from raw data to a model using only a pipeline after the split, a test shows that cross-validation with `select` finds nothing in pure noise, and no operation is written twice.

## 3.4: trustworthy comparisons

```python
changes = compare_datasets(train, new)  # column, test, effect size, corrected p-value, verdict
TargetAnalyzer(df, 'plan').compare_groups('income')  # which plans differ, and by how much
FeatureSelector(df, 'churned').select_by_permutation(k=10)
pipeline.fit_transform(X, y, groups=df['customer_id'])
```

| Core | What it does | Size |
|---|---|---|
| `compare_datasets()` | Finds columns that changed: values, missing share, new categories. The verdict uses the size of the change, not only the p-value | L |
| Which groups differ | Follow-up tests after ANOVA (Tukey), Welch's ANOVA (Games-Howell) and Kruskal-Wallis (Dunn). Today you only learn that some group differs | M |
| Permutation importance | Measured on held-out rows, so columns with many values get no advantage | M |
| Groups in `target_encode` | Rows of one customer or patient stay in the same fold | M |

| Extras | What it does | Size |
|---|---|---|
| Selection stability | How often a feature is chosen when the data is resampled | M |
| Intervals for effect sizes | For Cohen's d, eta squared and Cramér's V | M |
| Detectable effect | The smallest difference your number of rows could find, so "not significant" isn't read as "no effect" | S |
| Patterns in missing values | Whether values are missing more often for some groups or target values | S |
| Overlap check | Rows or customers that are in both training and test data | S |

New analyses return result objects with `to_frame()` and `to_dict()` instead of plain dictionaries. Existing methods keep their output.

**Main risk:** more tests mean more ways to be wrong. No test ships without a simulation in `tests/test_calibration.py`.

**Done when** each new test keeps its error rate in simulations, and `compare_datasets()` doesn't raise an alarm for the tiny shift in the table above.

## 3.5: from analysis to features

```python
pipeline = TargetAnalyzer(train, 'churned').suggest_pipeline()  # a FeaturePipeline you can edit
features = create_time_features(df, time='date', group='store', lags=[1, 7], windows=[7, 28])
```

| Core | What it does | Size |
|---|---|---|
| `suggest_pipeline()` | Turns the output of `suggest_feature_engineering()` into a pipeline to edit and fit. The suggestions are text today, so they first need to name their step and options | L |
| Time-ordered data | Lags, rolling averages and time since the last event, per group and only from earlier rows | L |
| Plots in HTML reports | `export_report()` adds the plots that already exist, inside the one file. Reports are first split into calculating and formatting | L |
| `TargetAnalyzer` from parts | Separate parts instead of mixins, with the same methods. Removes 145 of today's 163 type errors | M |
| Warnings for 4.0 | A `FutureWarning` with the replacement, for every change below that can be detected | M |

| Extras | What it does | Size |
|---|---|---|
| Check suggestions | Keep a suggested step only if it helps a simple model in cross-validation | M |
| Row limit | For slow analyses, stated in the report. Text columns with very many distinct values take about a minute at 200,000 rows today | M |
| Watch new data | A pipeline stores a summary of its training data, so `compare_datasets()` works without the original | M |

**Main risk:** time features leak easily. Tests must show that changing a later row never changes an earlier one.

**Done when** code that runs on 3.5 without warnings needs only the 4.0 changes that no warning can detect, and the upgrade guide lists those.

## 4.0: cleaner defaults

Possible, not certain. It only makes sense if these together are worth one round of changes for users.

| Today | In 4.0 | Why |
|---|---|---|
| Python 3.8 and pandas 1.5 or later | Python 3.11 and pandas 2.2 or later | Older Python versions no longer get security fixes, and many workarounds could go |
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
