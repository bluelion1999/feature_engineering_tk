# Roadmap

What is planned after 3.2, in order. Plans can change, and nothing here has a date. What has shipped is in the [changelog](../CHANGELOG.md).

| Version | Theme | Breaks existing code |
|---|---|---|
| [3.3](#33-complete-the-pipeline) | Do everything in one pipeline | No |
| [3.4](#34-trustworthy-comparisons) | Trust results on new data and between groups | No |
| [3.5](#35-from-analysis-to-features) | Turn analysis into features, on larger data | No, but it warns about 4.0 |
| [4.0](#40-cleaner-defaults) | Fix defaults that surprise people | Yes |

Bug fixes don't wait for these. They go into patch releases such as 3.2.2.

## 3.3: complete the pipeline

`FeaturePipeline` is the only safe way to treat new data like the training data, but some work still has to happen outside it.

- **Feature selection step:** choose columns in training by variance, correlation or importance, and keep the same ones for new data. Selecting on all the data before splitting makes test scores look better than they are.
- **Text cleaning step:** the `clean_string_columns()` operations, so that `'NYC '` and `'nyc'` are one category in new data too.
- **Cyclical dates:** sine and cosine of hour, weekday and month, so that December is next to January.
- **`power` step:** Yeo-Johnson, which handles the negative numbers that `log` and `sqrt` can't.
- **`frequency_encode` step:** how common a category is. It needs no target.
- **Impute by group:** for example, the median income of each city, with the overall median for new cities.
- **`describe()`:** a readable list of what each step learned.

Small corrections:

- Replacing outliers with the median ignores infinite values.
- The `datetime` step rejects whole numbers in object columns, as it does for number columns.

**Done when** the tutorial notebook goes from raw data to a model using only a pipeline after the train/test split.

## 3.4: trustworthy comparisons

- **Compare two datasets:** find columns whose distribution changed between training and new data, with an effect size as well as a corrected p-value. In large data, tiny changes are significant.
- **Which groups differ:** follow-up tests after ANOVA (Tukey), Welch's ANOVA (Games-Howell) and Kruskal-Wallis (Dunn). Today you only learn that some group differs.
- **Small tables:** Fisher's exact test for 2x2 tables whose expected counts are too low for chi-square. Today there is only a warning.
- **Permutation importance:** random forest importance favors columns with many distinct values. This doesn't, if measured on held-out rows.
- **Selection stability:** how often a feature is chosen when the data is resampled.
- **Related rows:** let `target_encode` keep rows of one customer or patient in the same fold, to prevent leaks between them.

**Done when** each new test has a simulation in `tests/test_calibration.py` showing its error rate.

## 3.5: from analysis to features

- **`suggest_pipeline()`:** turn the output of `suggest_feature_engineering()` into a `FeaturePipeline` you can edit and fit.
- **Time-ordered data:** lags, rolling averages and time since the last event, per group and only from earlier rows.
- **Plots in HTML reports:** `export_report()` adds the plots that already exist.
- **Larger data:** an optional row limit for slow analyses, stated in the report. Text columns with very many distinct values take about a minute at 200,000 rows today.
- **Warnings for 4.0:** every change below that can be detected gives a `FutureWarning` with the replacement.

**Done when** code that runs on 3.5 without warnings needs only the 4.0 changes that no warning can detect, and the upgrade guide lists those.

## 4.0: cleaner defaults

Possible, not certain. It only makes sense if these together are worth one round of changes for users.

| Today | In 4.0 | Why |
|---|---|---|
| Python 3.8 and pandas 1.5 or later | Python 3.11 and pandas 2.2 or later | Older Python versions no longer get security fixes, and many workarounds could go |
| `select_features_auto()` can return text columns, and assumes classification | It returns columns a model can use, and detects the task | Fitting a model on the result fails today |
| `encode_` and `scale_` methods store encoders that `load_transformers()` doesn't apply | `FeaturePipeline` is the only way to save and reuse steps | The stored objects look ready to use, but calling the methods again refits them |
| `cramers_v()` uses Yates' correction for 2x2 tables | It uses the uncorrected statistic | The correction is meant for p-values, and makes the effect look smaller |
| With `dummy_na=True`, one-hot columns of whole numbers are named `n_1.0` by the method and `n_1` by its stored encoder | Both use `n_1` | New data gets other names than the training data. Saved models rely on today's names |
| `create_polynomial_features()` can overwrite a column | It raises an error, as one-hot encoding does | Lost data |
| Results are shared between calls to `TargetAnalyzer`, so changing one changes the next | Each call returns its own copy | Surprising results |
| `TargetAnalyzer` can be imported from `data_analysis` | Import it from the package | Already deprecated |

**Done when** the upgrade guide covers every row, and both notebooks run on 4.0.

## Not planned

- **Training or tuning models:** scikit-learn does this. The toolkit stops at features and advice.
- **Other table libraries**, such as Polars or Spark: it would mean a second version of nearly everything.
- **Dashboards:** reports stay files that you can share.

## Suggest a change

[Open an issue](https://github.com/bluelion1999/feature_engineering_tk/issues) that describes what you are trying to do. A real use case moves an item up more than anything else.
