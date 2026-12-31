# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [3.5.0] - 2026-12-31

### Added

- **`create_time_features()`:** past values, averages of past values and time since an event, for each group. A row only uses rows that are strictly earlier.
- **`TargetAnalyzer.suggest_pipeline()`:** turns the suggestions into a `FeaturePipeline` to edit and fit. With `check=True`, optional steps stay only if they improve a linear model in cross-validation.
- **`step` in `suggest_feature_engineering()`:** the pipeline step that carries out each suggestion.
- **Plots in HTML reports:** `export_report()` shows the target's distribution and the features most related to it, inside the one file. Leave them out with `plots=False`.
- **`summarize_dataset()`:** a small description of the training data to save with a model. `compare_datasets()` takes it in place of the data, so you can check new data when the training data is gone.
- **`labels='numbers'` and `labels='intervals'` in `create_binning()`:** choose what a bin without a name is.

### Changed

- **`suggest_feature_engineering()`** suggests using parts of dates, and dropping text with a different value in almost every row. It used to suggest encoding both as categories.
- **HTML and Markdown reports** have the same sections, titles and tables. Undefined numbers are shown as `N/A`.
- **Reports with many different text values** are much faster for a numeric target: about 20 seconds for 200,000 rows with 50,000 different values. Mutual information can differ slightly from before if categories have fewer than 8 rows, because scikit-learn rounded distances there.

### Deprecated

- **What 4.0 would change** now gives a `FutureWarning` that says how to write the code for both versions. The [upgrade guide](docs/upgrading.md#preparing-for-40) lists all of it, for example `save_transformers()`, and `select_features_auto()` without a `task`.

### Fixed

- **`plot_feature_by_class()`** failed for box plots if columns are named with numbers.
- **`analyze_mutual_information()`** returned nothing for a numeric target if one text column had no repeated value. Now only that column's score is missing.

## [3.4.0] - 2026-12-31

### Added

- **`compare_datasets()`:** which columns changed between two datasets, such as training data and new data: their values, missing values, categories and types. The verdict needs a change that matters, so tiny shifts in large data raise no alarm.
- **`FeatureSelector.select_by_permutation()`:** ranks features by how much worse predictions for held-out rows become without them. Unlike forest importance, it doesn't overrate columns with many different values. Also `method='permutation'` in the `select` step.
- **`groups` in the `target_encode` step:** keeps all rows of one customer or patient in the same fold, so that their other rows can't give away the target. Also in `select_by_permutation()` and the `select` step.
- **`DataAnalyzer.analyze_missing_patterns()`:** whether values are missing more often in some rows than in others.
- **`find_overlap()`:** test rows, or customers, that are also in the training data.
- **`FeatureSelector.check_stability()`:** how often each feature is selected in random halves of the rows.
- **Intervals for effect sizes:** `cohens_d_ci()`, `eta_squared_ci()` and `cramers_v_ci()` in `statistical_utils`.
- **`detectable_effect()` and `detectable_correlation()`:** the smallest effect your number of rows would probably find, so that "not significant" isn't read as "no effect".
- **`TargetAnalyzer.compare_groups()`:** which groups differ, and by how much. It follows ANOVA with Tukey's test, Welch's ANOVA with Games-Howell, and Kruskal-Wallis with Dunn's test. The result is an object with `pairs`, `groups`, `to_frame()` and `to_dict()`.
- **`statistical_utils.compare_pairs()`:** the same three follow-up tests for your own groups.

## [3.3.0] - 2026-12-31

### Added

- **`select` step** in `FeaturePipeline`: keeps the most useful columns by importance, correlation or variance. It chooses in training, so cross-validation stays honest.
- **Tuning:** every step option is a parameter, such as `select__k` in `GridSearchCV` or `set_params()`.
- **Column groups:** `'numeric'`, `'text'`, `'datetime'` or `'all'` instead of a list of columns.
- **`clean_text` step:** the operations of `clean_string_columns()`, for new data too.
- **Cyclical dates:** `create_datetime_features(cyclical=True)` and the `datetime` step give a sine and a cosine, so that December is next to January.
- **`feature_engineering_tk.transformers`:** the operations that learn from data as scikit-learn transformers, for use in any scikit-learn pipeline: `Impute`, `IndicateMissing`, `CapOutliers`, `Scale`, `Log`, `Sqrt`, `Power`, `Bin`, `OneHot`, `Ordinal`, `GroupRare`, `TargetEncode`, `FrequencyEncode`, `Aggregate` and `Drop`. What they learned can be read, such as `limits_` and `categories_`.
- **Your own steps:** any scikit-learn transformer in a `FeaturePipeline`, as in `(PCA(2), ['a', 'b'])`.
- **`FeatureEngineer.to_pipeline()`:** the operations you called with `inplace=True` as a `FeaturePipeline`, ready to fit and to use on new data.
- **`describe()`:** a table of what each step of a pipeline learned.
- **Filling by group:** `group_by` in the `impute` step, such as the median income of each city.
- **`power` step and `create_power_transform()`:** the Yeo-Johnson transformation, which makes skewed columns more symmetric and accepts negative values.
- **`frequency_encode` step:** how common each category is.
- **`compact=True` in the `onehot` step:** one byte per value.
- **Version check:** a saved pipeline warns when it is loaded with other versions of the libraries.
- **More data quality checks:** `validate_data_quality()` also reports placeholders such as -999 or `N/A`, numbers stored as text, and categories that differ only in case or spaces.
- A [roadmap](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/roadmap.md) for 3.3 to 4.0.

- `InfiniteValuesError`, which names the column. It is also a `ValueError` and a `ValidationError`, so existing code still catches it.

### Fixed

- `handle_outliers(method='iqr', action='cap')` crashed on `float32` columns with pandas 3. Capped `float32` columns now stay `float32` with every version of pandas.
- `handle_missing_values(strategy='interpolate')` crashed on nullable columns with pandas 1.5.
- `create_sqrt_transform()` was only correct to about three digits for `int8` and `uint8` columns.
- `handle_missing_values()` with `'mean'` filled every gap with infinity if a column had one infinite value. It now raises `InfiniteValuesError`, also for `'median'`.
- `handle_missing_values()` crashed when filling a nullable column of whole numbers with a fraction, and for the median or mode of sparse columns.
- `scale_features()` crashed on sparse columns.
- `handle_outliers(action='replace')` counted infinite values when it computed the median, which could replace outliers with infinity.
- The `datetime` step read whole numbers in a column of Python objects, such as 20240115, as nanoseconds since 1970. It now raises `DataTypeError`, as it does for columns of numbers.
- With pandas 1.5, `calculate_vif()`, reports and `convert_dtypes()` to `float` crashed on sparse columns.

### Changed

- **Repeated column names raise `ValidationError`** as soon as a DataFrame is passed to any class. Some methods used to accept them, others crashed or mixed the columns up. Rename them, or keep the first of each with `df.loc[:, ~df.columns.duplicated()]`.
- Problems in the data now give an error that names the column and says what to do: infinite values when scaling, binning or selecting features, lists in cells when encoding or filling, and text or dates passed to `cohens_d()`, `eta_squared()` or `calculate_mean_ci()`. These used to be errors from pandas, NumPy or scikit-learn. For text passed to these three functions, the error is no longer a `ValueError`.
- `create_binning()` raises `ValidationError` for a column without values, instead of adding an empty column.
- Sparse columns give a warning, because many methods don't support them.
- `scale_features()`, `create_log_transform()` and `create_sqrt_transform()` raise `ValidationError` for a column without values, instead of returning missing values.
- `create_log_transform()` and `create_sqrt_transform()` raise `InfiniteValuesError` for infinite values, and an error for complex numbers. A column with negative values is still skipped by `create_sqrt_transform()`.
- `handle_missing_values()` warns about columns without values, which it can't fill, and about numbers filled into text or the reverse. Columns of objects stay objects when filled, with every version of pandas.
- The `impute` step raises `ValidationError` if `fill_value` is a number and the column holds text.
- The `impute`, `scale`, `log` and `sqrt` steps keep `float32`, like the `FeatureEngineer` methods. Both turn `float16` into `float32`. All other types become `float64`, including nullable and sparse ones.
- `DataTypeError` is also a `TypeError`.
- **Python 3.9 or later is required.** On Python 3.8, pip keeps installing 3.2.1.
- Python 3.13 is supported, and CI also tests the oldest supported libraries.
- For contributors: the package is in `src/`, `pyproject.toml` holds all settings, and `ruff` replaces `flake8` and `black`. After pulling this change, run `pip install -e ".[dev]"` again.
- Thresholds, defaults, shared calculations and checks of column types are each defined in one place. Results don't change.
- `handle_outliers(action='cap')` logs the limits it used.
- The tutorial notebook sets rows aside before it explores, and uses only a pipeline after that. The tests run both notebooks.

## [3.2.1] - 2026-12-31

A bugfix release. Some fixes change results, or raise an error for calls that used to run:

- `calculate_vif()` can report much higher values if a table also has a column of very large numbers.
- Corrected p-values can become smaller if the data has constant text features and a class target.
- `encode_categorical_onehot()` and `filter_rows()` raise an error for input that used to give a wrong result.

The [upgrade guide](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/upgrading.md) lists what to do.

### Fixed

- **Plots failed on infinite values:** `plot_distributions()`, `plot_target_distribution()` and histograms from `plot_feature_by_class()`. All distribution, scatter and residual plots now leave such rows out, with a warning.
- **`plot_feature_by_class()`:**
  - Box plots of columns that don't hold numbers failed with an unclear error and left an empty figure open. They now raise `DataTypeError`.
  - Violin plots crashed when rows shared index labels.
  - Violin plots and histograms draw numbers stored as categories or objects as numbers.
  - A feature without any values gives a warning and `None` instead of an empty plot.
- **Wrong results:**
  - `calculate_vif()` returned about 1 for strongly related columns if another column held very large numbers, such as timestamps. It also reported constant decimals, such as 0.1, instead of leaving them out.
  - One infinite value kept the z-score method from finding any outliers in its column. Infinite values are now outliers themselves.
  - `FeatureSelector` treated a target column named `0` as no target, and returned it as a feature.
  - `analyze_class_distribution()` counted categories that don't occur, so balanced classes were reported as severely imbalanced.
  - Constant text features got a p-value of 1 with a class target, which weakened the corrected p-values of other features. They now have no p-value, like constant numbers.
  - Effect sizes of constant data were called "large". They are now "undefined".
  - With the newest scipy, columns of unsigned integers were called non-normal, so `TargetAnalyzer` could choose the wrong test for them.
  - `check_chi2_expected_frequencies()` was wrong for large counts in 32-bit tables.
  - `quick_analysis()` said there were no categorical columns if they had more than 50 distinct values.
- **Lost data:**
  - `clean_string_columns()` removed accented and non-Latin letters together with punctuation if `pyarrow` was installed, and always removed combining marks such as Hindi vowel signs. The other operations now also give the same text with and without `pyarrow`: 'ß' becomes 'SS' in upper case, and non-Latin digits and non-breaking spaces are recognized.
  - `convert_dtypes()` to `'str'` turned missing values into the text `'nan'` before pandas 3.
  - `apply_custom_function(new_column=0)` replaced the original column.
  - `TargetAnalyzer` left out boolean features with the newest scipy, nullable features with pandas 1.5, and features that share their name with the index.
  - `analyze_mutual_information()` returned nothing if one feature had an infinite value, or for some types of class label. It now leaves out only that feature.
  - The `impute` step left values missing if a category column was complete in training and had no values in the new data.
- **Crashes:**
  - `impute` and other numeric pipeline steps, on True/False columns with a missing value.
  - `create_flag_features()` and the `flag` step, on missing values in nullable and text columns. Functions now receive missing values of nullable columns as NaN instead of `pd.NA`, so test for them with `pd.isna()`.
  - Outlier detection and `plot_distributions()`, if the given columns include some that they can't handle, such as text and categories for outliers, or True/False for quartiles and histograms. They are now skipped with a warning.
  - `create_datetime_features()`, `create_flag_features()`, `create_aggregations()`, `encode_categorical_ordinal()` and the `aggregate` step, for column names that are numbers.
  - Stored label encoders for dates, `create_log_transform()` and `create_sqrt_transform()` for nullable columns without values, feature selection with nullable numbers in pandas 1.5, and reports for a target with both text and number labels.
  - `TargetAnalyzer` methods, for unknown names in `feature_columns`. They are now skipped with a warning.
- **Mistakes that went unnoticed:**
  - `encode_categorical_onehot()` raises `ValidationError` if a new column would have the name of another column.
  - `filter_rows()` raises `TypeError` if the condition isn't True or False, such as 0 and 1.
  - `create_datetime_features()` warns when a column holds numbers, because 20240115 is read as a moment in 1970.
- **Two warnings from pandas 3.1** about features that pandas will remove, in `create_datetime_features()` and `TargetAnalyzer`. Columns of dictionaries or lists are now tested against a class target by their text.

## [3.2.0] - 2026-12-30

Some fixes change results, so compare before you upgrade a model in production:

- P-values for regression data with repeated index labels were far too small. Run those analyses again.
- `encode_categorical_label()` gives numeric columns other codes. Encode the training data again and retrain.
- `suggest_feature_engineering()` suggests binning far less often, and `detect_outliers_iqr()` skips columns that are mostly one value.
- Some calls that used to give a wrong or empty result now raise an error.

The [upgrade guide](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/upgrading.md) lists what to do.

### Added

- **`target_encode` step in `FeaturePipeline`** replaces a category with its average target, for columns with many categories. `fit_transform()` encodes each training row without using its own target, so the target doesn't leak. See the [guide](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/guides/pipelines.md).
- **`group_rare` step in `FeaturePipeline`** replaces uncommon categories, and ones not seen in training, with `'other'`.

### Fixed

- **P-values were far too small for regression when rows shared index labels**, which is common after `pd.concat()`. `analyze_feature_correlations()`, `analyze_feature_target_relationship()` and the reports counted such rows several times. With every label used twice, 18.5% of unrelated features were called significant instead of 5%. The correlations themselves were right. `plot_feature_vs_target()` drew the extra points too.
- **Text features were missing from classification results when rows shared index labels**, with only a log warning.
- **`analyze_residuals()` and `plot_residuals()` could compare the wrong rows** when the predictions had another index than the data. They now raise `ValidationError`. They also accept arrays, such as the result of `model.predict()`, and leave out missing predictions with a warning.
- **`analyze_feature_correlations()` returned nothing for an unknown `method`.** It now raises `InvalidMethodError`.
- **`FeatureSelector`:**
  - `get_feature_importance_df()` could return the scores of an earlier method after a method was run again.
  - `select_by_target_correlation()` and `select_by_statistical_test()` selected features without a score, such as constant ones, when `k` was large enough.
  - A misspelled `task`, such as `'Classification'`, was taken as regression. It now raises `InvalidMethodError`.
  - A negative `k` selected all but the last features. It now raises `ValidationError`.
  - Variance scores now use the same formula as the threshold they are compared with.
  - `exclude_columns` accepts one column name, and `select_by_missing_values()` works without rows.
- **`plot_feature_by_class()` histograms used different bins for each class**, so bar heights couldn't be compared. An unknown `plot_type` drew an empty plot and now raises `InvalidMethodError`. `plot_feature_vs_target()` skips unknown columns with a warning.
- **`suggest_feature_engineering()` suggested binning for noise.** For classification it did so for about 94% of unrelated features, because it only required that the class averages were similar. It now also requires that the classes are spread differently across the feature's range (chi-square test, 1% false discovery rate), and suggests up to three features, strongest first.
- **`encode_categorical_label()` sorted numbers as text**, so 10 came before 2. Codes for numeric columns now follow numeric order. Encoders that are already saved keep their old codes.
- **`detect_outliers_iqr()` flagged every unusual value in columns that are mostly one value.** When both quartiles are equal, the column is now skipped with a warning, as in `handle_outliers()`. This also affects `has_outliers` in `analyze_target_distribution()`.
- **Stored label encoders gave an error for columns of numbers**, because they only accepted text. They now accept the column as it is and match numbers by value, so 1 and 1.0 are the same. Encoders that are already saved keep the old behavior.
- **`create_ratio_features()` and the `ratio` step returned infinity when the denominator was exactly `-epsilon`.** Such rows are now divided by the denominator itself.
- **Columns of lists, dictionaries or arrays crashed `quick_analysis()`** and other methods that count values, including `validate_data_quality()`, `remove_duplicates()` and `TargetAnalyzer` reports. They are now counted by their text.
- **Stored one-hot encoders didn't match numbers by value** when the column had pandas' `category` type.
- **`DataPreprocessor` methods lost data without saying so:**
  - `handle_outliers(action='remove')` also removed ordinary rows that shared an index label with an outlier.
  - `clean_string_columns()` and `handle_whitespace_variants()` turned numbers in text columns into missing values. Values that aren't text are now kept.
  - `remove_high_cardinality_columns()` removed nearly every decimal measurement, such as income. Columns with decimals are now kept, and `validate_data_quality()` no longer reports them.
  - `remove_duplicates()` ignored unknown names in `subset`, so rows that weren't duplicates could be removed. It now removes nothing and warns.
  - `sample_data()` without `n` or `frac` kept a single row. It now raises `ValueError`.
  - `remove_constant_columns()` removed every column of a DataFrame without rows.
- **`convert_dtypes()` changed what values mean.** 300 became 44 as `int8`, numbers too large for `float32` became infinite, and the text `'False'` and missing values became `True` as `bool`. These now raise `ValidationError`. Dropping decimals gives a warning.
- **`handle_outliers(action='replace', replace_with='mean')` included the outliers in the mean**, so the replacement could be an outlier itself.
- **Nullable integer columns crashed** when filled with a fractional mean or median, or clipped to a fraction. Filling a `category` column with a new value crashed too.
- **`rename_columns()` could give two columns the same name**, and ignored unknown names. It now raises `ValidationError` for the first and warns about the second. `reorder_columns()` duplicated a column that was listed twice.
- **`validate_data_quality()` crashed on a DataFrame without rows.**
- **JSON reports stored true and false as text**, so `"False"` counted as true, and small counts as text too. They were also invalid JSON when a value was missing. Missing values are now `null` and infinite ones `"Infinity"`.
- **HTML and Markdown reports broke on names containing `<`, `&` or `|`**, and all reports crashed when columns were named with numbers.
- **`export_summary(format='json')` crashed on some parameters**, such as the type `float`, and left a damaged file.

## [3.1.2] - 2026-12-30

### Fixed

- **`create_polynomial_features()` returned wrong numbers for integer columns** when a result didn't fit the column's type. In an `int32` column, 60,000 squared became -694,967,296. Results are now 64-bit integers, or floats if they are too large for that. `FeaturePipeline` had the same problem.
- **`create_log_transform()` overflowed in small integer columns** when it shifted values to be positive, giving missing or infinite results.
- **`encode_categorical_ordinal()` encoded missing values as -1**, below the lowest category. They now stay missing, as in `FeaturePipeline`. Values that are not in `categories` are still -1, now with a warning.
- **Stored one-hot encoders returned all zeros for numbers written differently**, such as 1.0 after training on 1. Pandas makes that change itself when a value is missing. Numbers are now matched by value, and the encoder accepts the original column without converting it to text. Encoders saved by earlier versions keep the old behaviour, so refit and save them again.
- **`calculate_vif()` crashed on nullable integer columns with missing values.** It also left out constant and infinite columns without saying so, and returned an empty result if the calculation failed. It now names the columns it leaves out and raises errors.
- **`create_binning()` ignored `strategy='quantile'`** when `bins` was a NumPy integer.

### Changed

- **`create_binning()` warns about values outside the given edges**, which become missing. The lowest edge is not part of any bin.

## [3.1.1] - 2026-12-30

### Fixed

- **Failed conversions were hidden.** These methods logged a message and returned data that was unconverted or missing columns. They now raise `ValidationError` and change nothing:
  - `convert_dtypes()` when a column can't be converted
  - `create_datetime_features()` when the column isn't a date or a feature name is unknown
  - `create_aggregations()` when a function is unknown or fails
- **`handle_outliers()` with `method='iqr'` wiped out columns that are mostly one value.** When both quartiles are equal, every other value counted as an outlier, so capping made the column constant and removing deleted those rows. Such columns are now left unchanged, with a warning.
- **`suggest_feature_engineering()` suggested polynomial features for noise.** In simulations it did so for 44% of unrelated features. The squared term must now be significant (1% level, robust to uneven spread) and explain 20% more variance than a line. Curves centred away from zero are now found too.
- **`suggest_feature_engineering()` always suggested an interaction** between the top two features of a regression, related to the target or not. Both must now be significantly correlated with it.
- **One missing target value turned off the polynomial and scaling suggestions** for regression.
- **`generate_recommendations()` left out leakage suspects for classification**, and could report "No major issues detected" for a copy of the target. It now names the suspects for both tasks.
- **`analyze_data_quality()` missed transformed copies of a numeric target**, such as its logarithm. It now checks rank correlation as well.
- **`create_flag_features()` compared a list with the column row by row.** A list, array or Series now raises `ValidationError`; use a function to match several values.
- **`create_log_transform()` returned an unusable column when one value was negative infinity.** Only that row is now NaN, with a warning.
- **Installing the package also installed a top-level `benchmarks` module.** Only `feature_engineering_tk` is installed now.

## [3.1.0] - 2026-12-30

### Added

- **`FeaturePipeline`** learns imputation, outlier limits, encodings, scaling, log offsets, bins and group statistics from training data, then applies the same values to new data. It works inside scikit-learn's `Pipeline`, `cross_val_score()` and `GridSearchCV`, so each fold learns only from its own training rows. See the [guide](https://github.com/bluelion1999/feature_engineering_tk/blob/master/docs/guides/pipelines.md).

### Documentation

- **Split the documentation into focused pages** under `docs/`: a guide per task, a generated API reference, upgrade notes and developer pages. `README.md` is now a short introduction and `CLAUDE.md` holds only rules and links.
- **Fixed README examples that did nothing.** The preprocessing, feature engineering and complete pipeline examples called methods without `inplace=True`, discarded the results, and then read back the original data. Others used a parameter or columns that don't exist.
- **Documentation is now tested**: guide examples run, links resolve, and the API reference must match the code.
- Described the parameters of ten methods that had no parameter documentation or a wrong example.

## [3.0.1] - 2026-12-30

### Fixed

- **The encoder stored by `encode_categorical_onehot()` did not match the returned columns** with `drop_first=True`, `dummy_na=True`, missing values, integer categories, or an ordered categorical column. Applying it to new data gave extra or reordered columns. It now produces the same columns in the same order. Encoders saved by earlier versions keep the old behaviour, so refit and save them again.
- **`analyze_mutual_information()` silently skipped categorical features.** String, categorical and boolean columns are now scored as discrete features, so results and reports can contain more rows. Constant, datetime and identifier-like columns are left out.
- **`select_by_statistical_test()` gave different results between runs** when `score_func` was `'mutual_info_classif'` or `'mutual_info_regression'`, and changed the global NumPy random state. Both now use a fixed seed.
- **Duration (timedelta) columns were treated as numeric** when picking columns automatically, which crashed `select_features_auto()`.
- **`FeatureSelector.selected_features` kept the previous result** when a selection method returned early.
- **Constant features no longer get an "Unequal variances detected" warning** with `check_assumptions=True`.

### Changed

- **`create_ratio_features()` warns when the denominator contains zeros**, since those ratios become extremely large. The values themselves are unchanged.

## [3.0.0] - 2026-12-30

### Added

- **`statistical_utils.welch_anova()`** - Welch's ANOVA for groups with unequal variances.
- **`statistical_utils.epsilon_squared()`** - effect size for the Kruskal-Wallis test.
- **`method='spearman'` in `statistical_utils.calculate_correlation_ci()`** - uses the Bonett-Wright standard error.
- **`include_categorical` in `select_by_importance()` (default `False`) and `select_features_auto()` (default `True`)**, and **`task` in `select_by_correlation()`**.

### Removed

- **`base.inplace_transform` decorator** - deleted outright rather than fixed. It was dead code (grep across the whole package confirmed zero `@inplace_transform` usages on any method) and structurally broken relative to its own docstring: the documented usage pattern told callers to reference a `df_result` variable inside the decorated method body, but the decorator never actually injected such a variable into the method's local scope (not possible from outside a function's frame), so a method written exactly as documented would raise `NameError` the moment it was called. Since it had no real callers anywhere in this codebase to preserve compatibility for, removing it was safer than patching a decorator nobody uses and whose "fixed" behavior nobody has validated against a real use case. **This is technically a breaking change** for any external code that imported `inplace_transform` directly from `feature_engineering_tk.base` - it was never re-exported from the top-level package (`feature_engineering_tk.__all__`), so this should affect nobody in practice, but is called out here for completeness. `Callable`/`functools.wraps` imports in `base.py` were also removed as they existed solely to support this decorator.

### Changed

- **BREAKING (exception type change): column-not-found errors now raise `ColumnNotFoundError` instead of a plain `ValueError`** at three call sites that previously did an ad-hoc `raise ValueError(f"...not found in dataframe")`, plus `utils.validate_columns(..., raise_on_missing=True)`. `ColumnNotFoundError` subclasses `ValidationError` -> `MLToolkitError` -> `Exception`, **not** `ValueError`, so `except ValueError:` around these calls will no longer catch it - callers must switch to `except ColumnNotFoundError:` (or the `MLToolkitError`/`ValidationError` base). This is part of wiring the previously-dead `ColumnNotFoundError` from the public exception hierarchy (`feature_engineering_tk/exceptions.py`) into real call sites so `except ColumnNotFoundError:` actually catches something. Affected sites:
  - `utils.validate_columns(df, columns, raise_on_missing=True)` - now raises `ColumnNotFoundError` for the first missing column, with `available_columns` populated from the DataFrame.
  - `FeatureSelector.select_by_target_correlation()`, `.select_by_statistical_test()`, `.select_by_importance()` - target-column-not-found check.
  - `TargetAnalyzer.__init__()` - target-column-not-found check (the invalid-`task` check is unaffected and still raises `ValueError`).
- **BREAKING (dict-key rename): `TargetAnalyzer.analyze_mutual_information()` regression output** - the regression-path column is now `relative_mi` instead of `normalized_mi`. Classification is unaffected (`normalized_mi` unchanged there). See "Fixed" below for why. Anything parsing the `mutual_info` report section by the old key name (e.g. `report['mutual_info']` entries, or direct `analyze_mutual_information()` DataFrame access) for a regression task needs to switch from `normalized_mi` to `relative_mi`.
- **Behavior change**: features previously flagged as classification leakage suspects solely due to a tiny p-value at large sample sizes will **no longer** be flagged unless they also cross the new large-effect-size threshold. This is intentional - it removes false positives without weakening detection of genuine leakage (near-perfect proxy features still trigger both the p-value and effect-size conditions). The leakage-suspect `reason` text now reports the effect size alongside the p-value (e.g. `"Extremely significant relationship (p=1.2e-45) AND large effect size (eta²=0.912, large)"`) so users can see why a feature was flagged.
- **`TargetAnalyzer.generate_full_report()` / `export_report()` now default to the fullest available analysis** - `generate_full_report()` gained `check_assumptions`, `report_effect_sizes`, `correct_multiple_tests`, and `alpha` parameters (all defaulting to the assumption-checking / effect-size / FDR-corrected behavior, i.e. `True`/`0.05`), threaded into its internal `analyze_feature_target_relationship()` call. `export_report()` now accepts `**report_kwargs` and forwards them to `generate_full_report()`. Existing no-arg calls to either method still work, but the `relationships` section of the report is now richer by default: `pvalue_corrected` / `significant_corrected` replace the plain `significant` column (multiple-testing correction is on by default), and `effect_size` / `effect_interpretation` / `assumptions_met` / `warnings` are included when applicable. Callers that parse `report['relationships']` items by the old `significant` key, or that snapshot-compare markdown/HTML report output, should pass `check_assumptions=False, report_effect_sizes=False, correct_multiple_tests=False` to `generate_full_report()`/`export_report()` to reproduce the exact pre-fix shape.

- **BREAKING: `select_features_auto()` can now return categorical and boolean columns.** They used to be dropped silently, however predictive. Encode them before modelling, or pass `include_categorical=False` for numeric features only. Near-unique text columns (such as IDs) and datetime columns are skipped with a warning.
- **BREAKING: `select_features_auto()` default `variance_threshold` is now `0.0` (was `0.01`)**. Variance depends on a feature's units, so the old cutoff dropped strong small-scale features such as rates. Only constant columns are dropped by default.
- **BREAKING: `select_by_correlation()` keeps the feature more strongly related to the target** instead of whichever column came first. It also no longer drops a feature solely because it correlates with one that was itself dropped. Without a target, earlier columns are still preferred.
- **BREAKING: `select_by_statistical_test()` and `select_by_importance()` raise on failure** instead of logging the error and returning `[]`. Rows with a missing target are dropped and missing feature values are median-imputed for scoring, with a warning.
- **`select_by_variance()` returns `[]` with a warning** when no feature passes the threshold, instead of raising scikit-learn's `ValueError`.
- **BREAKING: `apply_selection([])` returns only the target column** instead of every column. Calling `apply_selection()` before any selection still returns the original data.
- **BREAKING: automatic task detection treats numeric targets with more than 20 distinct values as regression.** Rounded prices and counts were detected as classification on large datasets. For more than 20 integer class labels, pass `task='classification'`.
- **`analyze_feature_target_relationship(check_assumptions=True)` can report `test_type` "Welch's ANOVA"**, and now also checks assumptions for categorical features with a regression target, where the flag was ignored. `generate_full_report()` checks assumptions by default, so its reports can show these tests too.

### Fixed

- **Inflated false positives with unequal variances** - `check_assumptions=True` detected unequal variances but still ran the standard ANOVA. With a small, high-variance group the false positive rate reached 27% at a nominal 5%. It now uses Welch's ANOVA.
- **One constant feature turned every FDR-corrected p-value into NaN** - NaN p-values are now left out of the correction.
- **Correction columns were missing when only one feature was analyzed** with `correct_multiple_tests=True`.
- **Kruskal-Wallis results had no effect size** - they now report epsilon-squared.
- **Spearman confidence intervals were too narrow** for strong correlations, because they used the Pearson standard error.
- **`analyze_residuals()` returned a different normality p-value on each call** above 5,000 rows.
- **`scale_features()` overwrote the previous scaler** when called again with the same method on different columns, so `save_transformers()` lost it. Later scalers are stored as `standard_scaler_2`, `standard_scaler_3`, and so on.
- **`select_features_auto()` returned every column when the target had a missing value**, because the failed fit was swallowed.
- **Wired 3 more previously-dead exceptions from `feature_engineering_tk/exceptions.py` into real raise sites** (following up on `ColumnNotFoundError` above - all four had been defined and exported from the public API since the exception hierarchy was introduced, but never actually raised anywhere):
  - `EmptyDataFrameError` - `FeatureEngineer.scale_features()` on a zero-row DataFrame used to crash with a low-level, confusing sklearn `ValueError` ("Found array with 0 sample(s)..."); it now raises `EmptyDataFrameError` before attempting to fit the scaler. (Note: `base.py`'s DataFrame-copy-at-init behavior is intentionally unchanged - initializing any toolkit class with an empty DataFrame still just logs a warning, per existing documented behavior.)
  - `InsufficientDataError` - `statistical_utils.apply_multiple_testing_correction([])` on an empty p-values list used to crash with a low-level `ZeroDivisionError` from inside `statsmodels.stats.multitest.multipletests`; it now raises `InsufficientDataError(operation='multiple testing correction', required=1, actual=0)` up front.
  - `ConstantColumnError` - `FeatureEngineer.create_binning(strategy='quantile')` on a constant (zero-variance) column used to silently succeed while producing an all-`NaN` binned column with a misleading "Binned column..." success log - `pandas.qcut()` collapses every bin edge to the same value and, with `duplicates='drop'`, returns all-`NaN` with no warning at all. It now raises `ConstantColumnError` up front. `strategy='uniform'` is unaffected (it produces a valid, if degenerate, single-bin result for constant data, so no guard was added there).
- **`utils.get_feature_columns()` silently ignored unmatched `exclude_columns` entries** - if a caller passed a typo'd or otherwise nonexistent column name (e.g. `exclude_columns=['taget']` instead of `'target'`), the function filtered against it as if it were valid, which is a no-op for anything that doesn't match, and gave no indication the exclusion request had no effect. Every other validation function in `utils.py` (`validate_columns()`, `validate_numeric_columns()`, `get_string_columns()`) already logs a warning in this situation; `get_feature_columns()` now does too (`"exclude_columns not found in DataFrame: [...]"`. This is a warning-only fix - the function still does not raise and still returns the same columns it always did, since callers throughout the codebase (`feature_selection.py`, `target_analyzer/quality.py`, `target_analyzer/statistical.py`, `target_analyzer/suggestions.py`) rely on its existing tolerant behavior.
- **Missing intercept in `DataAnalyzer.calculate_vif()`** - the design matrix passed to `statsmodels.stats.outliers_influence.variance_inflation_factor()` never included a constant/intercept column. VIF is only statistically meaningful relative to a regression that includes an intercept, so on any data that isn't already mean-zero (i.e. almost all real-world data) VIF values were badly wrong - features could be under- or over-reported by one to two orders of magnitude, including false positives above the library's own ">10 = high multicollinearity" guidance for features that are actually independent. Fixed by adding a constant column via `statsmodels.tools.tools.add_constant()` before computing per-feature VIF, and skipping the constant's own (not meaningful) VIF entry. `TargetAnalyzer.calculate_vif()` inherits the fix automatically since it delegates to `DataAnalyzer.calculate_vif()`.
- **Misleading mutual information normalization for regression** in `TargetAnalyzer.analyze_mutual_information()` - the regression path normalized each feature's MI score by `np.max(mi_scores)`, i.e. relative to the strongest feature *in that specific dataset*, not any fixed bound. On an all-noise-feature dataset, the noisiest-by-chance feature scored a "perfect" `1.000000` purely for being the best of a bad lot, which fed directly into `generate_recommendations()`'s low-MI feature-selection advice and could read as "well correlated." Classification already used a real fixed bound (`log(n_classes)`, since `MI(X;Y) <= H(Y) <= log(n_classes)` holds independent of other features) and was not affected. Continuous (differential) mutual information has no equivalent fixed bound, so rather than fake one, the regression output is now honestly labeled `relative_mi` (a within-analysis ranking aid only — see "Changed") and `generate_recommendations()` no longer thresholds it as if it were absolute; it now makes an explicitly relative claim with a caveat, and callers needing absolute magnitude are pointed at the raw `mutual_info` column.
- **Silent `fillna(0)` before mutual information computation** - `analyze_mutual_information()` filled missing feature values with `0` with no warning, which fabricates a fake mode and can bias the MI estimate if `0` is itself a meaningful, in-range observed value for a feature (not just "missing"). A `logger.warning` is now emitted (naming the affected columns and count) when this imputation actually fires, matching the imputation-warning style used elsewhere in the toolkit (e.g. `DataPreprocessor`'s multiple-modes warning).
- **Pandas 3.0 compatibility** - `clean_string_columns()`, `handle_whitespace_variants()`, `extract_string_length()`, and `get_categorical_summary()` silently no-op'd on string columns under pandas >= 3.0, which defaults string columns built from Python literals to a native `StringDtype` instead of `object`. Added a version-proof string-dtype check (`utils._is_string_like_dtype()`) used everywhere the toolkit was doing `dtype == 'object'`-based detection.
- **`handle_outliers()` cap action on integer columns** - assigning float cap bounds into an `int64` column via `.loc` now raises under pandas >= 3.0 instead of silently upcasting; integer columns are upcast to float before the cap assignment.
- **False-positive leakage detection on large classification datasets** - `TargetAnalyzer.analyze_data_quality()`'s classification leakage check flagged features based on `pvalue < 1e-10` alone, with no effect-size gate. At large N (hundreds of thousands+ rows), even a genuinely negligible true relationship produces a vanishingly small p-value purely from sample size, so real-world features with no practical leakage risk were being reported as "Extremely significant relationship" leakage suspects. The classification branch now additionally requires a large effect size (`statistical_utils.eta_squared()` for numeric features via ANOVA, `statistical_utils.cramers_v()` for categorical features via chi-square) before flagging - specifically a leakage-specific threshold of `effect_size >= 0.8`, stricter than the conventional "large" cutoff (eta² >= 0.14 / Cramér's V >= ~0.29-0.5), chosen to only catch near-deterministic "feature basically IS the target" relationships, mirroring the regression branch's existing `correlation > 0.99` gate.
- **Dead `has_outliers` branch in `TargetAnalyzer.recommend_models()`** - `analyze_target_distribution()` never populated a `has_outliers` key, so the regression-only recommendation of Huber Regressor for outlier-heavy targets could never fire. `analyze_target_distribution()` now runs `DataAnalyzer.detect_outliers_iqr()` on the target column (reusing the toolkit's existing IQR-based outlier detection rather than adding a new method) and populates `has_outliers` / `outlier_count` in the returned dict, so the Huber Regressor recommendation now actually triggers for regression targets with extreme outliers.
- **`FeatureEngineer.encode_categorical_onehot()` never populated `self.encoders`** - unlike `encode_categorical_label()` and `encode_categorical_ordinal()`, it built dummies with `pd.get_dummies()` directly and fit no transformer, so `save_transformers()`/`load_transformers()` silently omitted one-hot columns and unseen categories at inference time had no fitted encoder to fall back on. The method now also fits a `sklearn.preprocessing.OneHotEncoder` (`handle_unknown='ignore'`) per column and stores it in `self.encoders[f"{col}_onehot"]`, matching the storage convention used by the label/ordinal encoders; the returned DataFrame's columns/values are unchanged (still produced by `pd.get_dummies()`) so this is not a breaking change. Also added an opt-in `dummy_na` parameter (default `False`, preserving prior behavior) to explicitly flag missing values instead of silently encoding them as an all-zero row.
- **`check_normality(method='anderson')` ignored the `alpha` parameter** - the branch hardcoded `result.critical_values[2]` (scipy's 5% significance level) regardless of the requested `alpha`, so `alpha=0.01`, `0.05`, and `0.10` all produced identical output. On scipy >= 1.17, the branch now calls `stats.anderson(..., method='interpolate')` and compares the interpolated p-value against the requested `alpha` (same pattern as the `shapiro`/`normaltest` branches); on older scipy it maps `alpha` to the closest of scipy's fixed significance levels (15%/10%/5%/2.5%/1%) in the legacy critical-value table instead of always using index 2. A warning is logged when the requested `alpha` falls outside what the underlying table supports.
- **`check_normality(method='anderson')` scipy 1.19 crash risk** - calling `scipy.stats.anderson()` without a `method` argument already emits a `FutureWarning` on scipy >= 1.17 (`critical_values`/`significance_level`/`fit_result` are scheduled for removal in 1.19), which would have hard-crashed this branch on `AttributeError` once those attributes are dropped. Fixed by using the non-deprecated `method='interpolate'` API, with a `TypeError`-guarded fallback to the legacy attributes for scipy < 1.17.
- **`feature_selection.py` bugs found during a dedicated audit of this previously-untested module** (`FeatureSelector`, `select_features_auto()`):
  - `select_features_auto()`'s type hint claimed `-> pd.DataFrame` while the body actually returned a `(pd.DataFrame, FeatureSelector)` tuple (a v2.4.2 changelog entry described the tuple-returning fix but never updated the type hint/docstring). The type hint is now `Tuple[pd.DataFrame, FeatureSelector]` and the docstring documents both elements. Callers in `README.md`, `examples/quickstart.ipynb`, and `examples/tutorial_indepth.ipynb` that assigned the tuple to a single variable and then used it as a DataFrame (`.shape`, `.columns`, `.to_csv()`, passing it to `TargetAnalyzer`) were actually broken at runtime; these call sites now unpack the tuple correctly.
  - `select_by_missing_values()` mutated the caller's `exclude_columns` list via `.append()` instead of `+ [...]`, so reusing the same list object across calls silently grew it.
  - `select_by_target_correlation()` crashed with a raw, uninformative pandas `ValueError` when `target_column` held string/categorical labels; it now raises `DataTypeError` with a clear message before attempting the correlation.
  - `select_by_statistical_test()` silently fell back to `f_classif` for any unrecognized `score_func` string (e.g. a typo like `'f_clasif'`) instead of raising; it now raises `InvalidMethodError` listing the valid options.
- **`examples/tutorial_indepth.ipynb` crashed on the tree-based feature importance cell** - `FeatureSelector.select_by_importance()` returns `List[str]` (consistent with every other `select_by_*` method), but the cell treated the result as a DataFrame (`.shape[1]`, `.columns`), raising `AttributeError: 'list' object has no attribute 'shape'`. Every sibling cell in the same section already correctly threads the list through `selector.apply_selection(..., keep_target=True)` to get a DataFrame - this cell was just missing that call. Found and fixed by actually executing both example notebooks end-to-end (`jupyter nbconvert --execute`), not just checking they're valid JSON.
- **`handle_missing_values()` broke method chaining on an empty/all-invalid `columns` list** - when `inplace=True` and the resolved `columns` list ended up empty, the method returned `df_result` (a plain `DataFrame`) instead of `self`, silently breaking any subsequent chained call (`AttributeError: 'DataFrame' object has no attribute '...'`). Now matches the `return df_result if not inplace else self` pattern used by every sibling method.
- **Operation-history logging gaps** - `_log_operation()` was previously wired into only 6 of the ~18 inplace-capable `DataPreprocessor` methods, silently contradicting the documented "automatically logs all preprocessing operations when `inplace=True`" behavior. Added history logging to the remaining 12: `convert_dtypes()`, `clip_values()`, `remove_constant_columns()`, `remove_high_cardinality_columns()`, `rename_columns()`, `reorder_columns()`, `apply_custom_function()`, `reset_index_clean()`, `sample_data()`, `handle_whitespace_variants()`, `extract_string_length()`, and `create_missing_indicators()`. `get_preprocessing_summary()` / `export_summary()` now reflect the complete pipeline for any realistic sequence of `inplace=True` calls.
- **Pandas dtype fragility, round 2** - follow-up audit found the round-1 fix above was incomplete, plus one unrelated bug in the same class:
  - `utils.validate_numeric_columns()` raised `TypeError: Cannot interpret 'Int64Dtype()' as a data type` on pandas nullable dtypes (`Int64`, `Float64`, `boolean`) because it used `np.issubdtype(dtype, np.number)`. Switched to `pd.api.types.is_numeric_dtype()`, matching how `get_numeric_columns()` already handles these dtypes via `select_dtypes`. This crash previously broke `handle_outliers()`/`clip_values()` in `preprocessing.py` and several `feature_engineering.py` methods (`scale_features`, `create_polynomial_features`, `create_log_transform`, `create_sqrt_transform`, `create_binning`, `create_aggregations`, `create_ratio_features`).
  - `utils._is_string_like_dtype()` missed pyarrow-backed string columns (`pd.ArrowDtype(pyarrow.string())`, e.g. from `pd.read_parquet(dtype_backend="pyarrow")`) since `pd.ArrowDtype` is a sibling of `pd.StringDtype`, not a subclass. Now detected via an optional pyarrow check (pyarrow stays an optional, not required, dependency).
  - `utils.get_string_columns()` silently dropped Categorical-dtype columns, causing `clean_string_columns()`, `handle_whitespace_variants()`, and `extract_string_length()` to silently no-op on them. `_is_string_like_dtype()` now treats any Categorical as string-like; `data_analysis.get_categorical_summary()` simplified to rely on this instead of its own separate `select_dtypes(include=['category'])` workaround.
  - `handle_outliers(action='replace')` crashed with `TypeError: Invalid value ... for dtype 'int64'` when the replacement value (median/mean/nan) was fractional or NaN on an `int64` column; the sibling `action='cap'` branch already had this upcast-to-float fix, `action='replace'` was missed.
  - `data_analysis.detect_misclassified_categorical()` used a string-literal dtype check (`col_data.dtype in ['int64', 'int32', ...]`) that never matches pandas nullable integer dtypes (`Int64`, etc.); switched to `pd.api.types.is_integer_dtype()`.
- **`generate_full_report()` never surfaced effect sizes / assumption checks / multiple-testing correction, even though the underlying `analyze_feature_target_relationship()` fully supports them** - `generate_full_report()` called it with no arguments, so a "comprehensive" report never included this data unless a caller separately called `analyze_feature_target_relationship(...)` themselves. See "Changed" above for the new parameters and the resulting shape change. The markdown and HTML exporters (`_export_markdown`/`_export_html`) now build the relationships table dynamically based on which optional columns (`pvalue_corrected`, `effect_size`, `warnings`) are actually present, instead of assuming the old fixed shape - so they render an "Effect Size" / "P-Value (Corrected)" column when available and degrade cleanly (no `KeyError`) when a caller opts out of one or more flags.
- **`generate_full_report()` redundantly recomputed `analyze_data_quality()`, `analyze_mutual_information()`, and `calculate_vif()`** - it called each once directly and then called `generate_recommendations()`, which (verified by reading the method bodies - none of `analyze_data_quality`/`analyze_mutual_information`/`calculate_vif` consult `self._analysis_cache`, which is currently only used by `analyze_class_distribution()`/`analyze_target_distribution()` in `core.py`) recomputed all three from scratch again internally. `generate_recommendations()` now accepts optional `quality`, `mi_df`, and `vif_df` arguments and only computes whichever of them isn't passed in; `generate_full_report()` computes each exactly once and passes its results through. Calling `generate_recommendations()` with no arguments (the existing public signature) is unchanged and still computes everything itself.
- **Bare `except:` clauses swallowed `KeyboardInterrupt`/`SystemExit` in addition to ordinary errors** - a bare `except:` in Python 3 catches `BaseException`, not just `Exception`, which is almost always unintended and can make a stuck operation un-interruptible. Narrowed to `except Exception as e:` with a `logger.debug(...)` call (so the resilient "don't crash the whole report/plot over one optional sub-computation" behavior is unchanged, but failures are now diagnosable) at three sites: the mutual-information and VIF recommendation blocks in `TargetAnalyzer.generate_recommendations()` (`quality.py`), and the `np.polyfit` regression-line-fitting block in `TargetAnalyzer.plot_feature_vs_target()` (`visualization.py`).
- **`statistical_utils.check_normality()` and `bootstrap_ci()` silently reseeded the global numpy random state** - `check_normality()`'s large-sample subsampling path called `np.random.seed(42)` (a hardcoded seed) before `np.random.choice(...)`, and `bootstrap_ci()` called `np.random.seed(random_state)` when a `random_state` was passed. Both are read-only statistical analysis functions, but as a side effect they permanently reset the caller's process-wide numpy RNG state - any code run afterward that depends on `np.random` (train/test splits, other bootstrapping, model initialization, etc.) would silently become deterministic/corrupted. Both now use a local `np.random.default_rng(...)` instance (`Generator.choice`) instead of the global `np.random.*` functions, so global state is left untouched; `bootstrap_ci(random_state=None)` now uses an unseeded local `Generator` rather than leaving the global generator's existing state in place, and `bootstrap_ci(random_state=<int>)` remains fully reproducible via the local `Generator`.
- **`calculate_correlation_ci()` returned a degenerate `[r, r]` confidence interval at `r = ±1` instead of `NaN`** - the Fisher Z-transformation is undefined at `r = ±1` (`arctanh(±1) = ±inf`), but because `np.tanh(±inf)` saturates back to `±1.0` instead of raising, the function silently produced a zero-width interval (e.g. `[1.0, 1.0]`) that reads as perfect statistical certainty rather than "this cannot be computed." Now returns `ci_lower`/`ci_upper` as `np.nan` for `abs(r) >= 1`, matching the existing `n < 4` branch's NaN-CI shape.
- **`cramers_v(correction=True)` docstring mischaracterized what `correction` does** - it was documented as "Apply bias correction for small samples," but the parameter is passed straight through to `scipy.stats.chi2_contingency(table, correction=correction)`, which applies Yates' continuity correction (only for 2x2 tables, a chi-square test-statistic continuity adjustment) - an unrelated concept from the general small-sample "bias-corrected Cramér's V" effect size (Bergsma & Wicher, 2013) the old wording implied. The docstring now accurately describes `correction` as Yates' continuity correction. Also added an opt-in `bias_correction: bool = False` parameter that, when `True`, computes the real Bergsma & Wicher bias-corrected Cramér's V and returns it as `cramers_v` (with the uncorrected value additionally available as `cramers_v_uncorrected`); default behavior/output shape is unchanged when `bias_correction` is omitted.
- **BEHAVIOR CHANGE: `remove_constant_columns()` and `validate_data_quality()` disagreed on what counts as "constant" when NaN is present** - `remove_constant_columns()` used `nunique() <= 1` (pandas' default `dropna=True`), while `validate_data_quality()`'s `constant_columns` check used `nunique(dropna=False) <= 1`. For a column like `[5, 5, NaN]`, `remove_constant_columns()` silently dropped it as constant while `validate_data_quality()` reported the dataframe as free of constant columns - a real, user-facing inconsistency between two methods describing the same concept. Standardized on `dropna=True` (matching pandas' `nunique()` default and `remove_constant_columns()`'s existing behavior): a column counts as constant if it has at most 1 distinct non-null value, so `[5, 5, NaN]` is constant (effectively single-valued, missingness aside) and an all-NaN column is also still correctly constant (`nunique() == 0`). **User-visible change**: `validate_data_quality()`'s `constant_columns` list (and the derived `issues_found` count) will now also flag columns that have exactly one non-null value alongside any amount of missing data - previously only columns constant across *all* rows including NaN (i.e. effectively only all-same or all-NaN columns) were flagged.
- **Mutable default argument in `clean_string_columns()`** - `operations: List[str] = ['strip', 'lower']` (flake8 B006) used a single list object as the default across all calls. Changed to `operations: Optional[List[str]] = None` with the default assigned inside the method body (`if operations is None: operations = ['strip', 'lower']`), matching the `Optional[...] = None` pattern used elsewhere in this file. No behavior change for existing callers.
- **`create_polynomial_features(degree=3, interaction_only=True)` silently created 0 features** - the branching logic only handled `degree == 2` (with or without `interaction_only`) and `degree == 3 and not interaction_only`; the `degree == 3 and interaction_only == True` combination matched neither branch and returned the dataframe unchanged with no warning. Added a dedicated branch that generates three-way interaction terms `{col1}_x_{col2}_x_{col3}` for every combination of 3 distinct valid numeric columns (requires at least 3 columns; with fewer, 0 features are created and a `logger.warning` is emitted instead of silently no-op'ing). Docstring updated to document what `interaction_only` means at each degree.
- **`encode_categorical_label()` silently encoded NaN as the literal string `'nan'`** - `.astype(str)` converted real missing values into the four-character string `'nan'` before fitting `LabelEncoder`, which then assigned it an ordinary integer class indistinguishable from a genuine category, destroying missingness information. Now only non-null values are fit/transformed; NaN positions are left as NaN in the result. Columns with no missing values keep their historical integer dtype; columns containing NaN are upcast to `float64` (the only way to represent NaN outside the nullable-Int dtypes), matching how pandas itself upcasts when NaN is introduced into a numeric column. The stored `self.encoders[f"{col}_label"]` is fit only on the observed categories (no fake `'nan'` class) and remains usable for `save_transformers()`/`load_transformers()`.
- **Mutable default argument in `create_aggregations()`** - `agg_funcs: List[str] = ['mean', 'sum', 'std', 'min', 'max']` used a mutable list literal as a default value (flagged by flake8 B006), which is shared across all calls that don't pass `agg_funcs` explicitly and is a classic source of subtle cross-call state bugs if that shared list were ever mutated in place. Changed to `agg_funcs: Optional[List[str]] = None` with the default list constructed fresh inside the method body when `None` is passed.
- **`DataAnalyzer.get_cardinality_info()` crashed on an empty DataFrame** - `unique_count / len(self.df)` is plain Python `int` division, so calling it on a DataFrame with columns but 0 rows raised `ZeroDivisionError` instead of returning a usable result (contrast with `get_missing_summary()`'s equivalent ratio, which is a pandas `Series` division and safely produces `NaN` rather than crashing). `cardinality_ratio` is now set to `NaN` for every column when the DataFrame has 0 rows, with a `logger.warning` noting the degenerate case, matching the toolkit's "log, don't crash on empty input" convention; a DataFrame with 0 rows and 0 columns now correctly returns an empty DataFrame with the expected `column`/`unique_count`/`cardinality_ratio`/`dtype` columns instead of a shapeless empty one. Audited the rest of `data_analysis.py` for the same `/ len(self.df)` / `/ len(df` pattern - the only other occurrence (`get_missing_summary()`) is a Series division and does not share this risk.

### Tests

- Added `tests/test_feature_selection.py` (52 tests) covering every public method of `FeatureSelector` and `select_features_auto()` - happy paths, edge cases (empty DataFrame, all-constant columns, target column excluded from candidates, no columns surviving a filter), and regression tests for each of the four bugs fixed above.
- Added `tests/test_utils.py` and `tests/test_base.py` (previously no dedicated coverage existed for `utils.py`/`base.py`), plus regression tests for the round-2 dtype-fragility fixes in `tests/test_preprocessing.py` and `tests/test_data_analysis.py`.
- Added a chaining regression test, one history-tracking test per newly-wired method (13 total), and an end-to-end multi-method history test for `DataPreprocessor`.
- Added 6 tests for `check_normality()`: alpha-changes-result regression, out-of-range-alpha warning, a deprecation-crash regression test scoped to the anderson call path, and basic `normaltest` coverage.
- Added 9 tests for `encode_categorical_onehot()`: encoder population (both inplace modes), output-column-naming pin, save/load round-trip, unseen-category transform, `dummy_na` behavior.
- Added tests proving `recommend_models()` now fires the Huber Regressor recommendation for a regression target with genuine extreme outliers, and does not fire it for a clean target.
- Added a false-positive regression test (large-N, negligible effect, not flagged) and a true-positive test (near-perfect proxy feature, still flagged) for classification leakage detection.
- Added an all-noise-features regression test proving no feature gets a misleadingly perfect `relative_mi` score, a strong-feature-distinguishable-from-noise sanity test, and a `fillna(0)` warning test for `analyze_mutual_information()`.
- Added regression tests for the newly-wired `ColumnNotFoundError`/`EmptyDataFrameError`/`InsufficientDataError`/`ConstantColumnError` raise sites (`tests/test_utils.py`, `tests/test_feature_selection.py`, `tests/test_target_analyzer.py`, `tests/test_feature_engineering.py`, `tests/test_statistical_utils.py`), each covering both the new exception being raised with correct attributes/message and that existing valid-input behavior at the same call site is unaffected.
- Added tests for `generate_full_report()`'s new default-on parameters (effect sizes / corrected p-values present by default, explicit-off reproduces the legacy shape), `export_report()` kwarg-forwarding across all three formats, a call-count regression test proving `analyze_data_quality()`/`analyze_mutual_information()`/`calculate_vif()` each run exactly once per `generate_full_report()` call, a `generate_recommendations()` precomputed-arguments test, and `caplog`-based tests confirming the three narrowed `except Exception as e:` sites log a debug message (and still degrade gracefully) instead of swallowing failures silently.
- Added `TestGlobalRandomStateIsolation` (4 tests) proving `check_normality()` and `bootstrap_ci()` (both with and without `random_state`) leave `np.random.get_state()` unchanged, plus a reproducibility regression test confirming `bootstrap_ci(random_state=42)` still returns identical results across calls now that seeding goes through a local `Generator`.
- Added `r = ±1` NaN-CI regression tests for `calculate_correlation_ci()`, and `bias_correction` tests for `cramers_v()` (uncorrected-vs-corrected comparison, plus a small-table graceful-NaN case).
- Added tests proving `validate_data_quality()` flags a `[5, 5, NaN]`-style column and an all-NaN column as constant, plus a direct regression test asserting `remove_constant_columns()` and `validate_data_quality()` now agree on the same `[5, 5, NaN]` column. Added tests for `clean_string_columns()`'s default `operations` argument (omitted entirely, and confirming the default isn't a shared/mutated object across calls).
- Added tests for `create_polynomial_features(degree=3, interaction_only=True)`: 3-way product terms are created for 3+ columns, and a warning (no crash) is logged for fewer than 3 columns.
- Added tests for `encode_categorical_label()` NaN preservation (both `inplace=True` and `inplace=False`): NaN positions stay NaN, only real categories are fit into the encoder, no fake `'nan'` class appears.
- Added tests for `create_aggregations()` covering the mutable-default-argument fix: default `agg_funcs` still produces all 5 aggregations, and repeated calls with different explicit `agg_funcs` don't leak state between invocations.
- Added regression tests for `get_cardinality_info()`: a normal-DataFrame case pinning `cardinality_ratio` values and descending sort order, a 0-row/2-column case asserting `NaN` ratios instead of `ZeroDivisionError`, and a 0-row/0-column case asserting the correct empty-but-shaped output columns.

## [2.4.3] - 2026-01-20

### Fixed

- **Pandas 2.x compatibility** in `DataAnalyzer.get_basic_info()` - resolved `ValueError` when constructing a DataFrame from columns of different lengths by wrapping all values in single-element lists

### Tests

- Updated `get_basic_info` test to access values via `[0]` index to match the new construction. All 218 tests passing.

## [2.4.2] - 2026-01-20

### Added

- Quickstart and in-depth tutorial notebooks under `examples/`

### Fixed

- **`select_features_auto()`** in `feature_selection.py` - previously did not return an accessible reference to the underlying `FeatureSelector`; now returns the object so callers can inspect `selected_features` / `feature_scores` after the pipeline runs
- Bug fixes in the tutorial notebooks so they run end-to-end against the current API

## [2.4.1] - 2026-01-15

### Fixed

Critical bug fixes from TDD pass on the `fly_catcher` branch (7 total: 4 critical + 3 medium severity):

- **DataFrame reference bug** in `create_missing_indicators()` - fixed to use `df_result` instead of `self.df` when `inplace=False` (#1)
- **Division by zero** in class imbalance calculation - added protection for single-class targets (#2)
- **Unsafe `.iloc[0]` access** in `get_categorical_summary` - added validation for empty `value_counts` (#3)
- **NaN correlation handling** - added NaN checks in feature engineering suggestions to skip constant features (#4)
- **Incomplete outlier capping** - implemented zscore capping (previously only supported IQR method) (#5)
- **Mode calculation edge case** - added warning when multiple modes are detected during imputation (#6)
- **Missing groupby validation** - added upfront validation for single-class targets to improve efficiency (#7)

### Tests

- Added 7 comprehensive tests (218 total: 211 baseline + 7 new)
- Test-first approach: write failing test → fix bug → verify test passes
- 100% backward compatible, no regressions

## [2.4.0] - 2026-01-02

### Added

- **Statistical Robustness Utilities (statistical_utils.py)** - Comprehensive module for statistical validity and confidence
  - **Assumption Validation Functions**:
    - `check_normality()`: Shapiro-Wilk normality test with automatic fallback for large samples
    - `check_homogeneity_of_variance()`: Levene's test for equal variances across groups
    - `validate_sample_size()`: Sample size requirements validation for statistical tests
    - `check_chi2_expected_frequencies()`: Chi-square assumption checks (expected frequencies ≥5)

  - **Effect Size Calculations**:
    - `cohens_d()`: Cohen's d effect size for t-tests with interpretation (small/medium/large)
    - `eta_squared()`: Eta-squared (η²) effect size for ANOVA
    - `cramers_v()`: Cramér's V effect size for chi-square tests
    - `pearson_r_to_d()`: Convert Pearson correlation to Cohen's d

  - **Multiple Testing Corrections**:
    - `apply_multiple_testing_correction()`: Benjamini-Hochberg FDR and Bonferroni corrections
    - Controls false positive rates when testing multiple hypotheses

  - **Confidence Intervals**:
    - `calculate_mean_ci()`: Parametric confidence intervals for means (t-distribution)
    - `calculate_correlation_ci()`: Fisher Z-transformation for correlation confidence intervals
    - `bootstrap_ci()`: Non-parametric bootstrap confidence intervals for any statistic

- **Enhanced TargetAnalyzer Methods** - Optional statistical rigor for all statistical tests
  - **analyze_feature_target_relationship()** enhancements:
    - `check_assumptions=True`: Validates normality, homogeneity of variance, sample size
    - `report_effect_sizes=True`: Includes Cohen's d, eta-squared, Cramér's V
    - `correct_multiple_tests='fdr_bh'`: FDR or Bonferroni correction for multiple features
    - Non-parametric fallback: Automatic Kruskal-Wallis when ANOVA assumptions violated

  - **analyze_class_wise_statistics()** enhancements:
    - `include_ci=True`: Adds 95% confidence intervals for class means
    - `confidence_level=0.95`: Customizable confidence level (default 95%)

  - **analyze_feature_correlations()** enhancements:
    - `include_ci=True`: Fisher Z-transformation confidence intervals for correlations
    - `check_linearity=True`: Validates linear relationship assumption
    - `confidence_level=0.95`: Customizable confidence level (default 95%)

### Changed

- **TargetAnalyzer Statistical Methods** - Enhanced with opt-in statistical validation
  - All statistical tests now support comprehensive assumption checking
  - Effect sizes automatically calculated and interpreted when requested
  - Multiple testing corrections applied when analyzing multiple features
  - Non-parametric alternatives used when parametric assumptions violated

### Improved

- **Statistical Reliability** - Ensures valid, trustworthy statistical inferences
  - Prevents misuse of parametric tests when assumptions violated
  - Quantifies practical significance through effect sizes
  - Controls false discovery rates in multiple comparisons
  - Provides uncertainty quantification through confidence intervals

- **Code Quality**
  - New statistical_utils module with 11 well-tested utility functions
  - Clear documentation and examples for all statistical methods
  - All 211 tests passing - 100% backward compatibility maintained

### Tests

- Added 29 comprehensive tests in test_statistical_utils.py
  - 4 tests for normality checks (normal/non-normal data, sample size handling)
  - 3 tests for homogeneity of variance (equal/unequal variances, edge cases)
  - 2 tests for sample size validation (sufficient/insufficient data)
  - 2 tests for chi-square expected frequencies (valid/invalid tables)
  - 5 tests for effect sizes (Cohen's d, eta-squared, Cramér's V, conversions)
  - 2 tests for multiple testing corrections (FDR, Bonferroni)
  - 5 tests for confidence intervals (mean, correlation, bootstrap with custom statistics)
  - 3 tests for edge cases (NaN handling, zero variance, insufficient bootstrap data)
  - 3 integration tests (ANOVA, chi-square, correlation workflows)

All 211 tests pass successfully.

## [2.3.0] - 2025-12-10

### Added

- **Architecture Refactoring** - Major internal improvements for better maintainability
  - **FeatureEngineeringBase Class**: New base class for all toolkit classes
    - Shared `__init__()` method with DataFrame validation and copying
    - Shared `get_dataframe()` method
    - All 5 main classes (DataPreprocessor, FeatureEngineer, DataAnalyzer, TargetAnalyzer, FeatureSelector) now inherit from common base

  - **Utility Functions Module (utils.py)**: Centralized validation and column selection
    - `validate_and_copy_dataframe()`: DataFrame validation and copying
    - `validate_columns()`: Column existence validation with options
    - `get_numeric_columns()`: Extract numeric columns from DataFrame
    - `validate_numeric_columns()`: Validate and filter numeric columns
    - `get_string_columns()`: Extract string/object columns
    - `get_feature_columns()`: Get feature columns with exclusions
    - Eliminates ~250 lines of duplicate validation code across modules

  - **@inplace_transform Decorator**: Available for future method simplification

- **Benchmarking Infrastructure**
  - New `benchmarks/` directory with comprehensive benchmark suite
  - `benchmark_suite.py`: Performance testing for critical operations
  - `baseline_results.json`: Baseline performance measurements
  - `OPTIMIZATION_PLAN.md`: Detailed optimization strategy and results

### Changed

- **Performance Optimizations** - Significant speed improvements across the library
  - **Class-wise statistics 7x faster** (969ms → 138ms, 86% improvement)
    - Replaced nested filtering loops with single `groupby` operations
    - Eliminates N+1 query pattern in TargetAnalyzer

  - **Outlier detection 45% faster** (221ms → 120ms)
    - Accumulate rows to remove instead of removing in loop
    - Eliminates index alignment issues
    - Single removal operation at end

  - **Pre-computed aggregations**: Mean/median calculations optimized for large datasets
  - **Optimized string validation**: Set-based column existence checks

- **Code Reduction** - ~300 lines of redundant code eliminated (6.5% of codebase)
  - Single source of truth for validation operations
  - Consistent validation patterns across all classes
  - Outlier detection consolidated (DataPreprocessor delegates to DataAnalyzer)

### Improved

- **Code Quality**
  - Better separation of concerns (shared utilities vs domain logic)
  - Improved maintainability (changes to validation made once)
  - Cleaner, more organized codebase structure
  - All 182 tests passing - 100% backward compatibility maintained

- **Documentation**
  - Updated CLAUDE.md with refactoring details
  - Added OPTIMIZATION_PLAN.md with performance benchmarks
  - Comprehensive documentation of new architecture

### Technical Details

**Files Added**:
- `feature_engineering_tk/base.py`: Base class and decorators
- `feature_engineering_tk/utils.py`: Shared utility functions
- `benchmarks/benchmark_suite.py`: Benchmark infrastructure
- `benchmarks/__init__.py`: Package initialization
- `OPTIMIZATION_PLAN.md`: Optimization documentation

**Files Modified**:
- `feature_engineering_tk/preprocessing.py`: Uses base class and utilities, optimized outlier detection
- `feature_engineering_tk/feature_engineering.py`: Uses base class and utilities
- `feature_engineering_tk/data_analysis.py`: Uses base class and utilities, optimized N+1 patterns
- `feature_engineering_tk/feature_selection.py`: Uses base class and utilities

**Benefits**:
- Significantly faster statistical analysis (7x improvement for class-wise statistics)
- Improved code maintainability and consistency
- Single source of truth for validation logic
- Better performance for large datasets
- Cleaner architecture with clear separation of concerns

All 182 tests pass successfully.

## [2.2.0] - 2025-12-07

### Added

- **DataAnalyzer Enhancements** - Column type detection and binning suggestions

  - **Column Type Detection**
    - `detect_misclassified_categorical()`: Identifies numeric columns that should be categorical
    - Detects binary/flag columns (exactly 2 unique values)
    - Finds low cardinality numeric columns (≤10 unique values by default)
    - Identifies columns with very low unique ratios (many repeated values)
    - Catches integer columns with moderate cardinality (≤20 values)

  - **Binning Suggestions**
    - `suggest_binning()`: Recommends binning strategies based on distribution characteristics
    - Quantile binning for skewed distributions (abs(skewness) > 1.0)
    - Uniform binning for relatively uniform distributions
    - Handles outlier-heavy columns appropriately
    - Suggests appropriate number of bins (requires min 20 unique values)

  - **Enhanced `quick_analysis()` Function**
    - New "MISCLASSIFIED CATEGORICAL COLUMNS" section
    - New "BINNING SUGGESTIONS" section with actionable tips
    - Helps identify data type misclassifications during EDA
    - Provides intelligent binning recommendations without requiring a target column

- **DataPreprocessor Enhancements** - Major quality-of-life improvements

  - **Method Chaining Support**
    - All preprocessing methods now return `self` when `inplace=True` (previously returned `self.df`)
    - Enables fluent API pattern for cleaner, more readable code
    - Example: `preprocessor.method1(inplace=True).method2(inplace=True).method3(inplace=True)`

  - **Operation History Tracking**
    - Automatic logging of all preprocessing operations when `inplace=True`
    - `_operation_history`: Internal list tracking all operations with timestamps, parameters, and shape changes
    - `get_preprocessing_summary()`: Returns formatted text summary of all operations
    - `export_summary(filepath, format)`: Export preprocessing history to text/markdown/JSON formats
    - Enables full reproducibility and documentation of preprocessing pipelines

  - **String Preprocessing Methods (3 new methods)**
    - `clean_string_columns()`: Clean string columns with 7 operations (strip, lower, upper, title, remove_punctuation, remove_digits, remove_extra_spaces)
    - `handle_whitespace_variants()`: Standardize whitespace variants in categorical columns
    - `extract_string_length()`: Create length features from string columns

  - **Data Validation Methods (3 new methods)**
    - `validate_data_quality()`: Comprehensive data quality report (missing values, constant columns, infinite values, duplicate count)
    - `detect_infinite_values()`: Detect np.inf/-np.inf in numeric columns
    - `create_missing_indicators()`: Create binary indicator columns for missing values

  - **Enhanced Error Handling**
    - Better parameter validation across all preprocessing methods
    - Warnings for destructive operations (e.g., removing >30% of data)
    - Enhanced logging throughout preprocessing methods

### Changed

- **Breaking Change**: `DataPreprocessor` methods now return `self` when `inplace=True` instead of `self.df`
  - **Impact**: Code that assigns the return value when using `inplace=True` will now receive the preprocessor object instead of a DataFrame
  - **Benefit**: Enables method chaining
  - **Migration**: Use `.df` attribute to access DataFrame, or use method chaining
  - Example:
    ```python
    # Before v2.2.0:
    result = preprocessor.handle_missing_values(inplace=True)  # result was DataFrame

    # After v2.2.0:
    result = preprocessor.handle_missing_values(inplace=True)  # result is DataPreprocessor
    df = result.df  # Access DataFrame via .df attribute

    # Or use method chaining (recommended):
    preprocessor.method1(inplace=True).method2(inplace=True)
    ```

### Tests

- Added 51 comprehensive tests for new features (now 182 total tests)
  - **DataAnalyzer**: 9 tests for column type detection and binning suggestions
  - **DataPreprocessor**: 42 tests
    - 7 tests for string preprocessing
    - 6 tests for data validation
    - 6 tests for enhanced error handling
    - 6 tests for method chaining
    - 17 tests for operation history tracking

All 182 tests pass successfully.

## [2.1.1] - 2025-11-30

### Fixed

- **Critical Configuration Issues**
  - Fixed version mismatch: Updated `setup.py` from 2.0.0 to match 2.1.1 across all configuration files
  - Added missing `statsmodels>=0.14.0` dependency to `requirements.txt` and `setup.py`
  - Fixed `.gitignore` pattern conflict: Removed `test_*.py` pattern that conflicted with tracked test files

### Improved

- **Code Quality**
  - Removed unused `pointbiserialr` import from `data_analysis.py`
  - Replaced inefficient `.iterrows()` with `.to_dict('records')` for better performance (2 instances in `data_analysis.py`)

- **Documentation**
  - Added comprehensive `FeatureSelector` class docstring with attributes and usage examples
  - Added detailed `FeatureSelector.__init__()` docstring with Args/Raises sections
  - Added input validation to `FeatureSelector.__init__()` (TypeError and empty DataFrame checks)

- **Type Hints**
  - Enhanced type hint imports in `feature_selection.py` (added Dict, Callable, Any)
  - Updated `feature_scores` type hint from `dict` to `Dict[str, Dict[str, float]]`
  - Added explicit type hints to `selected_features: List[str]`
  - Improved `score_func` parameter type hint to `Optional[Union[str, Callable]]`

- **Configuration Files**
  - Fixed `MANIFEST.in` case sensitivity issue: `claude.md` → `CLAUDE.md`

All 131 tests pass successfully. Changes maintain backward compatibility.

## [2.1.0] - 2025-11-24

### Added

- **TargetAnalyzer Class** - Comprehensive target-aware statistical analysis for ML tasks
  - **Auto Task Detection**: Automatically detects classification vs regression based on target column characteristics
  - **Initialization**: `TargetAnalyzer(df, target_column, task='auto')` with intelligent task inference

- **Phase 1: Core Infrastructure**
  - `get_task_info()`: Get detected task type and target column information
  - `analyze_class_distribution()`: Class counts, percentages, and imbalance ratios (classification)
  - `get_class_imbalance_info()`: Detailed imbalance analysis with severity levels (mild/moderate/severe/extreme)
  - `analyze_target_distribution()`: Comprehensive target statistics with optional normality tests (regression)
  - `plot_class_distribution()`: Visualize class distribution with counts and percentages
  - `plot_target_distribution()`: Target histogram with KDE and Q-Q plot for normality assessment
  - `generate_summary_report()`: Legacy formatted text report for quick analysis
  - Caching mechanism for expensive computations

- **Phase 2: Classification Statistical Tests**
  - `analyze_feature_target_relationship()`: Chi-square tests for categorical features, ANOVA F-tests for numeric features
  - `analyze_class_wise_statistics()`: Mean, median, and std of numeric features per class
  - `plot_feature_by_class()`: Box plots, violin plots, or histograms showing feature distributions by class

- **Phase 3: Regression Analysis & Correlations**
  - `analyze_feature_correlations()`: Pearson and Spearman correlations with target
  - `analyze_mutual_information()`: Feature importance via mutual information (both classification and regression)
  - `plot_feature_vs_target()`: Scatter plots with regression lines for top correlated features
  - `analyze_residuals()`: Residual analysis with MAE, RMSE, R², and normality tests
  - `plot_residuals()`: Residual plots (residuals vs predicted, Q-Q plot for residual normality)

- **Phase 4: Data Quality & Recommendations**
  - `analyze_data_quality()`: Comprehensive checks for missing values, constant features, duplicates
  - Potential data leakage detection: Perfect correlations, suspicious p-values, zero variance features
  - `calculate_vif()`: Multicollinearity detection using Variance Inflation Factor (delegates to DataAnalyzer, auto-excludes target)
  - `generate_recommendations()`: Actionable recommendations with priority levels (high/medium/low) based on all analyses

- **Phase 5: Report Generation & Export**
  - `generate_full_report()`: Structured dictionary containing all analyses (distribution, relationships, MI scores, quality, VIF, recommendations)
  - `export_report()`: Multi-format export with three options:
    - **HTML**: Professional report with CSS styling, tables, and formatting
    - **Markdown**: Well-structured markdown with tables for documentation/GitHub
    - **JSON**: Machine-readable format for programmatic access
  - Reports include all relevant analyses based on task type

- **Phase 7: Feature Engineering Suggestions**
  - `suggest_feature_engineering()`: Intelligent feature transformation recommendations
  - **Skewness-based transforms**: Log, sqrt, or polynomial transforms for skewed distributions
  - **Categorical encoding strategies**: One-hot (low cardinality), target encoding (medium), ordinal based on data characteristics
  - **Scaling recommendations**: Based on feature value ranges and distributions
  - **Non-linear relationships**: Polynomial feature suggestions for features with non-linear target relationships
  - **Interaction terms**: Suggestions for correlated features that may benefit from interactions
  - **Missing value indicators**: Binary flags for features with significant missing data
  - **Binning suggestions**: For high-cardinality numeric features in classification tasks
  - Priority-sorted suggestions (high/medium/low) with detailed reasoning

- **Phase 8: Model Recommendations**
  - `recommend_models()`: ML algorithm suggestions tailored to dataset characteristics
  - **Classification models**: Handles class imbalance (SMOTE, class weights), dimensionality, binary vs multiclass
  - **Regression models**: Considers outliers, target distribution, feature relationships, non-linearity
  - **Dataset size awareness**: Different recommendations for small (<1000), medium, and large datasets
  - **Model-specific guidance**: Hyperparameter tuning suggestions, regularization recommendations
  - **Priority-sorted**: Random Forest, XGBoost, LightGBM, Linear models, Neural Networks based on data
  - Practical considerations for each recommended model

- **DataAnalyzer Enhancements**
  - `calculate_vif()`: Variance Inflation Factor calculation for multicollinearity detection (VIF > 10 indicates high collinearity)
  - Moved from TargetAnalyzer to DataAnalyzer for better separation of concerns (VIF is target-independent)
  - TargetAnalyzer delegates to DataAnalyzer for VIF, automatically excluding target column

- **Comprehensive Test Suite**
  - 87 new tests for TargetAnalyzer (total: 131 tests across all modules)
  - `test_target_analyzer.py`: Complete coverage of all 8 phases
    - Initialization and task detection (7 tests)
    - Classification analysis (6 tests)
    - Regression analysis (5 tests)
    - Summary reports and caching (4 tests)
    - Edge cases (3 tests)
    - Phase 2: Classification statistical tests (6 tests)
    - Phase 3: Regression correlations and MI (9 tests)
    - Phase 4: Data quality and recommendations (8 tests)
    - Phase 2-4: Integration tests (2 tests)
    - Phase 5: Report generation and export (9 tests)
    - Phase 7: Feature engineering suggestions (10 tests)
    - Phase 8: Model recommendations (10 tests)

- **Documentation**
  - Comprehensive README update with TargetAnalyzer usage examples
  - API Reference documentation for all 30+ TargetAnalyzer methods
  - Updated CLAUDE.md with architecture decisions and implementation details
  - FEATURE_PLAN.md documenting the phased development approach

### Changed

- **Architecture Refactoring**
  - VIF calculation relocated from TargetAnalyzer to DataAnalyzer
  - Improved separation of concerns: general EDA (DataAnalyzer) vs target-specific analysis (TargetAnalyzer)
  - TargetAnalyzer now delegates to DataAnalyzer for VIF with automatic target exclusion

- **Dependencies**
  - Added `statsmodels>=0.14.0` for VIF calculation and advanced statistical tests

- **README**
  - Updated header to "feature-engineering-tk v2.1.0" with professional badges
  - Added Features section highlighting 8 key capabilities
  - Added "What's New in v2.1.0" section with comprehensive TargetAnalyzer documentation
  - Expanded API Reference with complete method categorization
  - Added Contributing, Support, and Links sections

### Fixed

- Minor improvements to error handling in statistical tests for edge cases (constant features, small datasets)

## [2.0.0] - 2025-11-22

### Breaking Changes

- **Inplace parameter default changed from `True` to `False`** for all methods in `DataPreprocessor` and `FeatureEngineer`
  - This aligns with pandas conventions and prevents accidental data mutations
  - Migration: Add `inplace=True` to existing method calls or refactor to use returned DataFrames
  - See README.md for detailed migration guide

### Added

- **Transformer Persistence** (`FeatureEngineer`)
  - New `save_transformers(filepath)` method to save fitted encoders and scalers
  - New `load_transformers(filepath)` method to load previously fitted transformers
  - Enables deployment of consistent transformations in production environments

- **Custom Exception Hierarchy**
  - `MLToolkitError` - Base exception class
  - `ValidationError` - For validation failures
    - `InvalidStrategyError` - Invalid strategy parameter
    - `InvalidMethodError` - Invalid method parameter
    - `ColumnNotFoundError` - Column not found in DataFrame
    - `DataTypeError` - Invalid data type
    - `EmptyDataFrameError` - Empty DataFrame error
    - `InsufficientDataError` - Insufficient data for operation
  - `TransformerNotFittedError` - Attempting to save unfitted transformers
  - `ConstantColumnError` - Operation on constant column
  - All exceptions provide clear, actionable error messages

- **Comprehensive Logging System**
  - Replaced ~40 `print()` statements with proper logging using Python's `logging` module
  - Configurable log levels (DEBUG, INFO, WARNING, ERROR)
  - Applied across all modules for production-ready error tracking

- **Input Validation**
  - Type checking for all method parameters
  - Value range validation where applicable
  - Clear error messages with valid options
  - Prevents silent failures and data corruption

- **Comprehensive Test Suite**
  - 42 tests across 5 test files
  - `test_preprocessing.py` - 12 tests
  - `test_feature_engineering.py` - 13 tests
  - `test_data_analysis.py` - 6 tests
  - `test_exceptions.py` - 4 tests
  - `test_plotting.py` - 8 tests
  - Tests cover critical bugs, edge cases, and new features

- **Enhanced Documentation**
  - Comprehensive docstrings with Args/Returns/Raises sections
  - Developer documentation in `CLAUDE.md`
  - Migration guide in README.md

### Changed

- **Package Structure**
  - Fixed broken package structure by moving all modules to `feature_engineering_tk/` directory
  - Now properly installable via `pip install -e .`
  - Corrected `setup.py` configuration using `find_packages()`

- **Plotting Methods Return Values** (`DataAnalyzer`)
  - `plot_missing_values()` now returns `matplotlib.figure.Figure` object (or `None` if no data)
  - `plot_correlation_heatmap()` now returns `Figure` object (or `None` if insufficient data)
  - `plot_distributions()` now returns `Figure` object (or `None` if no numeric columns)
  - All plotting methods accept `show` parameter (default `True`)
  - Enables programmatic plot manipulation and saving
  - Example: `fig = analyzer.plot_missing_values(show=False); fig.savefig('plot.png')`

### Fixed

- **Critical: Inplace Operation Bugs** (9 methods affected)
  - `DataPreprocessor.convert_dtypes()` - Now correctly updates `self.df` when `inplace=True`
  - `DataPreprocessor.clip_values()` - Now correctly updates `self.df` when `inplace=True`
  - `DataPreprocessor.apply_custom_function()` - Now correctly updates `self.df` when `inplace=True`
  - `FeatureEngineer.encode_categorical_label()` - Fixed inplace behavior
  - `FeatureEngineer.encode_categorical_onehot()` - Fixed inplace behavior
  - `FeatureEngineer.encode_categorical_ordinal()` - Fixed inplace behavior
  - `FeatureEngineer.scale_features()` - Fixed inplace behavior
  - `FeatureEngineer.create_binning()` - Fixed inplace behavior
  - `FeatureEngineer.create_log_transform()` - Fixed inplace behavior
  - `FeatureEngineer.create_sqrt_transform()` - Fixed inplace behavior
  - These bugs caused silent data loss when `inplace=False` and incorrect behavior when `inplace=True`

- **Critical: Division by Zero Protection**
  - `DataAnalyzer.detect_outliers_zscore()` - Skips columns with zero standard deviation
  - `DataPreprocessor.handle_outliers()` (zscore method) - Skips constant columns
  - Prevents crashes and provides clear warning messages

- **Critical: Deprecated Pandas Methods**
  - Replaced `fillna(method='ffill')` with `ffill()`
  - Replaced `fillna(method='bfill')` with `bfill()`
  - Ensures compatibility with pandas >=2.0

### Development

- Added development dependencies: pytest, pytest-cov, black, flake8, mypy
- Set up proper package structure for pip installation
- Configured non-interactive matplotlib backend for testing

## [1.0.0] - 2025-11-20

### Added

- Initial release of Feature Engineering Toolkit
- `DataAnalyzer` - Exploratory data analysis and visualization
- `DataPreprocessor` - Data cleaning and preprocessing
- `FeatureEngineer` - Feature transformation and creation
- `FeatureSelector` - Feature selection methods
- Basic documentation and examples

[2.3.0]: https://github.com/bluelion1999/feature_engineering_tk/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/bluelion1999/feature_engineering_tk/compare/v2.1.1...v2.2.0
[2.1.1]: https://github.com/bluelion1999/feature_engineering_tk/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/bluelion1999/feature_engineering_tk/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/bluelion1999/feature_engineering_tk/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/bluelion1999/feature_engineering_tk/releases/tag/v1.0.0
