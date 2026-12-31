# Preprocessing

```python
import numpy as np
import pandas as pd
from feature_engineering_tk import DataPreprocessor

df = pd.DataFrame({
    'id': range(6),
    'name': [' Ana', 'BEN ', 'Cy', 'Dee', 'Eve', 'Eve'],
    'age': [25, np.nan, 41, 130, 38, 38],
    'income': [30e3, 45e3, np.nan, 52e3, 9e6, 9e6],
    'joined': ['2024-01-05'] * 6,
})
```

## Data that is rejected

Some problems have no safe automatic fix, so the library stops and says what is wrong:

| Problem | Error | What to do |
|---|---|---|
| Several columns with the same name | `ValidationError`, as soon as you pass the DataFrame | Rename them, or keep the first of each with `df.loc[:, ~df.columns.duplicated()]` |
| Infinite values, when scaling, binning or selecting features | `InfiniteValuesError` | Find them with `detect_infinite_values()`, then replace them with NaN or a limit |
| Lists or dictionaries in cells, when encoding or filling | `DataTypeError` | Split them with `df.explode()` or into columns |

Sparse columns give a warning, because many methods don't support them. Missing values are normal input and are not rejected.

## Keeping the result

By default a method returns a changed copy and leaves the preprocessor as it was. Pass `inplace=True` to change the preprocessor and chain calls.

```python
preprocessor = DataPreprocessor(df)

# Returns a new DataFrame; preprocessor is unchanged
filled = preprocessor.handle_missing_values(strategy='median', columns=['age'])

# Changes the preprocessor
cleaned = (
    preprocessor
    .drop_columns(['id'], inplace=True)
    .handle_missing_values(strategy='median', columns=['age', 'income'], inplace=True)
    .remove_duplicates(inplace=True)
    .get_dataframe()
)
```

The remaining examples each return a new DataFrame.

## Values and rows

```python
# Strategies: drop, mean, median, mode, forward_fill, backward_fill, interpolate, fill_value
preprocessor.handle_missing_values(strategy='mean', columns=['income'])
preprocessor.create_missing_indicators(['age'])  # adds age_was_missing

preprocessor.handle_outliers(columns=['income'], method='iqr', action='cap', multiplier=1.5)
preprocessor.clip_values('age', lower=0, upper=120)
preprocessor.filter_rows(lambda data: data['age'] > 18)
```

The `iqr` method leaves a column unchanged, with a warning, when its quartiles are equal. This happens when most rows hold one value, such as 0. Use `method='zscore'` for these columns.

## Columns

```python
preprocessor.convert_dtypes({'joined': 'datetime'})
preprocessor.remove_constant_columns()
preprocessor.remove_high_cardinality_columns(threshold=0.95)
preprocessor.rename_columns({'income': 'yearly_income'})
preprocessor.apply_custom_function('age', lambda age: age * 12, new_column='age_months')
```

`convert_dtypes()` raises `ValidationError` if any column can't be converted, and then changes none of them. That includes numbers that don't fit the new type, and text or missing values converted to `bool`.

`remove_high_cardinality_columns()` is meant for identifiers. It keeps columns with decimal numbers, because almost every measurement is distinct.

## Text

```python
# Also: upper, title, remove_digits, remove_extra_spaces
preprocessor.clean_string_columns(['name'], operations=['strip', 'lower', 'remove_punctuation'])
preprocessor.handle_whitespace_variants(['name'])
preprocessor.extract_string_length(['name'], suffix='_length')
```

## Checks and history

```python
quality = preprocessor.validate_data_quality()
print(quality['missing_values'], quality['issues_found'])
preprocessor.detect_infinite_values()

# Suspicious values. Nothing is changed
print(quality['placeholder_values'], quality['numbers_as_text'], quality['similar_categories'])

# Every inplace=True step is recorded
print(preprocessor.get_preprocessing_summary())
preprocessor.export_summary('preprocessing.md', format='markdown')
preprocessor.export_summary('preprocessing.json', format='json')
```

`validate_data_quality()` lists what deserves a look, because only you know whether it is wrong:

- **`placeholder_values`:** numbers such as -999 that repeat and lie far from the rest, and text such as `N/A`. Replace real placeholders with missing values, or they distort every average.
- **`numbers_as_text`:** text columns that only hold numbers. Codes with leading zeros, such as `01234`, are left out.
- **`similar_categories`:** categories that differ only in case or spaces. `clean_string_columns()` joins them.
