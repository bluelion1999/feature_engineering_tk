# Conventions

## Methods that change data

```python
def method_name(self, columns: List[str], inplace: bool = False) -> Union[pd.DataFrame, 'ClassName']:
    """
    One-line summary.

    Args:
        columns: Columns to change
        inplace: If True, modifies the internal dataframe. Default False.

    Returns:
        Self if inplace=True (for chaining), otherwise a changed copy

    Raises:
        TypeError: If columns is not a list
    """
    require_list('columns', columns)

    df_result = self.df if inplace else self.df.copy()
    valid_cols = validate_columns(df_result, columns)
    if not valid_cols:
        return self if inplace else df_result

    # ... change df_result ...

    return self._finish(df_result, inplace)
```

- With `inplace=True`, assign `self.df` and return `self` on every path, early returns included. `_finish()` does both.
- `DataPreprocessor` methods end with `_finish_and_log()`, which also records the step.
- Add the method to `CHANGES` in `tests/behavior.py`, which checks it with every kind of column.

## Errors and logging

- Wrong type: `TypeError`. Wrong value: an exception from `exceptions.py`.
- A column that doesn't exist: log a warning and continue with the rest, unless the method can't work without it.
- Let failures reach the caller. Don't catch one and return an empty result, which looks like a valid answer.
- Use `logger`, not `print()`, except in functions whose purpose is to print.

## Bad data

Decide by what the data means, not by whether code could be made to work:

| The data | Do | Examples |
|---|---|---|
| Has no single correct meaning, or makes the calculation impossible | Raise, and say how to fix it | Repeated column names, lists in cells, infinite values where a step learns from numbers, text where numbers are needed |
| Is suspicious, but could be right | Warn, or list it in a report | Duplicate rows, constant columns, sparse columns |
| Is normal in real tables | Handle it, and test it | Missing values, outliers, rare categories, repeated index labels |

- Check at the entrance: `FeatureEngineeringBase` and `FeaturePipeline` check column names once, so methods can rely on them. For columns, use `require_finite()` and `require_single_values()` from `utils.py`.
- Don't add code that makes the first kind work.
- Never drop or fill values without telling the user.

## Numbers

- Give thresholds, and defaults that several functions share, a name in `constants.py`. Numbers that are part of a formula stay there.
- Check for zero variance before dividing by a standard deviation.
- Missing values and constant columns are normal input. Decide what each method does with them and test it.
- Pass a seed to anything random. Never use or change NumPy's global random state.
- Prefer a missing result to a made-up one when a statistic is undefined.

## Dtypes

Support NumPy, pandas nullable (`Int64`), PyArrow and pandas 3 string columns. Use the checks in `_columns.py`, such as `is_numeric()`, instead of `pd.api.types` or dtype names, and `to_floats()` instead of `astype(float)`, which fails for some columns with missing values.

## Plots

Accept `show: bool = True` and return the `Figure`, or `None` if there is nothing to plot.

## Names of new columns

| Feature | Name |
|---|---|
| Powers | `{col}_squared`, `{col}_cubed` |
| Interactions | `{col1}_x_{col2}` |
| Transforms | `{col}_log`, `{col}_sqrt`, `{col}_power` |
| Bins | `{col}_binned` |
| Dates | `{col}_year`, `{col}_month`, ... |
| Cyclical dates | `{col}_month_sin`, `{col}_month_cos`, ... |
| Aggregations | `{agg_col}_{group_by}_{func}` |
| Ratios | `{numerator}_to_{denominator}_ratio` |
| Flags | `{col}_flag` |
| Missing indicators | `{col}_was_missing` |
| Earlier rows | `{col}_lag_1`, `{col}_lag_7D`, `{col}_mean_28D`, `{col}_since_last` |
| Encoded categories | `{col}_{category}`, `{col}_target`, `{col}_frequency` |

## Changing or removing something public

Only a major version may do this, after a minor version that warned:

1. Call `warn_about_4_0()` from `utils.py`. It gives a `FutureWarning`. Say what changes, and how to write the code so that it works in both versions.
2. Warn only if the caller's result would differ. Calls inside the library must not cause a warning.
3. Test in `tests/test_warnings_for_4_0.py` that it warns, and that the suggested code doesn't.
4. Add a row to [Preparing for 4.0](../upgrading.md#preparing-for-40). List a change there too if no warning can detect it.

## Compatibility

Code must run on Python 3.9 with the minimum versions in `pyproject.toml`. CI tests both. Dependencies are listed only in `pyproject.toml`.
