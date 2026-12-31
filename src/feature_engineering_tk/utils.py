"""
Utility functions for feature engineering toolkit.

This module provides shared validation and helper functions used across
all feature engineering toolkit classes.
"""

import logging
from typing import Any, Callable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .constants import EFFECT_SIZE_NAMES, ID_DISTINCT_RATIO, ID_MIN_DISTINCT
from .exceptions import ColumnNotFoundError, DataTypeError, InfiniteValuesError, ValidationError

logger = logging.getLogger(__name__)

# Results of pd.api.types.infer_dtype for date and time values
_DATETIME_KINDS = {'datetime64', 'datetime', 'date', 'timedelta64', 'timedelta', 'time', 'period'}


def _is_string_like_dtype(dtype) -> bool:
    """
    Check whether a column dtype should be treated as "string" by the toolkit.

    Matches classic object dtype (unconditionally, same as historical
    behavior - object columns are treated as string columns regardless of
    actual contents), pandas' native StringDtype (default for string columns
    in pandas >= 3.0), pyarrow-backed string columns (pd.ArrowDtype wrapping
    a pyarrow string type, e.g. from pd.read_parquet(dtype_backend="pyarrow")),
    and Categorical columns (treated as string-like unconditionally, matching
    this toolkit's historical treatment of categoricals as categorical
    summary/cleanup targets regardless of the category values' own dtype).

    Args:
        dtype: A pandas/numpy dtype instance (e.g. from Series.dtype)

    Returns:
        True if the dtype should be treated as a string column
    """
    if dtype == 'object' or isinstance(dtype, (pd.StringDtype, pd.CategoricalDtype)):
        return True

    # pd.ArrowDtype is a sibling of pd.StringDtype, not a subclass, so it
    # needs its own check. pyarrow isn't a hard dependency of this project,
    # so guard the import and skip this check gracefully if it's absent.
    if isinstance(dtype, pd.ArrowDtype):
        try:
            import pyarrow as pa
            return pa.types.is_string(dtype.pyarrow_dtype) or pa.types.is_large_string(dtype.pyarrow_dtype)
        except ImportError:
            return False

    return False


def validate_and_copy_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and create a copy of a DataFrame.

    Args:
        df: Input DataFrame to validate and copy

    Returns:
        Copy of the validated DataFrame

    Raises:
        TypeError: If input is not a pandas DataFrame
        ValidationError: If several columns have the same name
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    require_unique_names(df)

    sparse = [col for col, dtype in df.dtypes.items() if isinstance(dtype, pd.SparseDtype)]
    if sparse:
        logger.warning(f"Columns {sparse} are sparse, which many methods don't support. "
                       "Convert each with df[column].sparse.to_dense().")

    if df.empty:
        logger.warning("Initializing with empty DataFrame")

    return df.copy()


def require_unique_names(df: pd.DataFrame) -> None:
    """Raise ValidationError if several columns have the same name."""
    if not df.columns.is_unique:
        repeated = list(df.columns[df.columns.duplicated()].unique())
        raise ValidationError(f"Column names must be unique, but these are repeated: {repeated}. Rename them, or keep "
                              "the first of each with df.loc[:, ~df.columns.duplicated()].")


def require_finite(values: pd.Series, column: str, **advice: str) -> None:
    """Raise InfiniteValuesError if a column has infinite values."""
    if is_infinite(values).any():
        raise InfiniteValuesError(column, **advice)


def require_single_values(values: pd.Series, column: str) -> None:
    """Raise DataTypeError if cells hold lists, dictionaries or other collections."""
    if countable(values) is not values:
        raise DataTypeError(column, 'single values. Split lists into rows with df.explode() or into columns',
                            'collections in its cells')


def require_list(name: str, value: Any) -> None:
    """Raise TypeError if an argument is not a list."""
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list, got {type(value).__name__}")


def effect_size_name(value: float, limits: Sequence[float]) -> str:
    """Return 'negligible', 'small', 'medium' or 'large', given where the last three begin."""
    if np.isnan(value):
        return 'undefined'
    return EFFECT_SIZE_NAMES[int(np.searchsorted(limits, value, side='right'))]


def validate_columns(
    df: pd.DataFrame,
    columns: Union[str, List[str]],
    raise_on_missing: bool = False
) -> List[str]:
    """
    Validate that columns exist in DataFrame and return valid column list.

    Args:
        df: DataFrame to validate against
        columns: Single column name or list of column names to validate
        raise_on_missing: If True, raise error for missing columns.
                         If False, log warning and return only valid columns.

    Returns:
        List of valid column names that exist in the DataFrame

    Raises:
        ColumnNotFoundError: If raise_on_missing=True and columns are missing.
            NOTE: Prior to this change, this path raised a generic ValueError;
            ColumnNotFoundError does NOT subclass ValueError, so callers
            catching ValueError here need to catch ColumnNotFoundError (or
            its MLToolkitError base) instead.
        TypeError: If columns is not str or list
    """
    # Normalize to list
    if isinstance(columns, str):
        columns = [columns]
    elif not isinstance(columns, list):
        raise TypeError("columns must be a string or list of strings")

    # Find invalid columns
    invalid_cols = [col for col in columns if col not in df.columns]

    if invalid_cols:
        msg = f"Columns not found in DataFrame: {invalid_cols}"
        if raise_on_missing:
            raise ColumnNotFoundError(invalid_cols[0], available_columns=list(df.columns))
        else:
            logger.warning(msg)

    # Return only valid columns
    valid_cols = [col for col in columns if col in df.columns]

    if not valid_cols:
        logger.warning("No valid columns found after validation")

    return valid_cols


def get_numeric_columns(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None
) -> List[str]:
    """
    Get numeric columns from DataFrame.

    Args:
        df: DataFrame to extract numeric columns from
        columns: Optional subset of columns to filter. If None, checks all columns.

    Returns:
        List of column names with numeric dtypes (durations do not count as numeric)
    """
    if columns is None:
        # Get all numeric columns
        return df.select_dtypes(include=[np.number], exclude=['timedelta']).columns.tolist()
    else:
        # Get numeric columns from specified subset
        subset_df = df[columns]
        return subset_df.select_dtypes(include=[np.number], exclude=['timedelta']).columns.tolist()


def validate_numeric_columns(
    df: pd.DataFrame,
    columns: List[str]
) -> List[str]:
    """
    Validate that columns are numeric and return only valid numeric columns.

    Args:
        df: DataFrame containing the columns
        columns: List of column names to validate as numeric

    Returns:
        List of column names that are numeric
    """
    numeric_cols = []

    for col in columns:
        if col not in df.columns:
            logger.warning(f"Column '{col}' not found in DataFrame, skipping")
            continue

        # pd.api.types.is_numeric_dtype() (unlike np.issubdtype, which
        # raises TypeError on pandas nullable/extension dtypes such as
        # Int64, Float64, boolean) correctly recognizes both numpy and
        # pandas-native numeric dtypes.
        if not pd.api.types.is_numeric_dtype(df[col]):
            logger.warning(f"Column '{col}' is not numeric type, skipping")
            continue

        numeric_cols.append(col)

    if not numeric_cols:
        logger.warning("No valid numeric columns found")

    return numeric_cols


def get_string_columns(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None
) -> List[str]:
    """
    Get string/object columns from DataFrame.

    Args:
        df: DataFrame to extract string columns from
        columns: Optional subset of columns to filter. If None, checks all columns.

    Returns:
        List of column names with object/string dtypes
    """
    if columns is None:
        # Get all string columns
        return [col for col in df.columns if _is_string_like_dtype(df[col].dtype)]
    else:
        # Optimized validation using sets
        columns_set = set(df.columns)
        valid_cols = [col for col in columns if col in columns_set]
        missing_cols = set(columns) - columns_set

        if missing_cols:
            logger.warning(f"Columns not found in DataFrame: {missing_cols}")

        if not valid_cols:
            return []

        # Check dtypes without copying DataFrame
        string_cols = [col for col in valid_cols if _is_string_like_dtype(df[col].dtype)]
        non_string = set(valid_cols) - set(string_cols)

        if non_string:
            logger.warning(f"Non-string columns skipped: {non_string}")

        return string_cols


def get_feature_columns(
    df: pd.DataFrame,
    exclude_columns: Optional[List[str]] = None,
    numeric_only: bool = True
) -> List[str]:
    """
    Get feature columns with optional exclusions.

    Useful for filtering out target columns or other non-feature columns.

    Args:
        df: DataFrame to extract feature columns from
        exclude_columns: List of column names to exclude (e.g., target column)
        numeric_only: If True, return only numeric columns. If False, return all columns.

    Returns:
        List of feature column names after applying filters
    """
    if exclude_columns is None:
        exclude_columns = []

    # Warn about exclude_columns entries that don't actually exist in the
    # DataFrame (e.g. a typo like 'taget' instead of 'target') so callers
    # aren't silently left thinking their exclusion request took effect.
    missing = [col for col in exclude_columns if col not in df.columns]
    if missing:
        logger.warning(f"exclude_columns not found in DataFrame: {missing}")

    # Select columns based on type
    if numeric_only:
        cols = df.select_dtypes(include=[np.number], exclude=['timedelta']).columns.tolist()
    else:
        cols = df.columns.tolist()

    # Filter out excluded columns
    feature_cols = [col for col in cols if col not in exclude_columns]

    return feature_cols


def encode_categories(X: pd.DataFrame) -> pd.DataFrame:
    """
    Replace usable non-numeric columns with integer codes, for scoring only.

    Missing values get a code of their own (-1). Datetime-like columns, columns
    that look like identifiers and columns with unhashable values are left out
    with a warning. Columns with a single value are left out too.
    """
    codes = {}
    for col in X.columns:
        series = X[col]
        if (getattr(series.dtype, 'kind', 'O') in 'mM'
                or pd.api.types.infer_dtype(series, skipna=True) in _DATETIME_KINDS):
            logger.warning(f"Column '{col}' holds dates or times, skipping. "
                           "Extract datetime features first to have it considered")
            continue

        if isinstance(series.dtype, pd.CategoricalDtype):
            col_codes = series.cat.codes.to_numpy()
        else:
            try:
                col_codes = pd.factorize(series)[0]
            except TypeError:
                logger.warning(f"Column '{col}' holds unhashable values, skipping")
                continue

        known = col_codes[col_codes >= 0]
        n_distinct = len(np.unique(known))
        if n_distinct > ID_MIN_DISTINCT and n_distinct / len(known) > ID_DISTINCT_RATIO:
            logger.warning(f"Column '{col}' looks like an identifier "
                           f"({n_distinct} distinct values in {len(known)} rows), skipping")
            continue

        if len(np.unique(col_codes)) < 2:
            logger.info(f"Column '{col}' has a single value, skipping")
            continue

        codes[col] = col_codes

    return pd.DataFrame(codes, index=X.index)


def has_decimals(values: pd.Series) -> bool:
    """Check whether a column holds measurements: decimal numbers that aren't all whole."""
    if not pd.api.types.is_float_dtype(values):
        return False
    known = values.dropna().astype(float)
    return bool((np.isfinite(known) & (known % 1 != 0)).any())


def map_strings(value: Any, function: Callable[[str], str]) -> Any:
    """Return a copy of nested dicts and lists with a function applied to every string, keys included."""
    if isinstance(value, dict):
        return {map_strings(key, function): map_strings(item, function) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [map_strings(item, function) for item in value]
    return function(value) if isinstance(value, str) else value


def to_json_types(value: Any) -> Any:
    """
    Return a copy of nested data that json.dumps() writes as valid JSON.

    NumPy numbers and booleans become Python ones, missing values become None,
    infinite numbers become 'Infinity' or '-Infinity', and anything else that
    JSON doesn't have becomes text.
    """
    if isinstance(value, dict):
        return {str(key): to_json_types(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray, pd.Series, pd.Index)):
        return [to_json_types(item) for item in value]
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return None
        if np.isinf(value):
            return 'Infinity' if value > 0 else '-Infinity'
        return float(value)
    return str(value)


def _countable_value(value: Any) -> Any:
    try:
        hash(value)
        return value
    except TypeError:
        # repr() shortens long arrays, which would make different ones look equal
        return repr(value.tolist() if isinstance(value, np.ndarray) else value)


def countable(data: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
    """
    Return data that pandas can count and compare, for counting only.

    pandas can't count lists, dictionaries, sets or arrays, so they are replaced
    with their text. Everything else is unchanged.
    """
    if isinstance(data, pd.DataFrame):
        columns = [data[name] for name in data.columns]
        counted = [countable(column) for column in columns]
        if all(new is old for new, old in zip(counted, columns)):
            return data
        return pd.concat(counted, axis=1)
    # Lists only occur in columns that pandas calls mixed. Checking that first is much faster
    if not pd.api.types.is_object_dtype(data) or not pd.api.types.infer_dtype(data, skipna=True).startswith('mixed'):
        return data
    values = [_countable_value(value) for value in data]
    if all(new is old for new, old in zip(values, data)):
        return data
    return pd.Series(values, index=data.index, name=data.name, dtype=object)


def is_infinite(values: pd.Series) -> np.ndarray:
    """Return which values are positive or negative infinity, for a column of any type."""
    dtype = values.dtype
    if not (pd.api.types.is_float_dtype(dtype) or dtype == object or isinstance(dtype, pd.CategoricalDtype)):
        return np.zeros(len(values), dtype=bool)  # pyarrow columns of text and dates can't be compared with numbers
    return countable(values).isin([np.inf, -np.inf]).to_numpy(dtype=bool)


def without_infinite(df: pd.DataFrame, columns: List[Any]) -> pd.DataFrame:
    """
    Return the rows of df without infinite values in the given columns, for plotting.

    Logs a warning with the number of rows left out. Missing values are kept.
    """
    infinite = np.zeros(len(df), dtype=bool)
    for column in columns:
        found = is_infinite(df[column])
        if found.any():
            logger.warning(f"Leaving out {found.sum()} row(s) with infinite values in '{column}' from the plot")
        infinite |= found
    return df[~infinite] if infinite.any() else df


# What value_kind() returns for numbers
NUMBER_KINDS = ('integer', 'floating', 'mixed-integer-float', 'decimal')


def value_kind(values: pd.Series) -> str:
    """Return what a column's known values are, whatever its dtype, using the names of pandas' infer_dtype()."""
    if isinstance(values.dtype, pd.SparseDtype):
        values = values.sparse.to_dense()  # pandas 1.5 can't turn sparse columns into objects
    return pd.api.types.infer_dtype(values.dropna().astype(object), skipna=True)
