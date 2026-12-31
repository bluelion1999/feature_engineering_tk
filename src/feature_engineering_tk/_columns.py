"""
What the package needs to know about a column's values, whatever their type.

Numbers can be stored as NumPy, nullable, pyarrow, sparse, categorical or object
columns, which differ in how they handle missing values. Only this module
inspects types, so that every method treats them in the same way.
"""

import logging
from typing import Any, List, Union

import numpy as np
import pandas as pd

from .exceptions import DataTypeError

logger = logging.getLogger(__name__)

# What value_kind() returns for numbers
NUMBER_KINDS = ('integer', 'floating', 'mixed-integer-float', 'decimal')

# What infer_dtype() returns for date and time values
DATETIME_KINDS = ('datetime64', 'datetime', 'date', 'timedelta64', 'timedelta', 'time', 'period')


# Types

def is_numeric(data: Any, booleans: bool = True) -> bool:
    """Check for numbers. True and False count as numbers, as in pandas, unless booleans is False."""
    return pd.api.types.is_numeric_dtype(data) and (booleans or not is_boolean(data))


def is_integer(data: Any) -> bool:
    """Check for whole numbers."""
    return pd.api.types.is_integer_dtype(data)


def is_float(data: Any) -> bool:
    """Check for numbers that can have decimals."""
    return pd.api.types.is_float_dtype(data)


def is_complex(data: Any) -> bool:
    """Check for complex numbers."""
    return pd.api.types.is_complex_dtype(data)


def is_boolean(data: Any) -> bool:
    """Check for True and False."""
    return pd.api.types.is_bool_dtype(data)


def is_date(data: Any) -> bool:
    """Check for dates with times, with or without a time zone."""
    return pd.api.types.is_datetime64_any_dtype(data)


def is_duration(data: Any) -> bool:
    """Check for differences between dates."""
    return pd.api.types.is_timedelta64_dtype(data)


def is_object(data: Any) -> bool:
    """Check for a column of Python objects, which can hold anything."""
    return pd.api.types.is_object_dtype(data)


def is_category(data: Any) -> bool:
    """Check for a categorical column."""
    return isinstance(getattr(data, 'dtype', data), pd.CategoricalDtype)


def is_sparse(data: Any) -> bool:
    """Check for a sparse column."""
    return isinstance(getattr(data, 'dtype', data), pd.SparseDtype)


def is_extension(data: Any) -> bool:
    """Check for a type that NumPy doesn't have, such as nullable, pyarrow, categorical or sparse."""
    return pd.api.types.is_extension_array_dtype(data)


def is_text(data: Any) -> bool:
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
        data: A column, or its dtype

    Returns:
        True if the dtype should be treated as a string column
    """
    dtype = getattr(data, 'dtype', data)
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


# Values

def value_kind(values: pd.Series) -> str:
    """Return what a column's known values are, whatever its dtype, using the names of pandas' infer_dtype()."""
    # pandas 1.5 can't turn sparse columns into objects
    return pd.api.types.infer_dtype(to_dense(values).dropna().astype(object), skipna=True)


def holds_numbers(values: pd.Series) -> bool:
    """Check whether a column's values are numbers, whatever its dtype. Text such as '1' is not."""
    return value_kind(values) in ('integer', 'floating', 'mixed-integer-float')


def holds_dates(values: pd.Series) -> bool:
    """Check for dates, times or durations, also in a column of Python objects."""
    return (getattr(values.dtype, 'kind', 'O') in 'mM'
            or pd.api.types.infer_dtype(values, skipna=True) in DATETIME_KINDS)


def has_decimals(values: pd.Series) -> bool:
    """Check whether a column holds measurements: decimal numbers that aren't all whole."""
    if not is_float(values):
        return False
    known = to_floats(values.dropna())
    return bool((np.isfinite(known) & (known % 1 != 0)).any())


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
    if not is_object(data) or not pd.api.types.infer_dtype(data, skipna=True).startswith('mixed'):
        return data
    values = [_countable_value(value) for value in data]
    if all(new is old for new, old in zip(values, data)):
        return data
    return pd.Series(values, index=data.index, name=data.name, dtype=object)


def is_infinite(values: pd.Series) -> np.ndarray:
    """Return which values are positive or negative infinity, for a column of any type."""
    if is_float(values):
        return np.isinf(to_floats(values).to_numpy())
    if is_complex(values):
        return np.isinf(values.to_numpy())
    if is_object(values) or is_category(values):
        return countable(values).isin([np.inf, -np.inf]).to_numpy(dtype=bool)
    return np.zeros(len(values), dtype=bool)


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


def holds_text(values: pd.Series) -> bool:
    """Check whether the known values of a column are text. Unlike is_text(), this looks at the values."""
    return not is_category(values) and pd.api.types.infer_dtype(values, skipna=True) == 'string'


# Conversions

def to_dense(values: pd.Series) -> pd.Series:
    """Return a sparse column as an ordinary one, and any other column unchanged."""
    return values.sparse.to_dense() if is_sparse(values) else values


def to_floats(data: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
    """
    Return a column, or every column of a DataFrame, as NumPy floats with missing values as NaN.

    Raises what float() raises for values that aren't numbers. Text such as '1'
    becomes a number; use require_floats() to reject it.
    """
    if isinstance(data, pd.DataFrame):
        if all(isinstance(dtype, np.dtype) and dtype.kind in 'fiub' for dtype in data.dtypes):
            return data.astype(float)
        return pd.DataFrame({column: to_floats(data[column]) for column in data.columns}, index=data.index)
    data = to_dense(data)
    if not is_numeric(data):
        data = data.astype(object).where(data.notna(), np.nan)
    elif is_extension(data):
        return pd.Series(data.to_numpy(dtype=float, na_value=np.nan), index=data.index, name=data.name)
    return data.astype(float)


def to_nanoseconds(values: pd.Series) -> np.ndarray:
    """
    Return known dates or durations as whole numbers of nanoseconds, whatever unit they are stored in.

    Dates without a time zone are treated as UTC.
    """
    if getattr(values.dtype, 'kind', 'O') not in 'mM' or is_extension(values):
        values = values.astype(object)
    if is_duration(values) or value_kind(values) in ('timedelta64', 'timedelta'):
        return pd.to_timedelta(values).to_numpy().astype('timedelta64[ns]').astype('int64')
    dates = pd.DatetimeIndex(pd.to_datetime(values, utc=True)).tz_localize(None)
    return dates.to_numpy().astype('datetime64[ns]').astype('int64')


def require_floats(values: pd.Series) -> pd.Series:
    """Return a column as floats, with missing values as NaN. Raise DataTypeError if it doesn't hold numbers."""
    column, dtype = values.name, values.dtype
    if values.isna().all():  # pandas gives a column of None the object dtype
        return pd.Series(np.nan, index=values.index, dtype=float, name=column)
    if is_object(values):
        # True and False become objects as soon as one of them is missing
        values = pd.Series([np.nan if pd.isna(value) else float(value) if isinstance(value, (bool, np.bool_)) else value
                            for value in values], index=values.index, name=column)
    if not is_numeric(values) or is_complex(values):
        raise DataTypeError(column, 'numeric', str(dtype))
    return to_floats(values)


def common_float_dtype(df: pd.DataFrame) -> np.dtype:
    """Return the NumPy type for calculations with these columns: float32 if all of them are, otherwise float64."""
    small = all(dtype in (np.dtype('float32'), np.dtype('float16')) for dtype in df.dtypes)
    return np.dtype('float32' if small else 'float64')


def with_fractions(values: pd.Series) -> pd.Series:
    """Return whole numbers in a type that can hold fractions, and other columns unchanged. Nullable stays nullable."""
    if not is_integer(values):
        return values
    return values.astype('Float64' if is_extension(values) else 'float64')


def known_values(data: Any) -> np.ndarray:
    """Return the values that are not missing, as an array of numbers."""
    values = np.asarray(data)
    if values.dtype.kind not in 'fiuMm':
        # Nullable columns with missing values, columns of objects, and booleans, which scipy can't subtract
        values = pd.Series(values.ravel()).astype('Float64').to_numpy(dtype=float, na_value=np.nan)
    elif values.dtype.kind == 'u':
        # Differences between unsigned integers can't be negative, which gives wrong results in scipy
        values = values.astype(np.int64 if values.dtype.itemsize < 8 else float)
    return values[~np.isnan(values)]
