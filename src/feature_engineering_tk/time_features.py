"""Features for rows that are ordered in time, made only from earlier rows."""

import logging
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer

from ._columns import is_date, is_numeric, to_floats
from .constants import WINDOW_FUNCTIONS
from .exceptions import ColumnNotFoundError, DataTypeError, InvalidMethodError, ValidationError
from .utils import check_whole_number, get_numeric_columns, validate_and_copy_dataframe

logger = logging.getLogger(__name__)

NANOSECONDS_PER_DAY = 24 * 60 * 60 * 10 ** 9


class _Ranges(BaseIndexer):
    """Tell pandas which rows each window covers: from start up to, but not including, end."""

    def __init__(self, start: np.ndarray, end: np.ndarray):
        super().__init__()
        self.start, self.end = start.astype(np.int64), end.astype(np.int64)  # pandas accepts nothing else

    def get_window_bounds(self, num_values=0, min_periods=None, center=None, closed=None, step=None):
        return self.start, self.end


def _spans(name: str, values: Sequence[Union[int, str]], dates: bool) -> List[Union[int, pd.Timedelta]]:
    """Return numbers of rows as they are and texts such as '7D' as durations."""
    spans = []
    for value in values:
        if not isinstance(value, str):
            if isinstance(value, (int, np.integer)) and value < 0:
                raise ValidationError(f"{name} must be positive, got {value}. A negative one would use the future")
            check_whole_number(name, value, 1)
            spans.append(int(value))
            continue
        if not dates:
            raise ValidationError(f"{name} can only be a duration, such as {value!r}, if the time column holds dates")
        try:
            span = pd.Timedelta(value)
        except ValueError as error:
            raise ValidationError(f"{name} must be numbers of rows or durations such as '7D', got {value!r}") from error
        if not span > pd.Timedelta(0):
            raise ValidationError(f"{name} must be positive, got {value!r}")
        spans.append(span)
    return spans


def _times(values: pd.Series) -> np.ndarray:
    """Return a column of dates or numbers as numbers that can be sorted and subtracted."""
    if values.isna().any():
        raise ValidationError(f"The time is missing in {int(values.isna().sum())} row(s) of column '{values.name}'. "
                              "Remove or fill them first")
    if is_date(values):
        return pd.to_datetime(values.astype(object), utc=True).to_numpy().astype('datetime64[ns]').astype('int64')
    if not is_numeric(values, booleans=False):
        raise DataTypeError(values.name, 'dates or numbers. Convert text with pd.to_datetime()', str(values.dtype))
    return to_floats(values).to_numpy()


def create_time_features(df: pd.DataFrame, columns: Optional[List[str]] = None, *, time: str,
                         group: Union[str, List[str], None] = None, lags: Sequence[Union[int, str]] = (),
                         windows: Sequence[Union[int, str]] = (), functions: Sequence[str] = ('mean',),
                         since_last: bool = False, events: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Create features from earlier rows: past values, averages of past values, and time since an event.

    A row only uses rows of its group that are strictly earlier. Its own values and later
    rows are never used, so later data can't leak into the features, and it is safe to
    call this before splitting the data by time.

    Numbers count rows: lags=[1] is the previous row, however long ago it was. Text is a
    duration: lags=['7D'] is the row exactly 7 days earlier, and missing if there is none.
    windows=[7] covers the 7 previous rows, and windows=['7D'] the 7 days before the row.

    If you predict several days ahead, the latest values aren't known yet. Then leave out
    shorter lags and all windows, or shift the target instead.

    Args:
        df: The data, in any order
        columns: Numeric columns to use the past values of. Default: all except time and group
        time: Column of dates or numbers that orders the rows
        group: Column or columns that identify a series, such as a store. Default: all rows are one series
        lags: Past values to add, as columns such as 'sales_lag_1' or 'sales_lag_7D'
        windows: Periods to summarize, as columns such as 'sales_mean_7' or 'sales_mean_7D'
        functions: 'mean', 'median', 'std', 'min', 'max', 'sum' or 'count' for the windows.
            Missing values are left out
        since_last: If True, add the time since the previous row, such as 'date_since_last'
        events: Columns of True and False, or 1 and 0. For each, adds the time since the last
            earlier row where it was true, such as 'promo_since_last'

    Returns:
        Copy of df with the new columns. Times are in days, or in the unit of the time column
        if it holds numbers. Rows without enough history have missing values

    Raises:
        TypeError: If df is not a DataFrame
        ColumnNotFoundError: If a column doesn't exist
        DataTypeError: If a column isn't numeric, or time holds neither dates nor numbers
        InvalidMethodError: If a function is unknown
        ValidationError: If a time or group is missing, two rows of a group have the same time,
            an option is invalid, or a new column already exists

    Example:
        >>> create_time_features(df, ['sales'], time='date', group='store', lags=[1, 7], windows=['28D'])
    """
    result = validate_and_copy_dataframe(df)
    groups = [] if group is None else list(group) if isinstance(group, list) else [group]
    events = list(events or [])
    if columns is None:
        columns = [column for column in get_numeric_columns(result) if column not in [time, *groups, *events]]
    for column in [time, *groups, *columns, *events]:
        if column not in result.columns:
            raise ColumnNotFoundError(column, available_columns=list(result.columns))
    for column in [*columns, *events]:
        if not is_numeric(result[column]):
            raise DataTypeError(column, 'numeric', str(result[column].dtype))
    for function in functions:
        if function not in WINDOW_FUNCTIONS:
            raise InvalidMethodError(function, WINDOW_FUNCTIONS)
    if not (len(lags) or len(windows) or since_last or events):
        raise ValidationError("Nothing to create. Give lags, windows, since_last or events")
    if (len(lags) or len(windows)) and not columns:
        raise ValidationError("No numeric column to create features from")

    dates = is_date(result[time])
    times = _times(result[time])
    lag_spans, window_spans = _spans('lags', lags, dates), _spans('windows', windows, dates)
    for column in groups:
        if result[column].isna().any():
            raise ValidationError(f"The group is missing in {int(result[column].isna().sum())} row(s) of column "
                                  f"'{column}'. Remove or fill them first")

    # Sort by group and time, so that each group's earlier rows are right before a row
    codes = result.groupby(groups, sort=False, observed=True).ngroup().to_numpy() if groups else np.zeros(len(result), int)
    order = np.lexsort([times, codes])
    times, codes = times[order], codes[order]
    rows = np.arange(len(result))
    new_group = np.append(True, codes[1:] != codes[:-1])[:len(rows)]
    first = np.maximum.accumulate(np.where(new_group, rows, 0))
    if (~new_group[1:] & (times[1:] == times[:-1])).any():
        raise ValidationError(f"Some rows{' of a group' if groups else ''} have the same time in '{time}', so it isn't "
                              "clear which is earlier. Combine them first, or add columns to group")

    def start_of(span: Any) -> np.ndarray:
        """Return the first row of each window of this length."""
        if isinstance(span, int):
            return np.maximum(first, rows - span)
        starts = np.empty(len(rows), dtype=np.int64)
        bounds = np.append(np.flatnonzero(new_group), len(rows))
        for begin, end in zip(bounds[:-1], bounds[1:]):
            starts[begin:end] = begin + np.searchsorted(times[begin:end], times[begin:end] - span.value)
        return starts

    def since(position: np.ndarray, found: np.ndarray) -> np.ndarray:
        """Return the time since an earlier row, where there is one."""
        return np.where(found, times - times[position], np.nan) / (NANOSECONDS_PER_DAY if dates else 1)

    created = {}

    def add(name: str, values: np.ndarray) -> None:
        if name in created or name in result.columns:
            raise ValidationError(f"Column '{name}' already exists. Rename or drop it first")
        created[name] = np.empty(len(rows))
        created[name][order] = values

    numbers = {column: to_floats(result[column]).to_numpy()[order] for column in columns}
    for column, values in numbers.items():
        for label, span in zip(lags, lag_spans):
            position = rows - span if isinstance(span, int) else start_of(span)
            found = position >= first if isinstance(span, int) else (
                position < rows) & (times[position] == times - span.value)
            add(f"{column}_lag_{label}", np.where(found, values[position], np.nan))
        for label, span in zip(windows, window_spans):
            window = pd.Series(values).rolling(_Ranges(start_of(span), rows), min_periods=1)
            for function in functions:
                summary = getattr(window, function)().to_numpy()
                add(f"{column}_{function}_{label}", np.nan_to_num(summary) if function == 'count' else summary)
    if since_last:
        add(f"{time}_since_last", since(np.maximum(rows - 1, 0), ~new_group))
    for column in events:
        happened = to_floats(result[column]).to_numpy()[order] > 0
        latest = np.maximum.accumulate(np.where(happened, rows, -1))  # including this row
        previous = np.append(-1, latest[:-1])[:len(rows)]
        add(f"{column}_since_last", since(np.maximum(previous, 0), previous >= first))

    logger.info(f"Created {len(created)} time features")
    return pd.concat([result, pd.DataFrame(created, index=result.index)], axis=1)
