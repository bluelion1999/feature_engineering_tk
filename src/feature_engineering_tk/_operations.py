"""
The calculations that both the interactive classes and the pipeline steps use.

DataPreprocessor and FeatureEngineer apply them to the data they hold. Pipeline
steps apply them to training data and keep the result for new data.
"""

from typing import Any, Dict, List, NamedTuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from ._columns import is_infinite, is_numeric, to_floats
from .constants import IQR_MULTIPLIER, MAX_NUMERIC_CLASSES, ZSCORE_THRESHOLD
from .exceptions import InsufficientDataError, ValidationError

SCALERS = {'standard': StandardScaler, 'minmax': MinMaxScaler, 'robust': RobustScaler}

DATETIME_PARTS = {
    'year': lambda dates: dates.dt.year,
    'month': lambda dates: dates.dt.month,
    'day': lambda dates: dates.dt.day,
    'dayofweek': lambda dates: dates.dt.day_of_week,
    'hour': lambda dates: dates.dt.hour,
    'minute': lambda dates: dates.dt.minute,
    'second': lambda dates: dates.dt.second,
    'quarter': lambda dates: dates.dt.quarter,
    'dayofyear': lambda dates: dates.dt.day_of_year,
    'weekofyear': lambda dates: dates.dt.isocalendar().week,
    'is_weekend': lambda dates: dates.dt.day_of_week.isin([5, 6]).astype(int),
    'is_month_start': lambda dates: dates.dt.is_month_start.astype(int),
    'is_month_end': lambda dates: dates.dt.is_month_end.astype(int),
}


# After how many units each part of a date starts again
DATETIME_PERIODS = {'month': 12, 'day': 31, 'dayofweek': 7, 'hour': 24, 'minute': 60, 'second': 60, 'quarter': 4,
                    'dayofyear': 365.25, 'weekofyear': 52.18}


def datetime_features(dates: pd.Series, column: Any, parts: List[str], cyclical: bool = False) -> Dict[str, pd.Series]:
    """
    Return the parts of dates by the name of their new column.

    If cyclical, parts that repeat become a sine and a cosine, which place them on
    a circle. December is then as close to January as January is to February.
    """
    result = {}
    for part in parts:
        values = DATETIME_PARTS[part](dates)
        if cyclical and part in DATETIME_PERIODS:
            numbers = to_floats(values)
            angles = 2 * np.pi * numbers / DATETIME_PERIODS[part]
            result[f"{column}_{part}_sin"], result[f"{column}_{part}_cos"] = np.sin(angles), np.cos(angles)
        else:
            result[f"{column}_{part}"] = values
    return result


class Limits(NamedTuple):
    """The range of values that aren't outliers. It means nothing if there is no spread."""

    low: Any
    high: Any
    spread: Any


def iqr_limits(values: pd.Series, multiplier: float = IQR_MULTIPLIER) -> Limits:
    """Return the limits that lie `multiplier` interquartile ranges beyond the quartiles."""
    first, third = values.quantile(0.25), values.quantile(0.75)
    spread = third - first
    return Limits(first - multiplier * spread, third + multiplier * spread, spread)


def zscore_limits(values: pd.Series, threshold: float = ZSCORE_THRESHOLD) -> Limits:
    """Return the limits that lie `threshold` standard deviations from the mean, both without infinite values."""
    finite = values.mask(is_infinite(values))
    mean, spread = finite.mean(), finite.std()
    return Limits(mean - threshold * spread, mean + threshold * spread, spread)


def log_offset(minimum: Any) -> Any:
    """Return what to add to a column with this minimum, so that every value has a logarithm."""
    return abs(minimum) + 1 if pd.notna(minimum) and minimum <= 0 else 0.0


def missing_indicator(values: pd.Series) -> pd.Series:
    """Return 1 where a value is missing and 0 elsewhere."""
    return values.isna().astype(int)


def aggregation_name(column: Any, group_by: List[Any], function: str) -> str:
    """Return the name of the column that holds a statistic of each row's group."""
    return f"{column}_{'_'.join(map(str, group_by))}_{function}"


def assign_folds(rows: int, folds: int, seed: Optional[int], labels: Optional[np.ndarray] = None,
                 groups: Optional[pd.Series] = None) -> np.ndarray:
    """
    Return a fold number for each row, at random.

    Args:
        rows: Number of rows
        folds: Number of folds
        seed: Seed for the random order
        labels: The class of each row. If given, every fold gets a similar share of each class
        groups: The group of each row, such as a customer. If given, a group is never split between folds

    Raises:
        ValidationError: If a row has no group
        InsufficientDataError: If there are fewer groups than folds
    """
    random = np.random.RandomState(seed)
    numbers = np.empty(rows, dtype=int)
    if groups is None:
        order = random.permutation(rows)
        if labels is not None:
            order = order[np.argsort(labels[order], kind='stable')]  # keeps the random order within a class
        numbers[order] = np.arange(rows) % folds
        return numbers

    codes, names = pd.factorize(groups)
    if (codes < 0).any():
        raise ValidationError(f"The group is missing in {int((codes < 0).sum())} row(s) of column '{groups.name}'. "
                              "Remove or fill them first")
    if len(names) < folds:
        raise InsufficientDataError(f"splitting the groups of '{groups.name}' into folds", required=folds,
                                    actual=len(names))
    codes = random.permutation(len(names))[codes]  # GroupKFold itself has no seed
    splitter = GroupKFold(folds) if labels is None else StratifiedGroupKFold(folds, shuffle=True, random_state=random)
    for number, (_, held_out) in enumerate(splitter.split(np.zeros(rows), labels, codes)):
        numbers[held_out] = number
    return numbers


def detect_task(target: pd.Series) -> str:
    """Return 'classification' for text and for few distinct whole numbers, otherwise 'regression'."""
    if not is_numeric(target, booleans=False):
        return 'classification'
    is_code = target.nunique() <= MAX_NUMERIC_CLASSES and (target % 1 == 0).all()
    return 'classification' if is_code else 'regression'
