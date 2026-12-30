"""
The steps that FeaturePipeline can run.

Each step learns what it needs in fit() and only reads it in apply(). A step never
changes the DataFrame it is given; it returns the changes to make.
"""

import copy
import inspect
import logging
from collections import Counter
from itertools import combinations
from numbers import Number
from typing import Any, Dict, List, NamedTuple, Optional, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from .exceptions import (
    ConstantColumnError,
    DataTypeError,
    InvalidMethodError,
    InvalidStrategyError,
    ValidationError,
)
from .feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)

AGGREGATIONS = ['mean', 'median', 'std', 'var', 'min', 'max', 'sum', 'count', 'nunique']
DATETIME_FEATURES = ['year', 'month', 'day', 'dayofweek', 'hour', 'minute', 'second', 'quarter',
                     'dayofyear', 'weekofyear', 'is_weekend', 'is_month_start', 'is_month_end']


class Changes(NamedTuple):
    """What a step does to a DataFrame."""

    new: Dict[str, Any] = {}
    replaced: Dict[str, Any] = {}
    removed: List[str] = []


def _floats(X: pd.DataFrame, column: str) -> pd.Series:
    """Return a numeric column as floats, with missing values as NaN."""
    values = X[column]
    if values.isna().all():  # pandas gives a column of None the object dtype
        return pd.Series(np.nan, index=X.index, dtype=float)
    if pd.api.types.is_object_dtype(values):
        values = pd.Series([np.nan if pd.isna(value) else value for value in values], index=X.index)
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_complex_dtype(values):
        raise DataTypeError(column, 'numeric', str(X[column].dtype))
    if pd.api.types.is_extension_array_dtype(values):
        return pd.Series(values.to_numpy(dtype=float, na_value=np.nan), index=X.index)
    return values.astype(float)


def _known_floats(X: pd.DataFrame, column: str) -> pd.Series:
    """Return a numeric column as floats, requiring values that can be learned from."""
    _require_values(X, column)
    values = _floats(X, column)
    _require_finite(values, column)
    return values


def _require_finite(values: pd.Series, column: str) -> None:
    if np.isinf(values).any():
        raise ValidationError(f"Column '{column}' contains infinite values. Replace them, or limit them "
                              "with an earlier 'cap_outliers' step that uses method='iqr'.")


def _require_values(X: pd.DataFrame, column: str) -> None:
    if X[column].isna().all():
        raise ValidationError(f"Column '{column}' has no values to learn from")


def _positions(values: pd.Series, categories: List[Any]) -> np.ndarray:
    """
    Return each value's position in categories: -1 if unknown, -2 if missing.

    Values are compared with ==, not as text, so that 1 and 1.0 match. Integers
    become floats in pandas as soon as one value is missing.
    """
    lookup = {category: i for i, category in enumerate(categories)}
    missing = values.isna().to_numpy()
    return np.array([-2 if is_missing else lookup.get(value, -1)
                     for value, is_missing in zip(values.astype(object), missing)], dtype=int)


def _warn_unknown(values: pd.Series, positions: np.ndarray, result: str) -> None:
    unknown = positions == -1
    if unknown.any():
        examples = list(pd.unique(values[unknown].astype(object)))[:5]
        logger.warning(f"Column '{values.name}' has {int(unknown.sum())} row(s) with values "
                       f"not seen in training, such as {examples}. {result}")


def _categories(values: pd.Series) -> List[Any]:
    """Return the distinct values in the order pd.get_dummies() uses."""
    return list(pd.Categorical(values).categories)


def _check_choice(value: Any, choices: List[str], error=InvalidMethodError) -> None:
    if value not in choices:
        raise error(value, choices)


def _check_positive(name: str, value: Any) -> None:
    if not isinstance(value, Number) or not value > 0:
        raise ValidationError(f"{name} must be a positive number, got {value!r}")


def _check_list(name: str, value: Any) -> None:
    if not isinstance(value, list):
        raise ValidationError(f"{name} must be a list, got {type(value).__name__}")


def _check_keys(option: str, mapping: Optional[Dict[str, Any]], columns: List[str]) -> Dict[str, Any]:
    if mapping is None:
        return {}
    if not isinstance(mapping, dict):
        raise ValidationError(f"{option} must be a dictionary of column names, got {type(mapping).__name__}")
    unknown = [key for key in mapping if key not in columns]
    if unknown:
        raise ValidationError(f"{option} names columns that this step doesn't use: {unknown}")
    return mapping


class Step:
    """Base class. Subclasses take their options as keyword arguments."""

    def __init__(self, columns: List[str]):
        if not isinstance(columns, list):
            raise TypeError(f"columns must be a list, got {type(columns).__name__}")
        if not columns:
            raise ValidationError("A step needs at least one column")
        repeated = [column for column, count in Counter(columns).items() if count > 1]
        if repeated:
            raise ValidationError(f"Columns listed more than once in a step: {repeated}")
        self.columns = columns

    @property
    def required(self) -> List[str]:
        """Columns that must exist in the data."""
        return self.columns

    def fit(self, X: pd.DataFrame) -> None:
        """Learn from training data. Steps that learn nothing don't override this."""

    def apply(self, X: pd.DataFrame) -> Changes:
        """Return the changes to make to X, using only what fit() learned."""
        raise NotImplementedError


class Impute(Step):
    STRATEGIES = ['mean', 'median', 'mode', 'fill_value']

    def __init__(self, columns: List[str], strategy: str = 'median', fill_value: Any = None):
        super().__init__(columns)
        _check_choice(strategy, self.STRATEGIES, InvalidStrategyError)
        if strategy == 'fill_value' and pd.isna(fill_value):
            raise ValidationError("strategy='fill_value' needs a fill_value")
        self.strategy, self.fill_value = strategy, fill_value

    def fit(self, X):
        self.values, self.dtypes = {}, {}
        for column in self.columns:
            numeric = pd.api.types.is_numeric_dtype(X[column])
            if self.strategy == 'fill_value':
                value = self.fill_value
                if numeric and not isinstance(value, Number):
                    raise ValidationError(f"fill_value {value!r} is not a number, but column '{column}' is numeric")
            elif self.strategy == 'mode':
                _require_values(X, column)
                value = X[column].mode().iloc[0]
            else:
                value = getattr(_known_floats(X, column), self.strategy)()
                numeric = True
            self.values[column] = value
            self.dtypes[column] = float if numeric else self._fill(X[column], value).dtype

    def apply(self, X):
        replaced = {}
        for column, value in self.values.items():
            if self.dtypes[column] is float:
                replaced[column] = _floats(X, column).fillna(float(value))
            elif X[column].isna().all():
                # An all-missing column has lost its training dtype
                replaced[column] = pd.Series([value] * len(X), index=X.index, dtype=self.dtypes[column])
            else:
                replaced[column] = self._fill(X[column], value)
        return Changes(replaced=replaced)

    @staticmethod
    def _fill(values: pd.Series, value: Any) -> pd.Series:
        missing = values.isna()
        if not missing.any():
            return values
        if pd.api.types.is_numeric_dtype(values) and not isinstance(value, (Number, np.bool_)):
            raise DataTypeError(values.name, 'the same type as in training', str(values.dtype))
        if isinstance(values.dtype, pd.CategoricalDtype) and value not in values.cat.categories:
            values = values.cat.add_categories([value])
        values = values.copy()
        values[missing] = value
        return values


class IndicateMissing(Step):
    def __init__(self, columns: List[str], suffix: str = '_was_missing'):
        super().__init__(columns)
        self.suffix = suffix

    def apply(self, X):
        return Changes(new={f"{column}{self.suffix}": X[column].isna().astype(int) for column in self.columns})


class CapOutliers(Step):
    def __init__(self, columns: List[str], method: str = 'iqr', multiplier: float = 1.5, threshold: float = 3.0):
        super().__init__(columns)
        _check_choice(method, ['iqr', 'zscore'])
        _check_positive('multiplier', multiplier)
        _check_positive('threshold', threshold)
        self.method, self.multiplier, self.threshold = method, multiplier, threshold

    def fit(self, X):
        self.limits = {}
        for column in self.columns:
            if self.method == 'iqr':
                _require_values(X, column)
                values = _floats(X, column)  # quartiles can cope with a few infinite values
                low, high = values.quantile(0.25), values.quantile(0.75)
                spread, reach = high - low, self.multiplier
                if not np.isfinite([low, high]).all():
                    _require_finite(values, column)
            else:
                values = _known_floats(X, column)
                low = high = values.mean()
                spread, reach = values.std(), self.threshold
            if spread > 0:
                self.limits[column] = (low - reach * spread, high + reach * spread)
            else:
                logger.warning(f"Column '{column}' has no spread by the {self.method} method, so it is not capped")
                self.limits[column] = (-np.inf, np.inf)

    def apply(self, X):
        return Changes(replaced={column: _floats(X, column).clip(*limits) for column, limits in self.limits.items()})


class OneHot(Step):
    def __init__(self, columns: List[str], drop_first: bool = False, dummy_na: bool = False,
                 prefix: Optional[Dict[str, str]] = None):
        super().__init__(columns)
        self.drop_first, self.dummy_na = drop_first, dummy_na
        self.prefix = _check_keys('prefix', prefix, columns)

    def fit(self, X):
        self.categories = {}
        for column in self.columns:
            _require_values(X, column)
            self.categories[column] = _categories(X[column])

    def apply(self, X):
        new = {}
        for column, categories in self.categories.items():
            positions = _positions(X[column], categories)
            _warn_unknown(X[column], positions, "Their one-hot columns are all 0.")
            prefix = self.prefix.get(column, column)
            wanted = [(f"{prefix}_{category}", i) for i, category in enumerate(categories)]
            if self.dummy_na:
                wanted.append((f"{prefix}_nan", -2))
            for name, position in wanted[1:] if self.drop_first else wanted:
                if name in new:
                    raise ValidationError(f"Step would create column '{name}' twice")
                new[name] = (positions == position).astype(int)
        return Changes(new=new, removed=self.columns)


class Ordinal(Step):
    def __init__(self, columns: List[str], categories: Optional[Dict[str, List[Any]]] = None):
        super().__init__(columns)
        self.given = _check_keys('categories', categories, columns)
        for column, values in self.given.items():
            _check_list(f"categories for '{column}'", values)
            if len(set(values)) != len(values):
                raise ValidationError(f"categories for '{column}' lists a value more than once: {values}")

    def fit(self, X):
        self.categories = {}
        for column in self.columns:
            if column in self.given:
                self.categories[column] = list(self.given[column])
            else:
                _require_values(X, column)
                self.categories[column] = _categories(X[column])

    def apply(self, X):
        replaced = {}
        for column, categories in self.categories.items():
            positions = _positions(X[column], categories)
            _warn_unknown(X[column], positions, "They are encoded as -1.")
            replaced[column] = np.where(positions == -2, np.nan, positions.astype(float))
        return Changes(replaced=replaced)


class Scale(Step):
    SCALERS = {'standard': StandardScaler, 'minmax': MinMaxScaler, 'robust': RobustScaler}

    def __init__(self, columns: List[str], method: str = 'standard'):
        super().__init__(columns)
        _check_choice(method, list(self.SCALERS))
        self.method = method

    def fit(self, X):
        values = np.column_stack([_known_floats(X, column) for column in self.columns])
        self.scaler = self.SCALERS[self.method]().fit(values)

    def apply(self, X):
        columns = {column: _floats(X, column) for column in self.columns}
        for column, numbers in columns.items():
            _require_finite(numbers, column)
        values = np.column_stack(list(columns.values()))
        if len(X):  # scalers reject zero rows
            values = self.scaler.transform(values)
        return Changes(replaced={column: values[:, i] for i, column in enumerate(self.columns)})


class Log(Step):
    def fit(self, X):
        self.offsets = {}
        for column in self.columns:
            minimum = _known_floats(X, column).min()
            self.offsets[column] = abs(minimum) + 1 if minimum <= 0 else 0.0

    def apply(self, X):
        new = {}
        for column, offset in self.offsets.items():
            values = _floats(X, column) + offset
            new[f"{column}_log"] = np.log(_drop_invalid(values, values <= 0, column, 'log'))
        return Changes(new=new)


class Sqrt(Step):
    def fit(self, X):
        for column in self.columns:
            if _known_floats(X, column).min() < 0:
                raise ValidationError(f"Column '{column}' has negative values, which have no square root")

    def apply(self, X):
        new = {}
        for column in self.columns:
            values = _floats(X, column)
            new[f"{column}_sqrt"] = np.sqrt(_drop_invalid(values, values < 0, column, 'sqrt'))
        return Changes(new=new)


def _drop_invalid(values: pd.Series, invalid: pd.Series, column: str, step: str) -> pd.Series:
    """Replace values a function isn't defined for with NaN, and warn."""
    if invalid.any():
        logger.warning(f"Column '{column}' has {int(invalid.sum())} value(s) below the range that '{step}' "
                       "learned in training. The result is missing for them.")
    return values.mask(invalid)


class Bin(Step):
    def __init__(self, columns: List[str], bins: Union[int, List[float]] = 5, strategy: str = 'quantile',
                 labels: Optional[List[str]] = None):
        super().__init__(columns)
        _check_choice(strategy, ['quantile', 'uniform'], InvalidStrategyError)
        self.counted = isinstance(bins, (int, np.integer)) and not isinstance(bins, bool)
        if self.counted:
            _check_positive('bins', bins)
        elif not pd.api.types.is_list_like(bins) or not all(isinstance(edge, Number) for edge in bins):
            raise ValidationError(f"bins must be a whole number or a list of numbers, got {bins!r}")
        elif len(bins) < 2 or not (np.diff(np.asarray(bins, dtype=float)) > 0).all():
            raise ValidationError(f"bins must be at least two increasing edges, got {bins}")
        if labels is not None and len(set(labels)) != len(labels):
            raise ValidationError("labels must be unique")
        self.bins, self.strategy, self.labels = bins, strategy, labels

    def fit(self, X):
        self.edges = {}
        for column in self.columns:
            values = _known_floats(X, column)
            if not self.counted:
                edges = np.asarray(self.bins, dtype=float)
            elif self.strategy == 'quantile':
                if values.nunique() == 1:
                    raise ConstantColumnError(column, 'quantile binning')
                edges = pd.qcut(values, self.bins, retbins=True, duplicates='drop')[1]
            else:
                edges = pd.cut(values, self.bins, retbins=True)[1]
            if self.labels is not None and len(self.labels) != len(edges) - 1:
                raise ValidationError(f"Column '{column}' has {len(edges) - 1} bins but {len(self.labels)} labels. "
                                      "Repeated values can reduce the number of quantile bins.")
            self.edges[column] = edges

    def apply(self, X):
        new = {}
        for column, edges in self.edges.items():
            values = _floats(X, column)
            if self.counted:
                # The outer bins are open, so new extremes still belong to them
                codes = np.searchsorted(edges[1:-1], values, side='left').astype(float)
                outside = values.isna()
            else:
                codes = np.searchsorted(edges, values, side='left') - 1.0
                outside = ~((values > edges[0]) & (values <= edges[-1]))
            codes[outside.to_numpy()] = np.nan
            if self.labels is not None:
                codes = pd.Categorical.from_codes(
                    np.where(np.isnan(codes), -1, codes).astype(int), categories=self.labels, ordered=True)
            new[f"{column}_binned"] = codes
        return Changes(new=new)


class Polynomial(Step):
    def __init__(self, columns: List[str], degree: int = 2, interaction_only: bool = False):
        super().__init__(columns)
        if degree not in (2, 3):
            raise ValidationError(f"degree must be 2 or 3, got {degree!r}")
        if interaction_only and len(columns) < degree:
            raise ValidationError(f"Interactions of degree {degree} need at least {degree} columns")
        created = [f"{column}{power}" for column in columns for power in ('_squared', '_cubed')]
        created += [f"{first}_x_{second}" for first, second in combinations(columns, 2)]
        _check_not_inputs(created, columns)
        self.options = {'degree': degree, 'interaction_only': interaction_only}

    def apply(self, X):
        return _new_from_engineer(X, self.columns, 'create_polynomial_features', self.columns, **self.options)


class Ratio(Step):
    def __init__(self, columns: List[str], name: Optional[str] = None, epsilon: float = 1e-8):
        super().__init__(columns)
        if len(columns) != 2:
            raise ValidationError(f"'ratio' needs two columns, numerator then denominator, got {columns}")
        _check_not_inputs([name], columns)
        self.options = {'name': name, 'epsilon': epsilon}

    def apply(self, X):
        return _new_from_engineer(X, self.columns, 'create_ratio_features', *self.columns, **self.options)


def _check_not_inputs(created: List[Any], columns: List[str]) -> None:
    clashes = [name for name in created if name in columns]
    if clashes:
        raise ValidationError(f"A step would create columns with the names of its own inputs: {clashes}")


def _new_from_engineer(X: pd.DataFrame, columns: List[str], method: str, *args, **kwargs) -> Changes:
    """Create columns with a FeatureEngineer method that doesn't learn from the data."""
    numbers = pd.DataFrame({column: _floats(X, column) for column in columns}, index=X.index)
    result = getattr(FeatureEngineer(numbers), method)(*args, **kwargs)
    return Changes(new={name: result[name] for name in result.columns if name not in columns})


class Aggregate(Step):
    def __init__(self, columns: List[str], group_by: Union[str, List[str], None] = None,
                 agg_funcs: Optional[List[str]] = None):
        super().__init__(columns)
        if not group_by:
            raise ValidationError("'aggregate' needs group_by, the column or columns to group rows by")
        self.group_by = [group_by] if isinstance(group_by, str) else list(group_by)
        self.agg_funcs = ['mean', 'std'] if agg_funcs is None else agg_funcs
        if not isinstance(self.agg_funcs, list) or not self.agg_funcs:
            raise ValidationError("agg_funcs must be a list with at least one function name")
        for func in self.agg_funcs:
            _check_choice(func, AGGREGATIONS)

    @property
    def required(self):
        return self.columns + self.group_by

    def _keys(self, X: pd.DataFrame) -> pd.Series:
        """Return one tuple per row, or None where part of the group is missing."""
        keys = list(zip(*[X[column].astype(object) for column in self.group_by]))
        missing = X[self.group_by].isna().any(axis=1)
        return pd.Series([None if m else key for key, m in zip(keys, missing)],
                         index=X.index, dtype=object, name=', '.join(map(str, self.group_by)))

    def fit(self, X):
        keys = self._keys(X)
        self.groups = list(dict.fromkeys(keys.dropna()))
        if not self.groups:
            raise ValidationError(f"No row has a value in every group_by column: {self.group_by}")
        positions = _positions(keys, self.groups)
        self.statistics = {}
        for column in self.columns:
            grouped = _known_floats(X, column)[positions >= 0].groupby(positions[positions >= 0])
            for func in self.agg_funcs:
                name = f"{column}_{'_'.join(map(str, self.group_by))}_{func}"
                self.statistics[name] = grouped.agg(func).reindex(range(len(self.groups))).to_numpy(dtype=float)

    def apply(self, X):
        keys = self._keys(X)
        positions = _positions(keys, self.groups)
        _warn_unknown(keys, positions, "Their group statistics are missing.")
        return Changes(new={name: np.where(positions >= 0, values[positions], np.nan)
                            for name, values in self.statistics.items()})


class Datetime(Step):
    def __init__(self, columns: List[str], features: Optional[List[str]] = None, format: Optional[str] = None):
        super().__init__(columns)
        if features is not None:
            _check_list('features', features)
        for feature in features or []:
            _check_choice(feature, DATETIME_FEATURES)
        self.features, self.format = features, format

    def apply(self, X):
        new, replaced = {}, {}
        for column in self.columns:
            dates = pd.DataFrame({column: self._dates(X[column])})
            result = FeatureEngineer(dates).create_datetime_features(column, self.features)
            replaced[column] = result.pop(column)
            new.update({name: result[name] for name in result.columns})
        return Changes(new=new, replaced=replaced)

    def _dates(self, values: pd.Series) -> pd.Series:
        if pd.api.types.is_datetime64_any_dtype(values):
            return values
        if values.isna().all():
            return pd.Series(pd.NaT, index=values.index, dtype='datetime64[ns]')
        if pd.api.types.is_numeric_dtype(values):
            raise DataTypeError(values.name, 'dates', str(values.dtype))
        try:
            return pd.to_datetime(values, format=self.format)
        except (ValueError, TypeError) as error:
            raise ValidationError(f"Column '{values.name}' can't be read as dates: {error}") from error


_REQUIRED = object()


class Flag(Step):
    def __init__(self, columns: List[str], condition: Any = _REQUIRED, flag_name: Optional[str] = None):
        super().__init__(columns)
        if condition is _REQUIRED:
            raise ValidationError("'flag' needs a condition: a value to match, or a function")
        if pd.api.types.is_list_like(condition):
            raise ValidationError("condition must be one value or a function. To match several values, "
                                  "use a function that checks for them.")
        if flag_name is not None and len(columns) > 1:
            raise ValidationError("flag_name can only be used with one column")
        self.condition, self.flag_name = condition, flag_name

    def apply(self, X):
        new = {}
        for column in self.columns:
            if callable(self.condition):
                values = X[column]
                if values.isna().all():  # None would fail comparisons that NaN allows
                    values = pd.Series(np.nan, index=X.index)
                matches = values.apply(self.condition)
            else:
                matches = (X[column] == self.condition) & X[column].notna()
            new[self.flag_name or f"{column}_flag"] = matches.astype(int)
        return Changes(new=new)


class Drop(Step):
    def apply(self, X):
        return Changes(removed=self.columns)


STEPS = {
    'impute': Impute,
    'indicate_missing': IndicateMissing,
    'cap_outliers': CapOutliers,
    'onehot': OneHot,
    'ordinal': Ordinal,
    'scale': Scale,
    'log': Log,
    'sqrt': Sqrt,
    'bin': Bin,
    'polynomial': Polynomial,
    'ratio': Ratio,
    'aggregate': Aggregate,
    'datetime': Datetime,
    'flag': Flag,
    'drop': Drop,
}


def build_step(spec: Any) -> Step:
    """Create a step from (name, columns) or (name, columns, options)."""
    if not isinstance(spec, (tuple, list)) or len(spec) not in (2, 3):
        raise ValidationError(f"Each step must be (name, columns) or (name, columns, options), got {spec!r}")
    name, columns = spec[0], spec[1]
    options = spec[2] if len(spec) == 3 else {}
    if not isinstance(name, str) or name not in STEPS:
        raise ValidationError(f"Unknown step '{name}'. Valid steps: {list(STEPS)}")
    if not isinstance(options, dict):
        raise ValidationError(f"Options for step '{name}' must be a dictionary, got {type(options).__name__}")
    valid = [option for option in inspect.signature(STEPS[name]).parameters if option != 'columns']
    unknown = [option for option in options if option not in valid]
    if unknown:
        raise ValidationError(f"Unknown options {unknown} for step '{name}'. Valid options: {valid}")
    # Copied, so that changing the caller's lists later can't change a fitted step
    return STEPS[name](copy.deepcopy(columns), **copy.deepcopy(options))
