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
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ._operations import (
    DATETIME_PARTS,
    SCALERS,
    aggregation_name,
    iqr_limits,
    log_offset,
    missing_indicator,
    zscore_limits,
)
from .constants import (
    AGGREGATIONS,
    BINNING_STRATEGIES,
    FEATURES_TO_KEEP,
    HIGH_CORRELATION,
    IQR_MULTIPLIER,
    MAX_NUMERIC_CLASSES,
    MISSING_INDICATOR_SUFFIX,
    OUTLIER_METHODS,
    POLYNOMIAL_DEGREE,
    RANDOM_STATE,
    RATIO_EPSILON,
    SELECTION_METHODS,
    TASK_OPTIONS,
    TEXT_OPERATIONS,
    ZSCORE_THRESHOLD,
)
from .exceptions import (
    ConstantColumnError,
    DataTypeError,
    InvalidMethodError,
    InvalidStrategyError,
    ValidationError,
)
from .feature_engineering import FeatureEngineer, flag_values
from .feature_selection import FeatureSelector
from .preprocessing import DataPreprocessor
from .utils import get_numeric_columns, get_string_columns, require_finite, require_list, require_single_values

logger = logging.getLogger(__name__)

# Names that can replace a list of columns. The columns are looked up in training
COLUMN_GROUPS = {
    'numeric': get_numeric_columns,
    'text': get_string_columns,
    'datetime': lambda X: [column for column in X.columns if pd.api.types.is_datetime64_any_dtype(X[column])],
    'all': lambda X: list(X.columns),
}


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
        # True and False become objects as soon as one of them is missing
        values = pd.Series([np.nan if pd.isna(value) else float(value) if isinstance(value, (bool, np.bool_)) else value
                            for value in values], index=X.index)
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
    require_finite(values, column, advice="Replace them, or limit them with an earlier 'cap_outliers' step "
                                          "that uses method='iqr'.")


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
    require_single_values(values, values.name)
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
        require_list('columns', columns)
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

    def fit_apply(self, X: pd.DataFrame, y: Any) -> Changes:
        """
        Learn from training data and return the changes to make to it.

        Only steps that learn from the target override this.
        """
        self.fit(X)
        return self.apply(X)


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
            self.dtypes[column] = float if numeric else self._filled_dtype(X[column], value)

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

    @classmethod
    def _filled_dtype(cls, values: pd.Series, value: Any) -> Any:
        filled = cls._fill(values, value)
        if isinstance(filled.dtype, pd.CategoricalDtype) and value not in filled.cat.categories:
            filled = filled.cat.add_categories([value])  # nothing was missing in training
        return filled.dtype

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
    def __init__(self, columns: List[str], suffix: str = MISSING_INDICATOR_SUFFIX):
        super().__init__(columns)
        self.suffix = suffix

    def apply(self, X):
        return Changes(new={f"{column}{self.suffix}": missing_indicator(X[column]) for column in self.columns})


class CapOutliers(Step):
    def __init__(self, columns: List[str], method: str = 'iqr', multiplier: float = IQR_MULTIPLIER,
                 threshold: float = ZSCORE_THRESHOLD):
        super().__init__(columns)
        _check_choice(method, OUTLIER_METHODS)
        _check_positive('multiplier', multiplier)
        _check_positive('threshold', threshold)
        self.method, self.multiplier, self.threshold = method, multiplier, threshold

    def fit(self, X):
        self.limits = {}
        for column in self.columns:
            if self.method == 'iqr':
                _require_values(X, column)
                values = _floats(X, column)  # quartiles can cope with a few infinite values
                low, high, spread = iqr_limits(values, self.multiplier)
                if not np.isfinite(spread):
                    _require_finite(values, column)
            else:
                low, high, spread = zscore_limits(_known_floats(X, column), self.threshold)
            if spread > 0:
                self.limits[column] = (low, high)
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


class GroupRare(Step):
    def __init__(self, columns: List[str], min_share: float = 0.01, other: str = 'other'):
        super().__init__(columns)
        _check_positive('min_share', min_share)
        if min_share > 1:
            raise ValidationError(f"min_share is a share of the rows, so it can't be above 1, got {min_share}")
        if not isinstance(other, str):
            raise ValidationError(f"other must be text, got {other!r}")
        self.min_share, self.other = min_share, other

    def fit(self, X):
        self.kept = {}
        for column in self.columns:
            _require_values(X, column)
            counts = X[column].astype(object).value_counts()
            self.kept[column] = list(counts.index[counts / counts.sum() >= self.min_share])
            if not self.kept[column]:
                logger.warning(f"Every category in column '{column}' is rarer than {self.min_share:.1%}, so all of "
                               f"them become '{self.other}'")

    def apply(self, X):
        replaced = {}
        for column, kept in self.kept.items():
            values = X[column].astype(object)
            replaced[column] = values.mask(_positions(values, kept) == -1, self.other)
        return Changes(replaced=replaced)


class CleanText(Step):
    def __init__(self, columns: List[str], operations: Optional[List[str]] = None):
        super().__init__(columns)
        self.operations = ['strip', 'lower'] if operations is None else operations
        _check_list('operations', self.operations)
        for operation in self.operations:
            _check_choice(operation, TEXT_OPERATIONS)

    def fit(self, X):
        for column in self.columns:
            if not get_string_columns(X, [column]) and X[column].notna().any():
                raise DataTypeError(column, 'text', str(X[column].dtype))

    def apply(self, X):
        text = [column for column in self.columns if X[column].notna().any()]
        if not text:
            return Changes()
        result = DataPreprocessor(X[text]).clean_string_columns(text, self.operations)
        return Changes(replaced={column: result[column] for column in text})


class Select(Step):
    """
    Keep the most useful of its columns. Other columns are left alone.

    'variance' and 'correlation' only judge numeric columns, and keep the rest.
    'importance' judges every column, and drops those that can't be scored.
    """

    def __init__(self, columns: List[str], method: str = 'importance', k: int = FEATURES_TO_KEEP,
                 threshold: Optional[float] = None, task: str = 'auto', random_state: Optional[int] = RANDOM_STATE):
        super().__init__(columns)
        _check_choice(method, SELECTION_METHODS)
        _check_choice(task, TASK_OPTIONS)
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
            raise ValidationError(f"k must be a whole number from 1 up, got {k!r}")
        if threshold is None:
            threshold = HIGH_CORRELATION if method == 'correlation' else 0.0
        if not isinstance(threshold, Number) or not threshold >= 0:
            raise ValidationError(f"threshold must be a number from 0 up, got {threshold!r}")
        self.method, self.k, self.threshold = method, k, threshold
        self.task, self.random_state = task, random_state

    def fit_apply(self, X, y):
        numeric = get_numeric_columns(X, self.columns)
        for column in numeric:
            _require_finite(X[column], column)
        judged = self.columns if self.method == 'importance' else numeric
        kept = self._select(X[judged].reset_index(drop=True), X, y) if judged else []
        self.removed = [column for column in judged if column not in kept]
        logger.info(f"Selected {len(self.columns) - len(self.removed)} of {len(self.columns)} columns "
                    f"by {self.method}")
        return self.apply(X)

    def _select(self, features: pd.DataFrame, X: pd.DataFrame, y: Any) -> List[str]:
        if self.method == 'variance':
            return FeatureSelector(features).select_by_variance(self.threshold)
        if self.method == 'correlation' and y is None:
            return FeatureSelector(features).select_by_correlation(self.threshold)

        target = _checked_target(X, y, 'select')
        task = self._detect_task(target) if self.task == 'auto' else self.task
        name = 'target'
        while name in features.columns:
            name += '_'
        selector = FeatureSelector(features.assign(**{name: target}), target_column=name)
        if self.method == 'correlation':
            return selector.select_by_correlation(self.threshold, task=task)
        return selector.select_by_importance(self.k, task, random_state=self.random_state, include_categorical=True)

    @staticmethod
    def _detect_task(target: pd.Series) -> str:
        if not pd.api.types.is_numeric_dtype(target) or pd.api.types.is_bool_dtype(target):
            return 'classification'
        is_code = target.nunique() <= MAX_NUMERIC_CLASSES and (target % 1 == 0).all()
        return 'classification' if is_code else 'regression'

    def apply(self, X):
        return Changes(removed=self.removed)


def _checked_target(X: pd.DataFrame, y: Any, step: str) -> pd.Series:
    """Return the target as a Series in the order of the rows of X, or raise if that isn't certain."""
    if y is None:
        raise ValidationError(f"'{step}' needs the target. Pass it as y: fit_transform(X, y)")
    if np.ndim(y) != 1:
        raise ValidationError(f"The target must be one column, got {np.ndim(y)} dimensions")
    if len(y) != len(X):
        raise ValidationError(f"The target has {len(y)} rows, but X has {len(X)}")
    if isinstance(y, pd.Series) and X.index.is_unique and not y.index.equals(X.index) \
            and y.index.is_unique and y.index.isin(X.index).all():
        raise ValidationError("The target has the same index as X in a different order. Use y.loc[X.index]")
    target = pd.Series(y).reset_index(drop=True)
    if target.isna().any():
        raise ValidationError(f"The target is missing in {int(target.isna().sum())} row(s). Remove them first")
    return target


class TargetEncode(Step):
    """
    Replace each category with the average target of its training rows.

    A row's own target must not be part of its value, or a model would learn to
    trust the leak. Training rows are therefore split into folds, and each is
    encoded from the other folds. New rows use all of the training data.

    Averages are pulled towards the overall average, as if every category had
    `smoothing` more rows with exactly that value.
    """

    def __init__(self, columns: List[str], smoothing: float = 10.0, folds: int = 5, task: str = 'auto',
                 random_state: Optional[int] = RANDOM_STATE):
        super().__init__(columns)
        if not isinstance(smoothing, Number) or not 0 <= smoothing < np.inf:
            raise ValidationError(f"smoothing must be a number from 0 up, got {smoothing!r}")
        if not isinstance(folds, (int, np.integer)) or isinstance(folds, bool) or folds < 2:
            raise ValidationError(f"folds must be a whole number from 2 up, got {folds!r}")
        _check_choice(task, TASK_OPTIONS)
        self.smoothing, self.folds, self.task, self.random_state = smoothing, folds, task, random_state

    def fit_apply(self, X, y):
        targets = self._targets(X, y)  # one column of numbers per output
        self.overall = targets.mean(axis=0)
        self.categories, self.averages = {}, {}
        folds = self._assign_folds(targets)

        encoded = {}
        for column in self.columns:
            self.categories[column] = _categories(X[column])
            groups = self._groups(X[column], self.categories[column])
            n_groups = len(self.categories[column]) + 1
            self.averages[column] = self._average(groups, targets, n_groups)
            encoded[column] = np.empty(targets.shape)
            for fold in range(self.folds):
                held_out = folds == fold
                averages = self._average(groups[~held_out], targets[~held_out], n_groups)
                encoded[column][held_out] = averages[groups[held_out]]
        return self._changes(encoded)

    def apply(self, X):
        encoded = {}
        for column, categories in self.categories.items():
            positions = _positions(X[column], categories)
            _warn_unknown(X[column], positions, "They are encoded as the overall average.")
            encoded[column] = self.averages[column][self._groups(X[column], categories)]
            encoded[column][positions == -1] = self.overall
        return self._changes(encoded)

    @staticmethod
    def _groups(values: pd.Series, categories: List[Any]) -> np.ndarray:
        """Return each row's category number. Missing values are the last category."""
        positions = _positions(values, categories)
        return np.where(positions == -2, len(categories), positions)

    def _average(self, groups: np.ndarray, targets: np.ndarray, n_groups: int) -> np.ndarray:
        counts = np.bincount(groups, minlength=n_groups)[:, None] + self.smoothing
        sums = np.column_stack([np.bincount(groups, weights=target, minlength=n_groups) for target in targets.T])
        # The overall average is the same for every fold. One per fold would tell
        # a model which fold a row is in, and so something about its target.
        with np.errstate(invalid='ignore'):
            averages = (sums + self.smoothing * self.overall) / counts
        return np.where(counts > 0, averages, self.overall)

    def _assign_folds(self, targets: np.ndarray) -> np.ndarray:
        """Split rows into folds at random, with the classes spread evenly."""
        order = np.random.RandomState(self.random_state).permutation(len(targets))
        if self.classes is not None:
            order = order[np.lexsort(targets[order].T)]  # keeps the random order within a class
        folds = np.empty(len(targets), dtype=int)
        folds[order] = np.arange(len(targets)) % self.folds
        return folds

    def _changes(self, encoded: Dict[str, np.ndarray]) -> Changes:
        new = {}
        for column, values in encoded.items():
            names = [f"{column}_target"]
            if values.shape[1] > 1:
                names = [f"{column}_target_{name}" for name in self.classes]
            for i, name in enumerate(names):
                if name in new:
                    raise ValidationError(f"Step would create column '{name}' twice")
                new[name] = values[:, i]
        return Changes(new=new, removed=self.columns)

    def _targets(self, X: pd.DataFrame, y: Any) -> np.ndarray:
        """Return the target as numbers: itself, 0 and 1 for two classes, or a column per class."""
        target = _checked_target(X, y, 'target_encode')

        numeric = pd.api.types.is_numeric_dtype(target) and not pd.api.types.is_bool_dtype(target)
        if self.task == 'regression' and not numeric:
            raise ValidationError(f"task='regression' needs a target of numbers, got {target.dtype}")
        self.classes = None
        distinct = target.nunique()
        if numeric and (self.task == 'regression' or (self.task == 'auto' and distinct != 2)):
            numbers = target.to_numpy(dtype=float)
            if not np.isfinite(numbers).all():
                raise ValidationError("The target contains infinite values")
            if self.task == 'auto' and 2 < distinct <= MAX_NUMERIC_CLASSES and (numbers % 1 == 0).all():
                logger.warning(f"The target has {distinct} distinct whole numbers, and 'target_encode' averages them. "
                               "If they are class codes, pass task='classification'. If not, pass task='regression'.")
            return numbers[:, None]

        if distinct < 2:
            raise ValidationError("The target needs at least two classes")
        self.classes = _categories(target.astype(object))
        positions = _positions(target, self.classes)
        if distinct == 2:
            return positions[:, None].astype(float)
        return np.eye(distinct)[positions]


class Scale(Step):
    def __init__(self, columns: List[str], method: str = 'standard'):
        super().__init__(columns)
        _check_choice(method, list(SCALERS))
        self.method = method

    def fit(self, X):
        values = np.column_stack([_known_floats(X, column) for column in self.columns])
        self.scaler = SCALERS[self.method]().fit(values)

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
            self.offsets[column] = log_offset(_known_floats(X, column).min())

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
        _check_choice(strategy, BINNING_STRATEGIES, InvalidStrategyError)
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
    def __init__(self, columns: List[str], degree: int = POLYNOMIAL_DEGREE, interaction_only: bool = False):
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
    def __init__(self, columns: List[str], name: Optional[str] = None, epsilon: float = RATIO_EPSILON):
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
        if group_by is None or hasattr(group_by, '__len__') and len(group_by) == 0:
            raise ValidationError("'aggregate' needs group_by, the column or columns to group rows by")
        self.group_by = list(group_by) if pd.api.types.is_list_like(group_by) else [group_by]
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
                name = aggregation_name(column, self.group_by, func)
                self.statistics[name] = grouped.agg(func).reindex(range(len(self.groups))).to_numpy(dtype=float)

    def apply(self, X):
        keys = self._keys(X)
        positions = _positions(keys, self.groups)
        _warn_unknown(keys, positions, "Their group statistics are missing.")
        return Changes(new={name: np.where(positions >= 0, values[positions], np.nan)
                            for name, values in self.statistics.items()})


class Datetime(Step):
    def __init__(self, columns: List[str], features: Optional[List[str]] = None, format: Optional[str] = None,
                 cyclical: bool = False):
        super().__init__(columns)
        if features is not None:
            _check_list('features', features)
        for feature in features or []:
            _check_choice(feature, list(DATETIME_PARTS))
        self.features, self.format, self.cyclical = features, format, cyclical

    def apply(self, X):
        new, replaced = {}, {}
        for column in self.columns:
            dates = pd.DataFrame({column: self._dates(X[column])})
            result = FeatureEngineer(dates).create_datetime_features(
                column, self.features, cyclical=self.cyclical)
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
            values = X[column]
            if callable(self.condition) and values.isna().all():  # None would fail comparisons that NaN allows
                values = pd.Series(np.nan, index=X.index)
            new[self.flag_name or f"{column}_flag"] = flag_values(values, self.condition)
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
    'group_rare': GroupRare,
    'clean_text': CleanText,
    'select': Select,
    'target_encode': TargetEncode,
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


def step_parameters(steps: Any) -> Dict[str, 'StepParameters']:
    """
    Return every step's options, with defaults for those not given, by the step's key.

    The key is the step's name. A second 'scale' step has the key 'scale_2'.
    Invalid steps are left out, because fit() reports them.
    """
    parameters, seen = {}, Counter()
    for i, spec in enumerate(steps if isinstance(steps, list) else []):
        try:
            name, _, options = read_spec(spec)
        except ValidationError:
            continue
        seen[name] += 1
        key = name if seen[name] == 1 else f"{name}_{seen[name]}"
        defaults = {option: parameter.default for option, parameter in _options(name).items()
                    if parameter.default is not _REQUIRED}
        parameters[key] = StepParameters(i, {**defaults, **options})
    return parameters


class StepParameters(NamedTuple):
    position: int
    options: Dict[str, Any]


def option_names(spec: Any) -> List[str]:
    """Return the names of the options that a step accepts."""
    return list(_options(spec[0]))


def _options(name: str) -> Dict[str, inspect.Parameter]:
    parameters = inspect.signature(STEPS[name]).parameters
    return {option: parameter for option, parameter in parameters.items() if option != 'columns'}


def read_spec(spec: Any) -> Tuple[str, Any, Dict[str, Any]]:
    """Return the name, columns and options of (name, columns) or (name, columns, options), or raise."""
    if not isinstance(spec, (tuple, list)) or len(spec) not in (2, 3):
        raise ValidationError(f"Each step must be (name, columns) or (name, columns, options), got {spec!r}")
    name, columns = spec[0], spec[1]
    options = spec[2] if len(spec) == 3 else {}
    if not isinstance(name, str) or name not in STEPS:
        raise ValidationError(f"Unknown step '{name}'. Valid steps: {list(STEPS)}")
    if not isinstance(options, dict):
        raise ValidationError(f"Options for step '{name}' must be a dictionary, got {type(options).__name__}")
    valid = list(_options(name))
    unknown = [option for option in options if option not in valid]
    if unknown:
        raise ValidationError(f"Unknown options {unknown} for step '{name}'. Valid options: {valid}")
    if isinstance(columns, str) and columns not in COLUMN_GROUPS:
        raise TypeError(f"columns must be a list, or one of {list(COLUMN_GROUPS)}, got '{columns}'")
    return name, columns, options


def uses_group(spec: Any) -> bool:
    """Check whether a step names a group of columns, which is only known once the data is."""
    return isinstance(read_spec(spec)[1], str)


def build_step(spec: Any, X: Optional[pd.DataFrame] = None) -> Optional[Step]:
    """Create a step. For a column group, look its columns up in X, and return None if there are none."""
    name, columns, options = read_spec(spec)
    if isinstance(columns, str):
        group, columns = columns, COLUMN_GROUPS[columns](X)
        if not columns:
            logger.warning(f"Skipping step '{name}', because there are no '{group}' columns")
            return None
    # Copied, so that changing the caller's lists later can't change a fitted step
    return STEPS[name](copy.deepcopy(columns), **copy.deepcopy(options))
