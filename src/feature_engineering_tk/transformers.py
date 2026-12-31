"""
Operations on DataFrames that learn from training data and apply the same values to new data.

Each is a scikit-learn transformer, so it works alone, in scikit-learn's Pipeline
and in FeaturePipeline. FeatureEngineer uses the same classes.
"""

import copy
import logging
from collections import Counter
from numbers import Number
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone

from ._columns import (
    common_float_dtype,
    holds_text,
    is_category,
    is_date,
    is_float,
    is_integer,
    is_numeric,
    is_object,
    require_floats,
    to_dense,
    with_fractions,
)
from ._operations import (
    SCALERS,
    aggregation_name,
    assign_folds,
    iqr_limits,
    log_offset,
    missing_indicator,
    zscore_limits,
)
from .constants import (
    AGGREGATIONS,
    BINNING_STRATEGIES,
    IQR_MULTIPLIER,
    MAX_DESCRIPTION,
    MAX_NUMERIC_CLASSES,
    MISSING_INDICATOR_SUFFIX,
    OUTLIER_METHODS,
    RANDOM_STATE,
    SMALLEST_SPREAD,
    TASK_OPTIONS,
    ZSCORE_THRESHOLD,
)
from .exceptions import (
    ColumnNotFoundError,
    ConstantColumnError,
    DataTypeError,
    EmptyDataFrameError,
    InvalidMethodError,
    InvalidStrategyError,
    TransformerNotFittedError,
    ValidationError,
)
from .utils import (
    get_numeric_columns,
    get_string_columns,
    require_finite,
    require_list,
    require_single_values,
    require_unique_names,
)

logger = logging.getLogger(__name__)

# Names that can replace a list of columns. The columns are looked up in training
COLUMN_GROUPS = {
    'numeric': get_numeric_columns,
    'text': get_string_columns,
    'datetime': lambda X: [column for column in X.columns if is_date(X[column])],
    'all': lambda X: list(X.columns),
}


class Changes(NamedTuple):
    """What an operation does to a DataFrame."""

    new: Dict[str, Any] = {}
    replaced: Dict[str, Any] = {}
    removed: List[str] = []


def apply_changes(changes: Changes, X: pd.DataFrame) -> pd.DataFrame:
    """Return a new DataFrame with the changes made. New columns go at the end."""
    kept = X.drop(columns=changes.removed)
    taken = [name for name in changes.new if name in kept.columns]
    if taken:
        raise ValidationError(f"A step would create columns that already exist: {taken}")
    for column, values in changes.replaced.items():
        kept[column] = values
    if len(changes.replaced) > 1:
        kept = kept.copy()  # joins the columns in memory again, which later steps need to be fast
    if not changes.new:
        return kept
    return pd.concat([kept, pd.DataFrame(changes.new, index=X.index)], axis=1)


def require_columns(X: pd.DataFrame, columns: List[str]) -> None:
    """Raise ColumnNotFoundError if a column is missing."""
    for column in columns:
        if column not in X.columns:
            raise ColumnNotFoundError(column, list(X.columns))


def check_columns(columns: Any) -> None:
    """Raise an error unless columns is a list of one or more different names."""
    require_list('columns', columns)
    if not columns:
        raise ValidationError("A step needs at least one column")
    repeated = [column for column, count in Counter(columns).items() if count > 1]
    if repeated:
        raise ValidationError(f"Columns listed more than once in a step: {repeated}")


def check_choice(value: Any, choices: List[str], error=InvalidMethodError) -> None:
    """Raise an error if a value is not one of the choices."""
    if value not in choices:
        raise error(value, choices)


def require_values(X: pd.DataFrame, column: str) -> None:
    """Raise ValidationError if every value of a column is missing."""
    if X[column].isna().all():
        raise ValidationError(f"Column '{column}' has no values to learn from")


def reject_infinite(values: pd.Series, column: str) -> None:
    """Raise InfiniteValuesError if a column has infinite values, with advice on limiting them."""
    require_finite(values, column, advice="Replace them, or limit them first with handle_outliers() or a "
                                          "'cap_outliers' step, which can cope with them if method='iqr'.")


def known_floats(X: pd.DataFrame, column: str) -> pd.Series:
    """Return a numeric column as floats, requiring values that can be learned from."""
    require_values(X, column)
    values = require_floats(X[column])
    reject_infinite(values, column)
    return values


def category_positions(values: pd.Series, categories: List[Any]) -> np.ndarray:
    """
    Return each value's position in categories: -1 if unknown, -2 if missing.

    Values are compared with ==, not as text, so that 1 and 1.0 match. Integers
    become floats in pandas as soon as one value is missing.
    """
    lookup = {category: i for i, category in enumerate(categories)}
    missing = values.isna().to_numpy()
    return np.array([-2 if is_missing else lookup.get(value, -1)
                     for value, is_missing in zip(values.astype(object), missing)], dtype=int)


def warn_unknown(values: pd.Series, positions: np.ndarray, result: str) -> None:
    """Warn about values that weren't in the training data, and say what happens to them."""
    unknown = positions == -1
    if unknown.any():
        examples = list(pd.unique(values[unknown].astype(object)))[:5]
        logger.warning(f"Column '{values.name}' has {int(unknown.sum())} row(s) with values "
                       f"not seen in training, such as {examples}. {result}")


def category_groups(values: pd.Series, categories: List[Any]) -> np.ndarray:
    """Return each row's category number. Missing values are one more category, the last, and unknown ones are -1."""
    positions = category_positions(values, categories)
    return np.where(positions == -2, len(categories), positions)


def distinct_values(values: pd.Series) -> List[Any]:
    """Return the distinct values in the order pd.get_dummies() uses."""
    require_single_values(values, values.name)
    return list(pd.Categorical(values).categories)


def check_whole_number(name: str, value: Any, lowest: int) -> None:
    """Raise ValidationError unless a value is a whole number that isn't too low."""
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < lowest:
        raise ValidationError(f"{name} must be a whole number from {lowest} up, got {value!r}")


def check_positive(name: str, value: Any) -> None:
    """Raise ValidationError unless a value is a positive number."""
    if not isinstance(value, Number) or not value > 0:
        raise ValidationError(f"{name} must be a positive number, got {value!r}")


def check_list(name: str, value: Any) -> None:
    """Raise ValidationError unless a value is a list."""
    if not isinstance(value, list):
        raise ValidationError(f"{name} must be a list, got {type(value).__name__}")


def check_keys(option: str, mapping: Optional[Dict[str, Any]], columns: List[str]) -> Dict[str, Any]:
    """Return a dictionary by column, or raise ValidationError if it names other columns."""
    if mapping is None:
        return {}
    if not isinstance(mapping, dict):
        raise ValidationError(f"{option} must be a dictionary of column names, got {type(mapping).__name__}")
    unknown = [key for key in mapping if key not in columns]
    if unknown:
        raise ValidationError(f"{option} names columns that this step doesn't use: {unknown}")
    return mapping


def checked_target(X: pd.DataFrame, y: Any, step: str) -> pd.Series:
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


def list_group_columns(group_by: Union[str, List[str]]) -> List[str]:
    """Return the names of the columns that define the groups."""
    return list(group_by) if pd.api.types.is_list_like(group_by) else [group_by]


def group_keys(X: pd.DataFrame, group_by: Union[str, List[str]]) -> pd.Series:
    """Return one tuple per row, or None where part of the group is missing."""
    columns = list_group_columns(group_by)
    keys = list(zip(*[X[column].astype(object) for column in columns]))
    missing = X[columns].isna().any(axis=1)
    return pd.Series([None if m else key for key, m in zip(keys, missing)],
                     index=X.index, dtype=object, name=', '.join(map(str, columns)))


def learn_groups(X: pd.DataFrame, group_by: Union[str, List[str]]) -> Tuple[List[Tuple], np.ndarray]:
    """Return the groups in training data, and the position of each row's group. It is negative without a group."""
    require_columns(X, list_group_columns(group_by))
    keys = group_keys(X, group_by)
    groups = list(dict.fromkeys(keys.dropna()))
    if not groups:
        raise ValidationError(f"No row has a value in every group_by column: {list_group_columns(group_by)}")
    return groups, category_positions(keys, groups)


def aggregate_groups(values: pd.Series, positions: np.ndarray, func: str, n_groups: int) -> np.ndarray:
    """Return a statistic of each group, with NaN where it has no values."""
    known = positions >= 0
    return values[known].groupby(positions[known]).agg(func).reindex(range(n_groups)).to_numpy(dtype=float)


def format_value(value: Any) -> str:
    """Return a value as short text."""
    if isinstance(value, Number) and not isinstance(value, bool):
        return f"{value:,.0f}" if 1e4 <= abs(value) < 1e12 else f"{value:.4g}"
    return str(value)


def format_values(values: Any) -> str:
    """Return the first values as one line of text."""
    return ', '.join(format_value(value) for value in list(values)[:MAX_DESCRIPTION])


def describe_categories(categories: List[Any]) -> str:
    """Return the number of categories and the first ones."""
    return f"{len(categories)} categories: {format_values(categories)}"


def installed_versions() -> Dict[str, str]:
    """Return the versions of the libraries that a saved transformer depends on."""
    from . import __version__
    return {'feature-engineering-tk': __version__, 'pandas': pd.__version__, 'numpy': np.__version__,
            'scikit-learn': sklearn.__version__, 'scipy': scipy.__version__}


class DataFrameTransformer(TransformerMixin, BaseEstimator):
    """
    Base class: a scikit-learn transformer from DataFrame to DataFrame.

    Subclasses implement _learn(), which returns the training data transformed, and
    _run(), which transforms new data. _learn() must only set attributes once
    everything has worked, so that a failed fit keeps the earlier one.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> 'DataFrameTransformer':
        """
        Learn from training data.

        Args:
            X: Training features, without the target
            y: The target, which only target encoding and feature selection use

        Returns:
            Self

        Raises:
            TypeError: If X is not a DataFrame
            ValidationError: If an option is invalid, or the data can't be learned from
        """
        self._fit(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        """
        Learn from training data and return it transformed.

        Args:
            X: Training features, without the target
            y: The target, which only target encoding and feature selection use

        Returns:
            Transformed DataFrame. Except for target encoding, it is the same as fit(X).transform(X)
        """
        return self._fit(X, y)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply what was learned to data.

        Args:
            X: Data with at least the columns seen in fit, in any order

        Returns:
            DataFrame with the same columns for every call, and one row per input row

        Raises:
            TransformerNotFittedError: If fit has not been called
            ColumnNotFoundError: If a column seen in fit is missing
        """
        self._check_fitted()
        self._check_dataframe(X)
        expected = list(self.feature_names_in_)
        require_columns(X, expected)
        extra = [column for column in X.columns if column not in set(expected)]
        if extra:
            logger.warning(f"Columns not seen in training are left out: {extra}")
        return self._run(X[expected]).copy()

    def get_feature_names_out(self, input_features: Optional[Any] = None) -> np.ndarray:
        """
        Get the names of the columns that transform returns.

        Args:
            input_features: Ignored, accepted for scikit-learn

        Returns:
            Array of column names

        Raises:
            TransformerNotFittedError: If fit has not been called
        """
        self._check_fitted()
        return self.feature_names_out_.copy()

    def describe(self) -> pd.DataFrame:
        """
        List what was learned from the training data, in words.

        Returns:
            DataFrame with one row per column of each step: 'step', 'column' and 'learned'

        Raises:
            TransformerNotFittedError: If fit has not been called

        Example:
            >>> pipe.describe()
        """
        self._check_fitted()
        rows = [(step, column, text if len(text) <= MAX_DESCRIPTION else text[:MAX_DESCRIPTION] + '...')
                for step, column, text in self._describe_all()]
        return pd.DataFrame(rows, columns=['step', 'column', 'learned'])

    def _describe_all(self) -> List[Tuple[str, Any, str]]:
        """Return the rows of describe()."""
        raise NotImplementedError

    def __setstate__(self, state: Dict[str, Any]) -> None:
        super().__setstate__(state)
        installed = installed_versions()
        changed = [f"{name} {version}, not {installed[name]}"
                   for name, version in getattr(self, 'versions_', {}).items() if version != installed[name]]
        if changed:
            logger.warning(f"This {type(self).__name__} was saved with {'; '.join(changed)}. Its results could differ. "
                           "Fit it again with the installed versions if you can.")

    def _fit(self, X: pd.DataFrame, y: Any) -> pd.DataFrame:
        self._check_dataframe(X)
        if X.empty:
            raise EmptyDataFrameError(f"Cannot fit {type(self).__name__} on an empty DataFrame")
        result = self._learn(X, y)
        self.versions_ = installed_versions()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.feature_names_out_ = np.asarray(result.columns, dtype=object)
        return result.copy()

    def _check_fitted(self) -> None:
        if not hasattr(self, 'feature_names_out_'):
            raise TransformerNotFittedError(type(self).__name__)

    @staticmethod
    def _check_dataframe(X: Any) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X must be a pandas DataFrame, got {type(X).__name__}. If it comes from another "
                            "scikit-learn transformer, call set_output(transform='pandas') on that one.")
        require_unique_names(X)


class Operation(DataFrameTransformer):
    """
    Base class: one operation on some of the columns.

    As scikit-learn requires, __init__ only stores the options and fit() checks
    them. Subclasses implement _fit_columns() and _changes(). What they learn has a
    name that ends with an underscore.
    """

    def __init__(self, columns: Union[str, List[str]]):
        self.columns = columns

    def _check_options(self) -> None:
        """Raise an error if an option is invalid. FeaturePipeline calls this for every step before any runs."""

    def _check_columns(self, columns: List[str]) -> None:
        """Raise an error if an option doesn't suit the columns. Called like _check_options(), once they are known."""

    def _fit_columns(self, X: pd.DataFrame, columns: List[str]) -> None:
        """Learn from training data."""

    def _fit_changes(self, X: pd.DataFrame, columns: List[str], y: Any) -> Changes:
        """
        Learn from training data and return the changes to make to it.

        Only operations that learn from the target override this.
        """
        self._fit_columns(X, columns)
        return self._changes(X)

    def _changes(self, X: pd.DataFrame) -> Changes:
        """Return the changes to make to the columns in self.columns_, using only what _fit_columns() learned."""
        raise NotImplementedError

    def _describe(self, column: str) -> str:
        """Say what was learned from a column."""
        return 'Nothing to learn'

    def _describe_all(self):
        return [(type(self).__name__, column, self._describe(column)) for column in self.columns_]

    def _learn(self, X: pd.DataFrame, y: Any) -> pd.DataFrame:
        self._check_options()
        fitted = copy.copy(self)  # an error halfway must not change what an earlier fit learned
        fitted.columns_ = self._find_columns(X)
        if fitted.columns_:
            fitted._check_columns(fitted.columns_)
            X = apply_changes(fitted._fit_changes(X, fitted.columns_, y), X)
        vars(self).update(vars(fitted))
        return X

    def _run(self, X: pd.DataFrame) -> pd.DataFrame:
        return apply_changes(self._changes(X), X) if self.columns_ else X

    def _find_columns(self, X: pd.DataFrame) -> List[str]:
        if isinstance(self.columns, str) and self.columns in COLUMN_GROUPS:
            found = COLUMN_GROUPS[self.columns](X)
            if not found:
                logger.warning(f"{type(self).__name__} changes nothing, because there are no '{self.columns}' columns")
            return found
        check_columns(self.columns)
        require_columns(X, self.columns)
        return list(self.columns)


class GroupedOperation(Operation):
    """Base class: an operation with an option `groups`, a column whose equal values mark rows that belong together."""

    def _find_columns(self, X):
        found = super()._find_columns(X)
        if self.groups is None:
            return found
        require_columns(X, [self.groups])
        if self.groups in found and not isinstance(self.columns, str):
            raise ValidationError(f"Column '{self.groups}' can't be one of the columns and define the groups")
        return [column for column in found if column != self.groups]


def is_number(value: Any) -> bool:
    """Check whether a single value is a number, or True or False."""
    return isinstance(value, (Number, np.bool_))


def compute_fill_value(values: pd.Series, column: str, strategy: str) -> Any:
    """Return the 'mean', 'median' or 'mode' of a column, to fill its missing values with."""
    if strategy != 'mode':
        return getattr(known_floats(pd.DataFrame({column: values}), column), strategy)()
    require_single_values(values, column)
    modes = to_dense(values).mode()
    if len(modes) > 1:
        logger.warning(f"Column '{column}' has {len(modes)} modes. Using first mode: {modes.iloc[0]}")
    return modes.iloc[0]


def fill_missing(values: pd.Series, value: Any) -> pd.Series:
    """Return a column with missing values replaced. Its type only changes if it can't hold the value."""
    missing = values.isna()
    if not missing.any():
        return values
    values = to_dense(values)
    if is_category(values):
        if value not in values.cat.categories:
            values = values.cat.add_categories([value])
    elif is_integer(values) and is_number(value) and value % 1 != 0:
        values = with_fractions(values)
    if is_object(values):  # fillna() would guess a new type in some versions of pandas
        values = values.copy()
        values[missing] = value
        return values
    return values.fillna(value)


class Impute(Operation):
    """
    Fill missing values.

    Columns of numbers become floats, so that new data always has the same type.

    Args:
        columns: The columns to fill, or a group such as 'numeric'
        strategy: 'median', 'mean', 'mode' (the most common value) or 'fill_value'
        fill_value: The value to use with strategy='fill_value'
        group_by: The column or columns that define groups. Each group then gets its own median
            or mean. New groups, and those without any values, get the one of all rows

    Attributes:
        values_: What each column is filled with
        groups_: The groups, as one tuple of values each
        group_values_: What each column is filled with by group, in the order of groups_

    Example:
        >>> impute = Impute(['age'], strategy='mean').fit(X_train)
        >>> X_new = impute.transform(X_new)
    """

    def __init__(self, columns: Union[str, List[str]], strategy: str = 'median', fill_value: Any = None,
                 group_by: Union[str, List[str], None] = None):
        super().__init__(columns)
        self.strategy = strategy
        self.fill_value = fill_value
        self.group_by = group_by

    def _check_options(self) -> None:
        check_choice(self.strategy, ['mean', 'median', 'mode', 'fill_value'], InvalidStrategyError)
        if self.strategy == 'fill_value' and pd.isna(self.fill_value):
            raise ValidationError("strategy='fill_value' needs a fill_value")
        if self.group_by is not None:
            if self.strategy not in ('mean', 'median'):
                raise ValidationError(f"group_by needs strategy 'median' or 'mean', got '{self.strategy}'")
            if not list_group_columns(self.group_by):
                raise ValidationError("group_by must name at least one column")

    def _check_columns(self, columns):
        shared = [] if self.group_by is None else [c for c in list_group_columns(self.group_by) if c in columns]
        if shared:
            raise ValidationError(f"Columns can't be filled by their own groups: {shared}")

    def _fit_columns(self, X, columns):
        values, dtypes = {}, {}
        for column in columns:
            values[column] = self._value(X, column)
            if is_numeric(X[column]) or self.strategy in ('mean', 'median'):
                dtypes[column] = common_float_dtype(X[[column]])
            else:
                dtypes[column] = self._filled_dtype(X[column], values[column])
        self.values_, self.dtypes_ = values, dtypes
        if self.group_by is not None:
            self.groups_, positions = learn_groups(X, self.group_by)
            self.group_values_ = {
                column: aggregate_groups(require_floats(X[column]), positions, self.strategy, len(self.groups_))
                for column in columns}

    def _value(self, X: pd.DataFrame, column: str) -> Any:
        if self.strategy != 'fill_value':
            require_values(X, column)
            return compute_fill_value(X[column], column, self.strategy)
        if is_numeric(X[column]) and not is_number(self.fill_value):
            raise ValidationError(f"fill_value {self.fill_value!r} is not a number, but column '{column}' is numeric")
        if holds_text(X[column]) and is_number(self.fill_value):
            raise ValidationError(f"fill_value {self.fill_value!r} is a number, but column '{column}' holds text")
        return self.fill_value

    @staticmethod
    def _filled_dtype(values: pd.Series, value: Any) -> Any:
        filled = fill_missing(values, value)
        if is_category(filled) and value not in filled.cat.categories:
            filled = filled.cat.add_categories([value])  # nothing was missing in training
        return filled.dtype

    def _fill_by_group(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return X with the missing values of known groups filled."""
        keys = group_keys(X, self.group_by)
        positions = category_positions(keys, self.groups_)
        missing = X[self.columns_].isna().any(axis=1).to_numpy()
        warn_unknown(keys[missing], positions[missing], f"They get the {self.strategy} of all rows.")
        filled = {}
        for column, values in self.group_values_.items():
            numbers = require_floats(X[column])
            filled[column] = numbers.where(numbers.notna() | (positions < 0), values[positions])
        return pd.DataFrame(filled, index=X.index)

    def _describe(self, column):
        overall = f"Missing values become {format_value(self.values_[column])}"
        return overall if self.group_by is None else f"{overall}, or the {self.strategy} of the row's group ({len(self.groups_)} groups)"

    def _changes(self, X):
        replaced = {}
        if self.group_by is not None:
            X = self._fill_by_group(X)
        for column, value in self.values_.items():
            dtype = self.dtypes_[column]
            if is_float(dtype):
                replaced[column] = require_floats(X[column]).fillna(float(value)).astype(dtype)
            elif X[column].isna().all():
                # An all-missing column has lost its training dtype
                replaced[column] = pd.Series([value] * len(X), index=X.index, dtype=dtype)
            elif is_numeric(X[column]) and not is_number(value):
                raise DataTypeError(column, 'the same type as in training', str(X[column].dtype))
            else:
                replaced[column] = fill_missing(X[column], value)
        return Changes(replaced=replaced)


# What to call the numbers that each scaler learns
SCALE_LABELS = {
    'standard': [('mean_', 'mean'), ('scale_', 'standard deviation')],
    'minmax': [('data_min_', 'lowest'), ('data_max_', 'highest')],
    'robust': [('center_', 'median'), ('scale_', 'interquartile range')],
}


class Scale(Operation):
    """
    Put numeric columns on a common scale.

    Args:
        columns: The columns to scale, or 'numeric' for all numeric columns
        method: 'standard' (mean 0, standard deviation 1), 'minmax' (0 to 1) or
            'robust' (median 0, interquartile range 1)

    Attributes:
        scaler_: The fitted scikit-learn scaler

    Example:
        >>> scale = Scale(['age', 'income'], method='robust')
        >>> X_train = scale.fit_transform(X_train)
        >>> X_new = scale.transform(X_new)
    """

    def __init__(self, columns: Union[str, List[str]], method: str = 'standard'):
        super().__init__(columns)
        self.method = method

    def _check_options(self) -> None:
        check_choice(self.method, list(SCALERS))

    def _fit_columns(self, X, columns):
        dtype = common_float_dtype(X[columns])
        values = pd.DataFrame({column: known_floats(X, column) for column in columns}).astype(dtype)
        if not all(isinstance(column, str) for column in columns):
            values = values.to_numpy()  # scikit-learn only accepts names that are text
        self.scaler_, self.dtype_ = SCALERS[self.method]().fit(values), dtype

    def _describe(self, column):
        learned = [(label, getattr(self.scaler_, name)) for name, label in SCALE_LABELS[self.method]]
        i = self.columns_.index(column)
        return ', '.join(f"{label} {format_value(values[i])}" for label, values in learned).capitalize()

    def _changes(self, X):
        numbers = pd.DataFrame({column: require_floats(X[column]) for column in self.columns_})
        for column in self.columns_:
            reject_infinite(numbers[column], column)
        numbers = numbers.astype(self.dtype_)
        if len(X):  # scalers reject zero rows
            named = hasattr(self.scaler_, 'feature_names_in_')
            values = np.asarray(self.scaler_.transform(numbers if named else numbers.to_numpy()))
            numbers = pd.DataFrame(values, index=X.index, columns=self.columns_)
        return Changes(replaced={column: numbers[column] for column in self.columns_})


class ColumnFunction(Operation):
    """
    Base class: add a column with a function of each column. The original stays.

    Subclasses set name, which ends the name of the new column, and implement _calculate().
    """

    name = ''

    def _calculate(self, values: pd.Series, column: str) -> pd.Series:
        """Return the function's result, with NaN where it isn't defined."""
        raise NotImplementedError

    def _fit_columns(self, X, columns):
        self.dtypes_ = {column: common_float_dtype(X[[column]]) for column in columns}

    def _changes(self, X):
        return Changes(new={
            f"{column}_{self.name}": self._calculate(require_floats(X[column]), column).astype(self.dtypes_[column])
            for column in self.columns_})

    def _drop_invalid(self, values: pd.Series, invalid: pd.Series, column: str) -> pd.Series:
        """Replace values the function isn't defined for with NaN, and warn."""
        if invalid.any():
            logger.warning(f"Column '{column}' has {int(invalid.sum())} value(s) below the range that '{self.name}' "
                           "learned in training. The result is missing for them.")
        return values.mask(invalid)


class Log(ColumnFunction):
    """
    Add the natural logarithm of numeric columns, as '{column}_log'.

    A column with values of 0 or less in training is shifted first, so that its
    lowest value becomes 1. New values below that range have a missing result.

    Args:
        columns: The columns to use, or 'numeric' for all numeric columns

    Attributes:
        offsets_: What is added to each column first

    Example:
        >>> X_train = Log(['income']).fit_transform(X_train)
    """

    name = 'log'

    def _fit_columns(self, X, columns):
        self.offsets_ = {column: log_offset(known_floats(X, column).min()) for column in columns}
        for column, offset in self.offsets_.items():
            if offset:
                logger.info(f"Column '{column}' has values of 0 or less, so {offset} is added before the logarithm")
        super()._fit_columns(X, columns)

    def _describe(self, column):
        offset = self.offsets_[column]
        return f"{format_value(offset)} is added first" if offset else 'No shift needed'

    def _calculate(self, values, column):
        shifted = values + self.offsets_[column]
        return np.log(self._drop_invalid(shifted, shifted <= 0, column))


class Sqrt(ColumnFunction):
    """
    Add the square root of numeric columns, as '{column}_sqrt'.

    Negative values are an error in training, and have a missing result in new data.

    Args:
        columns: The columns to use, or 'numeric' for all numeric columns

    Example:
        >>> X_train = Sqrt(['income']).fit_transform(X_train)
    """

    name = 'sqrt'

    def _fit_columns(self, X, columns):
        for column in columns:
            if known_floats(X, column).min() < 0:
                raise ValidationError(f"Column '{column}' has negative values, which have no square root")
        super()._fit_columns(X, columns)

    def _calculate(self, values, column):
        return np.sqrt(self._drop_invalid(values, values < 0, column))


class Power(ColumnFunction):
    """
    Make skewed numeric columns more symmetric with the Yeo-Johnson transformation, as '{column}_power'.

    It works like a logarithm or a root whose strength is learned from the training data. Unlike
    those, it accepts negative values. The result isn't scaled.

    Args:
        columns: The columns to use, or 'numeric' for all numeric columns

    Attributes:
        powers_: The power of each column. 1 changes nothing, and 0 is a logarithm

    Example:
        >>> X_train = Power(['balance']).fit_transform(X_train)
    """

    name = 'power'

    def _fit_columns(self, X, columns):
        self.powers_ = {column: self._find_power(known_floats(X, column).dropna(), column) for column in columns}
        super()._fit_columns(X, columns)

    @staticmethod
    def _find_power(values: pd.Series, column: str) -> float:
        """Return the power that makes a column most like a normal distribution."""
        if values.nunique() == 1:
            logger.warning(f"Column '{column}' has one distinct value, so 'power' leaves it as it is")
            return 1.0
        with np.errstate(all='ignore'):
            result, power = stats.yeojohnson(values.to_numpy(dtype=float))
            largest = np.abs(result).max()
        # Far from 0 the best power is extreme. The result then overflows, or its differences vanish
        if not largest <= np.finfo('float32').max or np.ptp(result) <= SMALLEST_SPREAD * largest:
            raise ValidationError(f"Column '{column}' has values too far from 0, compared with their differences, for "
                                  "'power'. Put it on a common scale first, with a 'scale' step")
        return float(power)

    def _describe(self, column):
        return f"Power {format_value(self.powers_[column])}"

    def _calculate(self, values, column):
        return pd.Series(stats.yeojohnson(values.to_numpy(dtype=float), self.powers_[column]), index=values.index)


class IndicateMissing(Operation):
    """
    Add a column that is 1 where a value is missing, and 0 elsewhere.

    Args:
        columns: The columns to check, or a group such as 'numeric'
        suffix: What the name of each new column ends with
    """

    def __init__(self, columns: Union[str, List[str]], suffix: str = MISSING_INDICATOR_SUFFIX):
        super().__init__(columns)
        self.suffix = suffix

    def _changes(self, X):
        return Changes(new={f"{column}{self.suffix}": missing_indicator(X[column]) for column in self.columns_})


class CapOutliers(Operation):
    """
    Limit values to a range learned from the training data.

    Args:
        columns: The columns to limit, or 'numeric' for all numeric columns
        method: 'iqr' (from the quartiles) or 'zscore' (from the mean)
        multiplier: How many interquartile ranges from the quartiles, for 'iqr'
        threshold: How many standard deviations from the mean, for 'zscore'

    Attributes:
        limits_: The lowest and highest value of each column
    """

    def __init__(self, columns: Union[str, List[str]], method: str = 'iqr', multiplier: float = IQR_MULTIPLIER,
                 threshold: float = ZSCORE_THRESHOLD):
        super().__init__(columns)
        self.method = method
        self.multiplier = multiplier
        self.threshold = threshold

    def _check_options(self):
        check_choice(self.method, OUTLIER_METHODS)
        check_positive('multiplier', self.multiplier)
        check_positive('threshold', self.threshold)

    def _fit_columns(self, X, columns):
        self.limits_ = {}
        for column in columns:
            if self.method == 'iqr':
                require_values(X, column)
                values = require_floats(X[column])  # quartiles can cope with a few infinite values
                low, high, spread = iqr_limits(values, self.multiplier)
                if not np.isfinite(spread):
                    reject_infinite(values, column)
            else:
                low, high, spread = zscore_limits(known_floats(X, column), self.threshold)
            if spread > 0:
                self.limits_[column] = (low, high)
            else:
                logger.warning(f"Column '{column}' has no spread by the {self.method} method, so it is not capped")
                self.limits_[column] = (-np.inf, np.inf)

    def _describe(self, column):
        low, high = self.limits_[column]
        return f"Limited to {format_value(low)} to {format_value(high)}" if np.isfinite(low) else 'Not limited, no spread'

    def _changes(self, X):
        return Changes(replaced={column: require_floats(X[column]).clip(*limits) for column, limits in self.limits_.items()})


class OneHot(Operation):
    """
    Replace each column with one column of 0 and 1 per category.

    A category that wasn't in the training data gets 0 in every column.

    Args:
        columns: The columns to encode, or 'text' for all text columns
        drop_first: Leave out each column's first category
        dummy_na: Add a column for missing values
        prefix: What the new names start with, by column. The default is the column's name
        compact: Use one byte per value instead of eight

    Attributes:
        categories_: The categories of each column
    """

    def __init__(self, columns: Union[str, List[str]], drop_first: bool = False, dummy_na: bool = False,
                 prefix: Optional[Dict[str, str]] = None, compact: bool = False):
        super().__init__(columns)
        self.drop_first = drop_first
        self.dummy_na = dummy_na
        self.prefix = prefix
        self.compact = compact

    def _check_columns(self, columns):
        check_keys('prefix', self.prefix, columns)

    def _fit_columns(self, X, columns):
        self.categories_ = {}
        for column in columns:
            require_values(X, column)
            self.categories_[column] = distinct_values(X[column])

    def _describe(self, column):
        return describe_categories(self.categories_[column])

    def _changes(self, X):
        new = {}
        for column, categories in self.categories_.items():
            positions = category_positions(X[column], categories)
            warn_unknown(X[column], positions, "Their one-hot columns are all 0.")
            prefix = (self.prefix or {}).get(column, column)
            wanted = [(f"{prefix}_{category}", i) for i, category in enumerate(categories)]
            if self.dummy_na:
                wanted.append((f"{prefix}_nan", -2))
            for name, position in wanted[1:] if self.drop_first else wanted:
                if name in new:
                    raise ValidationError(f"Step would create column '{name}' twice")
                new[name] = (positions == position).astype('int8' if self.compact else int)
        return Changes(new=new, removed=self.columns_)


class Ordinal(Operation):
    """
    Replace categories with 0, 1, 2 and so on. Unknown ones become -1, and missing values stay missing.

    Args:
        columns: The columns to encode, or 'text' for all text columns
        categories: The order of the categories, by column. The default is sorted

    Attributes:
        categories_: The categories of each column, in order
    """

    def __init__(self, columns: Union[str, List[str]], categories: Optional[Dict[str, List[Any]]] = None):
        super().__init__(columns)
        self.categories = categories

    def _check_columns(self, columns):
        for column, values in check_keys('categories', self.categories, columns).items():
            check_list(f"categories for '{column}'", values)
            if len(set(values)) != len(values):
                raise ValidationError(f"categories for '{column}' lists a value more than once: {values}")

    def _fit_columns(self, X, columns):
        self.categories_, given = {}, self.categories or {}
        for column in columns:
            if column in given:
                self.categories_[column] = list(given[column])
            else:
                require_values(X, column)
                self.categories_[column] = distinct_values(X[column])

    def _describe(self, column):
        return describe_categories(self.categories_[column])

    def _changes(self, X):
        replaced = {}
        for column, categories in self.categories_.items():
            positions = category_positions(X[column], categories)
            warn_unknown(X[column], positions, "They are encoded as -1.")
            replaced[column] = np.where(positions == -2, np.nan, positions.astype(float))
        return Changes(replaced=replaced)


class GroupRare(Operation):
    """
    Combine categories that are rare in the training data, and new ones, into one.

    Args:
        columns: The columns to change, or 'text' for all text columns
        min_share: The share of rows that a category needs to be kept
        other: The name of the combined category

    Attributes:
        kept_: The categories that are kept, by column
    """

    def __init__(self, columns: Union[str, List[str]], min_share: float = 0.01, other: str = 'other'):
        super().__init__(columns)
        self.min_share = min_share
        self.other = other

    def _check_options(self):
        check_positive('min_share', self.min_share)
        if self.min_share > 1:
            raise ValidationError(f"min_share is a share of the rows, so it can't be above 1, got {self.min_share}")
        if not isinstance(self.other, str):
            raise ValidationError(f"other must be text, got {self.other!r}")

    def _fit_columns(self, X, columns):
        self.kept_ = {}
        for column in columns:
            require_values(X, column)
            counts = X[column].astype(object).value_counts()
            self.kept_[column] = list(counts.index[counts / counts.sum() >= self.min_share])
            if not self.kept_[column]:
                logger.warning(f"Every category in column '{column}' is rarer than {self.min_share:.1%}, so all of "
                               f"them become '{self.other}'")

    def _describe(self, column):
        return f"Keeps {describe_categories(self.kept_[column])}"

    def _changes(self, X):
        replaced = {}
        for column, kept in self.kept_.items():
            values = X[column].astype(object)
            replaced[column] = values.mask(category_positions(values, kept) == -1, self.other)
        return Changes(replaced=replaced)


class FrequencyEncode(Operation):
    """
    Replace each category with its share of the training rows, as '{column}_frequency'.

    Missing values count as one more category. New categories get 0.

    Args:
        columns: The columns to encode, or 'text' for all text columns

    Attributes:
        categories_: The categories of each column
        shares_: The share of each category. The last one is for missing values
    """

    def _fit_columns(self, X, columns):
        self.categories_ = {column: distinct_values(X[column]) for column in columns}
        self.shares_ = {
            column: np.bincount(category_groups(X[column], categories), minlength=len(categories) + 1) / len(X)
            for column, categories in self.categories_.items()}

    def _describe(self, column):
        shares = zip(self.categories_[column], self.shares_[column])
        most_common = sorted(shares, key=lambda pair: -pair[1])[:MAX_DESCRIPTION]
        return ', '.join(f"{format_value(category)} {share:.1%}" for category, share in most_common) or 'No categories'

    def _changes(self, X):
        new = {}
        for column, categories in self.categories_.items():
            groups = category_groups(X[column], categories)
            warn_unknown(X[column], groups, "They get a frequency of 0.")
            new[f"{column}_frequency"] = np.where(groups == -1, 0, self.shares_[column][groups])
        return Changes(new=new, removed=self.columns_)


class TargetEncode(GroupedOperation):
    """
    Replace each category with the average target of its training rows.

    A row's own target must not be part of its value, or a model would learn to
    trust the leak. Training rows are therefore split into folds, and each is
    encoded from the other folds. New rows use all of the training data.

    If several rows belong to the same customer or patient, name that column in
    `groups`. Otherwise, a customer's other rows can give away the target.

    Averages are pulled towards the overall average, as if every category had
    `smoothing` more rows with exactly that value.

    Args:
        columns: The columns to encode, or 'text' for all text columns
        smoothing: How strongly to pull averages towards the overall average
        folds: How many parts to split the training rows into
        task: 'classification', 'regression', or 'auto' to decide from the target
        random_state: Seed for splitting the rows
        groups: A column whose rows with the same value stay in the same fold, such as a customer number.
            Only used in training, and left in the data

    Attributes:
        overall_: The overall average, one per new column
        categories_: The categories of each column
        averages_: The averages of each column's categories. The last row is for missing values
    """

    def __init__(self, columns: Union[str, List[str]], smoothing: float = 10.0, folds: int = 5, task: str = 'auto',
                 random_state: Optional[int] = RANDOM_STATE, groups: Optional[str] = None):
        super().__init__(columns)
        self.groups = groups
        self.smoothing = smoothing
        self.folds = folds
        self.task = task
        self.random_state = random_state

    def _check_options(self):
        if not isinstance(self.smoothing, Number) or not 0 <= self.smoothing < np.inf:
            raise ValidationError(f"smoothing must be a number from 0 up, got {self.smoothing!r}")
        check_whole_number('folds', self.folds, 2)
        check_choice(self.task, TASK_OPTIONS)

    def _fit_changes(self, X, columns, y):
        targets = self._targets(X, y)  # one column of numbers per output
        self.overall_ = targets.mean(axis=0)
        self.categories_, self.averages_ = {}, {}
        folds = self._assign_folds(targets, X)

        encoded = {}
        for column in columns:
            self.categories_[column] = distinct_values(X[column])
            groups = category_groups(X[column], self.categories_[column])
            n_groups = len(self.categories_[column]) + 1
            self.averages_[column] = self._average(groups, targets, n_groups)
            encoded[column] = np.empty(targets.shape)
            for fold in range(self.folds):
                held_out = folds == fold
                averages = self._average(groups[~held_out], targets[~held_out], n_groups)
                encoded[column][held_out] = averages[groups[held_out]]
        return self._encoded(encoded)

    def _describe(self, column):
        return f"Overall average {format_values(self.overall_)}. {describe_categories(self.categories_[column])}"

    def _changes(self, X):
        encoded = {}
        for column, categories in self.categories_.items():
            groups = category_groups(X[column], categories)
            warn_unknown(X[column], groups, "They are encoded as the overall average.")
            encoded[column] = self.averages_[column][groups]
            encoded[column][groups == -1] = self.overall_
        return self._encoded(encoded)

    def _average(self, groups: np.ndarray, targets: np.ndarray, n_groups: int) -> np.ndarray:
        counts = np.bincount(groups, minlength=n_groups)[:, None] + self.smoothing
        sums = np.column_stack([np.bincount(groups, weights=target, minlength=n_groups) for target in targets.T])
        # The overall average is the same for every fold. One per fold would tell
        # a model which fold a row is in, and so something about its target.
        with np.errstate(invalid='ignore'):
            averages = (sums + self.smoothing * self.overall_) / counts
        return np.where(counts > 0, averages, self.overall_)

    def _assign_folds(self, targets: np.ndarray, X: pd.DataFrame) -> np.ndarray:
        """Return the fold of each row."""
        labels = None
        if self.classes_ is not None:
            labels = targets.argmax(axis=1) if targets.shape[1] > 1 else targets[:, 0]
        groups = None if self.groups is None else X[self.groups]
        return assign_folds(len(targets), self.folds, self.random_state, labels, groups)

    def _encoded(self, encoded: Dict[str, np.ndarray]) -> Changes:
        new = {}
        for column, values in encoded.items():
            names = [f"{column}_target"]
            if values.shape[1] > 1:
                names = [f"{column}_target_{name}" for name in self.classes_]
            for i, name in enumerate(names):
                if name in new:
                    raise ValidationError(f"Step would create column '{name}' twice")
                new[name] = values[:, i]
        return Changes(new=new, removed=list(encoded))

    def _targets(self, X: pd.DataFrame, y: Any) -> np.ndarray:
        """Return the target as numbers: itself, 0 and 1 for two classes, or a column per class."""
        target = checked_target(X, y, 'target_encode')

        numeric = is_numeric(target, booleans=False)
        if self.task == 'regression' and not numeric:
            raise ValidationError(f"task='regression' needs a target of numbers, got {target.dtype}")
        self.classes_ = None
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
        self.classes_ = distinct_values(target.astype(object))
        positions = category_positions(target, self.classes_)
        if distinct == 2:
            return positions[:, None].astype(float)
        return np.eye(distinct)[positions]


class Bin(Operation):
    """
    Add the number of the interval that each value is in, as '{column}_binned'.

    Args:
        columns: The columns to bin, or 'numeric' for all numeric columns
        bins: The number of bins, or a list of edges
        strategy: 'quantile' (equally many rows) or 'uniform' (equally wide)
        labels: Names to use instead of numbers

    Attributes:
        edges_: The edges of each column's bins
    """

    def __init__(self, columns: Union[str, List[str]], bins: Union[int, List[float]] = 5, strategy: str = 'quantile',
                 labels: Optional[List[str]] = None):
        super().__init__(columns)
        self.bins = bins
        self.strategy = strategy
        self.labels = labels

    def _check_options(self):
        check_choice(self.strategy, BINNING_STRATEGIES, InvalidStrategyError)
        bins, labels = self.bins, self.labels
        if self._counted():
            check_positive('bins', bins)
        elif not pd.api.types.is_list_like(bins) or not all(isinstance(edge, Number) for edge in bins):
            raise ValidationError(f"bins must be a whole number or a list of numbers, got {bins!r}")
        elif len(bins) < 2 or not (np.diff(np.asarray(bins, dtype=float)) > 0).all():
            raise ValidationError(f"bins must be at least two increasing edges, got {bins}")
        if labels is not None and len(set(labels)) != len(labels):
            raise ValidationError("labels must be unique")

    def _counted(self) -> bool:
        """Check whether bins is a number of bins, not a list of edges."""
        return isinstance(self.bins, (int, np.integer)) and not isinstance(self.bins, bool)

    def _fit_columns(self, X, columns):
        self.edges_ = {}
        for column in columns:
            values = known_floats(X, column)
            if not self._counted():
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
            self.edges_[column] = edges

    def _describe(self, column):
        return f"{len(self.edges_[column]) - 1} bins with edges {format_values(self.edges_[column])}"

    def _changes(self, X):
        new = {}
        for column, edges in self.edges_.items():
            values = require_floats(X[column])
            if self._counted():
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


class Aggregate(Operation):
    """
    Add statistics of each row's group, learned from the training data.

    Args:
        columns: The columns to summarize, or 'numeric' for all numeric columns
        group_by: The column or columns that define the groups
        agg_funcs: The statistics to add, such as 'mean'. The default is the mean and standard deviation

    Attributes:
        groups_: The groups, as one tuple of values each
        statistics_: The values of each new column, in the order of groups_
    """

    def __init__(self, columns: Union[str, List[str]], group_by: Union[str, List[str], None] = None,
                 agg_funcs: Optional[List[str]] = None):
        super().__init__(columns)
        self.group_by = group_by
        self.agg_funcs = agg_funcs

    def _check_options(self):
        if self.group_by is None or hasattr(self.group_by, '__len__') and len(self.group_by) == 0:
            raise ValidationError("'aggregate' needs group_by, the column or columns to group rows by")
        functions = self._functions()
        if not isinstance(functions, list) or not functions:
            raise ValidationError("agg_funcs must be a list with at least one function name")
        for func in functions:
            check_choice(func, AGGREGATIONS)

    def _functions(self) -> List[str]:
        return ['mean', 'std'] if self.agg_funcs is None else self.agg_funcs

    def _fit_columns(self, X, columns):
        self.groups_, positions = learn_groups(X, self.group_by)
        self.statistics_ = {
            aggregation_name(column, list_group_columns(self.group_by), func):
                aggregate_groups(known_floats(X, column), positions, func, len(self.groups_))
            for column in columns for func in self._functions()}

    def _describe(self, column):
        return f"{', '.join(self._functions())} of {len(self.groups_)} groups"

    def _changes(self, X):
        keys = group_keys(X, self.group_by)
        positions = category_positions(keys, self.groups_)
        warn_unknown(keys, positions, "Their group statistics are missing.")
        return Changes(new={name: np.where(positions >= 0, values[positions], np.nan)
                            for name, values in self.statistics_.items()})


class Custom(Operation):
    """
    Run any scikit-learn transformer on some of the columns.

    Columns in its result that have the name of an input replace it. Other inputs are removed.
    FeaturePipeline creates it for steps such as (PCA(2), ['a', 'b']).

    Args:
        columns: The columns to pass to the transformer, or a group such as 'numeric'
        transformer: The transformer. Its result must be a DataFrame, or it must have set_output()

    Attributes:
        transformer_: The fitted copy of the transformer
    """

    def __init__(self, columns: Union[str, List[str]], transformer: Any = None):
        super().__init__(columns)
        self.transformer = transformer

    def _check_options(self):
        name = getattr(self.transformer, '__name__', '')
        if isinstance(self.transformer, type):
            raise ValidationError(f"{name} is a class. Create the transformer: {name}()")
        missing = [method for method in ('fit', 'transform', 'get_params') if not hasattr(self.transformer, method)]
        if missing:
            raise ValidationError(f"{self.transformer!r} is not a scikit-learn transformer. It has no {missing}")

    def _fit_changes(self, X, columns, y):
        transformer = clone(self.transformer)
        if hasattr(transformer, 'set_output'):
            transformer.set_output(transform='pandas')
        if hasattr(transformer, 'fit_transform'):
            result = transformer.fit_transform(X[columns], y)
        else:
            result = transformer.fit(X[columns], y).transform(X[columns])
        self._check_result(result, X)
        self.transformer_ = transformer
        self.empty_ = result.iloc[:0]
        return self._replace_inputs(result)

    def _check_result(self, result: Any, X: pd.DataFrame) -> None:
        name = type(self.transformer).__name__
        if not isinstance(result, pd.DataFrame):
            raise ValidationError(f"{name} returned a {type(result).__name__}. A step must return a DataFrame")
        require_unique_names(result)
        if not result.index.equals(X.index):
            raise ValidationError(f"{name} must return the rows it was given, in the same order and with the same index")

    def _replace_inputs(self, result: pd.DataFrame) -> Changes:
        same = [column for column in result.columns if column in self.columns_]
        return Changes(new={column: result[column] for column in result.columns if column not in same},
                       replaced={column: result[column] for column in same},
                       removed=[column for column in self.columns_ if column not in same])

    def _describe(self, column):
        return f"Used by {type(self.transformer).__name__}, which returns {format_values(self.empty_.columns)}"

    def _changes(self, X):
        if not len(X):  # scikit-learn rejects zero rows
            return self._replace_inputs(self.empty_)
        result = self.transformer_.transform(X[self.columns_])
        self._check_result(result, X)
        if list(result.columns) != list(self.empty_.columns):
            raise ValidationError(f"{type(self.transformer).__name__} returned other columns than in training: "
                                  f"{list(result.columns)}, not {list(self.empty_.columns)}")
        return self._replace_inputs(result)


class Drop(Operation):
    """
    Remove columns.

    Args:
        columns: The columns to remove, or a group such as 'text'
    """

    def _describe(self, column):
        return 'Removed'

    def _changes(self, X):
        return Changes(removed=self.columns_)
