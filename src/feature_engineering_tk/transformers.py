"""
Operations on DataFrames that learn from training data and apply the same values to new data.

Each is a scikit-learn transformer, so it works alone, in scikit-learn's Pipeline
and in FeaturePipeline. FeatureEngineer uses the same classes.
"""

import logging
from collections import Counter
from typing import Any, Dict, List, NamedTuple, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ._columns import common_float_dtype, is_date, require_floats
from ._operations import SCALERS, log_offset
from .exceptions import (
    ColumnNotFoundError,
    EmptyDataFrameError,
    InvalidMethodError,
    TransformerNotFittedError,
    ValidationError,
)
from .utils import get_numeric_columns, get_string_columns, require_finite, require_list, require_unique_names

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

    def _fit(self, X: pd.DataFrame, y: Any) -> pd.DataFrame:
        self._check_dataframe(X)
        if X.empty:
            raise EmptyDataFrameError(f"Cannot fit {type(self).__name__} on an empty DataFrame")
        result = self._learn(X, y)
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
    them. Subclasses implement _fit_columns() and _changes().
    """

    def __init__(self, columns: Union[str, List[str]]):
        self.columns = columns

    def _check_options(self) -> None:
        """Raise an error if an option is invalid. FeaturePipeline calls this for every step before any runs."""

    def _fit_columns(self, X: pd.DataFrame, columns: List[str]) -> None:
        """Learn from training data."""

    def _changes(self, X: pd.DataFrame) -> Changes:
        """Return the changes to make to the columns in self.columns_, using only what _fit_columns() learned."""
        raise NotImplementedError

    def _learn(self, X: pd.DataFrame, y: Any) -> pd.DataFrame:
        self._check_options()
        columns = self._find_columns(X)
        if columns:
            self._fit_columns(X, columns)
        self.columns_ = columns
        return self._run(X)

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
