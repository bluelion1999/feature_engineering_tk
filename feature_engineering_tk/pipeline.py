"""A scikit-learn transformer that learns feature steps once and applies them to new data."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ._pipeline_steps import Changes, build_step, option_names, step_parameters, uses_group
from .exceptions import (
    ColumnNotFoundError,
    EmptyDataFrameError,
    TransformerNotFittedError,
    ValidationError,
)
from .utils import require_unique_names

logger = logging.getLogger(__name__)


class FeaturePipeline(TransformerMixin, BaseEstimator):
    """
    Learn feature steps from training data and apply them unchanged to new data.

    Works on its own, or inside scikit-learn's Pipeline, cross_val_score() and
    GridSearchCV, which refit it on each training fold. Save it with joblib.

    Args:
        steps: List of (name, columns) or (name, columns, options), run in order.
            Names: impute, indicate_missing, cap_outliers, onehot, ordinal,
            group_rare, target_encode, clean_text, scale, log, sqrt, bin, polynomial, ratio, aggregate, datetime,
            flag, select, drop. Columns that no step uses pass through unchanged.
            Instead of a list, columns can be 'numeric', 'text', 'datetime' or 'all': the
            columns of that kind which reach the step in training.

    Every option is a parameter for GridSearchCV and set_params(), such as select__k.
    A second step with the same name is called scale_2, a third scale_3.

    Example:
        >>> pipe = FeaturePipeline([
        ...     ('impute', ['age'], {'strategy': 'median'}),
        ...     ('onehot', ['plan']),
        ...     ('scale', ['age']),
        ... ])
        >>> pipe.fit(X_train)
        >>> pipe.transform(X_new)
    """

    def __init__(self, steps: List[Tuple]):
        self.steps = steps

    def fit(self, X: pd.DataFrame, y: Any = None) -> 'FeaturePipeline':
        """
        Learn every step's values from training data.

        Args:
            X: Training features, without the target
            y: The target. Only 'target_encode' uses it.

        Returns:
            Self

        Raises:
            TypeError: If X is not a DataFrame, or steps is not a list
            ValidationError: If a step is invalid or can't learn from the data
        """
        self._fit(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        """
        Learn from training data and return it transformed.

        Always use this for training rows if there is a 'target_encode' step. It
        encodes each row without using that row's own target, while transform()
        uses everything it learned, which would leak the target.

        Args:
            X: Training features, without the target
            y: The target. Only 'target_encode' uses it.

        Returns:
            Transformed DataFrame. Without a 'target_encode' step, it is the same
            as fit(X).transform(X)
        """
        return self._fit(X, y)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the learned steps to data.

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
        _require_columns(X, expected)
        extra = [column for column in X.columns if column not in set(expected)]
        if extra:
            logger.warning(f"Columns not seen in training are left out: {extra}")
        X = X[expected]
        for step in self.fitted_steps_:
            X = _apply(step.apply(X), X)
        return X.copy()

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """
        Get the parameters: the steps and, if deep, every step's options.

        Args:
            deep: If True, include options such as select__k

        Returns:
            Dictionary of parameter names and values
        """
        params = super().get_params(deep=False)
        if deep:
            for key, step in step_parameters(self.steps).items():
                params.update({f"{key}__{option}": value for option, value in step.options.items()})
        return params

    def set_params(self, **params: Any) -> 'FeaturePipeline':
        """
        Set the steps, or single options of a step. Call fit again afterwards.

        Args:
            **params: steps, or options such as select__k=20

        Returns:
            Self

        Raises:
            ValueError: If there is no such step or option

        Example:
            >>> pipe.set_params(select__k=20)
        """
        options = {name: params.pop(name) for name in list(params) if '__' in name}
        super().set_params(**params)
        if not options:
            return self
        available, steps = step_parameters(self.steps), list(self.steps)
        for name, value in options.items():
            key, _, option = name.partition('__')
            if key not in available or option not in option_names(steps[available[key].position]):
                raise ValueError(f"Invalid parameter '{name}'. Valid parameters: {sorted(self.get_params())}")
            position = available[key].position
            spec = steps[position]
            given = spec[2] if len(spec) == 3 else {}
            steps[position] = (spec[0], spec[1], {**given, option: value})
        self.steps = steps
        return self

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
            raise EmptyDataFrameError("Cannot fit a FeaturePipeline on an empty DataFrame")
        if not isinstance(self.steps, list):
            raise TypeError(f"steps must be a list, got {type(self.steps).__name__}")

        fitted = []
        result = X
        # Built before any of them runs, so that mistakes show at once. Groups need the earlier steps' result
        built = [None if uses_group(spec) else build_step(spec) for spec in self.steps]
        for spec, step in zip(self.steps, built):
            step = step or build_step(spec, result)
            if step is None:
                continue
            _require_columns(result, step.required)
            result = _apply(step.fit_apply(result, y), result)
            fitted.append(step)

        # Set only once everything has worked, so a failed fit keeps the earlier one
        self.fitted_steps_ = fitted
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.feature_names_out_ = np.asarray(result.columns, dtype=object)
        return result.copy()

    def _check_fitted(self) -> None:
        if not hasattr(self, 'fitted_steps_'):
            raise TransformerNotFittedError('FeaturePipeline')

    @staticmethod
    def _check_dataframe(X: Any) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X must be a pandas DataFrame, got {type(X).__name__}. If it comes from another "
                            "scikit-learn transformer, call set_output(transform='pandas') on that one.")
        require_unique_names(X)


def _require_columns(X: pd.DataFrame, columns: List[str]) -> None:
    for column in columns:
        if column not in X.columns:
            raise ColumnNotFoundError(column, list(X.columns))


def _apply(changes: Changes, X: pd.DataFrame) -> pd.DataFrame:
    """Return a new DataFrame with a step's changes. New columns go at the end."""
    kept = X.drop(columns=changes.removed)
    taken = [name for name in changes.new if name in kept.columns]
    if taken:
        raise ValidationError(f"A step would create columns that already exist: {taken}")
    for column, values in changes.replaced.items():
        kept[column] = values
    if not changes.new:
        return kept
    return pd.concat([kept, pd.DataFrame(changes.new, index=X.index)], axis=1)
