"""A scikit-learn transformer that learns feature steps once and applies them to new data."""

from typing import Any, Dict, List, Tuple

import pandas as pd

from ._pipeline_steps import build_step, option_names, step_parameters, uses_group, with_option
from .transformers import DataFrameTransformer


class FeaturePipeline(DataFrameTransformer):
    """
    Learn feature steps from training data and apply them unchanged to new data.

    Works on its own, or inside scikit-learn's Pipeline, cross_val_score() and
    GridSearchCV, which refit it on each training fold. Save it with joblib.

    Args:
        steps: List of (name, columns) or (name, columns, options), run in order.
            Names: impute, indicate_missing, cap_outliers, onehot, ordinal,
            group_rare, target_encode, frequency_encode, clean_text, scale, log, sqrt, power, bin,
            polynomial, ratio, aggregate, datetime, flag, select, drop.
            A scikit-learn transformer can replace the name, as in (PCA(2), ['a', 'b']).
            Columns that no step uses pass through unchanged.
            Instead of a list, columns can be 'numeric', 'text', 'datetime' or 'all': the
            columns of that kind which reach the step in training.

    Always use fit_transform() for training rows if there is a 'target_encode' step. It
    encodes each row without using that row's own target, while transform() uses
    everything it learned, which would leak the target.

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
            steps[position] = with_option(steps[position], option, value)
        self.steps = steps
        return self

    def _learn(self, X: pd.DataFrame, y: Any) -> pd.DataFrame:
        if not isinstance(self.steps, list):
            raise TypeError(f"steps must be a list, got {type(self.steps).__name__}")

        fitted, names = [], []
        # Built before any of them runs, so that mistakes show at once. Groups need the earlier steps' result
        built = [None if uses_group(spec) else build_step(spec) for spec in self.steps]
        for spec, step, name in zip(self.steps, built, step_parameters(self.steps)):
            step = step or build_step(spec, X)
            if step is None:
                continue
            X = step._learn(X, y)
            fitted.append(step)
            names.append(name)
        self.fitted_steps_, self.fitted_names_ = fitted, names
        return X

    def _describe_all(self):
        return [(name, column, text) for name, step in zip(self.fitted_names_, self.fitted_steps_)
                for _, column, text in step._describe_all()]

    def _run(self, X: pd.DataFrame) -> pd.DataFrame:
        for step in self.fitted_steps_:
            X = step._run(X)
        return X
