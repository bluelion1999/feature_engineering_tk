"""
The steps that FeaturePipeline can run.

Those that learn from data are in transformers.py. The ones here use FeatureEngineer,
DataPreprocessor or FeatureSelector, which transformers.py can't import.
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
from sklearn.base import clone

from ._columns import holds_numbers, is_date, is_numeric, require_floats
from ._operations import (
    DATETIME_PARTS,
)
from .constants import (
    FEATURES_TO_KEEP,
    HIGH_CORRELATION,
    MAX_NUMERIC_CLASSES,
    POLYNOMIAL_DEGREE,
    RANDOM_STATE,
    RATIO_EPSILON,
    SELECTION_METHODS,
    TASK_OPTIONS,
    TEXT_OPERATIONS,
)
from .exceptions import (
    DataTypeError,
    ValidationError,
)
from .feature_engineering import FeatureEngineer, flag_values
from .feature_selection import FeatureSelector
from .preprocessing import DataPreprocessor
from .transformers import (
    COLUMN_GROUPS,
    Aggregate,
    Bin,
    CapOutliers,
    Changes,
    Custom,
    Drop,
    FrequencyEncode,
    GroupedOperation,
    GroupRare,
    Impute,
    IndicateMissing,
    Log,
    OneHot,
    Operation,
    Ordinal,
    Power,
    Scale,
    Sqrt,
    TargetEncode,
    check_choice,
    check_columns,
    check_list,
    check_whole_number,
    checked_target,
    reject_infinite,
)
from .utils import get_numeric_columns, get_string_columns

logger = logging.getLogger(__name__)

class CleanText(Operation):
    """Clean text like DataPreprocessor.clean_string_columns()."""

    def __init__(self, columns: Union[str, List[str]], operations: Optional[List[str]] = None):
        super().__init__(columns)
        self.operations = operations

    def _check_options(self):
        check_list('operations', self._operations())
        for operation in self._operations():
            check_choice(operation, TEXT_OPERATIONS)

    def _operations(self) -> List[str]:
        return ['strip', 'lower'] if self.operations is None else self.operations

    def _fit_columns(self, X, columns):
        for column in columns:
            if not get_string_columns(X, [column]) and X[column].notna().any():
                raise DataTypeError(column, 'text', str(X[column].dtype))

    def _changes(self, X):
        text = [column for column in self.columns_ if X[column].notna().any()]
        if not text:
            return Changes()
        result = DataPreprocessor(X[text]).clean_string_columns(text, self._operations())
        return Changes(replaced={column: result[column] for column in text})


class Select(GroupedOperation):
    """
    Keep the most useful of its columns. Other columns are left alone.

    'variance' and 'correlation' only judge numeric columns, and keep the rest.
    'importance' and 'permutation' judge every column, and drop those that can't be scored.
    'permutation' is slower but fairer, and with `groups` keeps the rows of one customer together.
    """

    def __init__(self, columns: Union[str, List[str]], method: str = 'importance', k: int = FEATURES_TO_KEEP,
                 threshold: Optional[float] = None, task: str = 'auto', random_state: Optional[int] = RANDOM_STATE,
                 groups: Optional[str] = None):
        super().__init__(columns)
        self.groups = groups
        self.method = method
        self.k = k
        self.threshold = threshold
        self.task = task
        self.random_state = random_state

    def _check_options(self):
        check_choice(self.method, SELECTION_METHODS)
        check_choice(self.task, TASK_OPTIONS)
        check_whole_number('k', self.k, 1)
        if self.groups is not None and self.method != 'permutation':
            raise ValidationError("groups needs method='permutation'")
        if self.threshold is not None and (not isinstance(self.threshold, Number) or not self.threshold >= 0):
            raise ValidationError(f"threshold must be a number from 0 up, got {self.threshold!r}")

    def _describe(self, column):
        return 'Removed' if column in self.removed_ else 'Kept'

    def _fit_changes(self, X, columns, y):
        numeric = get_numeric_columns(X, columns)
        for column in numeric:
            reject_infinite(X[column], column)
        judged = columns if self.method in ('importance', 'permutation') else numeric
        used = judged if self.groups is None else [*judged, self.groups]
        kept = self._select(X[used].reset_index(drop=True), X, y) if judged else []
        self.removed_ = [column for column in judged if column not in kept]
        logger.info(f"Selected {len(columns) - len(self.removed_)} of {len(columns)} columns "
                    f"by {self.method}")
        return self._changes(X)

    def _select(self, features: pd.DataFrame, X: pd.DataFrame, y: Any) -> List[str]:
        threshold = self.threshold
        if threshold is None:
            threshold = HIGH_CORRELATION if self.method == 'correlation' else 0.0
        if self.method == 'variance':
            return FeatureSelector(features).select_by_variance(threshold)
        if self.method == 'correlation' and y is None:
            return FeatureSelector(features).select_by_correlation(threshold)

        target = checked_target(X, y, 'select')
        task = self._detect_task(target) if self.task == 'auto' else self.task
        name = 'target'
        while name in features.columns:
            name += '_'
        selector = FeatureSelector(features.assign(**{name: target}), target_column=name)
        if self.method == 'correlation':
            return selector.select_by_correlation(threshold, task=task)
        if self.method == 'permutation':
            return selector.select_by_permutation(self.k, task, random_state=self.random_state,
                                                  include_categorical=True, groups=self.groups)
        return selector.select_by_importance(self.k, task, random_state=self.random_state, include_categorical=True)

    @staticmethod
    def _detect_task(target: pd.Series) -> str:
        if not is_numeric(target, booleans=False):
            return 'classification'
        is_code = target.nunique() <= MAX_NUMERIC_CLASSES and (target % 1 == 0).all()
        return 'classification' if is_code else 'regression'

    def _changes(self, X):
        return Changes(removed=self.removed_)


class Polynomial(Operation):
    """Add powers and products like FeatureEngineer.create_polynomial_features()."""

    def __init__(self, columns: Union[str, List[str]], degree: int = POLYNOMIAL_DEGREE, interaction_only: bool = False):
        super().__init__(columns)
        self.degree = degree
        self.interaction_only = interaction_only

    def _check_options(self):
        if self.degree not in (2, 3):
            raise ValidationError(f"degree must be 2 or 3, got {self.degree!r}")

    def _check_columns(self, columns):
        if self.interaction_only and len(columns) < self.degree:
            raise ValidationError(f"Interactions of degree {self.degree} need at least {self.degree} columns")
        created = [f"{column}{power}" for column in columns for power in ('_squared', '_cubed')]
        created += [f"{first}_x_{second}" for first, second in combinations(columns, 2)]
        _check_not_inputs(created, columns)

    def _changes(self, X):
        return _new_from_engineer(X, self.columns_, 'create_polynomial_features', self.columns_, degree=self.degree,
                                  interaction_only=self.interaction_only)


class Ratio(Operation):
    """Add the ratio of two columns like FeatureEngineer.create_ratio_features()."""

    def __init__(self, columns: Union[str, List[str]], name: Optional[str] = None, epsilon: float = RATIO_EPSILON):
        super().__init__(columns)
        self.name = name
        self.epsilon = epsilon

    def _check_columns(self, columns):
        if len(columns) != 2:
            raise ValidationError(f"'ratio' needs two columns, numerator then denominator, got {columns}")
        _check_not_inputs([self.name], columns)

    def _changes(self, X):
        return _new_from_engineer(X, self.columns_, 'create_ratio_features', *self.columns_, name=self.name, epsilon=self.epsilon)


def _check_not_inputs(created: List[Any], columns: List[str]) -> None:
    clashes = [name for name in created if name in columns]
    if clashes:
        raise ValidationError(f"A step would create columns with the names of its own inputs: {clashes}")


def _new_from_engineer(X: pd.DataFrame, columns: List[str], method: str, *args, **kwargs) -> Changes:
    """Create columns with a FeatureEngineer method that doesn't learn from the data."""
    numbers = pd.DataFrame({column: require_floats(X[column]) for column in columns}, index=X.index)
    result = getattr(FeatureEngineer(numbers), method)(*args, **kwargs)
    return Changes(new={name: result[name] for name in result.columns if name not in columns})


class Datetime(Operation):
    """Add parts of dates like FeatureEngineer.create_datetime_features()."""

    def __init__(self, columns: Union[str, List[str]], features: Optional[List[str]] = None, format: Optional[str] = None,
                 cyclical: bool = False):
        super().__init__(columns)
        self.features = features
        self.format = format
        self.cyclical = cyclical

    def _check_options(self):
        if self.features is not None:
            check_list('features', self.features)
        for feature in self.features or []:
            check_choice(feature, list(DATETIME_PARTS))

    def _changes(self, X):
        new, replaced = {}, {}
        for column in self.columns_:
            dates = pd.DataFrame({column: self._dates(X[column])})
            result = FeatureEngineer(dates).create_datetime_features(
                column, self.features, cyclical=self.cyclical)
            replaced[column] = result.pop(column)
            new.update({name: result[name] for name in result.columns})
        return Changes(new=new, replaced=replaced)

    def _dates(self, values: pd.Series) -> pd.Series:
        if is_date(values):
            return values
        if values.isna().all():
            return pd.Series(pd.NaT, index=values.index, dtype='datetime64[ns]')
        if is_numeric(values) or holds_numbers(values):
            raise DataTypeError(values.name, 'dates', str(values.dtype))
        try:
            return pd.to_datetime(values, format=self.format)
        except (ValueError, TypeError) as error:
            raise ValidationError(f"Column '{values.name}' can't be read as dates: {error}") from error


class _REQUIRED:
    """The default of an option that must be given. A class stays the same object when copied."""


class Flag(Operation):
    """Add 1 where a condition is true and 0 elsewhere, like FeatureEngineer.create_flag_features()."""

    def __init__(self, columns: Union[str, List[str]], condition: Any = _REQUIRED, flag_name: Optional[str] = None):
        super().__init__(columns)
        self.condition = condition
        self.flag_name = flag_name

    def _check_options(self):
        if self.condition is _REQUIRED:
            raise ValidationError("'flag' needs a condition: a value to match, or a function")
        if pd.api.types.is_list_like(self.condition):
            raise ValidationError("condition must be one value or a function. To match several values, "
                                  "use a function that checks for them.")

    def _check_columns(self, columns):
        if self.flag_name is not None and len(columns) > 1:
            raise ValidationError("flag_name can only be used with one column")

    def _changes(self, X):
        new = {}
        for column in self.columns_:
            values = X[column]
            if callable(self.condition) and values.isna().all():  # None would fail comparisons that NaN allows
                values = pd.Series(np.nan, index=X.index)
            new[self.flag_name or f"{column}_flag"] = flag_values(values, self.condition)
        return Changes(new=new)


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
    'frequency_encode': FrequencyEncode,
    'scale': Scale,
    'log': Log,
    'sqrt': Sqrt,
    'power': Power,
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
        if not isinstance(spec[0], str):
            parameters[key] = StepParameters(i, spec[0].get_params())
            continue
        defaults = {option: parameter.default for option, parameter in _options(name).items()
                    if parameter.default is not _REQUIRED}
        parameters[key] = StepParameters(i, {**defaults, **options})
    return parameters


class StepParameters(NamedTuple):
    position: int
    options: Dict[str, Any]


def option_names(spec: Any) -> List[str]:
    """Return the names of the options that a step accepts."""
    return list(_options(spec[0])) if isinstance(spec[0], str) else list(spec[0].get_params())


def with_option(spec: Any, option: str, value: Any) -> Tuple:
    """Return a copy of a step with one option changed."""
    name, columns, options = read_spec(spec)
    if not isinstance(spec[0], str):
        return clone(spec[0]).set_params(**{option: value}), columns
    return name, columns, {**options, option: value}


def _options(name: str) -> Dict[str, inspect.Parameter]:
    parameters = inspect.signature(STEPS[name]).parameters
    return {option: parameter for option, parameter in parameters.items() if option != 'columns'}


def read_spec(spec: Any) -> Tuple[str, Any, Dict[str, Any]]:
    """
    Return the name, columns and options of a step, or raise.

    The name of a scikit-learn transformer is that of its class in lowercase, and it has its options itself.
    """
    if not isinstance(spec, (tuple, list)) or len(spec) not in (2, 3):
        raise ValidationError(f"Each step must be (name, columns) or (name, columns, options), got {spec!r}")
    name, columns = spec[0], spec[1]
    options = spec[2] if len(spec) == 3 else {}
    if hasattr(name, 'fit'):
        Custom(columns, name)._check_options()
        name = type(name).__name__.lower()
        if options:
            raise ValidationError(f"Set the options of '{name}' on the transformer itself")
        _check_group(columns)
        return name, columns, {}
    if not isinstance(name, str) or name not in STEPS:
        raise ValidationError(f"Unknown step '{name}'. Valid steps: {list(STEPS)}, "
                              "or a scikit-learn transformer with fit() and transform()")
    if not isinstance(options, dict):
        raise ValidationError(f"Options for step '{name}' must be a dictionary, got {type(options).__name__}")
    valid = list(_options(name))
    unknown = [option for option in options if option not in valid]
    if unknown:
        raise ValidationError(f"Unknown options {unknown} for step '{name}'. Valid options: {valid}")
    _check_group(columns)
    return name, columns, options


def _check_group(columns: Any) -> None:
    if isinstance(columns, str) and columns not in COLUMN_GROUPS:
        raise TypeError(f"columns must be a list, or one of {list(COLUMN_GROUPS)}, got '{columns}'")


def uses_group(spec: Any) -> bool:
    """Check whether a step names a group of columns, which is only known once the data is."""
    return isinstance(read_spec(spec)[1], str)


def build_step(spec: Any, X: Optional[pd.DataFrame] = None) -> Optional[Operation]:
    """Create a step. For a column group, look its columns up in X, and return None if there are none."""
    name, columns, options = read_spec(spec)
    if isinstance(columns, str):
        group = columns
        columns = [column for column in COLUMN_GROUPS[group](X) if column != options.get('groups')]
        if not columns:
            logger.warning(f"Skipping step '{name}', because there are no '{group}' columns")
            return None
    # Copied, so that changing the caller's lists later can't change a fitted step
    if isinstance(spec[0], str):
        step = STEPS[name](copy.deepcopy(columns), **copy.deepcopy(options))
    else:
        step = Custom(copy.deepcopy(columns), clone(spec[0]))
    step._check_options()
    check_columns(columns)
    step._check_columns(columns)
    return step
