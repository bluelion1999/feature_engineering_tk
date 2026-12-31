"""Turn suggested steps into a FeaturePipeline, and check which of them help a simple model."""

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import PredefinedSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .._columns import countable
from .._operations import assign_folds
from ..constants import ALPHA, CHECK_ROWS, RANDOM_STATE
from ..exceptions import ValidationError
from ..pipeline import FeaturePipeline

logger = logging.getLogger(__name__)

# Missing values are filled before a step that can't handle them, and columns are scaled before they are squared
STEP_ORDER = ['datetime', 'indicate_missing', 'drop', 'impute', 'power', 'scale', 'polynomial', 'bin', 'onehot',
              'target_encode']
# A model runs without these, so they have to prove that they help
OPTIONAL_STEPS = ['indicate_missing', 'power', 'polynomial', 'bin']


def without_information(X: pd.DataFrame) -> List[Any]:
    """Return the columns with at most one distinct value."""
    return [column for column in X.columns if countable(X[column].dropna()).nunique() <= 1]


def order_steps(specs: List[Tuple]) -> List[Tuple]:
    """Return steps in an order that works, with one step for all columns that get the same treatment."""
    columns: Dict[str, List[Any]] = {}
    options: Dict[str, Dict[str, Any]] = {}
    for i, (name, step_columns, *rest) in enumerate(specs):
        # Columns that share a 'polynomial' step are multiplied with each other. Dates have their own parts
        key = f"{name} {i}" if name in ('polynomial', 'datetime') else name
        columns.setdefault(key, []).extend(step_columns)
        options[key] = rest[0] if rest else {}
        if name == 'datetime':
            columns.setdefault('drop', []).extend(step_columns)
        elif name == 'bin':  # so that a linear model can treat the middle differently from both ends
            columns.setdefault('onehot', []).extend(f"{column}_binned" for column in step_columns)

    steps = [(key, (key.split()[0], names) + ((options[key],) if options.get(key) else ()))
             for key, names in columns.items()]
    steps.append(('impute', ('impute', 'numeric')))
    return [spec for _, spec in sorted(steps, key=lambda step: STEP_ORDER.index(step[1][0]))]


def _scores(specs: List[Tuple], X: pd.DataFrame, y: pd.Series, task: str, folds: np.ndarray) -> np.ndarray:
    """Return how well a linear model with these steps predicts each fold. Higher is better."""
    model, scoring = (LogisticRegression(max_iter=1000), 'neg_log_loss') if task == 'classification' else (
        Ridge(), 'neg_mean_squared_error')
    return cross_val_score(make_pipeline(FeaturePipeline(order_steps(specs)), StandardScaler(), model), X, y,
                           cv=PredefinedSplit(folds), scoring=scoring, error_score='raise')


def keep_helpful(specs: List[Tuple], X: pd.DataFrame, y: pd.Series, task: str, folds: int) -> List[Tuple]:
    """
    Return the steps without those optional ones that don't improve a linear model's predictions.

    Steps are tried one at a time, in the given order. A step stays if a one-sided t-test on the folds
    finds an improvement. The test allows for the training rows that the folds share (Nadeau and Bengio, 2003).
    """
    known = np.flatnonzero(y.notna())
    if len(known) > CHECK_ROWS:
        logger.info(f"The suggestions are checked on {CHECK_ROWS} random rows of {len(known)}")
        known = np.sort(np.random.RandomState(RANDOM_STATE).choice(known, CHECK_ROWS, replace=False))
    X, y = X.iloc[known].reset_index(drop=True), y.iloc[known].reset_index(drop=True)
    labels = pd.factorize(y)[0] if task == 'classification' else None
    fewest = len(y) if labels is None else np.bincount(labels).min() if len(labels) else 0
    if fewest < folds:
        raise ValidationError(f"check=True needs at least {folds} rows{' of each class' if labels is not None else ''}, "
                              f"but there are only {fewest}")
    numbers = assign_folds(len(y), folds, RANDOM_STATE, labels)

    kept = [spec for spec in specs if spec[0] not in OPTIONAL_STEPS]
    best = _scores(kept, X, y, task, numbers)
    limit = stats.t.ppf(1 - ALPHA, folds - 1) * np.sqrt(1 / folds + 1 / (folds - 1))
    for spec in specs:
        if spec[0] not in OPTIONAL_STEPS:
            continue
        scores = _scores([*kept, spec], X, y, task, numbers)
        gain = scores - best
        helps = gain.mean() > limit * gain.std(ddof=1)
        logger.info(f"Step '{spec[0]}' for {', '.join(map(str, spec[1]))} {'helps' if helps else 'does not help'} "
                    f"a linear model, so it is {'kept' if helps else 'left out'}")
        if helps:
            kept, best = [*kept, spec], scores
    return kept
