"""Mutual information with a numeric target, fast enough for text with thousands of distinct values."""

import numpy as np
import pandas as pd
from scipy.special import digamma
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import scale

from .constants import MUTUAL_INFORMATION_NEIGHBORS, RANDOM_STATE


def with_numeric_target(X: pd.DataFrame, y: pd.Series, discrete: np.ndarray) -> np.ndarray:
    """
    Return the scores of scikit-learn's mutual_info_regression(), without its search per category.

    Scores differ slightly from scikit-learn if categories have fewer than 8 rows. It rounds
    distances there, and then sometimes counts one neighbor too many or too few. A feature without any repeated value has no defined score. It is NaN here, where scikit-learn
    raises an error for all features.
    """
    scores = np.empty(X.shape[1])
    numeric = X.loc[:, ~discrete]
    if numeric.shape[1]:
        scores[~discrete] = mutual_info_regression(numeric, y, discrete_features=False, random_state=RANDOM_STATE,
                                                   n_neighbors=MUTUAL_INFORMATION_NEIGHBORS)

    # The same noise that scikit-learn adds to separate equal values, after its noise for the features
    random = np.random.RandomState(RANDOM_STATE)
    random.standard_normal(size=numeric.shape)
    target = scale(np.asarray(y, dtype=float), with_mean=False)
    target += 1e-10 * max(1, np.abs(target).mean()) * random.standard_normal(size=len(target))
    scores[discrete] = [_with_categories(target, X.loc[:, name].to_numpy()) for name in X.columns[discrete]]
    return scores


def _count_up_to(values: np.ndarray, radius: np.ndarray, ordered: np.ndarray) -> np.ndarray:
    """
    Count the sorted numbers x with x - value <= radius, for each value.

    Looking up value + radius isn't enough. Its rounding can take in the neighbor that the radius
    was chosen to leave out, so the numbers next to the limit are compared once more.
    """
    count = np.searchsorted(ordered, values + radius, side='right')
    padded = np.concatenate([[-np.inf], ordered, [np.inf]])
    while True:
        too_far = padded[count] - values > radius
        close = padded[count + 1] - values <= radius
        if not (too_far | close).any():
            return count
        count = np.where(too_far, np.searchsorted(ordered, padded[count], side='left'), count)
        count = np.where(close, np.searchsorted(ordered, padded[np.minimum(count + 1, len(ordered))], side='right'), count)


def _with_categories(values: np.ndarray, codes: np.ndarray) -> float:
    """
    Estimate the mutual information of numbers and categories (Ross, 2014).

    For each number, it compares how many numbers of its category and of all categories are nearby.
    Sorted numbers have their nearest neighbors next to them, which makes a search unnecessary.
    """
    codes, sizes = np.unique(codes, return_inverse=True, return_counts=True)[1:]
    repeated = sizes[codes] > 1
    values, codes = values[repeated], codes[repeated]
    if not len(values):
        return np.nan

    order = np.lexsort((values, codes))
    values, codes = values[order], codes[order]
    size = sizes[codes]
    neighbors = np.minimum(MUTUAL_INFORMATION_NEIGHBORS, size - 1)
    end = np.cumsum(sizes * (sizes > 1))[codes]  # where each category starts and ends in the sorted numbers
    start, position = end - size, np.arange(len(values))

    # The nearest k numbers are k + 1 numbers in a row. Try each row that contains the number itself
    distance = np.full(len(values), np.inf)
    for before in range(MUTUAL_INFORMATION_NEIGHBORS + 1):
        first, last = position - before, position - before + neighbors
        inside = (before <= neighbors) & (first >= start) & (last < end)
        here = values[inside]
        farthest = np.maximum(here - values[first[inside]], values[last[inside]] - here)
        distance[inside] = np.minimum(distance[inside], farthest)

    ordered = np.sort(values)
    radius = np.nextafter(distance, 0)  # leaves out the farthest neighbor itself
    nearby = _count_up_to(values, radius, ordered) + _count_up_to(-values, radius, -ordered[::-1]) - len(values)
    score = (digamma(len(values)) + digamma(neighbors).mean() - digamma(size).mean() - digamma(nearby).mean())
    return max(0.0, score)
