"""The fast mutual information gives the same scores as scikit-learn."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import digamma
from sklearn.feature_selection import mutual_info_regression

from feature_engineering_tk import TargetAnalyzer
from feature_engineering_tk._mutual_information import _with_categories, with_numeric_target
from feature_engineering_tk.constants import RANDOM_STATE

KINDS = ['related', 'unrelated', 'ties', 'large']


def make_data(kind, seed):
    rng = np.random.default_rng(seed)
    n = 120
    X = pd.DataFrame({'number': rng.normal(size=n), 'few': rng.integers(0, 3, n), 'one': 0,
                      'rare': np.where(np.arange(n) < 5, np.arange(n), 9), 'some': np.arange(n) % 8,
                      'many': rng.integers(0, 40, n), 'pairs': np.arange(n) // 2})
    y = {'related': X['few'] + X['number'] + rng.normal(size=n), 'unrelated': rng.normal(size=n),
         'ties': rng.integers(0, 4, n), 'large': 1e9 + rng.normal(size=n)}[kind]
    return X, pd.Series(y)


@pytest.mark.parametrize('seed', range(3))
@pytest.mark.parametrize('kind', KINDS)
def test_same_as_scikit_learn(kind, seed):
    X, y = make_data(kind, seed)
    X = X.drop(columns=['many', 'pairs'])  # scikit-learn rounds the distances in small categories
    discrete = np.array(X.columns != 'number')
    expected = mutual_info_regression(X, y, discrete_features=discrete, random_state=RANDOM_STATE)
    np.testing.assert_allclose(with_numeric_target(X, y, discrete), expected, rtol=1e-9, atol=1e-9)


def by_definition(values, codes, neighbors=3):
    """The estimate of Ross (2014), one row at a time."""
    repeated = pd.Series(codes).map(pd.Series(codes).value_counts()).to_numpy() > 1
    values, codes = values[repeated], codes[repeated]
    terms = []
    for i in range(len(values)):
        distances = np.abs(values - values[i])
        same = np.sort(distances[(codes == codes[i]) & (np.arange(len(values)) != i)])
        k = min(neighbors, len(same))
        nearby = (distances <= np.nextafter(same[k - 1], 0)).sum()
        terms.append(digamma(k) - digamma(len(same) + 1) - digamma(nearby))
    return max(0, digamma(len(values)) + np.mean(terms))


@pytest.mark.parametrize('seed', range(3))
@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('name', ['few', 'rare', 'some', 'many', 'pairs'])
def test_same_as_the_definition(kind, seed, name):
    X, y = make_data(kind, seed)
    values, codes = y.to_numpy(dtype=float), X[name].to_numpy()  # with equal values, because no noise is added
    assert _with_categories(values, codes) == pytest.approx(by_definition(values, codes), abs=1e-9)


def test_text_without_repeated_values_does_not_hide_the_other_features():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'x': np.arange(15.0), 'name': [f'name {i}' for i in range(15)], 'y': np.arange(15) + rng.normal(size=15)})
    result = TargetAnalyzer(df, 'y', task='regression').analyze_mutual_information().set_index('feature')
    assert result.loc['x', 'relative_mi'] == 1
    assert np.isnan(result.loc['name', 'mutual_info'])


def test_many_categories_need_no_search_for_each():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({'id': rng.integers(0, 50_000, 200_000)})
    score = with_numeric_target(X, pd.Series(rng.normal(size=len(X))), np.array([True]))  # took minutes
    assert score[0] < 0.1
