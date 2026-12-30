"""Regression tests for the bugs fixed in 3.0.1."""

import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import FeatureEngineer, FeatureSelector, TargetAnalyzer, select_features_auto
from feature_engineering_tk.utils import get_feature_columns, get_numeric_columns


@pytest.fixture
def rng():
    return np.random.default_rng(0)


class TestOneHotEncoderMatchesOutput:
    """The stored encoder must reproduce the columns the method returned."""

    @pytest.mark.parametrize('drop_first', [False, True])
    @pytest.mark.parametrize('dummy_na', [False, True])
    @pytest.mark.parametrize('values', [
        pytest.param(['b', 'a', 'c', 'a'], id='strings'),
        pytest.param(['b', 'a', np.nan, 'c'], id='missing'),
        pytest.param([10, 2, 1, 2], id='integers'),  # as text, '10' sorts before '2'
        pytest.param(pd.Categorical(['lo', 'hi', 'lo', 'hi'], categories=['lo', 'mid', 'hi']), id='categorical'),
    ])
    def test_encoder_reproduces_output(self, values, drop_first, dummy_na):
        df = pd.DataFrame({'c': values})
        engineer = FeatureEngineer(df)
        result = engineer.encode_categorical_onehot(['c'], drop_first=drop_first, dummy_na=dummy_na)

        encoded = engineer.encoders['c_onehot'].transform(df[['c']].astype(str).fillna('nan'))

        np.testing.assert_array_equal(encoded, result.to_numpy())

    def test_unseen_category_with_drop_first_is_all_zero(self):
        engineer = FeatureEngineer(pd.DataFrame({'c': ['a', 'b', 'c']}))
        engineer.encode_categorical_onehot(['c'], drop_first=True)
        encoded = engineer.encoders['c_onehot'].transform(pd.DataFrame({'c': ['new']}))
        assert encoded.tolist() == [[0, 0]]

    def test_all_missing_column(self):
        engineer = FeatureEngineer(pd.DataFrame({'c': [None, None], 'x': [1, 2]}))
        result = engineer.encode_categorical_onehot(['c'])
        assert list(result.columns) == ['x']


class TestMutualInformationCategoricals:
    def test_classification_includes_categorical(self, rng):
        y = rng.integers(0, 2, 400)
        df = pd.DataFrame({'cat': np.where(y == 1, 'a', 'b'), 'noise_cat': rng.choice(list('xyz'), 400),
                           'num': rng.normal(size=400), 'y': y})
        result = TargetAnalyzer(df, 'y').analyze_mutual_information().set_index('feature')
        assert set(result.index) == {'cat', 'noise_cat', 'num'}
        assert result.loc['cat', 'normalized_mi'] > 0.95
        assert result.loc['noise_cat', 'normalized_mi'] < 0.05

    def test_regression_includes_categorical(self, rng):
        cat = rng.choice(['a', 'b'], 400)
        df = pd.DataFrame({'cat': cat, 'num': rng.normal(size=400),
                           'y': np.where(cat == 'a', 5, 0) + rng.normal(size=400)})
        result = TargetAnalyzer(df, 'y').analyze_mutual_information()
        assert result.iloc[0]['feature'] == 'cat'

    def test_only_categorical_features_with_missing_values(self, rng):
        y = rng.integers(0, 2, 200)
        cat = pd.Series(np.where(y == 1, 'a', 'b'), dtype=object)
        cat.iloc[:5] = None
        result = TargetAnalyzer(pd.DataFrame({'cat': cat, 'y': y}), 'y').analyze_mutual_information()
        assert result['feature'].tolist() == ['cat']

    def test_identifier_is_skipped_with_warning(self, rng, caplog):
        df = pd.DataFrame({'id': [f'u{i}' for i in range(200)], 'num': rng.normal(size=200),
                           'y': rng.integers(0, 2, 200)})
        with caplog.at_level('WARNING'):
            result = TargetAnalyzer(df, 'y').analyze_mutual_information()
        assert result['feature'].tolist() == ['num']
        assert "'id'" in caplog.text


class TestSelection:
    def test_mutual_info_by_name_is_reproducible_and_leaves_global_rng_alone(self, rng):
        df = pd.DataFrame(rng.normal(size=(200, 4)), columns=list('abcd')).assign(y=rng.integers(0, 2, 200))
        scores = []
        for seed in (1, 2):
            np.random.seed(seed)
            before = np.random.get_state()[1].copy()
            selector = FeatureSelector(df, 'y')
            selector.select_by_statistical_test(k=2, score_func='mutual_info_classif')
            scores.append(selector.feature_scores['statistical_test'])
            np.testing.assert_array_equal(before, np.random.get_state()[1])
        assert scores[0] == scores[1]

    def test_timedelta_is_not_numeric(self, rng):
        df = pd.DataFrame({'x': rng.normal(size=60), 'wait': pd.to_timedelta(range(60), unit='s'),
                           'y': rng.integers(0, 2, 60)})
        assert get_numeric_columns(df) == ['x', 'y']
        assert get_numeric_columns(df, ['x', 'wait']) == ['x']
        assert get_feature_columns(df, ['y']) == ['x']
        result, _ = select_features_auto(df, 'y')
        assert list(result.columns) == ['x', 'y']

    @pytest.mark.parametrize('call', [
        lambda s: s.select_by_correlation(),
        lambda s: s.select_by_variance(),
        lambda s: s.select_by_target_correlation(),
        lambda s: s.select_by_statistical_test(),
    ])
    def test_early_return_replaces_previous_selection(self, call):
        selector = FeatureSelector(pd.DataFrame({'c': list('abab'), 'y': [0, 1, 0, 1]}), 'y')
        selector.selected_features = ['stale']
        assert call(selector) == []
        assert selector.selected_features == []

    def test_single_feature_correlation_filter_is_stored(self):
        selector = FeatureSelector(pd.DataFrame({'a': [1, 2, 3], 'y': [0, 1, 0]}), 'y')
        assert selector.select_by_correlation() == ['a']
        assert selector.selected_features == ['a']


def test_constant_feature_does_not_claim_unequal_variances(rng):
    df = pd.DataFrame({'const': 1.0, 'x': rng.normal(size=100), 'y': np.repeat([0, 1], 50)})
    result = TargetAnalyzer(df, 'y').analyze_feature_target_relationship(check_assumptions=True)
    warnings = result.set_index('feature').loc['const', 'warnings']
    assert 'Unequal variances' not in (warnings or '')


def test_ratio_warns_about_zero_denominators(caplog):
    engineer = FeatureEngineer(pd.DataFrame({'a': [5., 5., 5.], 'b': [0., 1., 0.]}))
    with caplog.at_level('WARNING'):
        engineer.create_ratio_features('a', 'b')
    assert "'b'" in caplog.text and '2' in caplog.text
    caplog.clear()
    with caplog.at_level('WARNING'):
        engineer.create_ratio_features('b', 'a')
    assert not caplog.text
