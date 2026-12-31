"""Regression tests for the problems fixed in 3.1.1."""

import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import DataPreprocessor, FeatureEngineer, TargetAnalyzer, ValidationError


def suggestions(df, kind, target='y', task='regression'):
    result = TargetAnalyzer(df, target, task=task).suggest_feature_engineering()
    return [s for s in result if kind in s['suggestion'].lower()]


class TestLeakage:
    def test_copy_of_a_class_target_is_in_the_recommendations(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 200)
        df = pd.DataFrame({'copy': y * 3.0, 'noise': rng.normal(size=200), 'y': y})
        text = ' '.join(TargetAnalyzer(df, 'y').generate_recommendations())
        assert 'leakage' in text and 'copy' in text and 'noise' not in text

    @pytest.mark.parametrize('transform', [np.log, np.exp, lambda y: -y ** 3])
    def test_transformed_copy_of_a_numeric_target_is_a_suspect(self, transform):
        rng = np.random.default_rng(0)
        y = rng.uniform(0.01, 8, 300)
        df = pd.DataFrame({'copy': transform(y), 'related': y + rng.normal(0, 1, 300), 'y': y})
        suspects = TargetAnalyzer(df, 'y').analyze_data_quality()['leakage_suspects']
        assert [s['feature'] for s in suspects] == ['copy']

    def test_linear_copy_is_listed_once(self):
        y = np.random.default_rng(0).normal(size=100)
        suspects = TargetAnalyzer(pd.DataFrame({'copy': 2 * y, 'y': y}), 'y').analyze_data_quality()['leakage_suspects']
        assert len(suspects) == 1


class TestSuggestions:
    def test_missing_target_does_not_turn_suggestions_off(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-300, 300, 300)
        df = pd.DataFrame({'x': x, 'y': x ** 2 / 1000 + rng.normal(size=300)})
        df.loc[0, 'y'] = np.nan
        assert suggestions(df, 'polynomial') and suggestions(df, 'scaler')

    def test_curve_away_from_zero_is_found(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(1000, 1100, 300)
        df = pd.DataFrame({'x': x, 'y': ((x - 1050) / 20) ** 2 + rng.normal(size=300)})
        assert suggestions(df, 'polynomial')

    @pytest.mark.parametrize('x', [np.repeat([0.0, 1.0], 50), np.r_[np.zeros(99), 1.0], np.r_[np.arange(98.0), 1e9, 2e9]])
    def test_degenerate_features_do_not_fail(self, x):
        df = pd.DataFrame({'x': x, 'y': np.random.default_rng(0).normal(size=100)})
        assert not suggestions(df, 'polynomial')

    def test_interactions_need_features_related_to_the_target(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame(rng.normal(size=(300, 3)), columns=['a', 'b', 'c'])
        assert not suggestions(df.assign(y=rng.normal(size=300)), 'interaction')
        assert not suggestions(df.assign(y=df['a'] + rng.normal(size=300)), 'interaction')
        found = suggestions(df.assign(y=df['a'] - df['b'] + rng.normal(size=300)), 'interaction')
        assert set(found[0]['feature'].split(', ')) == {'a', 'b'}


class TestOutliersWithoutSpread:
    @pytest.mark.parametrize('inplace', [True, False])
    @pytest.mark.parametrize('action', ['cap', 'remove', 'replace'])
    def test_mostly_one_value_is_left_alone(self, action, inplace, caplog):
        """The IQR is 0, so every other value would count as an outlier."""
        df = pd.DataFrame({'x': [0.0] * 80 + [1.0, 2.0, 3.0, 4.0] * 5})
        result = DataPreprocessor(df).handle_outliers(['x'], action=action, inplace=inplace)
        result = result.get_dataframe() if inplace else result
        pd.testing.assert_frame_equal(result, df)
        assert "'x'" in caplog.text and 'zscore' in caplog.text


class TestFeatureEngineer:
    @pytest.mark.parametrize('condition', [[1, 2], (1, 2), np.array([1, 2]), pd.Series([1, 2])])
    def test_flag_rejects_a_list(self, condition):
        """It used to be compared row by row."""
        with pytest.raises(ValidationError, match='function'):
            FeatureEngineer(pd.DataFrame({'x': [1, 5]})).create_flag_features('x', condition)

    def test_infinite_value_does_not_spoil_a_log_column(self):
        """It used to make the whole column infinite or missing. Since 3.3.0 it is an error."""
        with pytest.raises(ValidationError, match="'x'.*infinite"):
            FeatureEngineer(pd.DataFrame({'x': [-np.inf, -1.0, 2.0, np.nan]})).create_log_transform(['x'])


class TestFailuresAreRaised:
    """These used to log a message and return data that had not been converted."""

    @pytest.mark.parametrize('inplace', [True, False])
    def test_convert_dtypes(self, inplace):
        preprocessor = DataPreprocessor(pd.DataFrame({'a': ['1', '2'], 'b': ['1', 'x']}))
        before = preprocessor.get_dataframe().copy()
        with pytest.raises(ValidationError, match="'b'.*int"):
            preprocessor.convert_dtypes({'a': 'int64', 'b': 'int64'}, inplace=inplace)
        pd.testing.assert_frame_equal(preprocessor.get_dataframe(), before)

    @pytest.mark.parametrize('inplace', [True, False])
    @pytest.mark.parametrize('values, features, message', [
        (['2024-01-01', 'nope'], None, "'d'.*datetime"),
        (['2024-01-01', '2024-01-02'], ['month', 'moth'], 'moth'),
    ])
    def test_datetime_features(self, values, features, message, inplace):
        engineer = FeatureEngineer(pd.DataFrame({'d': values}))
        before = engineer.get_dataframe().copy()
        with pytest.raises(ValidationError, match=message):
            engineer.create_datetime_features('d', features, inplace=inplace)
        pd.testing.assert_frame_equal(engineer.get_dataframe(), before)

    @pytest.mark.parametrize('inplace', [True, False])
    def test_aggregations(self, inplace):
        engineer = FeatureEngineer(pd.DataFrame({'g': ['a', 'a'], 'x': [1.0, 2.0]}))
        before = engineer.get_dataframe().copy()
        with pytest.raises(ValidationError, match='men'):
            engineer.create_aggregations('g', 'x', ['mean', 'men'], inplace=inplace)
        pd.testing.assert_frame_equal(engineer.get_dataframe(), before)
