"""Regression tests for the bugs fixed after 3.1.2."""

import logging

import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import DataAnalyzer, DataPreprocessor, FeatureEngineer, TargetAnalyzer


class TestLabelOrder:
    """Numbers were sorted as text, so 10 came before 2."""

    @pytest.mark.parametrize('values', [
        pd.Series([10, 2, 1, 2]),
        pd.Series([10, 2, 1, 2], dtype='Int64'),
        pd.Series([10, 2, 1, 2], dtype='category'),
        pd.Series([10, 2, 1, 2], dtype=object),
        pd.Series([1.5, -3.0, -20.0, -3.0]),
    ])
    @pytest.mark.parametrize('inplace', [False, True])
    def test_numbers(self, values, inplace):
        engineer = FeatureEngineer(pd.DataFrame({'n': values}))
        result = engineer.encode_categorical_label(['n'], inplace=inplace)
        result = result.get_dataframe() if inplace else result
        assert result['n'].tolist() == [2, 1, 0, 1]

    def test_missing_values_stay_missing(self):
        result = FeatureEngineer(pd.DataFrame({'n': [10, None, 2]})).encode_categorical_label(['n'])
        np.testing.assert_array_equal(result['n'], [1, np.nan, 0])

    def test_text_keeps_its_order(self):
        result = FeatureEngineer(pd.DataFrame({'t': ['10', '2', '1']})).encode_categorical_label(['t'])
        assert result['t'].tolist() == [1, 2, 0]

    def test_stored_encoder_gives_the_same_codes(self, tmp_path):
        engineer = FeatureEngineer(pd.DataFrame({'n': [10, 2, 1]}))
        engineer.encode_categorical_label(['n'], inplace=True)
        engineer.save_transformers(tmp_path / 't.joblib')
        engineer.load_transformers(tmp_path / 't.joblib')
        encoder = engineer.encoders['n_label']
        assert encoder.transform(['1', '2', '10']).tolist() == [0, 1, 2]
        assert encoder.inverse_transform([2, 0]).tolist() == ['10', '1']


@pytest.mark.parametrize('new', [[2.0, 1.0], [2, 1]])
def test_stored_one_hot_encoder_matches_numbers_from_a_category_column(new):
    engineer = FeatureEngineer(pd.DataFrame({'n': pd.Series([1, 2], dtype='category')}))
    engineer.encode_categorical_onehot(['n'])
    encoded = engineer.encoders['n_onehot'].transform(pd.DataFrame({'n': new}))
    np.testing.assert_array_equal(encoded, [[0, 1], [1, 0]])


class TestIqrOutliers:
    """With equal quartiles, every value but the most common one was an outlier."""

    def test_mostly_constant_column(self, caplog):
        df = pd.DataFrame({'flat': [0] * 9 + [1, 2], 'x': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100]})
        with caplog.at_level(logging.WARNING):
            outliers = DataAnalyzer(df).detect_outliers_iqr()
        assert list(outliers) == ['x']
        assert 'flat' in caplog.text

    def test_constant_and_empty_columns_need_no_warning(self, caplog):
        df = pd.DataFrame({'constant': [1.0] * 5, 'empty': [np.nan] * 5})
        with caplog.at_level(logging.WARNING):
            assert DataAnalyzer(df).detect_outliers_iqr() == {}
        assert not caplog.records

    def test_agrees_with_handle_outliers(self, caplog):
        df = pd.DataFrame({'flat': [0] * 9 + [1, 2]})
        with caplog.at_level(logging.WARNING):
            result = DataPreprocessor(df).handle_outliers(['flat'], method='iqr', action='remove')
        pd.testing.assert_frame_equal(result, df)
        assert len(caplog.records) == 1


class TestBinningSuggestion:
    @staticmethod
    def binned(df, **options):
        found = TargetAnalyzer(df, 'y', task='classification').suggest_feature_engineering(**options)
        return [s['feature'] for s in found if s['category'] == 'binning']

    @staticmethod
    def frame(n=300):
        rng = np.random.default_rng(0)
        y = np.tile(['a', 'b'], n // 2)
        spread = np.where(y == 'a', 0.5, 2)
        return pd.DataFrame({
            'middle': rng.normal(0, spread),
            'linear': rng.normal(size=n) + (y == 'a'),
            'noise': rng.normal(size=n),
            'y': y,
        })

    def test_only_the_useful_feature(self):
        assert self.binned(self.frame()) == ['middle']

    def test_strongest_three(self):
        df = self.frame()
        for i in range(4):
            df[f'm{i}'] = df['middle'] + np.random.default_rng(i).normal(0, 0.1, len(df))
        assert len(self.binned(df)) == 3

    def test_missing_infinite_and_nullable_values(self):
        df = self.frame()
        df.loc[:4, 'middle'] = [np.nan, np.nan, np.inf, -np.inf, np.nan]
        df['whole'] = (df['noise'] * 100).round().astype('Int64')
        df.loc[7, 'whole'] = pd.NA
        df.loc[9, 'y'] = None
        assert 'whole' not in self.binned(df)

    def test_data_too_small_to_tell(self):
        assert self.binned(self.frame(12)) == []

    def test_empty_bins_between_repeated_values(self):
        # The 80% quantile is 1.2, and no value lies between 1 and 1.2
        df = pd.DataFrame({'x': [0] * 40 + [1] * 40 + [2] * 20, 'y': ['a', 'b'] * 50})
        assert self.binned(df) == []

    def test_constant_and_binary_features(self):
        df = self.frame().assign(constant=1.0, flag=[0, 0, 1] * 100)
        assert self.binned(df) == ['middle']
