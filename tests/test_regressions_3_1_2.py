"""Regression tests for the bugs fixed after 3.1.1."""

import logging

import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import DataAnalyzer, FeatureEngineer


class TestIntegerOverflow:
    """Integer columns wrapped around when a result didn't fit their type."""

    @pytest.mark.parametrize('dtype', ['int8', 'int16', 'int32', 'uint8', 'int64', 'Int8', 'Int64'])
    def test_powers_and_products(self, dtype):
        df = pd.DataFrame({'a': [100, 2], 'b': [90, 3], 'c': [80, 4]}).astype(dtype)
        engineer = FeatureEngineer(df)

        squared = engineer.create_polynomial_features(['a', 'b'])
        assert squared['a_squared'].tolist() == [10_000, 4]
        assert squared['a_x_b'].tolist() == [9_000, 6]
        assert pd.api.types.is_integer_dtype(squared['a_x_b'])

        assert engineer.create_polynomial_features(['a'], degree=3)['a_cubed'].tolist() == [1_000_000, 8]
        triple = engineer.create_polynomial_features(['a', 'b', 'c'], degree=3, interaction_only=True)
        assert triple['a_x_b_x_c'].tolist() == [720_000, 24]
        assert squared['a'].dtype == df['a'].dtype

    @pytest.mark.parametrize('dtype', ['int64', 'Int64'])
    def test_results_too_large_for_int64_become_floats(self, dtype):
        df = pd.DataFrame({'a': [-5 * 10**9, 3], 'b': [4 * 10**9, 2]}).astype(dtype)
        result = FeatureEngineer(df).create_polynomial_features(['a', 'b'])
        assert result['a_squared'].tolist() == [2.5e19, 9.0]
        assert result['a_x_b'].tolist() == [-2e19, 6.0]

    def test_integer_product_before_a_float(self):
        df = pd.DataFrame({'a': np.array([100], dtype='int8'), 'b': np.array([100], dtype='int8'), 'c': [0.5]})
        result = FeatureEngineer(df).create_polynomial_features(['a', 'b', 'c'], degree=3, interaction_only=True)
        assert result['a_x_b_x_c'].tolist() == [5000.0]

    def test_missing_values_stay_missing(self):
        df = pd.DataFrame({'a': pd.array([100, None], dtype='Int8'), 'e': pd.array([None, None], dtype='Int8')})
        result = FeatureEngineer(df).create_polynomial_features(['a', 'e'])
        assert result['a_squared'].isna().tolist() == [False, True]
        assert result['a_squared'][0] == 10_000
        assert result['a_x_e'].isna().all()

    @pytest.mark.parametrize('dtype', ['int8', 'Int8'])
    def test_log_offset(self, dtype):
        df = pd.DataFrame({'a': [-128, -100, 100]}).astype(dtype)
        result = FeatureEngineer(df).create_log_transform(['a'])
        np.testing.assert_allclose(result['a_log'].astype(float), np.log([1, 29, 229]))


class TestOrdinalMissingValues:
    """Missing values were encoded as -1, below the lowest category."""

    @pytest.mark.parametrize('inplace', [False, True])
    def test_text(self, inplace):
        df = pd.DataFrame({'s': ['low', None, 'high', np.nan]})
        result = FeatureEngineer(df).encode_categorical_ordinal('s', ['low', 'high'], inplace=inplace)
        result = result.get_dataframe() if inplace else result
        np.testing.assert_array_equal(result['s'], [0, np.nan, 1, np.nan])

    @pytest.mark.parametrize('values', [
        pd.Series([1, 2, None]),
        pd.Series([1, 2, None], dtype='Int64'),
        pd.Series([1, 2, None], dtype='category'),
        pd.Series([1, 2, None], dtype=object),
    ])
    def test_numbers(self, values):
        result = FeatureEngineer(pd.DataFrame({'n': values})).encode_categorical_ordinal('n', [2, 1])
        np.testing.assert_array_equal(result['n'].astype(float), [1, 0, np.nan])

    def test_unlisted_values_are_minus_one_with_a_warning(self, caplog):
        df = pd.DataFrame({'s': ['low', 'typo', 'high']})
        with caplog.at_level(logging.WARNING):
            result = FeatureEngineer(df).encode_categorical_ordinal('s', ['low', 'high'])
        assert result['s'].tolist() == [0, -1, 1]
        assert 'typo' in caplog.text

    def test_no_warning_when_everything_is_listed(self, caplog):
        with caplog.at_level(logging.WARNING):
            FeatureEngineer(pd.DataFrame({'s': ['low', None]})).encode_categorical_ordinal('s', ['low', 'high'])
        assert not caplog.records

    def test_a_category_can_be_missing(self):
        """Listing NaN as a category was allowed, and still is."""
        df = pd.DataFrame({'s': ['low', np.nan]}, dtype=object)
        result = FeatureEngineer(df).encode_categorical_ordinal('s', ['low', np.nan])
        assert result['s'][0] == 0

    def test_stored_encoder(self, tmp_path):
        engineer = FeatureEngineer(pd.DataFrame({'s': ['low', 'high']}))
        engineer.encode_categorical_ordinal('s', ['low', 'high'], inplace=True)
        engineer.save_transformers(tmp_path / 't.joblib')
        engineer.load_transformers(tmp_path / 't.joblib')
        encoder = engineer.encoders['s_ordinal']
        new = pd.DataFrame({'s': ['high', np.nan, 'typo']}, dtype=object)
        np.testing.assert_array_equal(encoder.transform(new).ravel(), [1, np.nan, -1])
        assert encoder.inverse_transform([[1.0]])[0, 0] == 'high'


class TestStoredOneHotEncoder:
    """Whole numbers arriving as floats, or the reverse, were encoded as all zeros."""

    @staticmethod
    def encoder(values, tmp_path, **options):
        engineer = FeatureEngineer(pd.DataFrame({'n': values}))
        expected = engineer.encode_categorical_onehot(['n'], **options)
        engineer.save_transformers(tmp_path / 't.joblib')
        loaded = FeatureEngineer(pd.DataFrame({'n': [0]}))
        loaded.load_transformers(tmp_path / 't.joblib')
        return loaded.encoders['n_onehot'], expected

    @pytest.mark.parametrize('train', [[1, 2, 10], [1.0, 2.0, 10.0]])
    @pytest.mark.parametrize('new', [
        pd.Series([10, 1, 3]),
        pd.Series([10.0, 1.0, 3.0]),
        pd.Series([10, 1, None]),
        pd.Series([10, 1, None], dtype='Int64'),
        pd.Series(['10', '1', '3']),
        pd.Series(['10.0', '1.0', 'nan']),
    ])
    def test_numbers_match_by_value(self, train, new, tmp_path):
        encoder, _ = self.encoder(train, tmp_path)
        encoded = encoder.transform(pd.DataFrame({'n': new}))
        np.testing.assert_array_equal(encoded, [[0, 0, 1], [1, 0, 0], [0, 0, 0]])

    def test_text_that_looks_like_numbers_is_matched_exactly(self, tmp_path):
        encoder, _ = self.encoder(['01', '02'], tmp_path)
        encoded = encoder.transform(pd.DataFrame({'n': ['01', '1', '1.0']}))
        np.testing.assert_array_equal(encoded, [[1, 0], [0, 0], [0, 0]])

    def test_large_identifiers_are_not_confused(self, tmp_path):
        encoder, _ = self.encoder([2**53, 2**53 + 2], tmp_path)
        encoded = encoder.transform(pd.DataFrame({'n': [2**53 + 1, 2**53 + 2]}))
        np.testing.assert_array_equal(encoded, [[0, 0], [0, 1]])

    @pytest.mark.parametrize('values', [['x', None, 'y'], [True, False, True], [1.5, None, 2.0]])
    @pytest.mark.parametrize('options', [{}, {'dummy_na': True}, {'drop_first': True}])
    def test_accepts_the_original_column(self, values, options, tmp_path):
        """No conversion to text is needed any more."""
        encoder, expected = self.encoder(values, tmp_path, **options)
        encoded = encoder.transform(pd.DataFrame({'n': values}))
        np.testing.assert_array_equal(encoded, expected)
        assert list(encoder.get_feature_names_out()) == list(expected.columns)

    def test_wrong_column_is_still_an_error(self, tmp_path):
        encoder, _ = self.encoder([1, 2], tmp_path)
        with pytest.raises(ValueError):
            encoder.transform(pd.DataFrame({'other': [1]}))


class TestVif:
    @staticmethod
    def frame():
        rng = np.random.default_rng(0)
        return pd.DataFrame({'a': rng.integers(0, 50, 60), 'b': rng.normal(size=60), 'c': rng.normal(size=60)})

    def test_nullable_integers_with_missing_values(self):
        plain = self.frame().astype({'a': float})
        plain.loc[3, 'a'] = np.nan
        nullable = plain.astype({'a': 'Int64'})
        pd.testing.assert_frame_equal(DataAnalyzer(nullable).calculate_vif(), DataAnalyzer(plain).calculate_vif())

    def test_columns_left_out_are_named(self, caplog):
        df = self.frame().assign(infinite=[np.inf] + [1.0] * 59, constant=1)
        with caplog.at_level(logging.WARNING):
            result = DataAnalyzer(df).calculate_vif()
        assert sorted(result['feature']) == ['a', 'b', 'c']
        assert 'infinite' in caplog.text and 'constant' in caplog.text

    def test_text_columns_are_skipped(self):
        df = self.frame().assign(t='x')
        result = DataAnalyzer(df).calculate_vif(columns=['a', 'b', 't'])
        assert sorted(result['feature']) == ['a', 'b']


class TestBinning:
    def test_warns_about_values_outside_the_edges(self, caplog):
        df = pd.DataFrame({'a': [0, 1.0, 5, 11, np.nan]})
        with caplog.at_level(logging.WARNING):
            result = FeatureEngineer(df).create_binning('a', [0, 5, 10])
        assert result['a_binned'].isna().tolist() == [True, False, False, True, True]
        assert '2 value(s)' in caplog.text

    def test_no_warning_when_all_values_fit(self, caplog):
        with caplog.at_level(logging.WARNING):
            FeatureEngineer(pd.DataFrame({'a': [1.0, 5, np.nan]})).create_binning('a', [0, 5, 10])
        assert not caplog.records

    def test_numpy_integer_uses_the_strategy(self):
        df = pd.DataFrame({'a': [1.0, 2, 3, 4, 5, 6, 7, 1000]})
        engineer = FeatureEngineer(df)
        expected = engineer.create_binning('a', 4, strategy='quantile')
        pd.testing.assert_frame_equal(engineer.create_binning('a', np.int64(4), strategy='quantile'), expected)
