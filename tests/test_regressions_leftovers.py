"""Regression tests for stored label encoders, ratios, and columns that hold lists."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

from feature_engineering_tk import DataAnalyzer, DataPreprocessor, FeatureEngineer, TargetAnalyzer, quick_analysis
from feature_engineering_tk import FeaturePipeline
from feature_engineering_tk.utils import countable


def stored_label_encoder(values, tmp_path):
    engineer = FeatureEngineer(pd.DataFrame({'n': values}))
    engineer.encode_categorical_label(['n'], inplace=True)
    engineer.save_transformers(tmp_path / 't.joblib')
    engineer.load_transformers(tmp_path / 't.joblib')
    return engineer.encoders['n_label']


class TestStoredLabelEncoder:
    @pytest.mark.parametrize('new', [
        pd.Series([10, 2, 3]), pd.Series([10.0, 2.0, 3.0]), pd.Series([10, 2, 3], dtype='Int64'),
        pd.Series([10, 2, 3], dtype='category'), pd.Series(['10', '2', '3']), [10, 2, 3], np.array([10.0, 2, 3]),
        pd.DataFrame({'n': [10, 2, 3]}),
    ])
    @pytest.mark.parametrize('trained', [[2, 3, 10], [2, 3, 10, None]])
    def test_numbers(self, trained, new, tmp_path):
        """It expected text, and integers become floats as soon as one is missing."""
        encoder = stored_label_encoder(trained, tmp_path)
        assert isinstance(encoder, LabelEncoder)
        assert encoder.transform(new).tolist() == [2, 0, 1]

    def test_decimals(self, tmp_path):
        assert stored_label_encoder([0.5, 1.5, 10.0], tmp_path).transform([10, 0.5]).tolist() == [2, 0]

    def test_text(self, tmp_path):
        encoder = stored_label_encoder(['b', 'a', '1'], tmp_path)
        assert encoder.transform(pd.Series(['a', 'b'])).tolist() == [1, 2]
        with pytest.raises(ValueError, match='unseen'):
            encoder.transform(pd.Series(['1.0']))  # text, so not the same as '1'

    @pytest.mark.parametrize('new', [[4], [np.nan], pd.Series([None], dtype='Int64')])
    def test_unknown_and_missing_values_still_raise(self, new, tmp_path):
        with pytest.raises(ValueError, match='unseen'):
            stored_label_encoder([2, 3, 10], tmp_path).transform(new)


class TestRatio:
    @pytest.mark.parametrize('dtype', ['float64', 'Float64'])
    @pytest.mark.parametrize('inplace', [False, True])
    def test_denominator_that_cancels_epsilon(self, inplace, dtype):
        """-epsilon + epsilon is 0, so the ratio was infinite."""
        df = pd.DataFrame({'a': [1.0, 1.0, 1.0, 1.0], 'b': pd.Series([-1e-8, 0.0, 2.0, None], dtype=dtype)})
        result = FeatureEngineer(df).create_ratio_features('a', 'b', name='r', inplace=inplace)
        ratios = (result.get_dataframe() if inplace else result)['r'].astype('Float64').to_numpy(float, na_value=np.nan)
        np.testing.assert_allclose(ratios, [-1e8, 1e8, 0.5, np.nan])

    def test_in_a_pipeline(self):
        df = pd.DataFrame({'a': [1.0, 1.0], 'b': [-1.0, 1.0]})
        result = FeaturePipeline([('ratio', ['a', 'b'], {'epsilon': 1.0, 'name': 'r'})]).fit_transform(df)
        assert result['r'].tolist() == [-1, 0.5]

    def test_epsilon_of_zero(self):
        result = FeatureEngineer(pd.DataFrame({'a': [1.0], 'b': [0.0]})).create_ratio_features('a', 'b', epsilon=0)
        assert np.isinf(result.iloc[0, 2])


class TestColumnsOfLists:
    @pytest.fixture
    def df(self):
        return pd.DataFrame({
            'tags': [['x', 'y'], ['x', 'y'], ['z'], None] * 5,
            'same': [{'k': 1}] * 20,
            'vector': [np.arange(2000), np.arange(2000), np.zeros(2000), np.ones(2000)] * 5,
            'n': [1.0, 1.0, 2.0, 3.0] * 5,
        })

    def test_quick_analysis(self, df, capsys):
        quick_analysis(df)
        assert 'tags' in capsys.readouterr().out

    def test_counts(self, df):
        analyzer = DataAnalyzer(df)
        assert analyzer.get_basic_info()['duplicates'][0] == 17
        counts = analyzer.get_cardinality_info().set_index('column')['unique_count']
        assert counts.to_dict() == {'tags': 2, 'same': 1, 'vector': 3, 'n': 3}
        summary = analyzer.get_categorical_summary().set_index('column')
        assert summary.loc['tags', 'top_value'] == "['x', 'y']" and summary.loc['tags', 'top_value_freq'] == 10

    @pytest.mark.parametrize('df', [
        pd.DataFrame(index=[1, 2]),
        pd.DataFrame([[1, 'a', 'b'], [1, 'a', 'b']], columns=['n', 'x', 'z'], index=[0, 0]),
        pd.DataFrame({'mixed': pd.Series([1, 'a', None, 1], dtype=object)}),
    ])
    def test_other_data_is_not_changed(self, df):
        assert countable(df) is df
        pd.testing.assert_frame_equal(DataPreprocessor(df).remove_duplicates(), df.drop_duplicates())

    def test_a_list_after_other_values(self):
        assert countable(pd.Series([1, 'a', [2], [2]], dtype=object)).nunique() == 3

    def test_long_arrays_are_compared_in_full(self):
        a, b = np.zeros(5000), np.zeros(5000)
        b[2500] = 1
        assert DataAnalyzer(pd.DataFrame({'v': [a, b]})).get_cardinality_info()['unique_count'][0] == 2

    @pytest.mark.parametrize('inplace', [False, True])
    def test_preprocessing(self, df, inplace):
        def run(method, *args, **kwargs):
            result = getattr(DataPreprocessor(df), method)(*args, inplace=inplace, **kwargs)
            return result.get_dataframe() if inplace else result

        quality = DataPreprocessor(df).validate_data_quality()
        assert quality['duplicate_rows'] == 17 and quality['constant_columns'] == ['same']
        assert list(run('remove_constant_columns')) == ['tags', 'vector', 'n']
        assert list(run('remove_high_cardinality_columns')) == list(df.columns)
        unique = run('remove_duplicates')
        assert len(unique) == 3 and unique['tags'].iloc[0] == ['x', 'y']
        assert len(run('remove_duplicates', ['tags'], keep=False)) == 0
        assert run('handle_whitespace_variants', ['tags'])['tags'].iloc[0] == ['x', 'y']

    @pytest.mark.parametrize('task', ['classification', 'regression'])
    def test_target_analyzer(self, df, task):
        df = df.assign(y=[0, 1] * 10 if task == 'classification' else np.arange(20.0))
        analyzer = TargetAnalyzer(df, 'y', task=task)
        assert analyzer.analyze_data_quality()['constant_features'] == ['same']
        assert analyzer.generate_full_report()['task'] == task
        analyzer.suggest_feature_engineering()
