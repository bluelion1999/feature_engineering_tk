"""Regression tests for silent data loss in DataPreprocessor and broken report files."""

import json
import logging

import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import DataPreprocessor, FeatureEngineer, TargetAnalyzer, ValidationError


def run(df, method, *args, inplace=False, **kwargs):
    preprocessor = DataPreprocessor(df)
    result = getattr(preprocessor, method)(*args, inplace=inplace, **kwargs)
    if inplace:
        assert result is preprocessor
        return preprocessor.get_dataframe()
    return result


both = pytest.mark.parametrize('inplace', [False, True])


class TestRowsAndColumnsLostByMistake:
    @both
    def test_outliers_with_a_repeated_index(self, inplace):
        """Rows that shared an index label with an outlier were removed too."""
        df = pd.DataFrame({'a': [1, 2, 3, 4, 100, 5]}, index=[0, 1, 2, 3, 0, 1])
        assert run(df, 'handle_outliers', ['a'], inplace=inplace)['a'].tolist() == [1, 2, 3, 4, 5]

    @both
    @pytest.mark.parametrize('subset', [['typo'], ['id', 'typo']])
    def test_duplicates_with_an_unknown_column(self, subset, inplace, caplog):
        """Dropping the unknown column from the subset removed rows that aren't duplicates."""
        df = pd.DataFrame({'id': [1, 1, 1], 'b': [1, 2, 2]})
        with caplog.at_level(logging.WARNING):
            pd.testing.assert_frame_equal(run(df, 'remove_duplicates', subset, inplace=inplace), df)
        assert 'typo' in caplog.text

    @both
    @pytest.mark.parametrize('subset, expected', [('id', 1), (['id', 'id'], 1), ([], 2), (None, 2)])
    def test_other_ways_to_name_the_subset(self, subset, expected, inplace, caplog):
        df = pd.DataFrame({'id': [1, 1, 1], 'b': [1, 2, 2]})
        with caplog.at_level(logging.WARNING):
            assert len(run(df, 'remove_duplicates', subset, inplace=inplace)) == expected
        assert not caplog.records

    @both
    def test_measurements_are_not_identifiers(self, inplace):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({'income': rng.normal(size=30), 'nullable': pd.array(rng.normal(size=30), dtype='Float64'),
                           'code': [f'c{i}' for i in range(30)], 'number': range(30),
                           'float_id': np.arange(30.0), 'group': ['a', 'b'] * 15})
        result = run(df, 'remove_high_cardinality_columns', inplace=inplace)
        assert list(result.columns) == ['income', 'nullable', 'group']
        quality = DataPreprocessor(df).validate_data_quality()
        assert quality['high_cardinality_columns'] == ['code', 'number', 'float_id']

    @both
    def test_constant_columns_without_rows(self, inplace):
        assert list(run(pd.DataFrame({'a': [], 'b': []}), 'remove_constant_columns', inplace=inplace)) == ['a', 'b']

    def test_validate_without_rows(self):
        assert DataPreprocessor(pd.DataFrame({'a': []})).validate_data_quality()['shape'] == (0, 1)

    @both
    def test_sample_needs_a_size(self, inplace):
        with pytest.raises(ValueError, match='n or frac'):
            run(pd.DataFrame({'a': range(50)}), 'sample_data', inplace=inplace)


class TestColumnNames:
    @both
    def test_rename_to_an_existing_name(self, inplace):
        with pytest.raises(ValidationError, match='b'):
            run(pd.DataFrame({'a': [1], 'b': [2]}), 'rename_columns', {'a': 'b'}, inplace=inplace)

    def test_swapping_names_is_allowed(self):
        assert list(run(pd.DataFrame({'a': [1], 'b': [2]}), 'rename_columns', {'a': 'b', 'b': 'a'})) == ['b', 'a']

    def test_rename_warns_about_unknown_columns(self, caplog):
        with caplog.at_level(logging.WARNING):
            run(pd.DataFrame({'a': [1]}), 'rename_columns', {'typo': 'b'})
        assert 'typo' in caplog.text

    def test_reorder_with_a_repeated_name(self):
        assert list(run(pd.DataFrame({'a': [1], 'b': [2]}), 'reorder_columns', ['b', 'b'])) == ['b', 'a']


class TestText:
    MIXED = pd.DataFrame({'a': [' X  Y ', 5, None, True]}, dtype=object)

    @both
    @pytest.mark.parametrize('method, args, expected', [
        ('clean_string_columns', (['a'],), 'x  y'),
        ('clean_string_columns', (['a'], ['remove_punctuation', 'remove_digits', 'upper']), ' X  Y '),
        ('handle_whitespace_variants', (['a'],), 'X Y'),
    ])
    def test_other_values_in_a_text_column_are_kept(self, method, args, expected, inplace):
        """Numbers became missing."""
        result = run(self.MIXED, method, *args, inplace=inplace)['a'].tolist()
        assert result[0] == expected and result[1] == 5 and result[2] is None and result[3] is True

    @pytest.mark.parametrize('method', ['clean_string_columns', 'handle_whitespace_variants'])
    def test_category_column_of_numbers(self, method):
        df = pd.DataFrame({'a': pd.Categorical([1, 2])})
        pd.testing.assert_frame_equal(run(df, method, ['a']), df)

    def test_text_categories(self):
        df = pd.DataFrame({'a': pd.Categorical([' X', 'y ', None])})
        result = run(df, 'clean_string_columns', ['a'])['a']
        assert result[:2].tolist() == ['x', 'y'] and pd.isna(result[2])

    def test_length_of_a_category_column_of_numbers(self):
        assert run(pd.DataFrame({'a': pd.Categorical([1, 2])}), 'extract_string_length', ['a'])['a_length'].isna().all()

    @pytest.mark.parametrize('values, dtype, expected, result_dtype', [
        ([[1, 2], [3]], object, [2, 1], 'int64'),
        (['ab', 'c'], object, [2, 1], 'int64'),
        (['ab', 5], object, [2, None], 'float64'),
        (['ab', None], 'string', [2, None], 'Int64'),
        (['ab', None], 'category', [2, None], 'float64'),
        ([], object, [], 'int64'),
    ])
    def test_lengths(self, values, dtype, expected, result_dtype):
        df = pd.DataFrame({'a': pd.Series(values, dtype=dtype)}).set_axis([0] * len(values))
        lengths = run(df, 'extract_string_length', ['a'])['a_length']
        assert [None if pd.isna(n) else n for n in lengths] == expected
        assert lengths.dtype == result_dtype


class TestConvert:
    @both
    @pytest.mark.parametrize('values, dtype', [
        ([300, 2], 'int8'), ([-1, 2], 'uint8'), ([70000.0, 2.0], 'int16'),
        (pd.Categorical([300, 2]), 'int8'), (['300', '2'], 'int8'), (np.array([300, 2], dtype=object), 'int8'),
        ([1e300, 1.0], 'float32'), (['1e300', '1'], 'float32'), (pd.array([1e300, None], dtype='Float64'), 'Float32'),
        (['False', 'True'], 'bool'), ([1.0, np.nan], 'bool'), ([True, None], bool),
    ])
    def test_values_that_would_change_meaning(self, values, dtype, inplace):
        """300 became 44, and 'False' and missing values became True."""
        with pytest.raises(ValidationError):
            run(pd.DataFrame({'a': values}), 'convert_dtypes', {'a': dtype}, inplace=inplace)

    @pytest.mark.parametrize('dtype', [float, object, 'category'])
    def test_dropping_decimals_warns(self, dtype, caplog):
        with caplog.at_level(logging.WARNING):
            assert run(pd.DataFrame({'a': pd.Series([1.9, 2.0], dtype=dtype)}), 'convert_dtypes', {'a': 'int64'})['a'].tolist() == [1, 2]
        assert '1 value(s)' in caplog.text

    @pytest.mark.parametrize('values, dtype, expected', [
        ([1.0, 2.0], 'int8', [1, 2]), (['1', '2'], 'int64', [1, 2]), ([0, 1], 'bool', [False, True]),
        ([True, False], 'int64', [1, 0]), ([2**62 + 1, 1], 'Int64', [2**62 + 1, 1]),
        ([str(2**62 + 1), '1'], 'int64', [2**62 + 1, 1]), ([np.inf, 1.0], 'float32', [np.inf, 1]),
        (['a', 'b'], 'category', ['a', 'b']), (pd.Categorical([3, 2]), 'int8', [3, 2]),
    ])
    def test_safe_conversions(self, values, dtype, expected, caplog):
        with caplog.at_level(logging.WARNING):
            result = run(pd.DataFrame({'a': values}), 'convert_dtypes', {'a': dtype})
        assert result['a'].tolist() == expected
        assert not caplog.records


class TestNumbers:
    @both
    @pytest.mark.parametrize('strategy, expected', [('mean', 4 / 3), ('median', 1.0)])
    def test_filling_nullable_integers(self, strategy, expected, inplace):
        df = pd.DataFrame({'a': pd.array([1, 1, None, 2], dtype='Int64')})
        assert run(df, 'handle_missing_values', strategy, inplace=inplace)['a'][2] == pytest.approx(expected)

    def test_fractional_median_of_nullable_integers(self):
        df = pd.DataFrame({'a': pd.array([1, 2, None], dtype='Int64')})
        assert run(df, 'handle_missing_values', 'median')['a'][2] == 1.5

    def test_clipping_nullable_integers_to_fractions(self):
        df = pd.DataFrame({'a': pd.array([1, 5, None], dtype='Int64')})
        result = run(df, 'clip_values', 'a', 1.5, 4.5)['a']
        assert result[:2].tolist() == [1.5, 4.5] and pd.isna(result[2])

    @both
    def test_outliers_are_replaced_with_the_mean_of_the_other_values(self, inplace):
        """The outlier was part of the mean, so its replacement was an outlier too."""
        df = pd.DataFrame({'a': [1, 2, 3, 4, 1e6]})
        result = run(df, 'handle_outliers', ['a'], action='replace', replace_with='mean', inplace=inplace)
        assert result['a'].tolist() == [1, 2, 3, 4, 2.5]

    @both
    def test_filling_a_category_column_with_a_new_value(self, inplace):
        df = pd.DataFrame({'a': pd.Categorical(['x', None]), 'b': ['y', None]})
        result = run(df, 'handle_missing_values', 'fill_value', fill_value='none', inplace=inplace)
        assert result['a'].tolist() == ['x', 'none'] and result['b'].tolist() == ['y', 'none']
        assert isinstance(result['a'].dtype, pd.CategoricalDtype)

    @both
    @pytest.mark.parametrize('kind', [dict, pd.Series])
    @pytest.mark.parametrize('value', ['x', 'new'])
    def test_filling_each_column_with_its_own_value(self, value, kind, inplace):
        df = pd.DataFrame({'a': pd.Categorical(['x', None]), 'b': [1.0, None], 'c': pd.Categorical(['z', None])})
        result = run(df, 'handle_missing_values', 'fill_value', fill_value=kind({'a': value, 'b': 0}), inplace=inplace)
        assert result['a'].tolist() == ['x', value] and result['b'].tolist() == [1, 0]
        assert pd.isna(result['c'][1])


def test_history_exports_any_parameter(tmp_path):
    preprocessor = DataPreprocessor(pd.DataFrame({'a': [1, None]}))
    preprocessor.convert_dtypes({'a': float}, inplace=True)
    preprocessor.handle_missing_values('fill_value', fill_value=np.int64(3), inplace=True)
    preprocessor.export_summary(tmp_path / 'h.json', format='json')
    operations = json.loads((tmp_path / 'h.json').read_text())['operations']
    assert operations[1]['parameters']['fill_value'] == 3


@pytest.fixture(params=['classification', 'regression'])
def analyzer(request):
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 40)
    X = pd.DataFrame({'a<b>&c': rng.normal(size=80) + y, 'p|q': rng.choice(['x|1', '<i>z</i>'], 80),
                      'const': 1, 'copy': 0.0, 'gaps': rng.normal(size=80)})
    X.loc[:20, 'gaps'] = np.nan
    X['copy'] = X['a<b>&c'] * 2
    return TargetAnalyzer(X.assign(y=y if request.param == 'classification' else rng.normal(size=80)), 'y',
                          task=request.param)


class TestReports:
    def test_json_is_valid_and_keeps_types(self, analyzer, tmp_path):
        analyzer.export_report(tmp_path / 'r.json', format='json')

        def reject(token):
            raise AssertionError(f'{token} is not valid JSON')
        report = json.loads((tmp_path / 'r.json').read_text(), parse_constant=reject)

        assert report['task_info']['missing_count'] == 0
        if analyzer.task == 'classification':
            assert report['imbalance']['is_balanced'] is True
            assert report['imbalance']['majority_class'] == 0
        else:
            assert isinstance(report['distribution']['is_normal'], bool)
        constant = [r for r in report['relationships'] if r['feature'] == 'const'][0]
        assert constant['pvalue'] is None
        assert 'Infinity' in [v['VIF'] for v in report['vif']] or max(v['VIF'] for v in report['vif']) > 1e6

    def test_html_escapes_names(self, analyzer, tmp_path):
        analyzer.export_report(tmp_path / 'r.html', format='html')
        text = (tmp_path / 'r.html').read_text(encoding='utf-8')
        assert 'a&lt;b&gt;&amp;c' in text and 'a<b>' not in text
        assert '<table>' in text

    def test_markdown_tables_keep_their_columns(self, analyzer, tmp_path):
        analyzer.export_report(tmp_path / 'r.md', format='markdown')
        lines = (tmp_path / 'r.md').read_text(encoding='utf-8').splitlines()
        table = [line for line in lines if line.startswith('| p\\|q |')]
        header = [line for line in lines if line.startswith('| Feature | Test Type')][0]
        assert table and table[0].replace('\\|', '').count('|') == header.count('|')
        assert not any('a<b>' in line for line in lines)

    @pytest.mark.parametrize('format', ['json', 'html', 'markdown'])
    def test_columns_named_with_numbers(self, analyzer, format, tmp_path):
        numbered = analyzer.df.set_axis(np.arange(6), axis=1)
        TargetAnalyzer(numbered, 5, task=analyzer.task).export_report(tmp_path / 'r', format=format)
        assert (tmp_path / 'r').stat().st_size > 100

    def test_suggestions_for_columns_named_with_numbers(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=(2, 200))
        df = pd.DataFrame({0: a, 1: b, 2: a + b})
        found = TargetAnalyzer(df, 2, task='regression').suggest_feature_engineering()
        assert any(s['feature'] == '0, 1' or s['feature'] == '1, 0' for s in found)


def test_aggregation_with_columns_named_with_numbers():
    result = FeatureEngineer(pd.DataFrame({0: ['x', 'x'], 1: [1.0, 3.0]})).create_aggregations([0], 1, ['mean'])
    assert result['1_0_mean'].tolist() == [2, 2]
