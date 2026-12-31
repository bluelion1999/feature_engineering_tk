"""Regression tests for the bugs found in the review before 3.2.1."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from feature_engineering_tk import (
    DataAnalyzer, DataPreprocessor, FeatureEngineer, FeaturePipeline, FeatureSelector, TargetAnalyzer,
    quick_analysis, select_features_auto, statistical_utils as su
)
from feature_engineering_tk.exceptions import ValidationError


@pytest.fixture
def rng():
    return np.random.default_rng(0)


class TestText:
    @pytest.mark.parametrize('dtype', [object, 'string', 'string[pyarrow]', 'category'])
    def test_punctuation_is_removed_but_letters_are_kept(self, dtype):
        """pyarrow's \\w only matches ASCII, and Python's doesn't match combining marks."""
        if dtype == 'string[pyarrow]':
            pytest.importorskip('pyarrow')
        text = ['José!', 'Zürich', 'Москва.', 'हिन्दी!', 'cafe\u0301, ok', 'I \u2665\ufe0f u', '1\ufe0f\u20e3', "it's"]
        df = pd.DataFrame({'t': pd.Series(text, dtype=dtype)})
        result = DataPreprocessor(df).clean_string_columns(['t'], ['remove_punctuation'])['t']
        assert result.tolist() == ['José', 'Zürich', 'Москва', 'हिन्दी', 'cafe\u0301 ok', 'I  u', '1', 'its']
        if dtype != 'category':
            assert result.dtype == df['t'].dtype

    def test_unusual_spaces(self):
        pytest.importorskip('pyarrow')
        df = pd.DataFrame({'t': pd.Series(['a\u00a0\u00a0b', None], dtype='string[pyarrow]')})
        result = DataPreprocessor(df).handle_whitespace_variants(['t'])['t']
        assert result[0] == 'a b' and result.isna()[1]

    def test_missing_values_stay_missing_as_text(self):
        df = pd.DataFrame({'m': ['a', None], 'f': [1.5, np.nan]})
        result = DataPreprocessor(df).convert_dtypes({'m': 'str', 'f': 'str'})
        assert result.isna().sum().tolist() == [1, 1] and result.iloc[0].tolist() == ['a', '1.5']


class TestVif:
    def test_columns_of_very_different_size(self, rng):
        a = rng.normal(size=200)
        df = pd.DataFrame({'a': a, 'b': a + rng.normal(size=200) * .1, 'ts': np.arange(200) * 86400e9 + 1.7e18})
        vif = DataAnalyzer(df).calculate_vif().set_index('feature')['VIF']
        expected = np.diag(np.linalg.inv(np.corrcoef(df.to_numpy().T)))
        np.testing.assert_allclose(vif[['a', 'b', 'ts']], expected, rtol=1e-6)

    @pytest.mark.parametrize('constant', [0.1, 1.1, [0.1, None] * 15])
    def test_constant_decimals_are_left_out(self, rng, constant):
        df = pd.DataFrame({'a': rng.normal(size=30), 'b': rng.normal(size=30), 'c': constant})
        assert set(DataAnalyzer(df).calculate_vif()['feature']) == {'a', 'b'}


class TestOutliers:
    @pytest.fixture
    def x(self, rng):
        return list(rng.normal(size=50)) + [500.0, np.inf, -np.inf, np.nan]

    @pytest.mark.parametrize('dtype', ['float64', 'Float64'])
    def test_zscore_with_infinite_values(self, x, dtype):
        """The mean and deviation became undefined, so nothing was an outlier."""
        df = pd.DataFrame({'x': pd.Series(x, dtype=dtype)})
        mask = DataAnalyzer(df).detect_outliers_zscore()['x']
        assert np.flatnonzero(mask.fillna(False)).tolist() == [50, 51, 52]
        preprocessor = DataPreprocessor(df)
        assert len(preprocessor.handle_outliers(['x'], method='zscore', action='remove')) == 51
        capped = preprocessor.handle_outliers(['x'], method='zscore', action='cap')['x'].astype(float)
        finite = np.array(x[:51])
        assert capped[50] == capped[51] == pytest.approx(finite.mean() + 3 * finite.std(ddof=1))
        assert capped[52] == pytest.approx(finite.mean() - 3 * finite.std(ddof=1))

    def test_zscore_constant_and_infinite(self):
        mask = DataAnalyzer(pd.DataFrame({'x': [1.0, 1.0, 1.0, np.inf]})).detect_outliers_zscore()['x']
        assert mask.tolist() == [False, False, False, True]

    @pytest.mark.parametrize('inplace', [False, True])
    def test_iqr_skips_booleans(self, inplace):
        preprocessor = DataPreprocessor(pd.DataFrame({'x': [1., 2, 3, 4, 100], 'f': [True, False, True, False, True]}))
        result = preprocessor.handle_outliers(['x', 'f'], action='cap', inplace=inplace)
        result = result.get_dataframe() if inplace else result
        assert result['x'].max() == 7 and result['f'].tolist() == [True, False, True, False, True]

    def test_zscore_still_accepts_booleans(self):
        mask = DataAnalyzer(pd.DataFrame({'f': [True] + [False] * 99})).detect_outliers_zscore(['f'])['f']
        assert mask.sum() == 1

    @pytest.mark.parametrize('method', ['detect_outliers_iqr', 'detect_outliers_zscore'])
    def test_text_is_skipped(self, method, caplog):
        df = pd.DataFrame({'x': [1.0] * 5 + [2.0] * 14 + [100.0], 's': list('ab') * 10})
        assert list(getattr(DataAnalyzer(df), method)(['x', 's'])) == ['x']
        assert "'s'" in caplog.text


class TestAnalysis:
    def test_quick_analysis_counts_long_text_columns(self, capsys):
        quick_analysis(pd.DataFrame({'name': [f'n{i}' for i in range(60)], 'c': list('ab') * 30, 'x': range(60)}))
        output = capsys.readouterr().out
        assert '2 categorical' in output and 'more than 50' in output and 'name' in output
        quick_analysis(pd.DataFrame({'name': [f'n{i}' for i in range(60)]}))
        assert 'No categorical columns found' not in capsys.readouterr().out

    def test_plot_distributions_skips_what_it_cant_draw(self):
        df = pd.DataFrame({'x': [1., 2, 3], 'b': [True, False, True], 'td': pd.to_timedelta([1, 2, 3], unit='D'),
                           'm': [1, 'a', 2], 's': list('abc'), 'o': pd.Series([1, 2.5, None], dtype=object)})
        analyzer = DataAnalyzer(df)
        assert analyzer.plot_distributions(['b', 'td', 'm'], show=False) is None
        assert plt.get_fignums() == []
        fig = analyzer.plot_distributions(list(df), show=False)
        assert [ax.get_xlabel() for ax in fig.axes] == ['x', 's', 'o']
        plt.close(fig)


class TestIntegerNames:
    def test_apply_custom_function_to_column_zero(self):
        result = DataPreprocessor(pd.DataFrame({'x': [1, 2], 0: [7, 8]})).apply_custom_function(
            'x', lambda v: v * 10, new_column=0)
        assert result['x'].tolist() == [1, 2] and result[0].tolist() == [10, 20]

    def test_target_named_zero_is_not_a_feature(self, rng):
        df = pd.DataFrame({0: [0, 1] * 20, 1: rng.normal(size=40)})
        selector = FeatureSelector(df, target_column=0)
        assert selector.select_by_variance() == [1] and selector.select_by_missing_values() == [1]
        assert list(selector.apply_selection([1])) == [1, 0]
        assert selector.select_by_target_correlation(k=1) == [1]
        assert 0 in select_features_auto(df, 0)[0]

    def test_feature_methods(self):
        df = pd.DataFrame({0: pd.date_range('2020', periods=2), 1: [1., 2.], 2: ['a', 'b']})
        engineer = FeatureEngineer(df)
        assert engineer.create_datetime_features(0, ['year'])['0_year'].tolist() == [2020, 2020]
        assert engineer.create_flag_features(1, 2)['1_flag'].tolist() == [0, 1]
        assert engineer.encode_categorical_ordinal(2, ['b', 'a'])[2].tolist() == [1, 0]
        assert engineer.create_aggregations(2, 1, ['mean'])['1_2_mean'].tolist() == [1, 2]
        steps = [('datetime', [0], {'features': ['year']}), ('aggregate', [1], {'group_by': 2, 'agg_funcs': ['mean']})]
        assert {'0_year', '1_2_mean'} <= set(FeaturePipeline(steps).fit_transform(df))
        for empty in (None, [], '', ()):
            with pytest.raises(ValidationError, match='group_by'):
                FeaturePipeline([('aggregate', [1], {'group_by': empty})]).fit(df)

    def test_filter_needs_true_and_false(self):
        preprocessor = DataPreprocessor(pd.DataFrame({0: [1, 2, 3], 1: [4, 5, 6]}))
        with pytest.raises(TypeError, match='boolean'):
            preprocessor.filter_rows(lambda df: (df[0] > 1).astype(int))
        for dtype in (bool, 'boolean', object):
            assert preprocessor.filter_rows(lambda df: (df[0] > 1).astype(dtype))[0].tolist() == [2, 3]
        empty = DataPreprocessor(pd.DataFrame({'a': []}))
        assert len(empty.filter_rows(pd.Series([], dtype=object))) == 0


class TestFeatures:
    def test_impute_a_category_that_was_complete_in_training(self):
        train = pd.DataFrame({'c': pd.Categorical(['a', 'b'])})
        pipeline = FeaturePipeline([('impute', ['c'], {'strategy': 'fill_value', 'fill_value': 'missing'})]).fit(train)
        assert pipeline.transform(pd.DataFrame({'c': [None]}))['c'].tolist() == ['missing']
        assert pipeline.transform(train)['c'].tolist() == ['a', 'b']

    @pytest.mark.parametrize('strategy', ['mode', 'mean'])
    def test_impute_booleans(self, strategy):
        pipeline = FeaturePipeline([('impute', ['b'], {'strategy': strategy})]).fit(pd.DataFrame({'b': [True] * 3}))
        assert pipeline.transform(pd.DataFrame({'b': [False, None]}))['b'].tolist() == [0, 1]

    @pytest.mark.parametrize('values, value', [
        (pd.array([1, None, 3], dtype='Int64'), 1), (pd.array(['x', None, 'y'], dtype='string'), 'x'),
        ([1.0, np.nan, 3.0], 1), (['x', None, 'y'], 'x'), (pd.Categorical(['x', None, 'y']), 'x'),
    ])
    def test_flags_with_missing_values(self, values, value):
        df = pd.DataFrame({'a': values})
        for condition in (value, lambda v: v == value):
            assert FeatureEngineer(df).create_flag_features('a', condition)['a_flag'].tolist() == [1, 0, 0]
            result = FeaturePipeline([('flag', ['a'], {'condition': condition})]).fit_transform(df)
            assert result['a_flag'].tolist() == [1, 0, 0]
        assert FeatureEngineer(df).create_flag_features('a', lambda v: pd.isna(v))['a_flag'].tolist() == [0, 1, 0]

    def test_flag_functions_still_see_none_and_nat(self):
        df = pd.DataFrame({'o': pd.Series(['x', None], dtype=object),
                           'd': pd.to_datetime(['2020-01-01', None]).tz_localize('UTC')})
        engineer = FeatureEngineer(df)
        assert engineer.create_flag_features('o', lambda v: v is None)['o_flag'].tolist() == [0, 1]
        assert engineer.create_flag_features('d', lambda v: v.year == 2020)['d_flag'].tolist() == [1, 0]

    def test_numbers_as_dates_give_a_warning(self, caplog):
        for values in ([20240115], pd.Series([20240115], dtype=object)):
            caplog.clear()
            FeatureEngineer(pd.DataFrame({'d': values})).create_datetime_features('d', ['year'])
            assert '1970' in caplog.text
        caplog.clear()
        result = FeatureEngineer(pd.DataFrame({'d': ['20240115']})).create_datetime_features('d', ['year'])
        assert result['d_year'].tolist() == [2024] and '1970' not in caplog.text

    @pytest.mark.parametrize('values', [
        pd.to_datetime(['2024-01-02', '2024-01-01', None]), pd.to_timedelta([2, 1, None], unit='D'),
        pd.to_datetime(['2024-01-02', '2024-01-01', None]).tz_localize('UTC'),
    ])
    def test_label_encoder_accepts_the_dates_it_was_fitted_on(self, values):
        df = pd.DataFrame({'d': values})
        engineer = FeatureEngineer(df)
        encoded = engineer.encode_categorical_label(['d'])['d']
        assert engineer.encoders['d_label'].transform(df['d'][:2]).tolist() == encoded[:2].tolist() == [1, 0]

    @pytest.mark.parametrize('inplace', [False, True])
    def test_onehot_name_clash(self, inplace):
        engineer = FeatureEngineer(pd.DataFrame({'z': ['p', 'q'], 'a': ['b', 'c'], 'a_b': [10, 20]}))
        with pytest.raises(ValidationError, match='a_b'):
            engineer.encode_categorical_onehot(['z', 'a'], inplace=inplace)
        assert list(engineer.df) == ['z', 'a', 'a_b'] and engineer.encoders == {}
        with pytest.raises(ValidationError, match='s_v'):
            FeatureEngineer(pd.DataFrame({'a': ['v'], 'b': ['v']})).encode_categorical_onehot(
                ['a', 'b'], prefix={'a': 's', 'b': 's'})

    def test_transforms_without_values(self):
        engineer = FeatureEngineer(pd.DataFrame({'a': pd.array([None, None], dtype='Int64')}))
        assert engineer.create_log_transform(['a'])['a_log'].isna().all()
        assert engineer.create_sqrt_transform(['a'])['a_sqrt'].isna().all()

    def test_selection_with_nullable_numbers(self, rng):
        df = pd.DataFrame({'x': pd.array(rng.integers(0, 9, 40), dtype='Int64'), 'z': rng.normal(size=40)})
        df['y'] = pd.array(df['x'] * 2 + rng.integers(0, 2, 40), dtype='Int64')
        assert 'x' in select_features_auto(df, 'y', 'regression')[0]
        assert FeatureSelector(df, 'y').select_by_target_correlation(k=1) == ['x']
        assert FeatureSelector(df, 'y').select_by_correlation() == ['x', 'z']


class TestTargetAnalyzer:
    @pytest.mark.parametrize('check', [False, True])
    @pytest.mark.parametrize('dtype', [bool, 'boolean'])
    def test_boolean_features(self, rng, check, dtype):
        b = rng.random(200) < .5
        df = pd.DataFrame({'b': pd.Series(b).astype(dtype), 'x': rng.normal(size=200),
                           't': (b ^ (rng.random(200) < .1)).astype(int)})
        result = TargetAnalyzer(df, 't').analyze_feature_target_relationship(check_assumptions=check)
        assert set(result['feature']) == {'b', 'x'} and result['pvalue'].iloc[0] < 1e-10

    def test_nullable_and_object_numbers(self):
        df = pd.DataFrame({'a': pd.array([1, 2, 3, 4, 5] * 10, dtype='Int64'), 'z': range(50), 't': [0, 1] * 25})
        analyzer = TargetAnalyzer(df, 't')
        assert set(analyzer.analyze_feature_target_relationship(check_assumptions=True)['feature']) == {'a', 'z'}
        assert analyzer.analyze_class_wise_statistics(include_ci=True)['a']['mean_ci_lower'].notna().all()
        plain, objects = pd.Series([1.0, 2, 4, 7, np.nan]), pd.Series([1, 2, 4, 7, None], dtype=object)
        assert su.calculate_mean_ci(objects) == su.calculate_mean_ci(plain)
        assert su.check_normality(objects) == su.check_normality(plain)
        assert su.cohens_d(objects, [1, 3]) == su.cohens_d(plain, [1, 3])
        seen = []
        su.bootstrap_ci(np.array([1, 2, 3]), lambda v: seen.append(v.dtype.kind) or v[0], n_bootstrap=1)
        assert set(seen) == {'i'}

    def test_mutual_information_leaves_out_infinite_features(self, rng, caplog):
        x = rng.normal(size=300)
        df = pd.DataFrame({'a': x, 'b': rng.normal(size=300), 't': (x > 0).astype(int)})
        expected = TargetAnalyzer(df[['a', 't']], 't').analyze_mutual_information()
        df.loc[0, 'b'] = np.inf
        result = TargetAnalyzer(df, 't').analyze_mutual_information()
        pd.testing.assert_frame_equal(result.reset_index(drop=True), expected.reset_index(drop=True))
        assert "'b'" in caplog.text
        df['t'] = df['b']
        TargetAnalyzer(df, 't', task='regression').generate_full_report()

    def test_mutual_information_with_any_labels(self, rng):
        x = rng.normal(size=300)
        df = pd.DataFrame({'a': x, 'c': np.where(x > 1, 'u', 'v'), 't': (x > 0).astype(int)})
        expected = TargetAnalyzer(df, 't').analyze_mutual_information()
        for labels in ({0: 'no', 1: 1}, {0: 5, 1: 2}, {0: pd.Timestamp('2020'), 1: pd.Timestamp('2021')}):
            target = pd.Series([labels[value] for value in df['t']], dtype=object)
            result = TargetAnalyzer(df.assign(t=target), 't', task='classification').analyze_mutual_information()
            pd.testing.assert_frame_equal(result, expected)

    def test_mixed_labels(self):
        df = pd.DataFrame({'a': range(40), 't': pd.Series([1, 'no'] * 20, dtype=object)})
        analyzer = TargetAnalyzer(df, 't')
        assert set(analyzer.get_task_info()['classes']) == {1, 'no'}
        analyzer.generate_full_report()
        analyzer.recommend_models()

    def test_undefined_effect_sizes(self, rng):
        df = pd.DataFrame({'a': rng.normal(size=100), 'k': 5.0})
        df['y'] = df['a'] + rng.normal(size=100)
        result = TargetAnalyzer(df, 'y').analyze_feature_target_relationship(report_effect_sizes=True)
        assert result.set_index('feature')['effect_interpretation'].to_dict() == {'a': 'large', 'k': 'undefined'}
        ones, more = np.full(30, 1.1), np.full(71, 1.1)
        assert su.eta_squared([ones, more])['interpretation'] == 'undefined'
        assert su.cohens_d(ones, more)['interpretation'] == 'undefined'
        assert su.cohens_d(ones, more, pooled=False)['interpretation'] == 'undefined'
        assert np.isfinite(su.cohens_d(ones, rng.normal(size=30))['cohens_d'])

    def test_unused_category(self):
        target = pd.Categorical(['hi', 'lo'] * 20, categories=['hi', 'lo', 'unused'])
        analyzer = TargetAnalyzer(pd.DataFrame({'a': range(40), 't': target}), 't')
        assert analyzer.get_class_imbalance_info()['imbalance_ratio'] == 1
        assert set(analyzer.analyze_class_distribution()['class']) == {'hi', 'lo'}

    def test_target_without_values(self):
        for target in (pd.Series([None] * 20, dtype=object), pd.Categorical([None] * 20, categories=['a'])):
            analyzer = TargetAnalyzer(pd.DataFrame({'a': range(20), 't': target}), 't', task='classification')
            assert isinstance(analyzer.recommend_models(), list)
            analyzer.generate_full_report()

    def test_constant_text_is_left_out_of_the_correction(self, rng):
        df = pd.DataFrame({'t': rng.integers(0, 2, 300)})
        df['g'] = np.where(rng.random(300) < .5 + .17 * df['t'], 'x', 'y')
        options = {'correct_multiple_tests': True, 'check_assumptions': True, 'report_effect_sizes': True}
        alone = TargetAnalyzer(df, 't').analyze_feature_target_relationship(**options)
        both = TargetAnalyzer(df.assign(k='z'), 't').analyze_feature_target_relationship(**options).set_index('feature')
        assert both.loc['g', 'pvalue_corrected'] == alone['pvalue_corrected'].iloc[0]
        assert np.isnan(both.loc['k', 'pvalue']) and both.loc['k', 'effect_interpretation'] == 'undefined'

    def test_expected_frequencies_of_large_counts(self):
        table = np.array([[60000, 40000], [40000, 60000]], dtype='int32')
        expected = su.check_chi2_expected_frequencies(table)['expected_frequencies']
        np.testing.assert_allclose(expected, stats.contingency.expected_freq(table))

    def test_index_with_the_name_of_a_column(self, rng):
        df = pd.DataFrame({'a': rng.normal(size=100), 's': rng.choice(list('xyz'), 100), 'y': rng.normal(size=100)})
        for target, task in (('y', 'regression'), ('s', 'classification')):
            plain = TargetAnalyzer(df, target, task=task)
            named = TargetAnalyzer(df.set_index('s', drop=False), target, task=task)
            pd.testing.assert_frame_equal(named.analyze_feature_target_relationship(),
                                          plain.analyze_feature_target_relationship())
            named.generate_full_report()
        for plot_type in ('box', 'violin', 'hist'):
            plt.close(named.plot_feature_by_class('a', plot_type=plot_type, show=False))

    @pytest.mark.parametrize('method', ['analyze_feature_target_relationship', 'analyze_class_wise_statistics',
                                        'analyze_mutual_information', 'analyze_feature_correlations'])
    def test_unknown_features_are_skipped(self, rng, method, caplog):
        df = pd.DataFrame({'a': rng.normal(size=100), 't': rng.normal(size=100)})
        task = 'classification' if 'class' in method else 'regression'
        analyzer = TargetAnalyzer(df.assign(t=df['t'] > 0) if task == 'classification' else df, 't', task=task)
        result = getattr(analyzer, method)(feature_columns=['a', 'nope'])
        assert len(result) == 1 and 'nope' in caplog.text
        assert len(getattr(analyzer, method)(feature_columns=('a',))) == 1
        assert len(getattr(analyzer, method)(feature_columns=['nope'])) == 0
