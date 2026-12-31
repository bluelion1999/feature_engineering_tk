"""Regression tests for FeatureSelector, plots, and rows that share index labels."""

import logging

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import FeatureSelector, TargetAnalyzer, select_features_auto
from feature_engineering_tk.exceptions import InvalidMethodError, ValidationError

matplotlib.use('Agg')  # a plot window would wait for someone to close it


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 60))
    return pd.DataFrame({'a': a, 'b': b, 'constant': 1.0, 'y': a + rng.normal(size=60)})


def regression(df):
    return TargetAnalyzer(df, 'y', task='regression')


class TestRepeatedIndexLabels:
    """Rows were looked up by label, so each counted once for every row sharing its label."""

    @pytest.fixture
    def repeated(self, df):
        return df.set_axis([0, 1, 2] * 20)

    @pytest.mark.parametrize('kwargs', [{}, {'method': 'spearman'}, {'check_linearity': True, 'include_ci': True}])
    def test_correlations(self, df, repeated, kwargs):
        expected = regression(df[['b', 'y']]).analyze_feature_correlations(**kwargs)
        result = regression(repeated[['b', 'y']]).analyze_feature_correlations(**kwargs)
        pd.testing.assert_frame_equal(result, expected)

    def test_relationships(self, df, repeated):
        expected = regression(df).analyze_feature_target_relationship(report_effect_sizes=True)
        result = regression(repeated).analyze_feature_target_relationship(report_effect_sizes=True)
        pd.testing.assert_frame_equal(result, expected)

    def test_text_features_of_a_classification(self, df, repeated):
        """They were left out, because pandas can't tabulate columns with repeated labels."""
        def analyze(data):
            data = data.assign(y=[0, 1] * 30, text=['x', 'y', 'x'] * 20)
            return TargetAnalyzer(data, 'y', task='classification').analyze_feature_target_relationship(
                check_assumptions=True, report_effect_sizes=True)
        assert 'text' in analyze(df)['feature'].tolist()
        pd.testing.assert_frame_equal(analyze(repeated), analyze(df))

    def test_scatter_plot(self, repeated):
        fig = regression(repeated).plot_feature_vs_target(['a'], show=False)
        assert len(fig.axes[0].collections[0].get_offsets()) == 60

    def test_residuals(self, df, repeated):
        expected = regression(df).analyze_residuals(df['a'])
        assert regression(repeated).analyze_residuals(repeated['a']) == expected

    def test_residuals_that_cannot_be_matched(self, repeated):
        with pytest.raises(ValidationError, match='repeated'):
            regression(repeated).analyze_residuals(repeated['a'][:30])


class TestPredictions:
    def test_array(self, df):
        """model.predict() returns an array, which has no index."""
        analyzer = regression(df)
        expected = analyzer.analyze_residuals(df['a'])
        assert analyzer.analyze_residuals(df['a'].to_numpy()) == expected
        assert analyzer.analyze_residuals(df[['a']].to_numpy()) == expected
        assert analyzer.analyze_residuals(df['a'].tolist()) == expected
        fig = analyzer.plot_residuals(df['a'].to_numpy(), show=False)
        assert len(fig.axes[0].collections[0].get_offsets()) == 60

    def test_array_for_the_rows_with_a_target(self, df):
        df.loc[:9, 'y'] = np.nan
        analyzer = regression(df)
        expected = analyzer.analyze_residuals(df['a'])
        assert analyzer.analyze_residuals(df['a'].to_numpy()[10:]) == expected
        assert analyzer.analyze_residuals(df['a'].to_numpy()) == expected

    def test_array_of_the_wrong_length(self, df):
        with pytest.raises(ValidationError, match='59'):
            regression(df).analyze_residuals(df['a'].to_numpy()[1:])

    @pytest.mark.parametrize('method', ['analyze_residuals', 'plot_residuals'])
    @pytest.mark.parametrize('start', [30, 900])
    def test_series_with_another_index(self, df, start, method):
        """Rows 30 to 59 were compared with the predictions for rows 0 to 29."""
        analyzer = regression(df.set_axis(range(start, start + 60)))
        with pytest.raises(ValidationError, match='index'):
            getattr(analyzer, method)(df['a'])

    def test_series_in_another_order_or_for_some_rows(self, df):
        analyzer = regression(df)
        assert analyzer.analyze_residuals(df['a'][::-1])['mae'] == pytest.approx((df['y'] - df['a']).abs().mean())
        assert analyzer.analyze_residuals(df['a'][:20])['mae'] == pytest.approx((df['y'] - df['a'])[:20].abs().mean())

    def test_missing_predictions_are_left_out(self, df, caplog):
        with caplog.at_level(logging.WARNING):
            result = regression(df).analyze_residuals(df['a'].where(df.index >= 5))
        assert result['mae'] == pytest.approx((df['y'] - df['a'])[5:].abs().mean())
        assert '5' in caplog.text


def test_unknown_correlation_method(df):
    with pytest.raises(InvalidMethodError, match='kendal'):
        regression(df).analyze_feature_correlations(method='kendal')


class TestPlots:
    def analyzer(self, df, classes=None):
        labels = np.where(df['y'] > 0, 1, 0) if classes is None else classes
        return TargetAnalyzer(df.assign(y=labels), 'y', task='classification')

    def test_unknown_plot_type(self, df):
        with pytest.raises(InvalidMethodError, match='bxo'):
            self.analyzer(df).plot_feature_by_class('a', plot_type='bxo', show=False)
        assert not plt.get_fignums()

    def test_histograms_share_their_bins(self, df):
        """Each class had its own bin width, so bar heights could not be compared."""
        fig = self.analyzer(df).plot_feature_by_class('a', plot_type='hist', show=False)
        bars = [[bar.get_x() for bar in group] for group in fig.axes[0].containers]
        assert len(bars) == 2
        np.testing.assert_allclose(bars[0], bars[1])
        assert sum(bar.get_height() for group in fig.axes[0].containers for bar in group) == 60

    def test_histogram_of_mixed_classes(self, df):
        analyzer = self.analyzer(df, pd.Series([1, 'x'] * 30, dtype=object))
        assert len(analyzer.plot_feature_by_class('a', plot_type='hist', show=False).axes[0].containers) == 2

    def test_unknown_features_are_skipped(self, df, caplog):
        with caplog.at_level(logging.WARNING):
            fig = regression(df).plot_feature_vs_target(['typo', 'a'], show=False)
            assert regression(df).plot_feature_vs_target(['typo'], show=False) is None
        assert len(fig.axes) == 1 and 'typo' in caplog.text


class TestFeatureSelector:
    def test_scores_come_from_the_last_method(self, df):
        """Running a method again returned the scores of a method that ran in between."""
        selector = FeatureSelector(df, 'y')
        selector.select_by_variance()
        selector.select_by_target_correlation()
        selector.select_by_variance()
        assert set(selector.get_feature_importance_df()['score_type']) == {'variance'}

    def test_features_without_a_score_are_not_selected(self, df):
        assert FeatureSelector(df, 'y').select_by_target_correlation(k=10) == ['a', 'b']
        classes = FeatureSelector(df.assign(y=[0, 1] * 30), 'y')
        assert classes.select_by_statistical_test(k=10) == ['a', 'b']

    @pytest.mark.parametrize('k', [-1, 2.0, True])
    @pytest.mark.parametrize('method', ['select_by_target_correlation', 'select_by_importance',
                                        'select_by_statistical_test'])
    def test_invalid_k(self, df, method, k):
        with pytest.raises(ValidationError, match='k must be'):
            getattr(FeatureSelector(df.assign(y=[0, 1] * 30), 'y'), method)(k=k)

    def test_numpy_k(self, df):
        assert FeatureSelector(df, 'y').select_by_target_correlation(k=np.int64(1)) == ['a']

    def test_unknown_task(self, df):
        """Anything but 'classification' was taken as regression."""
        df = df.assign(y=[0, 1] * 30)
        for method in ('select_by_importance', 'select_by_statistical_test', 'select_by_correlation'):
            with pytest.raises(InvalidMethodError, match='Classification'):
                getattr(FeatureSelector(df, 'y'), method)(task='Classification')
        with pytest.raises(InvalidMethodError, match='Classification'):
            select_features_auto(df, 'y', task='Classification')

    def test_variance_scores_match_the_threshold(self):
        """The stored variance used another formula, so a dropped feature could be above the threshold."""
        selector = FeatureSelector(pd.DataFrame({'a': [0.0, 1.0], 'b': [0.0, 9.0]}))
        assert selector.select_by_variance(threshold=0.3) == ['b']
        assert selector.feature_scores['variance'] == {'a': 0.25, 'b': 20.25}

    def test_exclude_one_column_by_name(self, df):
        assert FeatureSelector(df).select_by_variance(exclude_columns='a') == ['b', 'y']
        assert FeatureSelector(df.rename(columns={'b': 'abc'})).select_by_variance(exclude_columns='abc') == ['a', 'y']
        assert FeatureSelector(df, 'y').select_by_missing_values(exclude_columns='a') == ['b', 'constant']

    @pytest.mark.parametrize('kind', [list, tuple, pd.Index])
    def test_exclude_columns_from_any_sequence(self, df, kind):
        assert FeatureSelector(df, 'y').select_by_variance(exclude_columns=kind(['a'])) == ['b']

    def test_missing_values_without_rows(self, df):
        assert FeatureSelector(df[:0]).select_by_missing_values() == list(df.columns)
