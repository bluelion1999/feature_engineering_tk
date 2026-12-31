"""Regression tests for plots of infinite or non-numeric columns, and for pandas 4 deprecations."""

import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import DataAnalyzer, FeatureEngineer, FeaturePipeline, TargetAnalyzer
from feature_engineering_tk.exceptions import DataTypeError

N = 40


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        'x': [np.inf, -np.inf] + list(rng.normal(size=N - 2)),
        'y': [0, 1] * (N // 2),
        'z': rng.normal(size=N),
    }, index=[0, 1] * (N // 2))


class TestInfiniteValues:
    @pytest.mark.parametrize('dtype', ['float64', 'Float64', 'object'])
    @pytest.mark.parametrize('plot_type', ['box', 'violin', 'hist'])
    def test_feature_by_class(self, df, plot_type, dtype, caplog):
        df['x'] = df['x'].astype(dtype)
        fig = TargetAnalyzer(df, 'y', task='classification').plot_feature_by_class('x', plot_type=plot_type, show=False)
        assert np.isfinite(fig.axes[0].get_ylim()).all() and np.isfinite(fig.axes[0].get_xlim()).all()
        assert "2 row(s)" in caplog.text and "'x'" in caplog.text
        if plot_type == 'hist':
            assert sum(bar.get_height() for bar in fig.axes[0].patches) == N - 2

    def test_distributions(self, df, caplog):
        fig = DataAnalyzer(df).plot_distributions(['x', 'z'], show=False)
        assert [sum(bar.get_height() for bar in ax.patches) for ax in fig.axes] == [N - 2, N]
        assert "2 row(s)" in caplog.text

    def test_target_distribution(self, df):
        fig = TargetAnalyzer(df, 'x', task='regression').plot_target_distribution(show=False)
        assert sum(bar.get_height() for bar in fig.axes[0].patches) == N - 2
        assert 'inf' not in fig.axes[0].get_legend().get_texts()[0].get_text()

    def test_feature_vs_target_keeps_its_line(self, df):
        fig = TargetAnalyzer(df, 'z', task='regression').plot_feature_vs_target(['x'], show=False)
        assert len(fig.axes[0].lines) == 1
        assert len(fig.axes[0].collections[0].get_offsets()) == N - 2

    def test_residuals(self, df):
        fig = TargetAnalyzer(df, 'x', task='regression').plot_residuals(np.zeros(N), show=False)
        assert len(fig.axes[1].lines[0].get_xdata()) == N - 2

    def test_nothing_left_to_plot(self, df):
        df['x'] = np.inf
        for plot_type in ('box', 'violin', 'hist'):
            assert TargetAnalyzer(df, 'y', task='classification').plot_feature_by_class(
                'x', plot_type=plot_type, show=False) is None
        analyzer = TargetAnalyzer(df, 'x', task='regression')
        assert analyzer.plot_target_distribution(show=False) is None
        assert analyzer.plot_residuals(np.zeros(N), show=False) is None
        DataAnalyzer(df).plot_distributions(['x', 'z'], show=False)

    def test_finite_data_is_not_warned_about(self, df, caplog):
        DataAnalyzer(df).plot_distributions(['z'], show=False)
        assert 'infinite' not in caplog.text


class TestBoxPlotColumns:
    @pytest.mark.parametrize('values', [
        ['a', 'b'] * (N // 2), ['1', '2'] * (N // 2), [True, False] * (N // 2), [[1]] * N,
        pd.date_range('2020', periods=N), pd.array([True, None] * (N // 2), dtype='boolean'),
        pd.Categorical(['a', 'b'] * (N // 2)),
    ])
    def test_needs_numbers(self, df, values):
        """It failed with an unclear TypeError and left an empty figure open."""
        analyzer = TargetAnalyzer(df.assign(c=values), 'y', task='classification')
        with pytest.raises(DataTypeError, match="'c'.*hist"):
            analyzer.plot_feature_by_class('c', show=False)
        assert plt.get_fignums() == []

    @pytest.mark.parametrize('values', [
        pd.Categorical([1, 2] * (N // 2)), pd.array([1, None] * (N // 2), dtype='Int64'),
        pd.Series([1, 2.5] * (N // 2), dtype=object).to_numpy(),
        pytest.param(pd.to_timedelta(range(N), 'D'), marks=pytest.mark.skipif(
            pd.__version__ < '2', reason="older libraries can't plot durations")),
    ])
    def test_numbers_of_any_type(self, df, values):
        analyzer = TargetAnalyzer(df.assign(c=values), 'y', task='classification')
        assert analyzer.plot_feature_by_class('c', show=False) is not None

    def test_target_itself(self, df):
        assert TargetAnalyzer(df, 'y', task='classification').plot_feature_by_class('y', show=False) is not None


def test_dates_use_current_pandas_names():
    df = pd.DataFrame({'d': pd.to_datetime(['2024-03-02', '2024-03-04'])})
    features = ['dayofweek', 'dayofyear', 'is_weekend']
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        direct = FeatureEngineer(df).create_datetime_features('d', features=features)
        piped = FeaturePipeline([('datetime', ['d'], {'features': features})]).fit_transform(df)
    for result in (direct, piped):
        assert result[[f'd_{name}' for name in features]].to_numpy().tolist() == [[5, 62, 1], [0, 64, 0]]


@pytest.mark.parametrize('kind', [lambda v: {'k': v}, lambda v: [v]])
def test_columns_of_dictionaries_and_lists_are_tested_by_text(df, kind):
    df['text'] = list('ab') * (N // 2)
    df['held'] = [kind(value) for value in df['text']]
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        warnings.simplefilter('error', DeprecationWarning)
        result = TargetAnalyzer(df, 'y', task='classification').analyze_feature_target_relationship()
    pvalues = result.set_index('feature')['pvalue']
    assert pvalues['held'] == pvalues['text']
