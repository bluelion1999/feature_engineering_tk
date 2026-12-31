"""Tests for finding out which groups differ: compare_pairs() and TargetAnalyzer.compare_groups()."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from feature_engineering_tk import (
    ColumnNotFoundError,
    DataTypeError,
    InsufficientDataError,
    InvalidMethodError,
    TargetAnalyzer,
    ValidationError,
)
from feature_engineering_tk.statistical_utils import compare_pairs


@pytest.fixture
def groups():
    rng = np.random.default_rng(3)
    return [rng.normal(0, 1, 40), rng.normal(0.4, 1, 25), rng.normal(1.5, 1, 60)]


class TestComparePairs:
    def test_tukey_matches_scipy(self, groups):
        pairs = compare_pairs(groups, 'tukey')
        expected = stats.tukey_hsd(*groups)
        interval = expected.confidence_interval()
        for row in pairs.itertuples():
            i, j = row.group1, row.group2
            assert row.difference == pytest.approx(groups[i].mean() - groups[j].mean())
            assert row.pvalue == pytest.approx(expected.pvalue[i, j], abs=1e-6)
            assert (row.ci_lower, row.ci_upper) == pytest.approx((interval.low[i, j], interval.high[i, j]), abs=1e-4)

    def test_games_howell_matches_the_formula(self):
        """The formula of Games and Howell (1976), written out for one pair."""
        a, b, c = np.array([1.0, 2, 3, 4, 5]), np.array([2.0, 4, 6, 8, 10, 12]), np.array([20.0, 21, 22, 30])
        row = compare_pairs([a, b, c], 'games_howell').iloc[0]
        u, v = a.var(ddof=1) / 5, b.var(ddof=1) / 6
        df = (u + v) ** 2 / (u ** 2 / 4 + v ** 2 / 5)
        q = (a.mean() - b.mean()) / np.sqrt((u + v) / 2)
        assert row.statistic == pytest.approx(q)
        assert row.pvalue == pytest.approx(stats.studentized_range.sf(abs(q), 3, df), abs=1e-6)
        half = stats.studentized_range.ppf(0.95, 3, df) * np.sqrt((u + v) / 2)
        assert (row.ci_lower, row.ci_upper) == pytest.approx((row.difference - half, row.difference + half), rel=1e-4)

    @pytest.mark.parametrize('method', ['tukey', 'games_howell'])
    def test_intervals_agree_with_pvalues(self, method):
        rng = np.random.default_rng(8)
        pairs = compare_pairs([rng.normal(mean, 1, 25) for mean in (0, 0.3, 0.6, 0.9)], method)
        excludes_zero = (pairs['ci_lower'] > 0) | (pairs['ci_upper'] < 0)
        assert excludes_zero.tolist() == (pairs['pvalue'] < 0.05).tolist()
        assert 0 < excludes_zero.sum() < 6

    def test_games_howell_for_two_groups_is_welchs_t_test(self, groups):
        row = compare_pairs([groups[0], groups[2] * 3], 'games_howell').iloc[0]
        assert row.pvalue == pytest.approx(stats.ttest_ind(groups[0], groups[2] * 3, equal_var=False).pvalue, abs=1e-6)

    def test_dunn_for_two_groups_is_kruskal_wallis(self):
        a, b = [1, 2, 2, 3, 3, 3], [2, 3, 4, 4, 5]  # with ties
        row = compare_pairs([a, b], 'dunn').iloc[0]
        expected = stats.kruskal(a, b)
        assert row.statistic ** 2 == pytest.approx(expected.statistic)
        assert row.pvalue == pytest.approx(expected.pvalue)
        assert row.effect_size == pytest.approx(2 * stats.mannwhitneyu(a, b).statistic / 30 - 1)

    def test_dunn_corrects_for_the_number_of_pairs(self, groups):
        pairs = compare_pairs(groups, 'dunn')
        raw = 2 * stats.norm.sf(pairs['statistic'].abs())
        order = np.argsort(raw)
        holm = np.maximum.accumulate(raw[order] * [3, 2, 1]).clip(max=1)
        np.testing.assert_allclose(pairs['pvalue'].to_numpy()[order], holm)

    def test_labels_missing_values_and_order(self, groups):
        pairs = compare_pairs([np.append(groups[0], np.nan), *groups[1:]], labels=['a', 'b', 'c'])
        assert pairs[['group1', 'group2']].to_numpy().tolist() == [['a', 'b'], ['a', 'c'], ['b', 'c']]
        plain = compare_pairs(groups)
        np.testing.assert_allclose(pairs['pvalue'], plain['pvalue'])
        assert pairs['effect_interpretation'].iloc[1] == 'large'

    def test_many_groups_use_accurate_critical_values(self):
        rng = np.random.default_rng(0)
        groups = [rng.normal(0, i + 1, 5 + 4 * i) for i in range(8)]
        pairs = compare_pairs(groups, 'games_howell')
        assert len(pairs) == 28
        for row in pairs.iloc[[0, 12, 27]].itertuples():
            u, v = [np.var(groups[i], ddof=1) / len(groups[i]) for i in (row.group1, row.group2)]
            df = (u + v) ** 2 / (u ** 2 / (len(groups[row.group1]) - 1) + v ** 2 / (len(groups[row.group2]) - 1))
            exact = stats.studentized_range.ppf(0.95, 8, df) * np.sqrt((u + v) / 2)
            assert (row.ci_upper - row.ci_lower) / 2 == pytest.approx(exact, rel=1e-3)

    @pytest.mark.parametrize('method', ['tukey', 'games_howell', 'dunn'])
    def test_undefined_comparisons_stay_missing(self, method):
        pairs = compare_pairs([[1, 1, 1], [1, 1, 1]], method)
        assert pairs['pvalue'].isna().all()
        single = compare_pairs([[5.0], [1.0, 2, 3], [2.0, 3, 9]], method)
        assert single['pvalue'].notna().tolist() == ([False, False, True] if method == 'games_howell' else [True] * 3)

    @pytest.mark.parametrize('arguments, error', [
        (([[1, 2]],), InsufficientDataError),
        (([[1, 2], []],), InsufficientDataError),
        (([[1, 2], [3, 4]], 'nope'), InvalidMethodError),
        (([[1, 2], [3, 4]], 'tukey', ['a']), ValidationError),
        (([[1, 2], ['a', 'b']],), DataTypeError),
    ])
    def test_mistakes(self, arguments, error):
        with pytest.raises(error):
            compare_pairs(*arguments)


class TestCompareGroups:
    @pytest.fixture
    def df(self):
        rng = np.random.default_rng(1)
        plan = np.repeat(['basic', 'plus', 'pro'], [60, 60, 60])
        df = pd.DataFrame({'plan': plan, 'normal': rng.normal(0, 1, 180) + (plan == 'pro') * 2,
                           'uneven': rng.normal(0, 1, 180) * np.repeat([1, 1, 6], 60) + (plan == 'pro') * 4,
                           'skewed': rng.exponential(1, 180) * np.repeat([1, 1, 1], 60) + (plan == 'pro') * 1.5,
                           'city': rng.choice(['x', 'y'], 180)})
        df.loc[3, 'normal'] = np.nan
        return df

    @pytest.mark.parametrize('column, test, follow_up', [
        ('normal', 'ANOVA F-test', 'tukey'), ('uneven', "Welch's ANOVA", 'games_howell'),
        ('skewed', 'Kruskal-Wallis H-test', 'dunn')])
    def test_the_follow_up_fits_the_test(self, df, column, test, follow_up):
        result = TargetAnalyzer(df, 'plan').compare_groups(column)
        assert (result.test_type, result.pairs_method) == (test, follow_up)
        assert result.pvalue < 0.001
        assert (result.pairs['pvalue'] < 0.05).tolist() == [False, True, True]
        assert result.groups['group'].tolist() == ['basic', 'plus', 'pro']
        assert result.groups['rows'].tolist() == ([59, 60, 60] if column == 'normal' else [60] * 3)
        summary = TargetAnalyzer(df, 'plan').analyze_feature_target_relationship([column], check_assumptions=True)
        assert summary['pvalue'].iloc[0] == result.pvalue

    def test_numeric_target_by_category(self, df):
        result = TargetAnalyzer(df.dropna(), 'normal', task='regression').compare_groups('plan')
        assert (result.values, result.by) == ('normal', 'plan')
        assert result.pairs.iloc[1]['difference'] == pytest.approx(
            df.dropna().groupby('plan')['normal'].mean()[['basic', 'pro']].diff().iloc[1] * -1)

    def test_result_as_frame_dict_and_text(self, df):
        result = TargetAnalyzer(df, 'plan').compare_groups('normal')
        pd.testing.assert_frame_equal(result.to_frame(), result.pairs)
        data = json.loads(json.dumps(result.to_dict()))
        assert data['test_type'] == 'ANOVA F-test' and len(data['pairs']) == 3
        assert 'basic' in str(result) and 'ANOVA' in str(result)

    @pytest.mark.parametrize('target, column, error, match', [
        ('plan', 'nope', ColumnNotFoundError, 'nope'),
        ('plan', 'city', DataTypeError, 'city'),
        ('plan', 'plan', ValidationError, 'target'),
        ('normal', 'uneven', ValidationError, 'both numeric'),
    ])
    def test_mistakes(self, df, target, column, error, match):
        with pytest.raises(error, match=match):
            TargetAnalyzer(df.dropna(), target).compare_groups(column)

    def test_too_many_groups(self):
        df = pd.DataFrame({'v': np.arange(200.0) ** 1.1, 'id': [f'c{i % 50}' for i in range(200)]})
        with pytest.raises(ValidationError, match='50 groups'):
            TargetAnalyzer(df, 'v', task='regression').compare_groups('id')
