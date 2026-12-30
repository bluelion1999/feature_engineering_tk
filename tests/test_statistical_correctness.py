"""
Correctness tests for the statistics fixed in 3.0.0.

Covers which group-comparison test is chosen, Kruskal-Wallis effect sizes,
multiple testing with undefined p-values, Spearman confidence intervals and
reproducible residual diagnostics.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from feature_engineering_tk import TargetAnalyzer, statistical_utils

WELCH = "Welch's ANOVA"
KRUSKAL = 'Kruskal-Wallis H-test'
ANOVA = 'ANOVA F-test'


def normal_scores(n, mean=0.0, sd=1.0):
    """Perfectly normal-looking sample, so the normality check always passes."""
    return mean + sd * stats.norm.ppf((np.arange(n) + 0.5) / n)


def skewed_scores(n, scale=1.0):
    """Clearly non-normal (exponential) sample."""
    return scale * stats.expon.ppf((np.arange(n) + 0.5) / n)


def analyze(groups, task, **kwargs):
    """Compare groups through either branch that performs a group comparison."""
    values = np.concatenate(groups)
    labels = np.repeat([f'g{i}' for i in range(len(groups))], [len(g) for g in groups])
    if task == 'classification':
        df, feature = pd.DataFrame({'x': values, 'target': labels}), 'x'
    else:
        df, feature = pd.DataFrame({'x': labels, 'target': values}), 'x'
    analyzer = TargetAnalyzer(df, 'target', task=task)
    result = analyzer.analyze_feature_target_relationship(
        feature_columns=[feature], **kwargs)
    assert len(result) == 1
    return result.iloc[0]


@pytest.mark.parametrize('task', ['classification', 'regression'])
class TestGroupComparisonRouting:
    """The same routing applies to both group-comparison branches."""

    def test_unequal_variances_use_welch(self, task):
        groups = [normal_scores(150), normal_scores(35, mean=0.5, sd=4)]
        row = analyze(groups, task, check_assumptions=True, report_effect_sizes=True)
        expected = stats.ttest_ind(*groups, equal_var=False)

        assert row['test_type'] == WELCH
        assert row['pvalue'] == pytest.approx(expected.pvalue)
        assert row['statistic'] == pytest.approx(expected.statistic ** 2)
        assert not row['assumptions_met']
        assert 'Unequal variances detected' in row['warnings']
        assert row['effect_size'] == pytest.approx(
            statistical_utils.eta_squared(groups)['eta_squared'])

    def test_small_normal_groups_with_unequal_variances_use_welch(self, task):
        row = analyze([normal_scores(20), normal_scores(12, sd=6)], task, check_assumptions=True)
        assert row['test_type'] == WELCH

    def test_large_non_normal_groups_with_unequal_variances_use_welch(self, task):
        row = analyze([skewed_scores(100), skewed_scores(30, scale=6)], task, check_assumptions=True)
        assert row['test_type'] == WELCH
        assert 'Non-normal' in row['warnings']

    def test_small_non_normal_groups_with_unequal_variances_use_kruskal(self, task):
        row = analyze([skewed_scores(100), skewed_scores(29, scale=6)], task, check_assumptions=True)
        assert row['test_type'] == KRUSKAL

    def test_non_normal_equal_variances_use_kruskal_with_effect_size(self, task):
        groups = [skewed_scores(60), skewed_scores(60) + 0.5]
        row = analyze(groups, task, check_assumptions=True, report_effect_sizes=True)
        h, p = stats.kruskal(*groups)

        assert row['test_type'] == KRUSKAL
        assert row['pvalue'] == pytest.approx(p)
        assert row['effect_size'] == pytest.approx(h / 119)
        assert row['effect_interpretation'] in ('small', 'medium', 'large')

    def test_met_assumptions_use_anova(self, task):
        row = analyze([normal_scores(50), normal_scores(50, mean=0.5)], task, check_assumptions=True)
        assert row['test_type'] == ANOVA
        assert row['assumptions_met']
        assert row['warnings'] is None

    def test_default_stays_anova(self, task):
        row = analyze([normal_scores(150), normal_scores(35, sd=4)], task)
        assert row['test_type'] == ANOVA
        assert 'assumptions_met' not in row.index

    def test_zero_variance_group_uses_kruskal(self, task):
        row = analyze([np.full(40, 0.1), normal_scores(40, mean=1)], task, check_assumptions=True)
        assert row['test_type'] == KRUSKAL
        assert np.isfinite(row['pvalue'])

    def test_warnings_name_the_test_that_was_used(self, task):
        fallback = analyze([np.full(40, 0.1), skewed_scores(40)], task, check_assumptions=True)
        assert fallback['test_type'] == KRUSKAL
        assert fallback['warnings'].endswith("Welch's ANOVA undefined; using Kruskal-Wallis")

        welch = analyze([skewed_scores(100), skewed_scores(30, scale=6)], task, check_assumptions=True)
        assert 'Kruskal' not in welch['warnings']

    def test_single_row_group_does_not_hide_unequal_variances(self, task):
        groups = [normal_scores(150), normal_scores(35, sd=4), np.array([0.3])]
        row = analyze(groups, task, check_assumptions=True)
        assert row['test_type'] == KRUSKAL
        assert np.isfinite(row['pvalue'])
        assert not row['assumptions_met']

    @pytest.mark.filterwarnings('ignore')
    def test_all_values_equal_keeps_nan_anova_row(self, task):
        row = analyze([np.full(40, 3.0), np.full(40, 3.0)], task, check_assumptions=True,
                      correct_multiple_tests=True)
        assert row['test_type'] == ANOVA
        assert np.isnan(row['pvalue'])
        assert np.isnan(row['pvalue_corrected'])
        assert not row['significant_corrected']


class TestAssumptionWarnings:
    """Warnings stay readable in results and exported reports."""

    @pytest.fixture
    def regression_analyzer(self):
        target = np.concatenate([normal_scores(150), normal_scores(35, sd=4)])
        df = pd.DataFrame({
            'numeric': target + np.random.default_rng(0).normal(size=185),
            'category': ['a'] * 150 + ['b'] * 35,
            'target': target,
        })
        return TargetAnalyzer(df, 'target', task='regression')

    def test_rows_without_warnings_hold_none(self, regression_analyzer):
        result = regression_analyzer.analyze_feature_target_relationship(
            check_assumptions=True).set_index('feature')
        assert result.loc['numeric', 'warnings'] is None
        assert 'Unequal variances' in result.loc['category', 'warnings']

    def test_report_lists_only_features_with_warnings(self, regression_analyzer, tmp_path):
        path = tmp_path / 'report.md'
        regression_analyzer.export_report(str(path), format='markdown', check_assumptions=True)
        text = path.read_text(encoding='utf-8')
        assert '- **category**: ' in text
        assert '- **numeric**: nan' not in text

    def test_many_small_groups_are_summarised(self):
        row = analyze([normal_scores(4, mean=i) for i in range(200)], 'regression',
                      check_assumptions=True)
        assert 'Small sample size' in row['warnings']
        assert len(row['warnings']) < 300


class TestWelchAnova:
    def test_matches_welch_t_test_for_two_groups(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(0, 1, 40), rng.normal(0.5, 3, 15)
        t = stats.ttest_ind(a, b, equal_var=False)
        result = statistical_utils.welch_anova([a, b])

        assert set(result) == {'statistic', 'pvalue', 'df_between', 'df_within'}
        assert result['statistic'] == pytest.approx(t.statistic ** 2)
        assert result['pvalue'] == pytest.approx(t.pvalue)
        assert result['df_between'] == 1
        # Welch-Satterthwaite; ttest_ind only exposes df from scipy 1.11
        va, vb = a.var(ddof=1) / 40, b.var(ddof=1) / 15
        expected_df = (va + vb) ** 2 / (va ** 2 / 39 + vb ** 2 / 14)
        assert result['df_within'] == pytest.approx(expected_df)

    def test_ignores_nan(self):
        a, b = [1.0, 2.0, 4.0], [3.0, 9.0, 5.0]
        assert statistical_utils.welch_anova([a + [np.nan], b]) == statistical_utils.welch_anova([a, b])

    @pytest.mark.parametrize('groups', [
        [[1.0, 2.0, 3.0]],
        [[1.0, 2.0, 3.0], [1.0]],
        [[1.0, 2.0, 3.0], [1.0, np.nan]],
        [[1.0, 2.0, 3.0], [0.1] * 7],
    ])
    def test_undefined_input_raises(self, groups):
        with pytest.raises(ValueError):
            statistical_utils.welch_anova(groups)


class TestEpsilonSquared:
    @pytest.mark.parametrize('h, expected', [
        (0.5, 'negligible'), (3, 'small'), (10, 'medium'), (20, 'large')])
    def test_value_and_interpretation(self, h, expected):
        result = statistical_utils.epsilon_squared(h, n=101)
        assert result['epsilon_squared'] == pytest.approx(h / 100)
        assert result['percent_variance_explained'] == pytest.approx(h)
        assert result['interpretation'] == expected
        assert expected in result['description'].lower()

    @pytest.mark.parametrize('h, n', [(np.nan, 50), (1.0, 1)])
    def test_undefined(self, h, n):
        result = statistical_utils.epsilon_squared(h, n)
        assert np.isnan(result['epsilon_squared'])
        assert result['interpretation'] == 'undefined'


class TestCorrectionWithNaN:
    @pytest.mark.parametrize('method', ['fdr_bh', 'bonferroni', 'holm'])
    def test_nan_is_left_out_of_the_family(self, method):
        with_nan = statistical_utils.apply_multiple_testing_correction([0.01, np.nan, 0.04], method=method)
        without = statistical_utils.apply_multiple_testing_correction([0.01, 0.04], method=method)

        np.testing.assert_allclose(with_nan['corrected_pvalues'][[0, 2]], without['corrected_pvalues'])
        np.testing.assert_array_equal(with_nan['reject'][[0, 2]], without['reject'])
        assert np.isnan(with_nan['corrected_pvalues'][1])
        assert not with_nan['reject'][1]
        assert with_nan['num_significant_corrected'] == without['num_significant_corrected']

    def test_all_nan_rejects_nothing(self):
        result = statistical_utils.apply_multiple_testing_correction([np.nan, np.nan])
        assert np.isnan(result['corrected_pvalues']).all()
        assert result['reject'].dtype == bool
        assert not result['reject'].any()
        assert result['num_significant_raw'] == result['num_significant_corrected'] == 0

    @pytest.mark.filterwarnings('ignore')
    def test_constant_feature_does_not_disable_correction(self):
        df = pd.DataFrame({
            'signal': np.concatenate([normal_scores(50), normal_scores(50, mean=2)]),
            'constant': 1.0,
            'target': [0] * 50 + [1] * 50,
        })
        result = TargetAnalyzer(df, 'target', task='classification').analyze_feature_target_relationship(
            correct_multiple_tests=True).set_index('feature')
        assert result.loc['signal', 'pvalue_corrected'] == pytest.approx(result.loc['signal', 'pvalue'])
        assert result.loc['signal', 'significant_corrected']
        assert np.isnan(result.loc['constant', 'pvalue_corrected'])
        assert not result.loc['constant', 'significant_corrected']

    def test_single_feature_has_correction_columns(self):
        row = analyze([normal_scores(50), normal_scores(50, mean=2)], 'classification',
                      correct_multiple_tests=True)
        assert row['pvalue_corrected'] == pytest.approx(row['pvalue'])
        assert row['significant_raw'] and row['significant_corrected']
        assert 'significant' not in row.index


class TestSpearmanInterval:
    def test_uses_bonett_wright_standard_error(self):
        result = statistical_utils.calculate_correlation_ci(0.6, 50, method='spearman')
        margin = stats.norm.ppf(0.975) * np.sqrt((1 + 0.6 ** 2 / 2) / 47)
        assert result['ci_lower'] == pytest.approx(np.tanh(np.arctanh(0.6) - margin))
        assert result['ci_upper'] == pytest.approx(np.tanh(np.arctanh(0.6) + margin))

    def test_default_is_pearson(self):
        assert (statistical_utils.calculate_correlation_ci(0.6, 50)
                == statistical_utils.calculate_correlation_ci(0.6, 50, method='pearson'))

    @pytest.mark.parametrize('r, n', [(0.6, 50), (1.0, 50), (0.6, 3)])
    def test_unknown_method_raises(self, r, n):
        with pytest.raises(ValueError):
            statistical_utils.calculate_correlation_ci(r, n, method='kendall')

    @pytest.mark.parametrize('method', ['pearson', 'spearman'])
    def test_analyzer_uses_matching_interval(self, method):
        rng = np.random.default_rng(2)
        x = rng.normal(size=80)
        df = pd.DataFrame({'x': x, 'target': x + rng.normal(size=80)})
        row = TargetAnalyzer(df, 'target', task='regression').analyze_feature_correlations(
            method=method, include_ci=True).iloc[0]
        expected = statistical_utils.calculate_correlation_ci(row['correlation'], 80, method=method)
        assert row['ci_lower'] == pytest.approx(expected['ci_lower'])
        assert row['ci_upper'] == pytest.approx(expected['ci_upper'])


def test_residual_normality_is_reproducible():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({'x': rng.normal(size=9000)})
    df['target'] = df['x'] + rng.normal(size=9000)
    analyzer = TargetAnalyzer(df, 'target', task='regression')

    state = np.random.get_state()[1].copy()
    pvalues = {analyzer.analyze_residuals(df['x'])['shapiro_pvalue'] for _ in range(3)}
    assert len(pvalues) == 1
    np.testing.assert_array_equal(np.random.get_state()[1], state)
