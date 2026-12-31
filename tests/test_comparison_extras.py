"""Tests for effect size intervals, detectable effects, missing patterns, overlap and selection stability."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from feature_engineering_tk import (
    ColumnNotFoundError,
    DataAnalyzer,
    FeatureSelector,
    InsufficientDataError,
    InvalidMethodError,
    TargetAnalyzer,
    ValidationError,
    find_overlap,
    statistical_utils,
)
from feature_engineering_tk.statistical_utils import (
    cohens_d,
    cohens_d_ci,
    cramers_v_ci,
    detectable_correlation,
    detectable_effect,
    eta_squared,
    eta_squared_ci,
)


class TestEffectSizeIntervals:
    def test_intervals_hold_the_estimates(self):
        rng = np.random.default_rng(0)
        a, b, c = rng.normal(0, 1, 40), rng.normal(0.6, 1, 60), rng.normal(1, 1, 30)
        d, eta = cohens_d_ci(a, b), eta_squared_ci([a, b, c])
        assert d['cohens_d'] == cohens_d(a, b)['cohens_d']
        assert eta['eta_squared'] == pytest.approx(eta_squared([a, b, c])['eta_squared'])
        v = cramers_v_ci([[30, 10], [15, 25]])
        for result, name in ((d, 'cohens_d'), (eta, 'eta_squared'), (v, 'cramers_v')):
            assert result['ci_lower'] < result[name] < result['ci_upper']

    def test_lower_limit_is_zero_exactly_when_the_test_is_not_significant(self):
        """The 90% interval of eta-squared excludes 0 when the F-test has p < 0.05."""
        rng = np.random.default_rng(0)
        seen = set()
        for _ in range(40):
            groups = [rng.normal(mean, 1, 20) for mean in (0, 0.3, 0.6)]
            significant = stats.f_oneway(*groups).pvalue < 0.05
            assert (eta_squared_ci(groups, confidence=0.9)['ci_lower'] > 0) == significant
            seen.add(significant)
        assert seen == {True, False}

    def test_more_confidence_and_fewer_rows_are_wider(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(0, 1, 100), rng.normal(0.5, 1, 100)

        def width(result):
            return result['ci_upper'] - result['ci_lower']
        assert width(cohens_d_ci(a, b, 0.99)) > width(cohens_d_ci(a, b)) > 0
        assert width(cohens_d_ci(a[:20], b[:20])) > width(cohens_d_ci(a, b))

    @pytest.mark.parametrize('result', [
        cohens_d_ci([1, 1, 1], [1, 1]), cohens_d_ci([1], [1, 2, 3]), cohens_d_ci([], [1, 2]),
        eta_squared_ci([[1, 1], [1, 1]]), eta_squared_ci([[1, 2, 3]]), eta_squared_ci([[1], [2]]),
        cramers_v_ci([[1, 2]]), cramers_v_ci([[5, 0], [3, 0]])])
    def test_undefined_stays_missing(self, result):
        assert np.isnan([result['ci_lower'], result['ci_upper']]).all()

    def test_perfect_separation(self):
        assert eta_squared_ci([[1, 1], [2, 2]])['ci_lower'] == 1
        result = cramers_v_ci([[50, 0], [0, 50]])
        assert result['cramers_v'] == pytest.approx(1)
        assert 0.7 < result['ci_lower'] < result['ci_upper'] <= 1

    def test_large_data(self):
        result = eta_squared_ci([np.random.default_rng(i).normal(i / 10, 1, 200_000) for i in range(3)])
        assert 0 < result['ci_upper'] - result['ci_lower'] < 0.001


class TestDetectableEffect:
    @pytest.mark.parametrize('sizes', [[30, 30], [20, 100]])
    def test_two_groups_match_statsmodels(self, sizes):
        from statsmodels.stats.power import TTestIndPower
        expected = TTestIndPower().solve_power(nobs1=sizes[0], ratio=sizes[1] / sizes[0], power=0.8, alpha=0.05)
        assert detectable_effect(sizes)['cohens_d'] == pytest.approx(expected, abs=1e-3)

    def test_several_groups_match_statsmodels(self):
        from statsmodels.stats.power import FTestAnovaPower
        f = FTestAnovaPower().solve_power(nobs=120, k_groups=4, power=0.8, alpha=0.05)
        result = detectable_effect([30] * 4)
        assert result['eta_squared'] == pytest.approx(f ** 2 / (1 + f ** 2), rel=1e-3)
        assert result['cohens_d'] is None and result['interpretation'] == 'medium'

    def test_correlation(self):
        assert detectable_correlation(100) == pytest.approx(0.277, abs=0.002)
        assert detectable_correlation(10_000) < 0.03

    def test_compare_groups_reports_it(self):
        df = pd.DataFrame({'x': np.random.default_rng(0).normal(size=60), 'g': list('abc') * 20})
        result = TargetAnalyzer(df, 'g').compare_groups('x')
        assert result.detectable_effect == detectable_effect([20] * 3)['eta_squared']

    @pytest.mark.parametrize('call, error', [
        (lambda: detectable_effect([10]), InsufficientDataError),
        (lambda: detectable_effect([1, 1]), InsufficientDataError),
        (lambda: detectable_effect([10, 0]), ValidationError),
        (lambda: detectable_effect([10, 10], power=80), ValidationError),
        (lambda: detectable_correlation(3), InsufficientDataError)])
    def test_mistakes(self, call, error):
        with pytest.raises(error):
            call()


class TestMissingPatterns:
    @pytest.fixture
    def df(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({'age': rng.normal(40, 10, 600), 'plan': rng.choice(['a', 'b'], 600),
                           'income': rng.normal(size=600), 'random': rng.normal(size=600)})
        df.loc[(df['plan'] == 'a') & (rng.random(600) < 0.5), 'income'] = np.nan
        df.loc[rng.random(600) < 0.2, 'random'] = np.nan
        df.loc[0, 'age'] = np.nan
        return df

    def test_finds_the_related_column_only(self, df):
        result = DataAnalyzer(df).analyze_missing_patterns()
        assert result.related[['missing_column', 'related_column', 'verdict']].to_numpy().tolist() == [
            ['income', 'plan', 'strong']]
        assert result.skipped == ['age']
        assert set(result.to_frame()['missing_column']) == {'income', 'random'}
        assert 'plan' in str(result)
        json.dumps(result.to_dict())

    def test_columns_missing_together(self, df):
        df['twin'] = df['income'] * 2
        related = DataAnalyzer(df).analyze_missing_patterns(columns=['twin']).related
        assert related.iloc[0][['related_column', 'compared', 'effect_size']].tolist()[:2] == ['income', 'missing']

    def test_nothing_missing(self):
        result = DataAnalyzer(pd.DataFrame({'a': [1, 2], 'b': [3, 4]})).analyze_missing_patterns()
        assert result.to_frame().empty and 'No pattern' in str(result)


class TestOverlap:
    def test_whole_rows(self):
        train = pd.DataFrame({'a': [1, 2, 3], 'b': ['x', None, 'z']})
        test = pd.DataFrame({'b': [None, 'x', 'z'], 'a': [2.0, 5, 3]}, index=[7, 7, 9])
        result = find_overlap(train, test)
        assert (result.count, result.mask.tolist()) == (2, [True, False, True])
        assert result.share == pytest.approx(2 / 3)
        pd.testing.assert_frame_equal(result.to_frame(), test.iloc[[0, 2]])
        assert len(test[~result.mask]) == 1

    def test_by_customer(self):
        train = pd.DataFrame({'id': [1, 2, None], 'x': [1, 2, 3]})
        test = pd.DataFrame({'id': [2, 3, None], 'x': [9, 9, 9]})
        result = find_overlap(train, test, by='id')
        assert result.mask.tolist() == [True, False, False]  # a missing number is nobody's
        assert 'id' in str(result)
        assert find_overlap(train, test).count == 0

    def test_lists_and_empty_data(self):
        df = pd.DataFrame({'a': [[1], [2]]})
        assert find_overlap(df, df.head(1)).count == 1
        assert find_overlap(df, df.head(0)).share == 0

    def test_mistakes(self):
        df = pd.DataFrame({'a': [1]})
        with pytest.raises(ColumnNotFoundError):
            find_overlap(df, df, by='b')
        with pytest.raises(ValidationError):
            find_overlap(df, pd.DataFrame({'b': [1]}))
        with pytest.raises(TypeError):
            find_overlap(df, [1])


class TestStability:
    @pytest.fixture
    def selector(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(200, 8))).rename(columns='n{}'.format)
        return FeatureSelector(X.assign(target=(X['n0'] + rng.normal(size=200) > 0).astype(int)), 'target')

    @pytest.mark.parametrize('method', ['importance', 'target_correlation', 'statistical_test'])
    def test_real_features_are_stable_and_noise_is_not(self, selector, method):
        table = selector.check_stability(method, k=2, n_samples=10).to_frame()
        assert table.iloc[0].tolist() == ['n0', 1.0]
        assert len(table) == 8
        assert table['selected'].sum() == pytest.approx(2)
        assert table['selected'].iloc[1:].max() < 0.8

    def test_leaves_the_selector_alone_and_repeats(self, selector):
        selector.select_by_importance(k=3)
        scores, features = dict(selector.feature_scores), selector.get_selected_features()
        first, second = (selector.check_stability(k=1, n_samples=3, n_estimators=10) for _ in range(2))
        pd.testing.assert_frame_equal(first.to_frame(), second.to_frame())
        assert (selector.feature_scores, selector.get_selected_features()) == (scores, features)
        assert 'importance' in str(first)

    def test_mistakes(self, selector):
        with pytest.raises(InvalidMethodError):
            selector.check_stability('variance')
        with pytest.raises(ValidationError):
            selector.check_stability(n_samples=0)


def test_functions_are_public():
    assert statistical_utils.detectable_effect is detectable_effect
