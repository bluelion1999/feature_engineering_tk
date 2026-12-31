"""
Monte Carlo calibration tests.

Unit tests check that a statistic is computed; these check that it is *right*:
tests reject at their nominal rate under the null, intervals cover the truth at
their nominal rate, and FDR correction controls false discoveries. Seeds are
fixed, so results are deterministic; the tolerances cover Monte Carlo error.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression

from feature_engineering_tk import (
    DataAnalyzer,
    FeaturePipeline,
    TargetAnalyzer,
    compare_datasets,
    statistical_utils,
    summarize_dataset,
)
from feature_engineering_tk.target_analyzer.suggested_pipeline import keep_helpful


def _null_rejection_rate(draw_groups, n_features=600, seed=0):
    """Share of truly null features rejected at alpha=0.05 (each column is one simulation)."""
    rng = np.random.default_rng(seed)
    columns, labels = {}, None
    for i in range(n_features):
        groups = draw_groups(rng)
        columns[f'x{i}'] = np.concatenate(groups)
        labels = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    df = pd.DataFrame(columns)
    df['target'] = labels
    result = TargetAnalyzer(df, 'target', task='classification').analyze_feature_target_relationship(
        check_assumptions=True)
    assert len(result) == n_features
    return (result['pvalue'] < 0.05).mean()


@pytest.mark.parametrize('draw_groups', [
    pytest.param(lambda r: [r.normal(0, 1, 50) for _ in range(3)], id='equal-variances'),
    pytest.param(lambda r: [r.normal(0, 1, 150), r.normal(0, 4, 35)], id='small-group-high-variance'),
    pytest.param(lambda r: [r.normal(0, 4, 150), r.normal(0, 1, 35)], id='large-group-high-variance'),
    pytest.param(lambda r: [r.exponential(1, 60), r.exponential(1, 40)], id='skewed'),
])
def test_false_positive_rate_is_nominal(draw_groups):
    assert 0.02 <= _null_rejection_rate(draw_groups) <= 0.08


@pytest.mark.parametrize('method', ['pearson', 'spearman'])
def test_correlation_false_positive_rate_with_repeated_index_labels(method):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(60, 601))).rename(columns=str).set_axis(list(range(30)) * 2)
    result = TargetAnalyzer(df, '600', task='regression').analyze_feature_correlations(method=method)
    assert len(result) == 600
    assert 0.02 <= (result['pvalue'] < 0.05).mean() <= 0.08


def _coverage(interval, truth, n_sims=2000, seed=0):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_sims):
        ci = interval(rng)
        hits += ci['ci_lower'] <= truth <= ci['ci_upper']
    return hits / n_sims


def test_mean_ci_coverage():
    coverage = _coverage(lambda r: statistical_utils.calculate_mean_ci(r.normal(3, 2, 20)), truth=3)
    assert 0.93 <= coverage <= 0.97


@pytest.mark.parametrize('rho', [0.0, 0.5, 0.9])
@pytest.mark.parametrize('method', ['pearson', 'spearman'])
def test_correlation_ci_coverage(method, rho):
    corr = {'pearson': stats.pearsonr, 'spearman': stats.spearmanr}[method]
    # Population Spearman correlation of a bivariate normal with Pearson rho
    truth = rho if method == 'pearson' else 6 / np.pi * np.arcsin(rho / 2)

    def interval(rng):
        x, y = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 60).T
        return statistical_utils.calculate_correlation_ci(corr(x, y)[0], 60, method=method)

    assert 0.93 <= _coverage(interval, truth) <= 0.97


def test_fdr_correction_controls_false_discoveries():
    """20 real and 80 null features, plus a constant one that must not disturb the correction."""
    rng = np.random.default_rng(0)
    false_discovery_proportions, power = [], []
    for _ in range(40):
        y = np.repeat([0, 1], 100)
        X = rng.normal(size=(200, 100))
        X[:, :20] += 0.8 * y[:, None]
        df = pd.DataFrame(X, columns=[f'x{i}' for i in range(100)]).assign(constant=1.0, target=y)
        result = TargetAnalyzer(df, 'target', task='classification').analyze_feature_target_relationship(
            correct_multiple_tests=True).set_index('feature')
        assert result['pvalue_corrected'].drop('constant').notna().all()
        found = result.index[result['significant_corrected']]
        real = {f'x{i}' for i in range(20)}
        false_discovery_proportions.append(len(set(found) - real) / max(len(found), 1))
        power.append(len(set(found) & real) / 20)
    assert np.mean(false_discovery_proportions) <= 0.07
    assert np.mean(power) >= 0.9


@pytest.mark.parametrize('draw', [
    pytest.param(lambda r, n: (r.normal(size=n), r.normal(size=n)), id='normal-noise'),
    pytest.param(lambda r, n: (r.lognormal(size=n), r.lognormal(size=n)), id='skewed-noise'),
    pytest.param(lambda r, n: (lambda x: (x, x + x * r.normal(size=n)))(r.lognormal(size=n)), id='linear-growing-spread'),
])
def test_polynomial_suggestion_rarely_fires_without_curvature(draw):
    """The suggestion tests at 1%. Allow for skewed data and Monte Carlo error."""
    rng = np.random.default_rng(0)
    fired = 0
    for _ in range(400):
        x, y = draw(rng, 200)
        found = TargetAnalyzer(pd.DataFrame({'x': x, 'y': y}), 'y', task='regression').suggest_feature_engineering()
        fired += any('polynomial' in s['suggestion'] for s in found)
    assert fired / 400 <= 0.05


def test_polynomial_suggestion_finds_real_curvature():
    rng = np.random.default_rng(0)
    fired = 0
    for _ in range(100):
        x = rng.normal(size=200)
        df = pd.DataFrame({'x': x, 'y': 0.5 * x ** 2 + rng.normal(size=200)})
        found = TargetAnalyzer(df, 'y', task='regression').suggest_feature_engineering()
        fired += any('polynomial' in s['suggestion'] for s in found)
    assert fired >= 95


def _binning_rate(draw, n_sims, n=200):
    """Share of features for which binning is suggested, over datasets of three features."""
    rng = np.random.default_rng(0)
    fired = 0
    for _ in range(n_sims):
        y = np.repeat([0, 1], n // 2)
        df = pd.DataFrame({f'x{i}': draw(rng, y) for i in range(3)}).assign(y=y)
        found = TargetAnalyzer(df, 'y', task='classification').suggest_feature_engineering()
        fired += sum(s['category'] == 'binning' for s in found)
    return fired / (3 * n_sims)


@pytest.mark.parametrize('draw', [
    pytest.param(lambda r, y: r.normal(size=len(y)), id='normal-noise'),
    pytest.param(lambda r, y: r.lognormal(size=len(y)), id='skewed-noise'),
    pytest.param(lambda r, y: r.poisson(2, size=len(y)), id='count-noise'),
])
def test_binning_suggestion_rarely_fires_for_noise(draw):
    """The suggestion tests at 1%. Allow for Monte Carlo error."""
    assert _binning_rate(draw, 200) <= 0.02


def test_binning_suggestion_finds_a_class_in_the_middle():
    """One class lies between two halves of the other, so their means are the same."""
    def draw(rng, y):
        return np.where(y == 1, rng.normal(0, 0.5, len(y)), rng.normal(0, 2, len(y)))
    assert _binning_rate(draw, 40) >= 0.9


def _r2_with_target_encoding(category_effect, cross_fitted, n=300, n_categories=100, n_sims=40):
    """
    Average R-squared on new data of a linear model on one real feature and an encoded category.

    The real feature alone explains 0.2 of the variance when categories have no effect.
    """
    rng = np.random.default_rng(0)
    scores = []
    for _ in range(n_sims):
        effects = rng.normal(0, category_effect, n_categories)
        category, x = rng.integers(0, n_categories, 2 * n), rng.normal(size=2 * n)
        y = effects[category] + 0.5 * x + rng.normal(size=2 * n)
        X = pd.DataFrame({'c': category})
        pipe = FeaturePipeline([('target_encode', ['c'])])
        train = pipe.fit_transform(X[:n], y[:n])
        if not cross_fitted:
            train = pipe.transform(X[:n])
        model = LinearRegression().fit(np.column_stack([train, x[:n]]), y[:n])
        scores.append(model.score(np.column_stack([pipe.transform(X[n:]), x[n:]]), y[n:]))
    return np.mean(scores)


def test_target_encoding_noise_does_not_hurt_a_model():
    assert _r2_with_target_encoding(0, cross_fitted=True) >= 0.17
    # The same check catches a leak: encoding training rows with their own targets
    assert _r2_with_target_encoding(0, cross_fitted=False) <= 0.1


def test_target_encoding_finds_real_category_effects():
    """At most 0.56 of the variance can be explained."""
    assert _r2_with_target_encoding(1, cross_fitted=True) >= 0.35


def _pair_false_alarms(draw_groups, method, n_sims=2000, seed=0):
    """Share of datasets where any of the pairs of equal groups is called different."""
    rng = np.random.default_rng(seed)
    datasets = [draw_groups(rng) for _ in range(n_sims)]
    count = len(datasets[0])
    first, second = np.triu_indices(count, 1)
    # The parts of compare_pairs(), because it takes up to half a second for each dataset
    if method == 'dunn':
        z = np.array([statistical_utils._rank_differences(groups, first, second) for groups in datasets])
        # Holm's method rejects something exactly when the smallest p-value times the number of pairs is below 5%
        return (2 * stats.norm.sf(np.abs(z)).min(axis=1) * len(first) < 0.05).mean()
    parts = [statistical_utils._mean_differences(groups, first, second, method == 'tukey')[:3] for groups in datasets]
    difference, scale, freedoms = (np.concatenate(part) for part in zip(*parts))
    limits = statistical_utils._critical_ranges(count, freedoms, 0.95)
    return (np.abs(difference) > limits * scale).reshape(n_sims, -1).any(axis=1).mean()


@pytest.mark.parametrize('method, draw_groups', [
    pytest.param('tukey', lambda r: [r.normal(0, 1, n) for n in (30, 30, 30, 30)], id='tukey'),
    pytest.param('tukey', lambda r: [r.normal(0, 1, n) for n in (15, 40, 80)], id='tukey-uneven-sizes'),
    pytest.param('games_howell', lambda r: [r.normal(0, s, n) for s, n in ((4, 20), (1, 60), (2, 40))],
                 id='games-howell-uneven-variances'),
    pytest.param('games_howell', lambda r: [r.normal(0, s, 30) for s in (1, 1, 5, 5)], id='games-howell-4-groups'),
    pytest.param('dunn', lambda r: [r.exponential(1, n) for n in (15, 25, 40)], id='dunn-skewed'),
    pytest.param('dunn', lambda r: [r.poisson(1, n).astype(float) for n in (20, 20, 20, 20)], id='dunn-ties'),
])
def test_comparing_pairs_rarely_finds_differences_in_noise(method, draw_groups):
    # Holm's method and different group sizes make some of them stricter than 5%
    assert 0.02 <= _pair_false_alarms(draw_groups, method) <= 0.065


def test_tukey_would_fail_where_games_howell_is_chosen():
    """The reason to choose the follow-up by the data: Tukey gives false alarms if small groups vary more."""
    def draw(rng):
        return [rng.normal(0, 4, 20), rng.normal(0, 1, 60), rng.normal(0, 1, 60)]
    assert _pair_false_alarms(draw, 'tukey') > 0.12
    assert _pair_false_alarms(draw, 'games_howell') <= 0.065


@pytest.mark.parametrize('draw', [
    pytest.param(lambda r, n: r.normal(size=n), id='numbers'),
    pytest.param(lambda r, n: r.poisson(1, n), id='few-numbers'),
    pytest.param(lambda r, n: r.choice(list('abc'), n, p=[0.9, 0.08, 0.02]), id='uneven-categories'),
    pytest.param(lambda r, n: r.zipf(1.5, n).clip(max=300).astype(str), id='many-categories'),
    pytest.param(lambda r, n: np.where(r.random(n) < 0.03, np.nan, 1.0), id='missing'),
])
@pytest.mark.parametrize('rows', [(60, 40), (1000, 300)])
def test_same_data_is_rarely_called_different(draw, rows):
    rng = np.random.default_rng(0)
    old, new = (pd.DataFrame({f'c{i}': draw(rng, n) for i in range(800)}) for n in rows)
    result = compare_datasets(old, new).to_frame()
    assert (result['pvalue'] < 0.05).mean() <= 0.07
    # The correction for 800 columns leaves almost no false alarms
    assert (~result['verdict'].isin(['stable', 'unknown'])).mean() <= 0.0025


@pytest.mark.parametrize('d', [0.0, 0.5, 1.0])
def test_cohens_d_ci_coverage(d):
    coverage = _coverage(lambda r: statistical_utils.cohens_d_ci(r.normal(d, 1, 30), r.normal(0, 1, 50)), truth=d, n_sims=1500)
    assert 0.93 <= coverage <= 0.97


@pytest.mark.parametrize('shift', [0.0, 0.5, 1.0])
def test_eta_squared_ci_coverage(shift):
    strength = 90 * np.var([0, 0, shift])
    coverage = _coverage(lambda r: statistical_utils.eta_squared_ci([r.normal(mean, 1, 30) for mean in (0, 0, shift)]),
                         truth=strength / (strength + 90), n_sims=1000)
    # An effect of 0 is the lowest possible value, so only the upper limit can miss it
    assert 0.93 <= coverage <= (0.99 if shift == 0 else 0.97)


@pytest.mark.parametrize('shift', [0.0, 0.05, 0.1])
def test_cramers_v_ci_coverage(shift):
    shares = np.array([[1 / 6 + shift, 1 / 6, 1 / 6 - shift], [1 / 6 - shift, 1 / 6, 1 / 6 + shift]])
    expected = np.outer(shares.sum(axis=1), shares.sum(axis=0))
    truth = np.sqrt(((shares - expected) ** 2 / expected).sum())
    coverage = _coverage(lambda r: statistical_utils.cramers_v_ci(r.multinomial(200, shares.ravel()).reshape(2, 3)),
                         truth=truth, n_sims=1000)
    assert 0.93 <= coverage <= 0.99


def test_detectable_effect_is_found_with_the_promised_power():
    d = statistical_utils.detectable_effect([30, 60])['cohens_d']
    rng = np.random.default_rng(0)
    found = stats.ttest_ind(rng.normal(d, 1, (3000, 30)), rng.normal(0, 1, (3000, 60)), axis=1).pvalue < 0.05
    assert 0.77 <= found.mean() <= 0.83
    r = statistical_utils.detectable_correlation(50)
    found = [stats.pearsonr(*rng.multivariate_normal([0, 0], [[1, r], [r, 1]], 50).T)[1] < 0.05 for _ in range(2000)]
    assert 0.77 <= np.mean(found) <= 0.83


def test_values_missing_at_random_show_no_pattern():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(300, 25))).rename(columns=str)
    df = df.mask(rng.random(df.shape) < 0.1)
    result = DataAnalyzer(df).analyze_missing_patterns()
    assert (result.to_frame()['pvalue'] < 0.05).mean() <= 0.07
    assert len(result.related) <= 2


@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_suggested_steps_that_cannot_help_are_left_out(task):
    rng, kept = np.random.default_rng(0), 0
    specs = [('power', ['b']), ('polynomial', ['c']), ('bin', ['c']), ('indicate_missing', ['a'])]
    for _ in range(25):
        X = pd.DataFrame({'a': rng.normal(size=200), 'b': rng.lognormal(size=200), 'c': rng.normal(size=200)})
        X = X.mask(rng.random(X.shape) < 0.1)
        y = X['a'].fillna(0) + rng.normal(size=200)
        kept += len(keep_helpful(specs, X, y > 0 if task == 'classification' else y, task, folds=5))
    assert kept / (25 * len(specs)) <= 0.05


@pytest.mark.parametrize('new_rows', [500, 20_000])
def test_same_data_is_rarely_called_different_from_a_summary(new_rows):
    rng = np.random.default_rng(0)
    old, new = (pd.DataFrame(rng.normal(size=(rows, 800)).round(3)) for rows in (20_000, new_rows))
    pvalues = compare_datasets(summarize_dataset(old), new).table['pvalue']
    assert 0.025 <= (pvalues < 0.05).mean() <= 0.07
