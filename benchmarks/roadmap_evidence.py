"""
Measure the problems that versions 3.3 and 3.4 were planned to solve.

Run it from the repository root: python -m benchmarks.roadmap_evidence
"""

import logging

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, cross_val_score

from feature_engineering_tk import FeaturePipeline

RUNS = 20


def selection_before_split():
    """Accuracy on pure noise, where 0.5 is the truth, with features chosen before or inside the folds."""
    def best(X, y):
        return np.argsort(-np.abs(np.corrcoef(X.T, y)[-1, :-1]))[:20]

    before, inside = [], []
    for seed in range(RUNS):
        rng = np.random.default_rng(seed)
        X, y = rng.normal(size=(100, 1000)), rng.integers(0, 2, 100)
        before.append(cross_val_score(LogisticRegression(), X[:, best(X, y)], y, cv=5).mean())
        for train, test in KFold(5, shuffle=True, random_state=seed).split(X):
            chosen = best(X[train], y[train])
            model = LogisticRegression().fit(X[train][:, chosen], y[train])
            inside.append(model.score(X[test][:, chosen], y[test]))
    return f"before the split {np.mean(before):.2f}, inside the folds {np.mean(inside):.2f}"


def importance_bias():
    """How often noise with many values ranks above a real feature with two values."""
    forest = permutation = 0
    for seed in range(RUNS):
        rng = np.random.default_rng(seed)
        real = rng.integers(0, 2, 600)
        y = np.where(rng.random(600) < .6, real, 1 - real)
        X = pd.DataFrame({'real': real, 'noise': rng.normal(size=600)})
        model = RandomForestClassifier(50, random_state=0).fit(X[:400], y[:400])
        forest += model.feature_importances_[1] > model.feature_importances_[0]
        held_out = permutation_importance(model, X[400:], y[400:], n_repeats=5, random_state=0).importances_mean
        permutation += held_out[1] > held_out[0]
    return f"noise wins {forest} of {RUNS} by forest importance, {permutation} of {RUNS} by permutation"


def related_rows():
    """Target encoding a customer number, with five rows and one random target per customer."""
    scores = []
    for seed in range(RUNS):
        rng = np.random.default_rng(seed)
        customer = np.repeat(np.arange(200), 5)
        y = np.repeat(rng.integers(0, 2, 200), 5)
        X = pd.DataFrame({'customer': [f'c{number}' for number in customer]})
        new = customer >= 150
        pipeline = FeaturePipeline([('target_encode', ['customer'], {'task': 'classification'})])
        train = pipeline.fit_transform(X[~new], y[~new])
        model = LogisticRegression().fit(train, y[~new])
        scores.append((model.score(train, y[~new]), model.score(pipeline.transform(X[new]), y[new])))
    known, unknown = np.mean(scores, axis=0)
    return f"accuracy {known:.2f} on training rows, {unknown:.2f} for new customers"


def small_tables():
    """False alarms at the 5% level in 2x2 tables of 40 rows with small expected counts."""
    rng = np.random.default_rng(0)
    chi2 = fisher = tables = 0
    for _ in range(4000):
        a, b = (rng.random(10) < .15).sum(), (rng.random(30) < .15).sum()
        if a + b == 0:
            continue
        table = [[a, 10 - a], [b, 30 - b]]
        tables += 1
        chi2 += stats.chi2_contingency(table, correction=False)[1] < .05
        fisher += stats.fisher_exact(table)[1] < .05
    return f"chi-square {chi2 / tables:.3f}, Fisher {fisher / tables:.3f}"


def tiny_shift():
    """A shift of 0.01 standard deviations in 500,000 rows."""
    rng = np.random.default_rng(1)
    result = stats.ks_2samp(rng.normal(size=500_000), rng.normal(.01, 1, 500_000))
    return f"p = {result.pvalue:.0e}, largest difference {result.statistic:.3f}"


def cyclical_month():
    """Explained variance of a yearly pattern in a linear model."""
    rng = np.random.default_rng(2)
    month = rng.integers(1, 13, 1000)
    y = np.cos(2 * np.pi * (month - 1) / 12) + rng.normal(size=1000) * .5
    angle = 2 * np.pi * month / 12
    number = cross_val_score(LinearRegression(), month[:, None], y).mean()
    circle = cross_val_score(LinearRegression(), np.column_stack([np.sin(angle), np.cos(angle)]), y).mean()
    return f"R2 {number:.2f} for the month number, {circle:.2f} for sine and cosine"


def onehot_memory():
    """Memory of 1,000 one-hot columns for 20,000 rows."""
    X = pd.DataFrame({'c': [f'c{row % 1000}' for row in range(20_000)]})
    size = FeaturePipeline([('onehot', ['c'], {})]).fit_transform(X).memory_usage().sum()
    return f"{size / 1e6:.0f} MB, against {20_000 * 1000 / 1e6:.0f} MB with one byte per value"


if __name__ == '__main__':
    logging.disable(logging.WARNING)
    for check in (selection_before_split, importance_bias, related_rows, small_tables, tiny_shift,
                  cyclical_month, onehot_memory):
        print(f"{check.__name__}: {check()}")
