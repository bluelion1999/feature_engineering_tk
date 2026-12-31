"""Tests for permutation importance, and for keeping the rows of one group together."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from feature_engineering_tk import (
    ColumnNotFoundError,
    FeaturePipeline,
    FeatureSelector,
    InsufficientDataError,
    ValidationError,
)
from feature_engineering_tk.transformers import TargetEncode


def customers(seed=0, count=200, rows=5):
    """Return rows of customers whose target is random, but the same in all of a customer's rows."""
    rng = np.random.default_rng(seed)
    customer = np.repeat(np.arange(count), rows)
    X = pd.DataFrame({'customer': customer, 'code': [f'c{c}' for c in customer], 'x': rng.normal(size=len(customer))})
    return X, pd.Series(rng.integers(0, 2, count)[customer])


class TestGroupsInTargetEncode:
    def test_a_group_is_never_encoded_from_its_own_rows(self):
        X, y = customers()
        plain = TargetEncode(['code']).fit_transform(X, y)
        grouped = TargetEncode(['code'], groups='customer').fit_transform(X, y)
        assert abs(np.corrcoef(plain['code_target'], y)[0, 1]) > 0.9  # the leak
        # Each customer is only in one fold, so nothing is known about their code
        np.testing.assert_allclose(grouped['code_target'], y.mean())
        assert 'customer' in grouped

    @pytest.mark.parametrize('target', ['numbers', 'two classes', 'three classes'])
    def test_folds_keep_groups_together_and_balanced(self, target):
        X, y = customers(count=60)
        y = {'numbers': X['x'] + y, 'two classes': y, 'three classes': pd.Series(X['customer'] % 3).map(
            {0: 'a', 1: 'b', 2: 'c'})}[target]
        step = TargetEncode(['code'], groups='customer')
        folds = step._assign_folds(step._targets(X, y), X)
        assert pd.Series(folds).groupby(X['customer']).nunique().eq(1).all()
        assert np.abs(np.bincount(folds) - 60).max() <= 15

    def test_the_seed_decides_the_folds(self):
        X, y = customers(count=60)
        X['code'] = X['customer'] % 4
        first, same, other = (TargetEncode(['code'], groups='customer', random_state=seed).fit_transform(X, y)
                              for seed in (0, 0, 1))
        pd.testing.assert_frame_equal(first, same)
        assert not first.equals(other)

    def test_new_data_and_cross_validation(self):
        X, y = customers()
        pipe = FeaturePipeline([('target_encode', ['code'], {'groups': 'customer'}), ('drop', ['customer'])])
        train = pipe.fit_transform(X, y)
        assert list(pipe.transform(X.head(3))) == list(train) == ['x', 'code_target']
        scores = cross_val_score(make_pipeline(pipe, DecisionTreeClassifier(random_state=0)), X, y,
                                 groups=X['customer'], cv=GroupKFold(4), error_score='raise')
        assert 0.35 < scores.mean() < 0.65  # honest: the target is random

    def test_text_columns_leave_the_group_column_alone(self):
        X, y = customers()
        X['customer'] = 'id' + X['customer'].astype(str)
        assert list(TargetEncode('text', groups='customer').fit_transform(X, y)) == ['customer', 'x', 'code_target']

    def test_mistakes(self):
        X, y = customers(count=4)
        with pytest.raises(ColumnNotFoundError, match='nope'):
            TargetEncode(['code'], groups='nope').fit(X, y)
        with pytest.raises(InsufficientDataError, match='5'):
            TargetEncode(['code'], groups='customer').fit(X, y)
        with pytest.raises(ValidationError, match='customer'):
            TargetEncode(['customer'], groups='customer').fit(X, y)
        X, y = customers()
        with pytest.raises(ValidationError, match='missing'):
            TargetEncode(['code'], groups='customer').fit(X.assign(customer=X['customer'].where(X['x'] < 1)), y)


def flag_and_noise(seed, n=400):
    """A weak yes/no feature, and noise with many different values, which forests overrate."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return pd.DataFrame({**{f'noise{i}': rng.normal(size=n) for i in range(4)},
                         'flag': np.where(rng.random(n) < 0.65, y, 1 - y), 'target': y})


class TestPermutationImportance:
    def test_prefers_a_real_yes_no_feature_to_noise(self):
        forest, permuted = [], []
        for seed in range(5):
            selector = FeatureSelector(flag_and_noise(seed), 'target')
            forest += selector.select_by_importance(k=1)
            permuted += selector.select_by_permutation(k=1, n_estimators=40)
        assert forest.count('flag') <= 1
        assert permuted.count('flag') >= 4

    def test_scores_are_zero_for_noise(self):
        selector = FeatureSelector(flag_and_noise(0), 'target')
        assert selector.select_by_permutation(k=2)[0] == 'flag'
        scores = selector.get_feature_importance_df().set_index('feature')['score']
        assert (selector.get_feature_importance_df()['score_type'] == 'permutation').all()
        assert scores['flag'] > 0.05
        assert scores.drop('flag').abs().max() < 0.05

    @pytest.mark.parametrize('task', ['regression', 'three classes'])
    def test_other_targets(self, task):
        rng = np.random.default_rng(0)
        x = rng.normal(size=300)
        y = x + rng.normal(0, 0.3, 300) if task == 'regression' else np.digitize(x, [-0.5, 0.5]).astype(str)
        df = pd.DataFrame({'noise': rng.normal(size=300), 'x': x, 'target': y})
        selector = FeatureSelector(df, 'target')
        assert selector.select_by_permutation(1, 'regression' if task == 'regression' else 'classification') == ['x']

    def test_groups_stop_a_customer_number_from_winning(self):
        X, y = customers(count=80)
        df = X.drop(columns='code').assign(number=X['customer'], target=y)
        plain, grouped = FeatureSelector(df.drop(columns='customer'), 'target'), FeatureSelector(df, 'target')
        plain.select_by_permutation(k=1)
        grouped.select_by_permutation(k=1, groups='customer')
        assert plain.feature_scores['permutation']['number'] > 0.2
        assert abs(grouped.feature_scores['permutation']['number']) < 0.15
        assert 'customer' not in grouped.feature_scores['permutation']

    def test_same_result_every_time_and_missing_values(self):
        df = flag_and_noise(1)
        df.loc[::7, 'noise1'] = np.nan
        first, second = FeatureSelector(df, 'target'), FeatureSelector(df, 'target')
        first.select_by_permutation(k=2, n_estimators=10)
        second.select_by_permutation(k=2, n_estimators=10)
        assert first.feature_scores == second.feature_scores

    def test_in_a_pipeline(self):
        df = flag_and_noise(0)
        X = df.drop(columns='target').assign(customer=range(len(df)))
        pipe = FeaturePipeline([('select', 'all', {'method': 'permutation', 'k': 1, 'groups': 'customer'})])
        assert list(pipe.fit_transform(X, df['target'])) == ['flag', 'customer']

    def test_mistakes(self):
        df = flag_and_noise(0)
        with pytest.raises(ValueError, match='target_column'):
            FeatureSelector(df).select_by_permutation()
        with pytest.raises(InsufficientDataError):
            FeatureSelector(df.assign(target=[1] + [0] * 399), 'target').select_by_permutation()
        with pytest.raises(ColumnNotFoundError):
            FeatureSelector(df, 'target').select_by_permutation(groups='nope')
        with pytest.raises(ValidationError):
            FeaturePipeline([('select', 'all', {'groups': 'noise0'})]).fit(df.drop(columns='target'), df['target'])
