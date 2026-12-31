"""Tests for suggest_pipeline() and the steps named by suggest_feature_engineering()."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from feature_engineering_tk import FeaturePipeline, TargetAnalyzer, ValidationError


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 400
    x = rng.uniform(-3, 3, n)
    df = pd.DataFrame({
        'curved': x,
        'skewed': rng.lognormal(8, 1, n),
        'plan': rng.choice(['basic', 'plus', 'pro'], n),
        'city': rng.choice([f'city {i}' for i in range(30)], n),
        'member': [f'M{i:05}' for i in range(n)],
        'joined': pd.Timestamp('2023-01-01') + pd.to_timedelta(rng.integers(0, 700, n), unit='D'),
        'constant': 1,
        'empty': np.nan,
        'price': x ** 2 + rng.normal(0, 1, n),
    })
    df.loc[rng.choice(n, 60, replace=False), 'skewed'] = np.nan
    df.loc[rng.choice(n, 10, replace=False), ['plan', 'city', 'joined']] = None
    return df


def steps_of(pipeline):
    return {(name, column) for name, columns, *_ in pipeline.steps
            for column in ([columns] if isinstance(columns, str) else columns)}


def by_feature(analyzer):
    return {(s['feature'], s['category']): s['step'] for s in analyzer.suggest_feature_engineering()}


def test_suggestions_name_their_step(df):
    steps = by_feature(TargetAnalyzer(df, 'price'))
    assert steps[('curved', 'transformations')] == ('polynomial', ['curved'])
    assert steps[('skewed', 'transformations')] == ('power', ['skewed'])
    assert steps[('skewed', 'scaling')] == ('scale', ['skewed'])
    assert steps[('skewed', 'missing_values')] == ('indicate_missing', ['skewed'])
    assert steps[('plan', 'encoding')] == ('onehot', ['plan'])
    assert steps[('city', 'encoding')] == ('target_encode', ['city'], {'task': 'regression'})
    # A date isn't a category, and a different text in every row tells a model nothing
    assert steps[('joined', 'dates')][0] == 'datetime'
    assert steps[('member', 'identifiers')] == ('drop', ['member'])
    assert ('member', 'encoding') not in steps and ('joined', 'encoding') not in steps


def test_date_parts_that_never_change_are_left_out(df):
    _, _, options = by_feature(TargetAnalyzer(df, 'price'))[('joined', 'dates')]
    assert options == {'features': ['year', 'month', 'day', 'dayofweek']}


@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_a_model_can_use_the_result(df, task):
    if task == 'classification':
        df['price'] = np.where(df['price'] > 3, 'high', 'low')
    train, new = df.iloc[:300], df.iloc[300:].drop(columns='price')
    pipeline = TargetAnalyzer(train, 'price').suggest_pipeline()
    assert isinstance(pipeline, FeaturePipeline)
    X, y = train.drop(columns='price'), train['price']
    prepared = pipeline.fit_transform(X, y)
    later = pipeline.transform(new)
    model = (LinearRegression() if task == 'regression' else LogisticRegression(max_iter=5000)).fit(prepared, y)
    assert len(model.predict(later)) == len(new)
    assert list(later) == list(prepared)
    assert not {'member', 'constant', 'empty', 'joined'} & set(prepared)
    # Also when values are missing that were always known in training
    new.loc[new.index[:3]] = None
    assert np.isfinite(pipeline.transform(new.astype(X.dtypes.drop('constant'))).to_numpy(dtype=float)).all()


def test_binned_features_become_columns_for_each_range():
    rng = np.random.default_rng(1)
    x = rng.normal(size=600)
    df = pd.DataFrame({'x': x, 'y': np.where(abs(x) < 0.6, 'middle', 'outside')})
    pipeline = TargetAnalyzer(df, 'y').suggest_pipeline()
    assert {('bin', 'x'), ('onehot', 'x_binned')} <= steps_of(pipeline)
    X = pipeline.fit_transform(df[['x']], df['y'])
    assert LogisticRegression().fit(X, df['y']).score(X, df['y']) > 0.8


def test_skewed_columns_that_power_cannot_handle_have_no_step():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({'time': 1e12 + rng.lognormal(0, 1, 300), 'y': rng.normal(size=300)})
    analyzer = TargetAnalyzer(df, 'y')
    assert by_feature(analyzer)[('time', 'transformations')] is None
    assert 'power' not in {name for name, *_ in analyzer.suggest_pipeline().steps}
    analyzer.suggest_pipeline().fit_transform(df[['time']], df['y'])


def test_nothing_to_do():
    df = pd.DataFrame({'x': [1.0, 2, 3, 4, 5, 6], 'y': [1.0, 3, 2, 5, 4, 6]})
    pipeline = TargetAnalyzer(df, 'y').suggest_pipeline()
    assert pipeline.steps == [('impute', 'numeric')]


def test_only_the_target():
    with pytest.raises(ValidationError, match='feature'):
        TargetAnalyzer(pd.DataFrame({'y': [1.0, 3, 2, 5]}), 'y').suggest_pipeline()


def test_check_keeps_what_helps(df, caplog):
    caplog.set_level('INFO')
    analyzer = TargetAnalyzer(df, 'price')
    checked = steps_of(analyzer.suggest_pipeline(check=True))
    assert ('polynomial', 'curved') in checked
    assert ('power', 'skewed') not in checked and ('power', 'skewed') in steps_of(analyzer.suggest_pipeline())
    # What a model can't do without stays
    assert {('onehot', 'plan'), ('target_encode', 'city'), ('drop', 'member'), ('impute', 'numeric')} <= checked
    assert 'skewed' in caplog.text


def test_check_is_repeatable_and_leaves_the_global_random_state(df):
    analyzer = TargetAnalyzer(df, 'price')
    before = np.random.get_state()[1].copy()
    assert analyzer.suggest_pipeline(check=True).steps == analyzer.suggest_pipeline(check=True).steps
    np.testing.assert_array_equal(before, np.random.get_state()[1])


def test_check_needs_enough_rows_of_each_class():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'x': rng.lognormal(size=100), 'y': ['a'] * 98 + ['b'] * 2})
    with pytest.raises(ValidationError, match='rows of each class'):
        TargetAnalyzer(df, 'y').suggest_pipeline(check=True)


def test_rows_without_a_target_are_not_used_to_check(df):
    df.loc[:20, 'price'] = np.nan
    assert ('polynomial', 'curved') in steps_of(TargetAnalyzer(df, 'price').suggest_pipeline(check=True))
