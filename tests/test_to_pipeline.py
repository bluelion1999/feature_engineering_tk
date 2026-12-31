"""Tests for turning exploration in FeatureEngineer into a pipeline, and for honest cross-validation with one."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from feature_engineering_tk import FeatureEngineer, FeaturePipeline, FeatureSelector, ValidationError


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        'age': rng.integers(18, 80, 60).astype(float),
        'income': rng.lognormal(10, 1, 60),
        'plan': rng.choice(['basic', 'plus', 'pro'], 60),
        'city': rng.choice(['Lima', 'Oslo'], 60),
        'joined': pd.date_range('2024-01-01', periods=60).strftime('%Y-%m-%d'),
    })


CALLS = {
    'label': (lambda e, i: e.encode_categorical_label(['plan', 'city'], inplace=i)),
    'onehot': (lambda e, i: e.encode_categorical_onehot(['plan', 'nope'], True, {'plan': 'p', 'nope': 'n'}, inplace=i)),
    'ordinal': (lambda e, i: e.encode_categorical_ordinal('plan', ['pro', 'plus', 'basic'], inplace=i)),
    'scale': (lambda e, i: e.scale_features(['age', 'income'], 'robust', inplace=i)),
    'polynomial': (lambda e, i: e.create_polynomial_features(['age', 'income'], 3, inplace=i)),
    'interactions': (lambda e, i: e.create_polynomial_features(['age', 'income'], interaction_only=True, inplace=i)),
    'log': (lambda e, i: e.create_log_transform(['income'], inplace=i)),
    'sqrt': (lambda e, i: e.create_sqrt_transform(['income', 'age'], inplace=i)),
    'power': (lambda e, i: e.create_power_transform(['age'], inplace=i)),
    'datetime': (lambda e, i: e.create_datetime_features('joined', ['month'], i, cyclical=True)),
    'datetime_all': (lambda e, i: e.create_datetime_features('joined', inplace=i)),
    'aggregate': (lambda e, i: e.create_aggregations(['plan', 'city'], 'income', ['mean', 'max'], inplace=i)),
    'aggregate_all': (lambda e, i: e.create_aggregations('plan', 'income', inplace=i)),
    'ratio': (lambda e, i: e.create_ratio_features('income', 'age', epsilon=0.5, inplace=i)),
    'flag': (lambda e, i: e.create_flag_features('plan', 'pro', 'is_pro', inplace=i)),
}


@pytest.mark.parametrize('name', CALLS)
def test_the_pipeline_repeats_each_method(df, name):
    engineer = CALLS[name](FeatureEngineer(df), True)
    pipeline = engineer.to_pipeline()
    assert isinstance(pipeline, FeaturePipeline)
    result = pipeline.fit_transform(df)
    pd.testing.assert_frame_equal(result, engineer.get_dataframe()[result.columns], check_dtype=False)
    assert result.shape == engineer.df.shape


@pytest.mark.parametrize('bins, options', [(3, {}), (4, {'strategy': 'uniform'}), ([0, 40, 100], {'labels': ['a', 'b']})])
def test_bins_become_numbers_unless_there_are_labels(df, bins, options):
    engineer = FeatureEngineer(df).create_binning('age', bins, inplace=True, **options)
    result, expected = engineer.to_pipeline().fit_transform(df)['age_binned'], engineer.df['age_binned']
    if 'labels' in options:
        assert result.tolist() == expected.tolist()
    else:
        assert result.tolist() == expected.cat.codes.tolist()


def test_a_whole_exploration_works_on_new_data(df):
    engineer = (FeatureEngineer(df).create_datetime_features('joined', ['month'], inplace=True)
                .create_log_transform(['income'], inplace=True)
                .encode_categorical_onehot(['plan', 'city'], inplace=True)
                .scale_features(['age', 'income_log'], inplace=True))
    engineer.create_sqrt_transform(['age'])  # only tried, so not part of the pipeline
    pipeline = engineer.to_pipeline()
    assert [step[0] for step in pipeline.steps] == ['datetime', 'log', 'onehot', 'scale']
    pipeline.fit(df[:40])
    assert pipeline.transform(df[40:]).columns.tolist() == engineer.df.columns.tolist()


def test_the_pipeline_is_independent(df):
    columns = ['income']
    engineer = FeatureEngineer(df).create_log_transform(columns, inplace=True)
    pipeline = engineer.to_pipeline()
    columns.append('age')
    engineer.scale_features(['age'], inplace=True)
    pipeline.steps[0][1].append('age')
    assert len(pipeline.steps) == 1
    assert [step[1] for step in engineer.to_pipeline().steps] == [['income'], ['age']]


def test_calls_that_change_nothing_leave_no_step(df):
    engineer = FeatureEngineer(df)
    engineer.create_ratio_features('age', 'nope', inplace=True)
    engineer.create_log_transform(['nope'], inplace=True)
    engineer.encode_categorical_label([], inplace=True)
    engineer.create_polynomial_features(['age', 'income'], 3, interaction_only=True, inplace=True)
    with pytest.raises(ValidationError, match='inplace=True'):
        engineer.to_pipeline()


class TestSelectionInCrossValidation:
    """Choosing columns with all rows finds patterns in noise. Choosing in each training fold doesn't."""

    @pytest.mark.parametrize('method, options', [('importance', {'k': 5}), ('correlation', {'threshold': 0.15})])
    def test_noise_scores_like_a_coin(self, method, options):
        scores, leaked = [], []
        for seed in range(12):
            rng = np.random.default_rng(seed)
            X = pd.DataFrame(rng.normal(size=(80, 100)), columns=[f'x{i}' for i in range(100)])
            y = pd.Series(np.tile([0, 1], 40), name='y')
            select = FeaturePipeline([('scale', 'numeric'), ('select', 'numeric', {'method': method, **options})])
            model = make_pipeline(select, LogisticRegression())
            scores.append(cross_val_score(model, X, y, cv=3, error_score='raise').mean())
            selector = FeatureSelector(X.assign(y=y), target_column='y')
            chosen = (selector.select_by_importance(5) if method == 'importance'
                      else selector.select_by_correlation(0.15))
            leaked.append(cross_val_score(LogisticRegression(), X[chosen], y, cv=3).mean())
        assert abs(np.mean(scores) - 0.5) < 0.05
        assert np.mean(leaked) > 0.6
