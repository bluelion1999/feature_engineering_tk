"""Everything that 4.0 changes and that can be detected warns, and can be written so that it doesn't."""

import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import (
    FeatureEngineer,
    InvalidMethodError,
    TargetAnalyzer,
    select_features_auto,
    statistical_utils,
)


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    return pd.DataFrame({'x': rng.normal(size=100), 'z': rng.normal(size=100), 'n': [1.0, 2.0, np.nan, 3.0] * 25,
                         'plan': rng.choice(['a', 'b'], 100), 'y': [0, 1] * 50, 'price': rng.normal(size=100)})


@pytest.fixture(autouse=True)
def only_expected_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        yield


def warns(match):
    return pytest.warns(FutureWarning, match=f'In version 4.0.*{match}')


def test_select_features_auto_with_text(df):
    data = df[['x', 'plan', 'y']]
    with warns('plan'):
        select_features_auto(data, 'y', task='classification')
    select_features_auto(data, 'y', task='classification', include_categorical=False)
    select_features_auto(df[['x', 'z', 'y']], 'y')


def test_select_features_auto_without_a_task(df):
    with warns("task='classification'"):
        with pytest.raises(ValueError):  # today's default can't handle decimal numbers
            select_features_auto(df[['x', 'z', 'price']], 'price')
    select_features_auto(df[['x', 'z', 'price']], 'price', task='regression')


def test_saved_transformers(df, tmp_path):
    engineer = FeatureEngineer(df)
    engineer.scale_features(['x'], inplace=True)
    with warns('FeaturePipeline'):
        engineer.save_transformers(tmp_path / 't.joblib')
    with warns('FeaturePipeline'):
        engineer.load_transformers(tmp_path / 't.joblib')


def test_cramers_v_of_a_two_by_two_table():
    table = np.array([[20, 10], [10, 20]])
    with warns('correction=True'):
        today = statistical_utils.cramers_v(table)
    assert today == statistical_utils.cramers_v(table, correction=True)
    assert statistical_utils.cramers_v(table, correction=False)['cramers_v'] > today['cramers_v']
    statistical_utils.cramers_v(np.array([[20, 10, 5], [10, 20, 5]]))


def test_an_analysis_does_not_warn_about_code_that_is_not_the_users(df):
    TargetAnalyzer(df[['plan', 'y']], 'y').analyze_feature_target_relationship(report_effect_sizes=True)


def test_onehot_names_of_whole_numbers(df):
    with warns('Int64'):
        assert 'n_1.0' in FeatureEngineer(df).encode_categorical_onehot(['n'], dummy_na=True)
    whole = FeatureEngineer(df.astype({'n': 'Int64'})).encode_categorical_onehot(['n'], dummy_na=True)
    assert 'n_1' in whole and 'n_1.0' not in whole
    FeatureEngineer(df.assign(n=df['n'] / 2)).encode_categorical_onehot(['n'], dummy_na=True)
    FeatureEngineer(df).encode_categorical_onehot(['plan'], dummy_na=True)


@pytest.mark.parametrize('options, taken', [
    ({}, 'x_squared'), ({}, 'x_x_z'), ({'degree': 3}, 'z_cubed'), ({'interaction_only': True}, 'x_x_z')])
def test_polynomials_that_overwrite_a_column(df, options, taken):
    with warns(taken):
        FeatureEngineer(df.assign(**{taken: 0})).create_polynomial_features(['x', 'z'], **options)
    FeatureEngineer(df).create_polynomial_features(['x', 'z'], **options)


def test_binning_without_labels(df):
    engineer = FeatureEngineer(df)
    with warns("labels='intervals'"):
        today = engineer.create_binning('x', bins=4)
    pd.testing.assert_frame_equal(today, engineer.create_binning('x', bins=4, labels='intervals'))
    engineer.create_binning('x', bins=2, labels=['low', 'high'])


@pytest.mark.parametrize('bins, strategy', [(4, 'quantile'), (3, 'uniform'), ([-1, 0, 1], 'quantile')])
def test_binning_with_numbers_gives_what_the_pipeline_step_gives(df, bins, strategy):
    engineer = FeatureEngineer(df.assign(x=df['x'].where(df['z'] > -1)))
    engineer.create_binning('x', bins, 'numbers', strategy, inplace=True)
    step = engineer.to_pipeline().fit_transform(engineer.df.drop(columns='x_binned'))
    pd.testing.assert_series_equal(engineer.df['x_binned'], step['x_binned'])


def test_unknown_labels(df):
    with pytest.raises(InvalidMethodError, match='numbers'):
        FeatureEngineer(df).create_binning('x', 3, labels='letters')


def test_old_import():
    from feature_engineering_tk import data_analysis
    with pytest.warns(FutureWarning, match='from feature_engineering_tk import TargetAnalyzer'):
        assert data_analysis.TargetAnalyzer is TargetAnalyzer


def test_old_versions_warn_once_at_import():
    code = ("import warnings\nwith warnings.catch_warnings(record=True) as seen:\n    warnings.simplefilter('always')\n"
            "    import feature_engineering_tk\nprint(sum('4.0' in str(w.message) for w in seen))")
    seen = subprocess.run([sys.executable, '-c', code], stdout=subprocess.PIPE, check=True, encoding='utf-8').stdout
    old = sys.version_info < (3, 11) or tuple(map(int, pd.__version__.split('.')[:2])) < (2, 2)
    assert int(seen) == int(old)
