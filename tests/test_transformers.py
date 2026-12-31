"""Tests for the operations that work as scikit-learn transformers, in a FeaturePipeline and in FeatureEngineer."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

from feature_engineering_tk import (
    ColumnNotFoundError,
    DataTypeError,
    EmptyDataFrameError,
    FeatureEngineer,
    FeaturePipeline,
    InfiniteValuesError,
    InvalidMethodError,
    TransformerNotFittedError,
    ValidationError,
)
from feature_engineering_tk.transformers import Scale


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({'age': rng.normal(40, 9, 60), 'income': rng.lognormal(10, 1, 60),
                         'city': rng.choice(['Lima', 'Oslo'], 60)}, index=np.arange(60) + 500)
    data.iloc[3, 0] = np.nan
    return data


@pytest.mark.parametrize('method', ['standard', 'minmax', 'robust'])
def test_all_three_ways_to_scale_agree(df, method):
    before = df.copy()
    alone = Scale(['age', 'income'], method=method).fit(df)
    pipe = FeaturePipeline([('scale', ['age', 'income'], {'method': method})]).fit(df)
    interactive = FeatureEngineer(df).scale_features(['age', 'income'], method=method)
    pd.testing.assert_frame_equal(alone.transform(df), interactive)
    pd.testing.assert_frame_equal(pipe.transform(df), interactive)
    pd.testing.assert_frame_equal(alone.transform(df.iloc[:5]), interactive.iloc[:5])
    pd.testing.assert_frame_equal(df, before)


def test_new_data_is_scaled_with_training_values(df):
    scale = Scale(['income']).fit(df)
    new = pd.DataFrame({'extra': [1], 'city': ['Rome'], 'income': [df['income'].mean()], 'age': [1.0]})
    result = scale.transform(new)
    assert result.columns.tolist() == ['age', 'income', 'city'] == scale.get_feature_names_out().tolist()
    assert result['income'].iloc[0] == pytest.approx(0)
    assert scale.transform(new.iloc[:0]).shape == (0, 3)


def test_works_in_a_scikit_learn_pipeline(df):
    y = (df['income'] > df['income'].median()).astype(int)
    X = df[['income']]
    search = GridSearchCV(make_pipeline(Scale(['income']), LogisticRegression()),
                          {'scale__method': ['standard', 'minmax']}, cv=3).fit(X, y)
    assert search.best_score_ > 0.8


def test_can_be_cloned_saved_and_changed(df, tmp_path):
    scale = Scale(['age'], method='robust').fit(df)
    copy = clone(scale)
    assert copy.get_params() == {'columns': ['age'], 'method': 'robust'}
    with pytest.raises(TransformerNotFittedError):
        copy.transform(df)
    joblib.dump(scale, tmp_path / 'scale.joblib')
    pd.testing.assert_frame_equal(joblib.load(tmp_path / 'scale.joblib').transform(df), scale.transform(df))


def test_a_group_of_columns_is_chosen_in_training(df, caplog):
    scale = Scale('numeric').fit(df)
    assert scale.columns == 'numeric' and scale.columns_ == ['age', 'income']
    unchanged = Scale('datetime').fit_transform(df)
    pd.testing.assert_frame_equal(unchanged, df)
    assert "no 'datetime' columns" in caplog.text


@pytest.mark.parametrize('columns, method, error', [
    ('age', 'standard', TypeError),
    ([], 'standard', ValidationError),
    (['age', 'age'], 'standard', ValidationError),
    (['weight'], 'standard', ColumnNotFoundError),
    (['city'], 'standard', DataTypeError),
    (['age'], 'log', InvalidMethodError),
])
def test_mistakes_are_reported_by_fit(df, columns, method, error):
    scale = Scale(columns, method=method)
    with pytest.raises(error):
        scale.fit(df)


def test_data_that_cannot_be_used(df):
    with pytest.raises(EmptyDataFrameError):
        Scale(['age']).fit(df.iloc[:0])
    with pytest.raises(TypeError, match='DataFrame'):
        Scale(['age']).fit(df['age'].to_numpy())
    with pytest.raises(ValidationError, match='unique'):
        Scale(['age']).fit(df.set_axis(['age', 'age', 'city'], axis=1))
    with pytest.raises(ColumnNotFoundError):
        Scale(['age']).fit(df).transform(df[['income']])


def test_a_failed_fit_keeps_the_earlier_one(df):
    scale = Scale(['age']).fit(df)
    expected = scale.transform(df)
    with pytest.raises(InfiniteValuesError):
        scale.fit(df.assign(age=np.inf))
    pd.testing.assert_frame_equal(scale.transform(df), expected)


def scale_interactively(df):
    return FeatureEngineer(df).scale_features(['a'])


def scale_in_pipeline(df):
    return FeaturePipeline([('scale', ['a'])]).fit_transform(df)


@pytest.mark.parametrize('run', [scale_interactively, scale_in_pipeline])
class TestSameRulesEverywhere:
    def test_float32_stays_float32(self, run):
        assert run(pd.DataFrame({'a': np.array([1, 2, 4], dtype='float32')}))['a'].dtype == 'float32'

    def test_sparse_columns_can_be_scaled(self, run):
        values = [0.0, 0.0, 3.0]
        result = run(pd.DataFrame({'a': pd.arrays.SparseArray(values)}))
        pd.testing.assert_frame_equal(result, run(pd.DataFrame({'a': values})))

    def test_a_column_without_values_is_an_error(self, run):
        with pytest.raises(ValidationError, match="'a' has no values"):
            run(pd.DataFrame({'a': [np.nan, np.nan]}))

    def test_complex_numbers_are_an_error(self, run):
        with pytest.raises(DataTypeError):
            run(pd.DataFrame({'a': [1 + 1j, 2]}))

    def test_infinite_values_are_an_error(self, run):
        with pytest.raises(InfiniteValuesError, match="'a'"):
            run(pd.DataFrame({'a': [1.0, np.inf]}))


def test_float32_model_accepts_float64_data():
    scale = Scale(['a', 'b']).fit(pd.DataFrame({'a': [1, 2, 4], 'b': [3, 5, 9]}, dtype='float32'))
    assert (scale.transform(pd.DataFrame({'a': [1.0], 'b': [2]})).dtypes == 'float32').all()


def test_column_names_can_mix_text_and_numbers():
    df = pd.DataFrame({'a': [1.0, 2.0], 1: [3.0, 5.0]})
    assert Scale(['a', 1]).fit_transform(df).to_numpy().tolist() == [[-1, -1], [1, 1]]


def test_feature_engineer_still_stores_the_scikit_learn_scaler(df):
    engineer = FeatureEngineer(df).scale_features(['age', 'income'], inplace=True)
    scaler = engineer.scalers['standard_scaler']
    assert scaler.feature_names_in_.tolist() == ['age', 'income']
    np.testing.assert_allclose(scaler.transform(df[['age', 'income']]), engineer.df[['age', 'income']])


def test_listing_a_column_twice_scales_it_once(df):
    once = FeatureEngineer(df).scale_features(['age'])
    pd.testing.assert_frame_equal(FeatureEngineer(df).scale_features(['age', 'age']), once)
