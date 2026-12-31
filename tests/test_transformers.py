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
    DataPreprocessor,
    DataTypeError,
    EmptyDataFrameError,
    FeatureEngineer,
    FeaturePipeline,
    InfiniteValuesError,
    InvalidMethodError,
    TransformerNotFittedError,
    ValidationError,
)
from feature_engineering_tk.transformers import Impute, Log, Scale, Sqrt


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


def add_interactively(name, df):
    return getattr(FeatureEngineer(df), f'create_{name}_transform')(['a'])


def add_in_pipeline(name, df):
    return FeaturePipeline([(name, ['a'])]).fit_transform(df)


def add_alone(name, df):
    return {'log': Log, 'sqrt': Sqrt}[name](['a']).fit_transform(df)


@pytest.mark.parametrize('name', ['log', 'sqrt'])
@pytest.mark.parametrize('run', [add_interactively, add_in_pipeline, add_alone])
class TestLogAndSqrt:
    @pytest.mark.parametrize('dtype, expected', [
        ('float64', 'float64'), ('float32', 'float32'), ('float16', 'float32'), ('int8', 'float64'), ('Int64', 'float64'),
        ('Float64', 'float64'), ('Sparse[float64]', 'float64')])
    def test_adds_an_exact_column(self, run, name, dtype, expected):
        """The square root of a small integer used to have only three correct digits."""
        df = pd.DataFrame({'a': pd.Series([28, 70, 126]).astype(dtype)})
        result = run(name, df)
        assert result.columns.tolist() == ['a', f'a_{name}'] and result['a'].dtype == df['a'].dtype
        assert result[f'a_{name}'].dtype == expected
        np.testing.assert_allclose(result[f'a_{name}'], getattr(np, name)([28.0, 70, 126]), rtol=1e-6)

    def test_missing_values_stay_missing(self, run, name):
        result = run(name, pd.DataFrame({'a': [1.0, np.nan, 4.0]}, index=[5, 5, 7]))
        assert result[f'a_{name}'].isna().tolist() == [False, True, False]
        assert result.index.tolist() == [5, 5, 7]

    @pytest.mark.parametrize('values, error, match', [
        ([np.nan, np.nan], ValidationError, "'a' has no values"),
        ([1.0, np.inf], InfiniteValuesError, "'a'"),
        ([1j, 2], DataTypeError, "'a'"),
    ])
    def test_unusable_columns_are_an_error(self, run, name, values, error, match):
        with pytest.raises(error, match=match):
            run(name, pd.DataFrame({'a': values}))


def test_log_says_how_far_it_shifts_a_column(caplog):
    with caplog.at_level('INFO'):
        FeatureEngineer(pd.DataFrame({'a': [-1.0, 5], 'b': [1, 2]})).create_log_transform(['a', 'b'])
    assert "'a' has values of 0 or less, so 2.0 is added" in caplog.text and "'b' has" not in caplog.text


def test_log_and_sqrt_use_what_training_showed(caplog):
    train, new = pd.DataFrame({'a': [-1.0, 0, 5]}), pd.DataFrame({'a': [-3.0, 5]})
    log = Log(['a']).fit(train)
    assert log.offsets_ == {'a': 2}
    np.testing.assert_allclose(log.transform(train)['a_log'], np.log([1, 2, 7]))
    np.testing.assert_allclose(log.transform(new)['a_log'], [np.nan, np.log(7)])
    assert "'a' has 1 value(s) below" in caplog.text
    with pytest.raises(ValidationError, match='negative'):
        Sqrt(['a']).fit(train)
    assert Log('numeric').fit_transform(train.assign(b='x')).columns.tolist() == ['a', 'b', 'a_log']


def test_feature_engineer_skips_the_square_root_of_negative_columns(caplog):
    df = pd.DataFrame({'a': [-1.0, 4], 'b': [1.0, 4]})
    assert FeatureEngineer(df).create_sqrt_transform(['a', 'b', 'nope']).columns.tolist() == ['a', 'b', 'b_sqrt']
    assert caplog.text.count('nope') == 1
    assert "negative values, which have no square root: ['a']" in caplog.text


@pytest.mark.parametrize('name', ['log', 'sqrt'])
def test_feature_engineer_replaces_its_columns_when_run_again(name):
    """A notebook cell can run twice, also with the columns that the first run added."""
    engineer = FeatureEngineer(pd.DataFrame({'a': [1.0, 4], 'b': [2, 3]}))
    add = getattr(engineer, f'create_{name}_transform')
    once = add(['a', 'a'], inplace=True).df.copy()
    pd.testing.assert_frame_equal(add(['a'], inplace=True).df, once)
    assert add(['a', f'a_{name}']).columns.tolist() == ['a', 'b', f'a_{name}', f'a_{name}_{name}']


@pytest.mark.parametrize('name', ['log', 'sqrt'])
def test_an_error_leaves_the_feature_engineer_unchanged(name):
    engineer = FeatureEngineer(pd.DataFrame({'a': [1.0, 4], 'b': [2, np.inf]}))
    with pytest.raises(InfiniteValuesError, match="'b'"):
        getattr(engineer, f'create_{name}_transform')(['a', 'b'], inplace=True)
    assert engineer.df.columns.tolist() == ['a', 'b']


def fill_interactively(df, strategy, **options):
    return DataPreprocessor(df).handle_missing_values(strategy, columns=['a'], **options)


def fill_in_pipeline(df, strategy, **options):
    return FeaturePipeline([('impute', ['a'], {'strategy': strategy, **options})]).fit_transform(df)


@pytest.mark.parametrize('run', [fill_interactively, fill_in_pipeline])
class TestImpute:
    @pytest.mark.parametrize('strategy, expected', [('mean', 2.5), ('median', 2), ('mode', 2)])
    @pytest.mark.parametrize('dtype', ['float64', 'float32', 'Int64', 'Float32', 'Sparse[float64]'])
    def test_numbers(self, run, strategy, expected, dtype):
        values = [1, None, 2, 2, 5]
        df = pd.DataFrame({'a': pd.Series(values, dtype='float64' if dtype != 'Int64' else 'Int64').astype(dtype)})
        result = run(df, strategy)['a']
        assert result.tolist() == [1, expected, 2, 2, 5]
        assert (result.dtype == 'float32') == (dtype == 'float32')

    @pytest.mark.parametrize('strategy', ['mean', 'median'])
    def test_infinite_and_complex_values_are_an_error(self, run, strategy):
        """One infinite value used to make every filled value infinite."""
        with pytest.raises(InfiniteValuesError, match="'a'"):
            run(pd.DataFrame({'a': [1, np.nan, np.inf]}), strategy)
        with pytest.raises(DataTypeError, match="'a'"):
            run(pd.DataFrame({'a': [1j, np.nan, 2]}), strategy)

    def test_a_fraction_fits_in_a_column_of_whole_numbers(self, run):
        df = pd.DataFrame({'a': pd.array([1, None], dtype='Int64')})
        assert run(df, 'fill_value', fill_value=1.5)['a'].tolist() == [1, 1.5]

    def test_lists_have_no_most_common_value(self, run):
        with pytest.raises(DataTypeError, match='explode'):
            run(pd.DataFrame({'a': [[1], [1], None]}), 'mode')

    def test_the_input_is_not_changed(self, run):
        df = pd.DataFrame({'a': [1.0, np.nan], 'b': [np.nan, 'x']})
        before = df.copy()
        result = run(df, 'mean')
        assert result['b'].isna().tolist() == [True, False]
        pd.testing.assert_frame_equal(df, before)


def test_impute_alone_learns_values_from_training():
    impute = Impute(['a', 'c'], strategy='mode').fit(pd.DataFrame({'a': [1, 1, 5], 'c': ['x', 'y', 'y']}))
    assert impute.values_ == {'a': 1, 'c': 'y'}
    result = impute.transform(pd.DataFrame({'a': [None, 7], 'c': [None, 'z']}))
    assert result['a'].tolist() == [1, 7] and result['c'].tolist() == ['y', 'z']
    with pytest.raises(ValidationError, match="'a' has no values"):
        Impute(['a']).fit(pd.DataFrame({'a': [np.nan]}))
    with pytest.raises(ValidationError, match='fill_value'):
        Impute(['a'], strategy='fill_value').fit(pd.DataFrame({'a': [1]}))
    with pytest.raises(ValidationError, match="'c' holds text"):
        Impute(['c'], strategy='fill_value', fill_value=0).fit(pd.DataFrame({'c': ['x', None]}))


class TestHandleMissingValues:
    def test_whole_numbers_stay_whole(self):
        df = pd.DataFrame({'full': [1, 2, 4], 'gap': pd.array([1, None, 3], dtype='Int8')})
        result = DataPreprocessor(df).handle_missing_values('median')
        assert result.dtypes.astype(str).tolist() == ['int64', 'Int8']
        large = pd.DataFrame({'id': pd.array([2**53 + 1, 2**53 + 1, None], dtype='Int64')})
        assert DataPreprocessor(large).handle_missing_values('mode')['id'].tolist() == [2**53 + 1] * 3

    @pytest.mark.parametrize('strategy', ['mean', 'median', 'mode'])
    def test_a_column_without_values_is_flagged(self, strategy, caplog):
        """One empty column shouldn't stop the others from being filled."""
        df = pd.DataFrame({'empty': [np.nan, np.nan], 'a': [1.0, np.nan]})
        result = DataPreprocessor(df).handle_missing_values(strategy)
        assert result['a'].tolist() == [1, 1] and result['empty'].isna().all()
        assert "'empty' has no values" in caplog.text

    def test_infinite_values_only_matter_where_something_is_filled(self):
        df = pd.DataFrame({'full': [1.0, np.inf], 'a': [1.0, np.nan]})
        assert DataPreprocessor(df).handle_missing_values('mean')['a'].tolist() == [1, 1]

    @pytest.mark.parametrize('values, value', [([1.0, None], 'none'), (['x', None], 0)])
    def test_mixing_types_is_flagged(self, values, value, caplog):
        result = DataPreprocessor(pd.DataFrame({'a': values})).handle_missing_values('fill_value', fill_value=value)
        assert result['a'].tolist() == [values[0], value]
        assert "'a'" in caplog.text and 'mix' in caplog.text

    def test_an_error_leaves_the_data_unchanged(self):
        preprocessor = DataPreprocessor(pd.DataFrame({'a': [1.0, np.nan], 'b': [np.inf, np.nan]}))
        with pytest.raises(InfiniteValuesError, match="'b'"):
            preprocessor.handle_missing_values('mean', inplace=True)
        assert preprocessor.df['a'].isna().sum() == 1
