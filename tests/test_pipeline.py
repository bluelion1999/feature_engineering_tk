"""Tests for FeaturePipeline: values are learned in fit and only applied in transform."""

import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from feature_engineering_tk import (
    ColumnNotFoundError,
    DataPreprocessor,
    DataTypeError,
    EmptyDataFrameError,
    FeatureEngineer,
    FeaturePipeline,
    TransformerNotFittedError,
    ValidationError,
)


def is_adult(age):
    return age >= 40


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 120
    data = pd.DataFrame({
        'age': rng.integers(18, 80, n).astype(float),
        'income': rng.lognormal(10, 1, n),
        'balance': rng.normal(0, 100, n),
        'visits': rng.integers(1, 9, n),
        'plan': rng.choice(['basic', 'plus', 'pro'], n),
        'city': rng.choice(['Lima', 'Oslo'], n),
        'joined': pd.date_range('2024-01-01', periods=n, freq='D'),
    }, index=np.arange(n) + 500)
    data.loc[data.index[:7], 'age'] = np.nan
    data.loc[data.index[5:9], 'city'] = None
    return data


ALL_STEPS = {
    'impute_mean': ('impute', ['age'], {'strategy': 'mean'}),
    'impute_median': ('impute', ['age']),
    'impute_mode': ('impute', ['city', 'age'], {'strategy': 'mode'}),
    'impute_value': ('impute', ['city'], {'strategy': 'fill_value', 'fill_value': 'none'}),
    'indicate_missing': ('indicate_missing', ['age']),
    'cap_iqr': ('cap_outliers', ['income', 'visits']),
    'cap_zscore': ('cap_outliers', ['income'], {'method': 'zscore', 'threshold': 2.0}),
    'onehot': ('onehot', ['plan', 'city', 'visits']),
    'onehot_options': ('onehot', ['plan', 'city'], {'drop_first': True, 'dummy_na': True, 'prefix': {'plan': 'p'}}),
    'ordinal': ('ordinal', ['plan', 'city'], {'categories': {'plan': ['basic', 'plus', 'pro']}}),
    'group_rare': ('group_rare', ['plan', 'city', 'visits'], {'min_share': 0.13}),
    'scale_standard': ('scale', ['age', 'visits']),
    'scale_minmax': ('scale', ['age'], {'method': 'minmax'}),
    'scale_robust': ('scale', ['age'], {'method': 'robust'}),
    'log': ('log', ['income', 'balance']),
    'sqrt': ('sqrt', ['income']),
    'power': ('power', ['income', 'balance']),
    'frequency_encode': ('frequency_encode', ['plan', 'city']),
    'impute_group': ('impute', ['age'], {'group_by': 'plan'}),
    'onehot_compact': ('onehot', ['plan'], {'compact': True}),
    'custom': (StandardScaler(), ['income', 'balance']),
    'bin_quantile': ('bin', ['age']),
    'bin_uniform': ('bin', ['age'], {'bins': 4, 'strategy': 'uniform'}),
    'bin_labels': ('bin', ['age'], {'bins': [0, 30, 50, 100], 'labels': ['a', 'b', 'c']}),
    'polynomial': ('polynomial', ['visits', 'income']),
    'ratio': ('ratio', ['income', 'visits']),
    'aggregate': ('aggregate', ['income'], {'group_by': ['plan', 'city'], 'agg_funcs': ['mean', 'max']}),
    'datetime': ('datetime', ['joined'], {'features': ['month', 'is_weekend']}),
    'flag_value': ('flag', ['plan'], {'condition': 'pro'}),
    'flag_callable': ('flag', ['age'], {'condition': is_adult, 'flag_name': 'adult'}),
    'drop': ('drop', ['joined', 'plan']),
}
every_step = pytest.mark.parametrize('step', list(ALL_STEPS.values()), ids=list(ALL_STEPS))


def make_X_y(n=200):
    rng = np.random.default_rng(1)
    X = pd.DataFrame({'a': rng.normal(size=n), 'b': rng.normal(size=n), 'c': rng.choice(['x', 'y'], n)})
    y = (X['a'] > 0).astype(int)
    X.loc[:9, 'a'] = np.nan
    return X, y


MODEL_STEPS = [('impute', ['a']), ('onehot', ['c']), ('scale', ['a', 'b'])]


class TestContract:
    @every_step
    def test_fit_transform_equals_fit_then_transform(self, df, step):
        pd.testing.assert_frame_equal(
            FeaturePipeline([step]).fit_transform(df), FeaturePipeline([step]).fit(df).transform(df))

    @every_step
    def test_rows_transform_the_same_alone_or_together(self, df, step):
        pipe = FeaturePipeline([step]).fit(df)
        together = pipe.transform(df.iloc[:12])
        alone = pd.concat([pipe.transform(df.iloc[[i]]) for i in range(12)])
        pd.testing.assert_frame_equal(alone, together, check_dtype=False, check_categorical=False)

    @every_step
    def test_other_rows_never_change_the_result(self, df, step):
        pipe = FeaturePipeline([step]).fit(df)
        changed = df.copy()
        changed.iloc[1:, changed.columns.get_loc('income')] *= 1000
        changed.iloc[1:, changed.columns.get_loc('age')] = 99.0
        pd.testing.assert_frame_equal(
            pipe.transform(changed).iloc[[0]], pipe.transform(df).iloc[[0]], check_dtype=False)

    @every_step
    def test_shape_index_and_names(self, df, step):
        before = df.copy()
        pipe = FeaturePipeline([step]).fit(df)
        shuffled = df.iloc[::-1][df.columns[::-1]]
        out = pipe.transform(shuffled)
        assert out.index.equals(shuffled.index)
        assert list(out.columns) == list(pipe.get_feature_names_out())
        pd.testing.assert_frame_equal(out.iloc[::-1], pipe.transform(df))
        pd.testing.assert_frame_equal(df, before)

    @every_step
    def test_zero_rows(self, df, step):
        pipe = FeaturePipeline([step]).fit(df)
        out = pipe.transform(df.iloc[:0])
        assert len(out) == 0 and list(out.columns) == list(pipe.get_feature_names_out())

    @every_step
    def test_saves_and_loads(self, df, step, tmp_path):
        pipe = FeaturePipeline([step]).fit(df)
        joblib.dump(pipe, tmp_path / 'pipe.joblib')
        pd.testing.assert_frame_equal(joblib.load(tmp_path / 'pipe.joblib').transform(df), pipe.transform(df))

    @every_step
    def test_repeated_index(self, df, step):
        repeated = df.set_axis([0] * len(df), axis=0)
        expected = FeaturePipeline([step]).fit_transform(df).reset_index(drop=True)
        actual = FeaturePipeline([step]).fit_transform(repeated).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected)

    def test_steps_run_in_order(self, df):
        steps = [('impute', ['age']), ('log', ['income']), ('scale', ['age', 'income_log'])]
        out = FeaturePipeline(steps).fit_transform(df)
        assert np.allclose(out[['age', 'income_log']].mean(), 0)
        assert np.allclose(out[['age', 'income_log']].std(ddof=0), 1)

    def test_no_steps_passes_data_through(self, df):
        pd.testing.assert_frame_equal(FeaturePipeline([]).fit_transform(df), df)


class TestParity:
    """On training data, steps match the existing methods."""

    @pytest.mark.parametrize('key, method', [
        ('impute_mean', lambda d: DataPreprocessor(d).handle_missing_values('mean', ['age'])),
        ('impute_median', lambda d: DataPreprocessor(d).handle_missing_values('median', ['age'])),
        ('impute_mode', lambda d: DataPreprocessor(d).handle_missing_values('mode', ['city', 'age'])),
        ('indicate_missing', lambda d: DataPreprocessor(d).create_missing_indicators(['age'])),
        ('cap_iqr', lambda d: DataPreprocessor(d).handle_outliers(['income', 'visits'], action='cap')),
        ('cap_zscore', lambda d: DataPreprocessor(d).handle_outliers(
            ['income'], method='zscore', action='cap', threshold=2.0)),
        ('onehot', lambda d: FeatureEngineer(d).encode_categorical_onehot(['plan', 'city', 'visits'])),
        ('onehot_options', lambda d: FeatureEngineer(d).encode_categorical_onehot(
            ['plan', 'city'], drop_first=True, dummy_na=True, prefix={'plan': 'p'})),
        ('scale_standard', lambda d: FeatureEngineer(d).scale_features(['age', 'visits'])),
        ('scale_minmax', lambda d: FeatureEngineer(d).scale_features(['age'], 'minmax')),
        ('scale_robust', lambda d: FeatureEngineer(d).scale_features(['age'], 'robust')),
        ('log', lambda d: FeatureEngineer(d).create_log_transform(['income', 'balance'])),
        ('sqrt', lambda d: FeatureEngineer(d).create_sqrt_transform(['income'])),
        ('polynomial', lambda d: FeatureEngineer(d).create_polynomial_features(['visits', 'income'])),
        ('ratio', lambda d: FeatureEngineer(d).create_ratio_features('income', 'visits')),
        ('aggregate', lambda d: FeatureEngineer(d).create_aggregations(['plan', 'city'], 'income', ['mean', 'max'])),
        ('datetime', lambda d: FeatureEngineer(d).create_datetime_features('joined', ['month', 'is_weekend'])),
        ('flag_value', lambda d: FeatureEngineer(d).create_flag_features('plan', 'pro')),
        ('flag_callable', lambda d: FeatureEngineer(d).create_flag_features('age', is_adult, 'adult')),
    ])
    def test_matches_existing_method(self, df, key, method):
        actual = FeaturePipeline([ALL_STEPS[key]]).fit_transform(df)
        expected = method(df).set_axis(df.index, axis=0)
        pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)
        assert actual.shape == expected.shape

    @pytest.mark.parametrize('bins, strategy', [(5, 'quantile'), (4, 'uniform'), ([20, 40, 60], 'quantile')])
    def test_bins_match_create_binning(self, df, bins, strategy):
        actual = FeaturePipeline([('bin', ['age'], {'bins': bins, 'strategy': strategy})]).fit_transform(df)
        codes = FeatureEngineer(df).create_binning('age', bins, strategy=strategy)['age_binned'].cat.codes
        np.testing.assert_array_equal(actual['age_binned'], codes.astype(float).replace(-1, np.nan))


class TestScikitLearn:
    def test_clone_and_params(self):
        pipe = FeaturePipeline(MODEL_STEPS)
        assert clone(pipe).get_params() == pipe.get_params()

    def test_cross_validation_and_grid_search(self):
        X, y = make_X_y()
        model = make_pipeline(FeaturePipeline(MODEL_STEPS), LogisticRegression())
        assert cross_val_score(model, X, y, error_score='raise').mean() > 0.9
        search = GridSearchCV(model, {'featurepipeline__steps': [MODEL_STEPS, MODEL_STEPS[:2]]}, error_score='raise')
        assert search.fit(X, y).best_score_ > 0.9

    def test_each_fold_learns_only_from_its_training_rows(self):
        X, y = make_X_y()
        X['a'] = np.arange(len(X), dtype=float) ** 2
        model = make_pipeline(FeaturePipeline([('onehot', ['c']), ('scale', ['a'])]), LogisticRegression())
        for train, test in KFold(4).split(X):
            changed = X.copy()
            changed.loc[changed.index[test], 'a'] = 1e9
            fitted = [clone(model).fit(data.iloc[train], y.iloc[train])[0] for data in (X, changed)]
            probe = X.iloc[train]
            pd.testing.assert_frame_equal(fitted[0].transform(probe), fitted[1].transform(probe))
            assert abs(fitted[0].transform(probe)['a'].mean()) < 1e-9

    def test_set_output_pandas(self, df):
        out = FeaturePipeline([('scale', ['age'])]).set_output(transform='pandas').fit_transform(df)
        assert out.index.equals(df.index)

    def test_failed_fit_keeps_the_earlier_fit(self, df):
        pipe = FeaturePipeline([('sqrt', ['income'])]).fit(df)
        expected = pipe.transform(df)
        with pytest.raises(ValidationError):
            pipe.fit(df.assign(income=-1.0))
        pd.testing.assert_frame_equal(pipe.transform(df), expected)


class TestNewData:
    def test_missing_column_raises(self, df):
        with pytest.raises(ColumnNotFoundError, match='age'):
            FeaturePipeline([('log', ['income'])]).fit(df).transform(df.drop(columns='age'))

    def test_extra_column_is_left_out_with_a_warning(self, df, caplog):
        out = FeaturePipeline([]).fit(df).transform(df.assign(surprise=1))
        assert 'surprise' not in out and 'surprise' in caplog.text

    def test_onehot_unknown_and_missing(self, caplog):
        train = pd.DataFrame({'c': ['a', 'b']})
        pipe = FeaturePipeline([('onehot', ['c'])]).fit(train)
        assert pipe.transform(pd.DataFrame({'c': ['b', None]})).to_numpy().tolist() == [[0, 1], [0, 0]]
        assert not caplog.text
        assert pipe.transform(pd.DataFrame({'c': ['zzz']})).to_numpy().tolist() == [[0, 0]]
        assert 'zzz' in caplog.text

    def test_ordinal_unknown_and_missing(self, caplog):
        pipe = FeaturePipeline([('ordinal', ['c'])]).fit(pd.DataFrame({'c': ['b', 'a']}))
        out = pipe.transform(pd.DataFrame({'c': ['a', 'b', 'zzz', None]}))['c']
        np.testing.assert_array_equal(out, [0, 1, -1, np.nan])
        assert 'zzz' in caplog.text

    @pytest.mark.parametrize('new', [
        pd.Series([1.0, 2.0, np.nan]), pd.Series([1, 2, None], dtype='Int64'), pd.Series([1, 2, None], dtype=object)])
    def test_integer_categories_match_other_number_types(self, new):
        train = pd.DataFrame({'c': [1, 2, 3], 'v': [1.0, 2.0, 3.0]})
        steps = [('aggregate', ['v'], {'group_by': 'c', 'agg_funcs': ['mean']}), ('onehot', ['c'])]
        out = FeaturePipeline(steps).fit(train).transform(pd.DataFrame({'c': new, 'v': 0.0}))
        assert out[['c_1', 'c_2', 'c_3']].to_numpy().tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 0]]
        np.testing.assert_array_equal(out['v_c_mean'], [1, 2, np.nan])

    def test_bins_outside_the_training_range(self):
        train, new = pd.DataFrame({'x': [1.0, 2, 3, 4]}), pd.DataFrame({'x': [-50.0, 50, np.nan]})
        counted = FeaturePipeline([('bin', ['x'], {'bins': 2})]).fit(train).transform(new)['x_binned']
        np.testing.assert_array_equal(counted, [0, 1, np.nan])
        explicit = FeaturePipeline([('bin', ['x'], {'bins': [0, 2, 4]})]).fit(train).transform(new)['x_binned']
        assert explicit.isna().all()

    def test_log_and_sqrt_out_of_range_are_missing(self, caplog):
        train = pd.DataFrame({'x': [-1.0, 5.0], 'z': [0.0, 4.0]})
        pipe = FeaturePipeline([('log', ['x']), ('sqrt', ['z'])]).fit(train)
        out = pipe.transform(pd.DataFrame({'x': [-2.0, 5.0], 'z': [-1.0, 9.0]}))
        np.testing.assert_allclose(out['x_log'], [np.nan, np.log(7)])
        np.testing.assert_allclose(out['z_sqrt'], [np.nan, 3])
        assert "'x'" in caplog.text and "'z'" in caplog.text

    def test_unseen_group_is_missing_and_can_be_imputed(self, df, caplog):
        step = ('aggregate', ['income'], {'group_by': 'plan', 'agg_funcs': ['mean']})
        new = df.iloc[:1].assign(plan='gold')
        assert FeaturePipeline([step]).fit(df).transform(new)['income_plan_mean'].isna().all()
        assert 'gold' in caplog.text
        filled = FeaturePipeline([step, ('impute', ['income_plan_mean'])]).fit(df).transform(new)
        assert filled['income_plan_mean'].notna().all()

    @pytest.mark.parametrize('step', [
        ('impute', ['age', 'city'], {'strategy': 'mode'}), ('scale', ['age']), ('bin', ['age']), ('onehot', ['city']),
        ('polynomial', ['age']), ('cap_outliers', ['age']), ('aggregate', ['age'], {'group_by': 'city'})])
    def test_single_row_of_none(self, df, step):
        train = df[['age', 'city']]
        pipe = FeaturePipeline([step]).fit(train)
        none, nan = pd.DataFrame({'age': [None], 'city': [None]}), pd.DataFrame({'age': [np.nan], 'city': [np.nan]})
        a, b = pipe.transform(none), pipe.transform(nan)
        assert a.isna().equals(b.isna())
        pd.testing.assert_frame_equal(a.dropna(axis=1), b.dropna(axis=1), check_dtype=False)
        if step[0] == 'impute':
            assert pipe.transform(none).notna().all(axis=None)

    @pytest.mark.parametrize('name', ['impute', 'cap_outliers', 'scale', 'log', 'sqrt', 'bin'])
    def test_nullable_integers(self, name):
        plain = pd.DataFrame({'x': [1.0, 2, 3, np.nan, 40]})
        nullable = plain.astype({'x': 'Int64'})
        step = (name, ['x'])
        column = {'log': 'x_log', 'sqrt': 'x_sqrt', 'bin': 'x_binned'}.get(name, 'x')
        a, b = (FeaturePipeline([step]).fit_transform(d)[column] for d in (plain, nullable))
        assert a.dtype == b.dtype == float
        np.testing.assert_allclose(a, b)

    def test_learned_steps_keep_their_dtype(self):
        train = pd.DataFrame({'x': [1, 2, 3, 4], 'c': [1, 2, 1, 2]})
        steps = [('ordinal', ['c']), ('bin', ['x'], {'bins': 2}), ('cap_outliers', ['x'])]
        pipe = FeaturePipeline(steps).fit(train)
        new = pd.DataFrame({'x': [1, np.nan], 'c': [np.nan, 2]})
        assert (pipe.transform(train).dtypes == float).all()
        assert (pipe.transform(new).dtypes == float).all()

    def test_text_dates_use_the_given_format(self):
        pipe = FeaturePipeline([('datetime', ['d'], {'features': ['month'], 'format': '%d/%m/%Y'})])
        pipe.fit(pd.DataFrame({'d': ['13/02/2024', '01/02/2024']}))
        assert pipe.transform(pd.DataFrame({'d': ['01/02/2024']}))['d_month'].tolist() == [2]


class TestLearning:
    def test_cap_leaves_columns_without_spread_alone(self, caplog):
        X = pd.DataFrame({'x': [0.0] * 20 + [5.0]})
        assert FeaturePipeline([('cap_outliers', ['x'])]).fit_transform(X)['x'].max() == 5
        assert "'x'" in caplog.text

    def test_labels_can_be_onehot_encoded(self, df):
        steps = [ALL_STEPS['bin_labels'], ('onehot', ['age_binned'])]
        out = FeaturePipeline(steps).fit(df).transform(df.iloc[[20]])
        assert out[['age_binned_a', 'age_binned_b', 'age_binned_c']].to_numpy().sum() == 1


class TestErrors:
    @pytest.mark.parametrize('steps, error, match', [
        ([('scael', ['age'])], ValidationError, 'scale'),
        ([('scale', ['age'], {'metod': 'minmax'})], ValidationError, 'method'),
        ([('scale', ['age'], {'method': 'max'})], ValidationError, 'minmax'),
        ([('scale', ['nope'])], ColumnNotFoundError, 'nope'),
        ([('aggregate', ['age'], {'group_by': 'nope'})], ColumnNotFoundError, 'nope'),
        ([('scale', ['plan'])], DataTypeError, 'plan'),
        ([('scale', 'age')], TypeError, 'list'),
        ([('scale', [])], ValidationError, 'column'),
        ([('scale', ['age', 'age'])], ValidationError, 'more than once'),
        ([('scale',)], ValidationError, 'step'),
        ('scale', TypeError, 'list'),
        ([('impute', ['age'], {'strategy': 'forward_fill'})], ValidationError, 'median'),
        ([('impute', ['age'], {'strategy': 'fill_value'})], ValidationError, 'fill_value'),
        ([('impute', ['age'], {'strategy': 'fill_value', 'fill_value': 'x'})], ValidationError, 'age'),
        ([('impute', ['empty'])], ValidationError, 'empty'),
        ([('scale', ['empty'])], ValidationError, 'empty'),
        ([('onehot', ['empty'])], ValidationError, 'empty'),
        ([('sqrt', ['balance'])], ValidationError, 'negative'),
        ([('log', ['income']), ('log', ['income'])], ValidationError, 'income_log'),
        ([('bin', ['age'], {'bins': 3, 'labels': ['a']})], ValidationError, 'labels'),
        ([('bin', ['age'], {'bins': [5, 1]})], ValidationError, 'increas'),
        ([('bin', ['constant'])], ValidationError, 'constant'),
        ([('bin', ['age'], {'bins': 2.5})], ValidationError, 'bins'),
        ([('ratio', ['age'])], ValidationError, 'two columns'),
        ([('ratio', ['age', 'income'], {'name': 'age'})], ValidationError, 'age'),
        ([('polynomial', ['age']), ('polynomial', ['age', 'age_squared'])], ValidationError, 'age_squared'),
        ([('polynomial', ['age'], {'degree': 4})], ValidationError, 'degree'),
        ([('aggregate', ['age'])], ValidationError, 'group_by'),
        ([('aggregate', ['age'], {'group_by': 'plan', 'agg_funcs': ['men']})], ValidationError, 'mean'),
        ([('flag', ['age'])], ValidationError, 'condition'),
        ([('datetime', ['plan'])], ValidationError, 'plan'),
        ([('datetime', ['joined'], {'features': ['moth']})], ValidationError, 'month'),
        ([('ordinal', ['plan'], {'categories': {'city': ['a']}})], ValidationError, 'city'),
    ])
    def test_fit_rejects(self, df, steps, error, match):
        pipe = FeaturePipeline(steps)  # scikit-learn expects __init__ not to validate
        with pytest.raises(error, match=match):
            pipe.fit(df.assign(empty=np.nan, constant=1.0))

    def test_not_fitted(self, df):
        for call in (lambda p: p.transform(df), lambda p: p.get_feature_names_out()):
            with pytest.raises(TransformerNotFittedError):
                call(FeaturePipeline([]))

    def test_bad_input(self, df):
        with pytest.raises(TypeError, match="set_output"):
            FeaturePipeline([]).fit(df.to_numpy())
        with pytest.raises(EmptyDataFrameError):
            FeaturePipeline([]).fit(df.iloc[:0])
        with pytest.raises(ValidationError, match='age'):
            FeaturePipeline([]).fit(pd.concat([df, df[['age']]], axis=1))

    def test_unreadable_date_in_new_data(self, df):
        pipe = FeaturePipeline([('datetime', ['joined'])]).fit(df)
        with pytest.raises(ValidationError, match='joined'):
            pipe.transform(df.assign(joined='not a date'))


class TestReviewFindings:
    """Inputs that used to give wrong output or an unclear error."""

    @pytest.mark.parametrize('step', [
        ('impute', ['x'], {'strategy': 'mean'}), ('scale', ['x']), ('log', ['x']), ('sqrt', ['x']), ('bin', ['x']),
        ('cap_outliers', ['x'], {'method': 'zscore'}), ('aggregate', ['x'], {'group_by': 'g'})])
    @pytest.mark.parametrize('infinity', [np.inf, -np.inf])
    def test_infinite_training_values_raise(self, step, infinity):
        """One infinite value would otherwise spoil what is learned for every row."""
        X = pd.DataFrame({'x': [1.0, 2.0, 3.0, infinity], 'g': list('aabb')})
        with pytest.raises(ValidationError, match="'x'.*infinite"):
            FeaturePipeline([step]).fit(X)

    def test_iqr_can_cap_infinite_values(self):
        X = pd.DataFrame({'x': list(range(20)) + [np.inf]}, dtype=float)
        assert np.isfinite(FeaturePipeline([('cap_outliers', ['x']), ('scale', ['x'])]).fit_transform(X)['x']).all()

    def test_infinite_new_value_names_the_column(self, df):
        pipe = FeaturePipeline([('scale', ['age', 'income'])]).fit(df)
        with pytest.raises(ValidationError, match="'income'.*infinite"):
            pipe.transform(df.assign(income=np.inf))

    def test_flag_function_on_a_row_of_none(self, df):
        pipe = FeaturePipeline([('flag', ['age'], {'condition': is_adult})]).fit(df[['age']])
        assert pipe.transform(pd.DataFrame({'age': [None]}))['age_flag'].tolist() == [0]

    def test_imputing_text_into_new_numbers_names_the_column(self):
        pipe = FeaturePipeline([('impute', ['c'], {'strategy': 'mode'})]).fit(pd.DataFrame({'c': ['a', 'a', 'b']}))
        with pytest.raises(DataTypeError, match="'c'"):
            pipe.transform(pd.DataFrame({'c': [1.0, np.nan]}))

    @pytest.mark.parametrize('replacement', [[], ['age', 'income']])
    def test_changing_the_step_lists_after_fit_has_no_effect(self, df, replacement):
        columns, options = ['age'], {'suffix': '_missing'}
        pipe = FeaturePipeline([('indicate_missing', columns, options), ('scale', columns)]).fit(df)
        expected = pipe.transform(df)
        columns[:] = replacement
        options['suffix'] = '_other'
        pd.testing.assert_frame_equal(pipe.transform(df), expected)

    @pytest.mark.parametrize('step, match', [
        (('flag', ['visits'], {'condition': [1, 2]}), 'function'),
        (('ordinal', ['plan'], {'categories': {'plan': ['basic', 'plus', 'plus', 'pro']}}), 'more than once'),
        (('ordinal', ['plan'], {'categories': {'plan': 'basic'}}), 'list'),
        (('impute', ['age'], {'strategy': 'fill_value', 'fill_value': np.nan}), 'fill_value'),
        (('bin', ['age'], {'bins': True}), 'bins'),
        (('bin', ['age'], {'bins': ['low', 'high']}), 'bins'),
        (('datetime', ['joined'], {'features': 'month'}), 'list'),
        ((['scale'], ['age']), 'Unknown step'),
    ])
    def test_misleading_options_raise(self, df, step, match):
        with pytest.raises(ValidationError, match=match):
            FeaturePipeline([step]).fit(df)

    def test_complex_numbers_raise(self):
        with pytest.raises(DataTypeError):
            FeaturePipeline([('scale', ['x'])]).fit(pd.DataFrame({'x': [1j, 2 + 0j]}))


def test_many_replaced_columns_stay_joined_in_memory():
    """pandas warns about fragmented DataFrames, and is slow with them."""
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 150))).add_prefix('x')
    with warnings.catch_warnings():
        warnings.simplefilter('error', pd.errors.PerformanceWarning)
        FeaturePipeline([('scale', 'numeric')]).fit_transform(df).assign(new=1)
