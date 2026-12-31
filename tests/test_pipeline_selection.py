"""Pipeline features of 3.3: column groups, tuning, and the select, clean_text and cyclical date steps."""

import logging

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline

from feature_engineering_tk import FeatureEngineer, FeaturePipeline
from feature_engineering_tk.exceptions import DataTypeError, InfiniteValuesError, InvalidMethodError, ValidationError


@pytest.fixture
def data():
    rng = np.random.RandomState(0)
    n = 200
    signal = rng.normal(size=n)
    X = pd.DataFrame({
        'signal': signal,
        'copy': signal * 2 + rng.normal(scale=0.01, size=n),
        'noise': rng.normal(size=n),
        'constant': 1.0,
        'city': rng.choice(['nyc', 'rome'], n),
        'joined': pd.date_range('2024-01-01', periods=n),
    })
    return X, pd.Series((signal > 0).astype(int))


class TestColumnGroups:
    @pytest.mark.parametrize('group, expected', [
        ('numeric', ['signal', 'copy', 'noise', 'constant']),
        ('text', ['city']),
        ('datetime', ['joined']),
        ('all', ['signal', 'copy', 'noise', 'constant', 'city', 'joined']),
    ])
    def test_groups(self, data, group, expected):
        pipe = FeaturePipeline([('drop', group)]).fit(data[0])
        assert pipe.fitted_steps_[0].columns == expected

    def test_group_is_decided_in_training(self, data):
        X = data[0]
        pipe = FeaturePipeline([('indicate_missing', 'numeric')]).fit(X)
        new = X.assign(noise='text')
        assert 'noise_was_missing' in pipe.transform(new)

    def test_group_sees_the_columns_of_earlier_steps(self, data):
        pipe = FeaturePipeline([('onehot', 'text'), ('drop', ['joined']), ('scale', 'numeric')]).fit(data[0])
        assert 'city_nyc' in pipe.fitted_steps_[2].columns

    def test_empty_group_is_skipped_with_a_warning(self, data, caplog):
        X = data[0][['noise']]
        with caplog.at_level(logging.WARNING):
            result = FeaturePipeline([('onehot', 'text')]).fit_transform(X)
        pd.testing.assert_frame_equal(result, X)
        assert "'text'" in caplog.text

    def test_a_column_name_is_not_a_group(self):
        with pytest.raises(TypeError, match="list.*numeric"):
            FeaturePipeline([('scale', 'age')]).fit(pd.DataFrame({'age': [1, 2]}))

    def test_bad_options_fail_before_any_step_runs(self, data):
        with pytest.raises(ValidationError, match='Unknown options'):
            FeaturePipeline([('scale', 'numeric', {'typo': 1})]).fit(data[0])


class TestSelect:
    def test_variance_drops_constant_columns_and_keeps_text(self, data):
        result = FeaturePipeline([('select', 'all', {'method': 'variance'})]).fit_transform(data[0])
        assert list(result) == ['signal', 'copy', 'noise', 'city', 'joined']

    def test_correlation_keeps_one_of_two_copies(self, data):
        X, y = data
        columns = ['signal', 'copy', 'noise']
        result = FeaturePipeline([('select', columns, {'method': 'correlation', 'threshold': 0.9})]).fit_transform(X, y)
        assert len({'signal', 'copy'} & set(result)) == 1 and 'noise' in result

    def test_importance_keeps_the_best_in_their_order(self, data):
        X, y = data
        pipe = FeaturePipeline([('select', ['noise', 'copy', 'signal'], {'k': 2})]).fit(X, y)
        assert list(pipe.transform(X)) == ['signal', 'copy', 'constant', 'city', 'joined']

    def test_new_data_gets_the_same_columns(self, data):
        X, y = data
        pipe = FeaturePipeline([('select', 'all', {'k': 2})]).fit(X, y)
        assert list(pipe.transform(X.head(1).assign(signal=0.0))) == ['signal', 'copy']

    def test_text_target_and_numbers_with_many_values(self, data):
        X, y = data
        for target in (y.map({0: 'no', 1: 'yes'}), X['signal'] * 3):
            result = FeaturePipeline([('select', 'numeric', {'k': 2})]).fit_transform(X, target)
            assert {'signal', 'copy'} <= set(result) and 'noise' not in result

    def test_importance_needs_the_target(self, data):
        with pytest.raises(ValidationError, match="'select'.*target"):
            FeaturePipeline([('select', 'all', {'k': 2})]).fit(data[0])

    @pytest.mark.parametrize('options, error', [
        ({'method': 'magic'}, InvalidMethodError), ({'k': 0}, ValidationError), ({'k': 1.5}, ValidationError),
        ({'method': 'variance', 'threshold': -1}, ValidationError), ({'task': 'other'}, InvalidMethodError),
    ])
    def test_invalid_options(self, data, options, error):
        with pytest.raises(error):
            FeaturePipeline([('select', 'all', options)]).fit(*data)

    @pytest.mark.parametrize('method', ['variance', 'correlation', 'importance'])
    def test_infinite_values(self, data, method):
        X, y = data
        with pytest.raises(InfiniteValuesError, match="'noise'"):
            FeaturePipeline([('select', 'numeric', {'method': method})]).fit(X.assign(noise=np.inf), y)

    def test_finds_nothing_in_pure_noise(self):
        rng = np.random.RandomState(1)
        X, y = pd.DataFrame(rng.normal(size=(120, 300))).add_prefix('f'), pd.Series([0, 1] * 60)
        model = make_pipeline(FeaturePipeline([('select', 'all', {'k': 10})]), LogisticRegression())
        assert 0.35 < cross_val_score(model, X, y, cv=5).mean() < 0.65


class TestTuning:
    STEPS = [('scale', 'numeric', {'method': 'robust'}), ('select', 'all', {'k': 3}), ('scale', ['signal'])]

    def test_options_are_parameters(self):
        params = FeaturePipeline(self.STEPS).get_params()
        assert params['select__k'] == 3 and params['scale__method'] == 'robust'
        assert params['scale_2__method'] == 'standard'
        assert set(FeaturePipeline(self.STEPS).get_params(deep=False)) == {'steps'}

    def test_setting_an_option_leaves_the_given_list_alone(self):
        pipe = FeaturePipeline(self.STEPS).set_params(select__k=1, scale_2__method='minmax')
        assert pipe.steps[1] == ('select', 'all', {'k': 1}) and pipe.steps[2][2] == {'method': 'minmax'}
        assert self.STEPS[1][2] == {'k': 3} and len(self.STEPS[2]) == 2

    @pytest.mark.parametrize('name', ['typo__k', 'select__typo', 'typo'])
    def test_unknown_parameter(self, name):
        with pytest.raises(ValueError, match='typo'):
            FeaturePipeline(self.STEPS).set_params(**{name: 1})

    def test_steps_can_be_replaced_together_with_an_option(self):
        pipe = FeaturePipeline(self.STEPS).set_params(select__k=2, steps=[('select', 'all')])
        assert pipe.steps == [('select', 'all', {'k': 2})]

    def test_grid_search(self, data):
        X, y = data
        model = make_pipeline(FeaturePipeline([('select', 'numeric', {}), ('drop', ['city', 'joined'])]),
                              LogisticRegression())
        search = GridSearchCV(model, {'featurepipeline__select__k': [1, 3]}, cv=3).fit(X, y)
        assert search.best_score_ > 0.9

    def test_clone_and_save(self, data, tmp_path):
        X, y = data
        pipe = clone(FeaturePipeline(self.STEPS[1:2])).fit(X, y)
        joblib.dump(pipe, tmp_path / 'pipe.joblib')
        pd.testing.assert_frame_equal(joblib.load(tmp_path / 'pipe.joblib').transform(X), pipe.transform(X))


class TestCleanText:
    def test_new_data_joins_the_training_category(self):
        pipe = FeaturePipeline([('clean_text', ['city']), ('onehot', ['city'])])
        pipe.fit(pd.DataFrame({'city': ['NYC ', 'rome', None]}))
        assert pipe.transform(pd.DataFrame({'city': [' nyc', None]}))['city_nyc'].tolist() == [1, 0]

    def test_operations(self):
        pipe = FeaturePipeline([('clean_text', 'text', {'operations': ['upper']})])
        assert pipe.fit_transform(pd.DataFrame({'a': ['x ']}))['a'].tolist() == ['X ']

    def test_errors(self):
        with pytest.raises(InvalidMethodError):
            FeaturePipeline([('clean_text', ['a'], {'operations': ['typo']})]).fit(pd.DataFrame({'a': ['x']}))
        with pytest.raises(DataTypeError, match="'a'"):
            FeaturePipeline([('clean_text', ['a'])]).fit(pd.DataFrame({'a': [1]}))

    def test_batch_without_values(self):
        pipe = FeaturePipeline([('clean_text', ['a'])]).fit(pd.DataFrame({'a': ['x']}))
        assert pipe.transform(pd.DataFrame({'a': [np.nan]}))['a'].isna().all()


class TestCyclicalDates:
    DATES = pd.DataFrame({'d': pd.to_datetime(['2024-12-15', '2025-01-15', '2024-06-15', None])})

    def test_december_is_next_to_january(self):
        result = FeatureEngineer(self.DATES).create_datetime_features('d', ['month', 'year'], cyclical=True)
        assert list(result) == ['d', 'd_month_sin', 'd_month_cos', 'd_year']
        points = result[['d_month_sin', 'd_month_cos']].to_numpy()
        december, january, june = points[:3]
        assert np.linalg.norm(december - january) == pytest.approx(2 * np.sin(np.pi / 12))
        assert np.linalg.norm(december - june) == pytest.approx(2)
        assert np.isnan(points[3]).all()

    @pytest.mark.parametrize('part', ['day', 'dayofweek', 'hour', 'minute', 'second', 'quarter', 'dayofyear',
                                      'weekofyear'])
    def test_every_repeating_part(self, part):
        result = FeatureEngineer(self.DATES).create_datetime_features('d', [part], cyclical=True)
        assert (result[f'd_{part}_sin'] ** 2 + result[f'd_{part}_cos'] ** 2).dropna().tolist() == pytest.approx([1] * 3)

    def test_step_matches_the_method(self):
        pipe = FeaturePipeline([('datetime', 'datetime', {'features': ['month'], 'cyclical': True})])
        expected = FeatureEngineer(self.DATES).create_datetime_features('d', ['month'], cyclical=True)
        pd.testing.assert_frame_equal(pipe.fit_transform(self.DATES), expected)
