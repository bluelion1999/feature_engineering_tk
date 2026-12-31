"""Tests for the target_encode and group_rare steps of FeaturePipeline."""

import logging

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline

from feature_engineering_tk import FeaturePipeline, ValidationError


def encode(**options):
    return FeaturePipeline([('target_encode', ['c'], options)])


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({'c': rng.choice(list('abcd'), 200), 'x': rng.normal(size=200)})
    return X, pd.Series((X['c'] == 'a') * 2.0 + rng.normal(size=200), name='y')


class TestLearnedValues:
    def test_new_data_gets_the_smoothed_average(self):
        X, y = pd.DataFrame({'c': ['a', 'a', 'b', 'b']}), [1.0, 3.0, 5.0, 11.0]
        # overall 5; a: (4 + 2 * 5) / 4, b: (16 + 2 * 5) / 4
        result = encode(smoothing=2).fit(X, y).transform(pd.DataFrame({'c': ['a', 'b']}))
        assert result.columns.tolist() == ['c_target']
        assert result['c_target'].tolist() == [3.5, 6.5]

    def test_no_smoothing_gives_the_plain_average(self):
        X, y = pd.DataFrame({'c': ['a', 'a', 'b']}), [1.0, 3.0, 5.0]
        assert encode(smoothing=0).fit(X, y).transform(X)['c_target'].tolist() == [2, 2, 5]

    def test_unseen_category_gets_the_overall_average_with_a_warning(self, data, caplog):
        X, y = data
        pipe = encode().fit(X, y)
        with caplog.at_level(logging.WARNING):
            result = pipe.transform(pd.DataFrame({'c': ['new'], 'x': [0.0]}))
        assert result['c_target'][0] == pytest.approx(y.mean())
        assert 'new' in caplog.text

    def test_missing_is_a_category_of_its_own(self):
        X = pd.DataFrame({'c': ['a', None, np.nan, 'a']})
        result = encode(smoothing=0).fit(X, [0, 1, 1, 0]).transform(pd.DataFrame({'c': [None, 'a']}))
        assert result['c_target'].tolist() == [1, 0]

    def test_missing_only_in_new_data_gets_the_overall_average(self):
        pipe = encode(smoothing=0).fit(pd.DataFrame({'c': ['a', 'b']}), [0, 1])
        assert pipe.transform(pd.DataFrame({'c': [None]}))['c_target'].tolist() == [0.5]

    def test_integers_match_floats(self):
        pipe = encode(smoothing=0).fit(pd.DataFrame({'c': [1, 2]}), [0, 1])
        assert pipe.transform(pd.DataFrame({'c': [2.0, 1.0]}))['c_target'].tolist() == [1, 0]


class TestCrossFitting:
    def test_a_rows_own_target_never_affects_its_value(self, data):
        """Changing one target moves the row's value only through the shared overall average."""
        X, y = data
        before = encode(smoothing=0).fit_transform(X, y)['c_target']
        for row in (0, 57, 199):
            changed = y.copy()
            changed[row] += 1000
            after = encode(smoothing=0).fit_transform(X, changed)['c_target']
            assert after[row] == before[row]
            assert (after != before).any()

    def test_a_category_seen_once_reveals_nothing(self):
        X = pd.DataFrame({'c': [f'id{i}' for i in range(50)]})
        y = np.arange(50.0)
        assert encode().fit_transform(X, y)['c_target'].unique() == pytest.approx([y.mean()])

    def test_fit_and_fit_transform_learn_the_same(self, data):
        X, y = data
        first, second = encode().fit(X, y), encode()
        second.fit_transform(X, y)
        pd.testing.assert_frame_equal(first.transform(X), second.transform(X))

    def test_later_steps_learn_from_the_cross_fitted_values(self, data):
        X, y = data
        pipe = FeaturePipeline([('target_encode', ['c']), ('scale', ['c_target'])])
        result = pipe.fit_transform(X, y)
        assert result['c_target'].mean() == pytest.approx(0)
        assert result['c_target'].std(ddof=0) == pytest.approx(1)

    def test_seeded_and_leaves_the_global_state_alone(self, data):
        X, y = data
        np.random.seed(1)
        state = np.random.get_state()[1].copy()
        first = encode().fit_transform(X, y)
        assert (np.random.get_state()[1] == state).all()
        pd.testing.assert_frame_equal(first, encode().fit_transform(X, y))
        assert not first.equals(encode(random_state=7).fit_transform(X, y))

    def test_fewer_rows_than_folds(self):
        result = encode(folds=5).fit_transform(pd.DataFrame({'c': ['a', 'a']}), [0, 1])
        assert result['c_target'].notna().all()


class TestTargets:
    @pytest.mark.parametrize('y', [
        ['no', 'yes', 'yes', 'yes'], [False, True, True, True], [0, 1, 1, 1],
        pd.Series(['no', 'yes', 'yes', 'yes'], dtype='category'),
        pd.Series([0, 1, 1, 1], dtype='Int64'), pd.Series([False, True, True, True], dtype='boolean'),
    ])
    def test_two_classes_give_one_column(self, y):
        X = pd.DataFrame({'c': ['a', 'a', 'b', 'b']})
        result = encode(smoothing=0).fit(X, y).transform(X)
        assert result['c_target'].tolist() == [0.5, 0.5, 1, 1]

    @pytest.mark.parametrize('y, options, names', [
        (['r', 'g', 'b', 'b'], {}, ['b', 'g', 'r']),
        ([2, 1, 0, 0], {'task': 'classification'}, ['0', '1', '2']),
    ])
    def test_more_classes_give_a_column_each(self, y, options, names):
        X = pd.DataFrame({'c': ['a', 'a', 'b', 'b']})
        result = encode(smoothing=0, **options).fit(X, y).transform(X)
        assert result.columns.tolist() == [f'c_target_{name}' for name in names]
        assert result.to_numpy().tolist() == [[0, .5, .5], [0, .5, .5], [1, 0, 0], [1, 0, 0]]

    def test_few_whole_numbers_are_averaged_with_a_warning(self, caplog):
        X = pd.DataFrame({'c': ['a', 'a', 'b', 'b']})
        with caplog.at_level(logging.WARNING):
            assert encode(smoothing=0).fit(X, [0, 1, 2, 2]).transform(X)['c_target'].tolist() == [.5, .5, 2, 2]
        assert "task='classification'" in caplog.text
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            encode(task='regression').fit(X, [0, 1, 2, 2])
        assert not caplog.records

    def test_array_and_series_targets_agree(self, data):
        X, y = data
        X.index = y.index = range(500, 700)
        pd.testing.assert_frame_equal(encode().fit_transform(X, y), encode().fit_transform(X, y.to_numpy()))

    @pytest.mark.parametrize('y, match', [
        (None, 'needs the target'),
        ([1.0, 2.0], 'rows'),
        ([1.0, np.nan, 2.0], 'missing'),
        ([1.0, np.inf, 2.0], 'infinite'),
        (['a', 'a', 'a'], 'two classes'),
        (pd.Series([1.0, 2.0, 3.0], index=[2, 1, 0]), 'order'),
        (np.ones((3, 2)), 'one column'),
    ])
    def test_unusable_target(self, y, match):
        with pytest.raises(ValidationError, match=match):
            encode().fit(pd.DataFrame({'c': ['a', 'b', 'a']}), y)

    def test_text_cannot_be_averaged(self):
        with pytest.raises(ValidationError, match='number'):
            encode(task='regression').fit(pd.DataFrame({'c': ['a', 'b']}), ['x', 'y'])

    def test_other_steps_still_need_no_target(self, data):
        FeaturePipeline([('onehot', ['c'])]).fit(data[0])


@pytest.mark.parametrize('options', [
    {'smoothing': -1}, {'smoothing': 'auto'}, {'folds': 1}, {'folds': 2.5}, {'task': 'ranking'}])
def test_bad_target_options(options, data):
    with pytest.raises(ValidationError):
        encode(**options).fit(*data)


class TestScikitLearn:
    def test_cross_validation_grid_search_and_joblib(self, data, tmp_path):
        X, y = data[0], (data[1] > 1).map({True: 'yes', False: 'no'})
        model = make_pipeline(encode(), LogisticRegression())
        assert cross_val_score(model, X, y).mean() > 0.6
        grid = GridSearchCV(model, {'featurepipeline__steps': [
            [('target_encode', ['c'], {'smoothing': s})] for s in (1, 20)]}, cv=3).fit(X, y)
        joblib.dump(grid.best_estimator_, tmp_path / 'm.joblib')
        assert (joblib.load(tmp_path / 'm.joblib').predict(X) == grid.predict(X)).all()

    def test_zero_rows_and_repeated_index(self, data):
        X, y = data
        X.index = [0] * len(X)
        pipe = encode()
        assert len(pipe.fit_transform(X, y.to_numpy())) == 200
        assert pipe.transform(X.iloc[:0]).columns.tolist() == ['x', 'c_target']


class TestGroupRare:
    X = pd.DataFrame({'c': ['a'] * 50 + ['b'] * 45 + ['q'] * 3 + ['z'] * 2})

    def test_rare_and_unseen_values_become_other(self):
        pipe = FeaturePipeline([('group_rare', ['c'], {'min_share': 0.05})])
        assert pipe.fit_transform(self.X)['c'].value_counts().to_dict() == {'a': 50, 'b': 45, 'other': 5}
        new = pipe.transform(pd.DataFrame({'c': ['a', 'z', 'new', None]}))['c']
        assert new[:3].tolist() == ['a', 'other', 'other']
        assert pd.isna(new[3])

    def test_exactly_the_minimum_share_is_kept(self):
        pipe = FeaturePipeline([('group_rare', ['c'], {'min_share': 0.03, 'other': 'rest'})])
        assert set(pipe.fit_transform(self.X)['c']) == {'a', 'b', 'q', 'rest'}

    def test_share_ignores_missing_values(self):
        X = pd.DataFrame({'c': ['a'] * 9 + ['b'] + [None] * 90})
        result = FeaturePipeline([('group_rare', ['c'], {'min_share': 0.1})]).fit_transform(X)['c']
        assert set(result.dropna()) == {'a', 'b'}

    @pytest.mark.parametrize('dtype', ['category', object, 'int64', 'Int64'])
    def test_types_and_a_following_onehot(self, dtype):
        X = pd.DataFrame({'c': pd.Series([1] * 50 + [2] * 49 + [3], dtype=dtype)})
        pipe = FeaturePipeline([('group_rare', ['c'], {'min_share': 0.05}), ('onehot', ['c'])])
        assert pipe.fit_transform(X).sum().to_dict() == {'c_1': 50, 'c_2': 49, 'c_other': 1}
        assert pipe.transform(pd.DataFrame({'c': [2.0, 9.0]})).to_numpy().tolist() == [[0, 1, 0], [0, 0, 1]]

    def test_warns_when_everything_is_rare(self, caplog):
        X = pd.DataFrame({'c': [f'id{i}' for i in range(200)]})
        with caplog.at_level(logging.WARNING):
            result = FeaturePipeline([('group_rare', ['c'], {'min_share': 0.01})]).fit_transform(X)
        assert set(result['c']) == {'other'}
        assert "'c'" in caplog.text

    @pytest.mark.parametrize('options', [{'min_share': 0}, {'min_share': 1.5}, {'min_share': 'x'}, {'other': None}])
    def test_bad_options(self, options):
        with pytest.raises(ValidationError):
            FeaturePipeline([('group_rare', ['c'], options)]).fit(self.X)
