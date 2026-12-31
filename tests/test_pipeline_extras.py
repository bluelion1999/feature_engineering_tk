"""Tests for filling by group, power, frequency encoding, compact one-hot columns, own steps, describe() and versions."""

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from feature_engineering_tk import (
    ColumnNotFoundError,
    DataPreprocessor,
    DataTypeError,
    FeatureEngineer,
    FeaturePipeline,
    TransformerNotFittedError,
    ValidationError,
)
from feature_engineering_tk.transformers import FrequencyEncode, Impute, OneHot, Power


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    return pd.DataFrame({'a': rng.normal(size=80), 'b': rng.normal(size=80), 'c': rng.normal(size=80),
                         'city': rng.choice(['x', 'y'], 80)}, index=np.arange(80) + 3)


class TestImputeByGroup:
    train = pd.DataFrame({'city': ['x', 'x', 'x', 'y', 'y', 'z', None], 'pay': [1, 3, None, 10, None, None, 100]})

    @pytest.mark.parametrize('strategy, overall', [('median', 6.5), ('mean', 28.5)])
    def test_groups_get_their_own_value(self, strategy, overall):
        """Groups without values, new groups and missing groups get the overall value."""
        impute = Impute(['pay'], strategy=strategy, group_by='city')
        assert impute.fit_transform(self.train)['pay'].tolist() == [1, 3, 2, 10, 10, overall, 100]
        new = pd.DataFrame({'city': ['x', 'new', None, 'z'], 'pay': [np.nan] * 4})
        assert impute.transform(new)['pay'].tolist() == [2, overall, overall, overall]

    def test_two_columns_make_a_group(self):
        df = pd.DataFrame({'g': [1, 1, 2, 2], 'h': ['a', 'a', 'a', 'a'], 'v': [1.0, None, 5, None]})
        steps = [('impute', ['v'], {'group_by': ['g', 'h']})]
        assert FeaturePipeline(steps).fit_transform(df)['v'].tolist() == [1, 1, 5, 5]

    @pytest.mark.parametrize('options, error, match', [
        ({'group_by': 'nope'}, ColumnNotFoundError, 'nope'),
        ({'group_by': 'pay'}, ValidationError, 'pay'),
        ({'group_by': 'city', 'strategy': 'mode'}, ValidationError, 'group_by'),
    ])
    def test_mistakes(self, options, error, match):
        with pytest.raises(error, match=match):
            Impute(['pay'], **options).fit(self.train)


class TestPower:
    def test_makes_a_skewed_column_symmetric(self):
        values = np.random.default_rng(0).lognormal(size=500) - 1  # has negative values
        df = pd.DataFrame({'a': values})
        result = Power(['a']).fit_transform(df)['a_power']
        assert abs(stats.skew(result)) < 0.2 and stats.skew(values) > 3
        np.testing.assert_allclose(result, stats.yeojohnson(values)[0], rtol=1e-6)
        same = [FeatureEngineer(df).create_power_transform(['a']), FeaturePipeline([('power', ['a'])]).fit_transform(df)]
        for other in same:
            np.testing.assert_allclose(other['a_power'], result)

    def test_new_data_uses_the_learned_power(self):
        power = Power(['a']).fit(pd.DataFrame({'a': [1.0, 2, 3, 50, None]}))
        result = power.transform(pd.DataFrame({'a': [2.0, None, -4]}))['a_power']
        np.testing.assert_allclose(result[[0, 2]], stats.yeojohnson(np.array([2.0, -4]), power.powers_['a']))
        assert np.isnan(result[1])

    def test_a_constant_column_stays_as_it_is(self, caplog):
        assert Power(['a']).fit_transform(pd.DataFrame({'a': [3.0, 3]}))['a_power'].tolist() == [3, 3]
        assert "'a'" in caplog.text

    @pytest.mark.parametrize('start', [2000, 1.7e9])
    def test_a_column_that_needs_scaling_first(self, start):
        """For years and timestamps the best power is so extreme that numbers overflow or differences vanish."""
        df = pd.DataFrame({'a': start + np.random.default_rng(0).lognormal(size=200)})
        with pytest.raises(ValidationError, match='scale'):
            Power(['a']).fit(df)
        assert FeaturePipeline([('scale', ['a']), ('power', ['a'])]).fit_transform(df)['a_power'].skew() < 1


def test_frequency_encode(caplog):
    train = pd.DataFrame({'c': ['a', 'a', 'b', None], 'v': range(4)})
    encode = FrequencyEncode(['c'])
    assert encode.fit_transform(train)['c_frequency'].tolist() == [0.5, 0.5, 0.25, 0.25]
    new = encode.transform(pd.DataFrame({'c': ['b', 'new', None], 'v': 0}))
    assert new.columns.tolist() == ['v', 'c_frequency'] and new['c_frequency'].tolist() == [0.25, 0, 0.25]
    assert 'new' in caplog.text
    pipe = FeaturePipeline([('frequency_encode', ['c'])])
    pd.testing.assert_frame_equal(pipe.fit_transform(train), encode.transform(train))


def test_compact_one_hot_columns_use_one_byte(df):
    wide, compact = OneHot(['city']).fit_transform(df), OneHot(['city'], compact=True).fit_transform(df)
    assert (compact[['city_x', 'city_y']].dtypes == 'int8').all()
    pd.testing.assert_frame_equal(wide, compact, check_dtype=False)


class AddOne(TransformerMixin, BaseEstimator):
    """The smallest transformer a user might write."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X + 1


class Broken(AddOne):
    def transform(self, X):
        return X.iloc[1:]


class TestOwnSteps:
    def test_columns_are_replaced_removed_and_added(self, df):
        result = FeaturePipeline([(AddOne(), ['a']), (PCA(2, random_state=0), ['b', 'c'])]).fit_transform(df)
        assert result.columns.tolist() == ['a', 'city', 'pca0', 'pca1']
        np.testing.assert_allclose(result['a'], df['a'] + 1)
        np.testing.assert_allclose(result[['pca0', 'pca1']], PCA(2, random_state=0).fit_transform(df[['b', 'c']]))

    def test_new_data_and_groups_of_columns(self, df):
        own = PCA(1)
        pipe = FeaturePipeline([('scale', 'numeric'), (own, 'numeric')]).fit(df[:60])
        expected = pipe.transform(df)
        pd.testing.assert_frame_equal(pipe.transform(df[60:]), expected[60:])
        assert not hasattr(own, 'components_')  # a copy was fitted, as in scikit-learn

    def test_options_can_be_tuned(self, df):
        y = (df['a'] > 0).astype(int)
        steps = [(PCA(1), ['a', 'b', 'c'])]
        pipe = FeaturePipeline(steps + [('drop', ['city'])])
        assert pipe.get_params()['pca__n_components'] == 1
        assert clone(pipe).set_params(pca__n_components=2).fit(df).fitted_steps_[0].transformer_.n_components_ == 2
        assert steps[0][0].n_components == 1
        search = GridSearchCV(make_pipeline(pipe, LogisticRegression()),
                              {'featurepipeline__pca__n_components': [1, 3]}, error_score='raise').fit(df, y)
        assert search.best_params_ == {'featurepipeline__pca__n_components': 3}

    def test_can_be_saved(self, df, tmp_path):
        pipe = FeaturePipeline([(PCA(1), ['a', 'b'])]).fit(df)
        joblib.dump(pipe, tmp_path / 'p.joblib')
        pd.testing.assert_frame_equal(joblib.load(tmp_path / 'p.joblib').transform(df), pipe.transform(df))

    @pytest.mark.parametrize('step, error, match', [
        ((object(), ['a']), ValidationError, 'fit'),
        ((PCA, ['a']), ValidationError, r'PCA\(\)'),
        ((PCA(), ['a'], {'k': 1}), ValidationError, 'options'),
        ((Broken(), ['a']), ValidationError, 'rows'),
        ((OneHotEncoder(), ['city']), ValueError, 'sparse'),
        ((PCA(1), ['nope']), ColumnNotFoundError, 'nope'),
    ])
    def test_mistakes(self, df, step, error, match):
        with pytest.raises(error, match=match):
            FeaturePipeline([step]).fit(df)


class TestDescribe:
    def test_lists_what_each_step_learned(self, df):
        df.iloc[0, 0] = np.nan
        pipe = FeaturePipeline([('impute', ['a']), ('onehot', ['city']), ('scale', ['a', 'b']), (PCA(1), ['a', 'c']),
                                ('drop', ['b'])]).fit(df)
        table = pipe.describe()
        assert table.columns.tolist() == ['step', 'column', 'learned']
        assert table['step'].tolist() == ['impute', 'onehot', 'scale', 'scale', 'pca', 'pca', 'drop']
        assert table['column'].tolist() == ['a', 'city', 'a', 'b', 'a', 'c', 'b']
        assert f"{df['a'].median():.4g}" in table['learned'][0] and 'x, y' in table['learned'][1]
        with pytest.raises(TransformerNotFittedError):
            FeaturePipeline([('drop', ['b'])]).describe()

    def test_every_step_says_something(self, df):
        from tests.test_all_transformers import COLUMNS, OPTIONS, STEPS
        data = df[['a', 'b', 'city']].assign(a=df['a'].abs() + 1, b=df['b'].abs() + 1,
                                             day=pd.date_range('2024-01-01', periods=80))
        for name in STEPS:
            columns = COLUMNS.get(name, ['a'])
            table = FeaturePipeline([(name, columns, OPTIONS.get(name, {}))]).fit(data, np.arange(80) % 2).describe()
            assert table['column'].tolist() == columns, name
            assert table['learned'].str.len().between(3, 120).all(), name


class TestVersions:
    def test_other_versions_give_a_warning(self, df, tmp_path, caplog):
        pipe = FeaturePipeline([('scale', ['a'])]).fit(df)
        joblib.dump(pipe, tmp_path / 'same.joblib')
        joblib.load(tmp_path / 'same.joblib')
        assert 'saved with' not in caplog.text
        pipe.versions_['pandas'] = '0.1.0'
        joblib.dump(pipe, tmp_path / 'other.joblib')
        pd.testing.assert_frame_equal(joblib.load(tmp_path / 'other.joblib').transform(df), pipe.transform(df))
        assert 'saved with pandas 0.1.0' in caplog.text


class TestSmallCorrections:
    def test_outliers_are_replaced_with_the_median_of_finite_values(self):
        df = pd.DataFrame({'a': [1.0, 2, 3, 4, np.inf, np.inf, np.inf]})
        result = DataPreprocessor(df).handle_outliers(['a'], method='zscore', action='replace', threshold=1.4)
        assert result['a'].tolist() == [1, 2, 3, 4, 2.5, 2.5, 2.5]

    def test_datetime_rejects_whole_numbers_in_a_column_of_objects(self):
        with pytest.raises(DataTypeError, match="'d'"):
            FeaturePipeline([('datetime', ['d'])]).fit(pd.DataFrame({'d': pd.Series([20240115, 20240116], dtype=object)}))
