"""Rules that every operation follows, because scikit-learn and FeaturePipeline rely on them."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from feature_engineering_tk import (
    ColumnNotFoundError,
    FeaturePipeline,
    TransformerNotFittedError,
    ValidationError,
    transformers,
)
from feature_engineering_tk._pipeline_steps import STEPS

OPTIONS = {'aggregate': {'group_by': 'city'}, 'flag': {'condition': 1}, 'datetime': {'features': ['month']},
           'impute': {'strategy': 'mode'}, 'select': {'method': 'variance'}}
COLUMNS = {'onehot': ['city'], 'ordinal': ['city'], 'group_rare': ['city'], 'clean_text': ['city'],
           'target_encode': ['city'], 'frequency_encode': ['city'], 'datetime': ['day'], 'ratio': ['a', 'b'], 'polynomial': ['a', 'b']}


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    return pd.DataFrame({'a': rng.lognormal(size=30), 'b': rng.uniform(1, 2, 30), 'city': rng.choice(['x', 'y'], 30),
                         'day': pd.date_range('2024-01-01', periods=30)}, index=np.arange(30) + 7)


@pytest.fixture
def y(df):
    return pd.Series(np.arange(30) % 2, index=df.index)


def create(name):
    return STEPS[name](COLUMNS.get(name, ['a']), **OPTIONS.get(name, {}))


@pytest.mark.parametrize('name', STEPS)
class TestEveryOperation:
    def test_gives_the_same_result_alone_as_in_a_pipeline(self, df, y, name):
        before = df.copy()
        alone = create(name)
        in_pipeline = FeaturePipeline([(name, COLUMNS.get(name, ['a']), OPTIONS.get(name, {}))])
        pd.testing.assert_frame_equal(alone.fit_transform(df, y), in_pipeline.fit_transform(df, y))
        pd.testing.assert_frame_equal(alone.transform(df[:4]), in_pipeline.transform(df[:4]))
        assert alone.get_feature_names_out().tolist() == alone.transform(df).columns.tolist()
        pd.testing.assert_frame_equal(df, before)

    def test_can_be_cloned_and_saved(self, df, y, name, tmp_path):
        fitted = create(name).fit(df, y)
        copy = clone(fitted)
        assert set(copy.get_params()) == {'columns', *OPTIONS.get(name, {}), *copy.get_params()}
        with pytest.raises(TransformerNotFittedError):
            copy.transform(df)
        expected = fitted.transform(df)
        pd.testing.assert_frame_equal(copy.fit(df, y).transform(df), expected)
        joblib.dump(fitted, tmp_path / 'fitted.joblib')
        pd.testing.assert_frame_equal(joblib.load(tmp_path / 'fitted.joblib').transform(df), expected)

    def test_creating_one_checks_nothing(self, name):
        """scikit-learn sets options after creating a transformer, so only fit can judge them."""
        operation = STEPS[name]('nonsense')
        with pytest.raises((TypeError, ValidationError)):
            operation.fit(pd.DataFrame({'a': [1]}))

    def test_a_failed_fit_keeps_the_earlier_one(self, df, y, name):
        fitted = create(name).fit(df, y)
        expected = fitted.transform(df)
        with pytest.raises(ColumnNotFoundError):
            fitted.fit(df.drop(columns=fitted.columns[-1]), y)
        pd.testing.assert_frame_equal(fitted.transform(df), expected)


def test_a_fit_that_fails_halfway_keeps_the_earlier_one(df):
    cap = transformers.CapOutliers(['a', 'b']).fit(df)
    limits = dict(cap.limits_)
    with pytest.raises(ValidationError, match="'b' has no values"):
        cap.fit(df.assign(a=1000.0, b=np.nan))
    assert cap.limits_ == limits


def test_learned_values_can_be_read(df, y):
    assert transformers.OneHot(['city']).fit(df).categories_ == {'city': ['x', 'y']}
    assert transformers.Ordinal(['city'], categories={'city': ['y', 'x']}).fit(df).categories_ == {'city': ['y', 'x']}
    assert transformers.GroupRare(['city'], min_share=0.01).fit(df).kept_['city']
    assert len(transformers.Bin(['a'], bins=3).fit(df).edges_['a']) == 4
    assert transformers.TargetEncode(['city']).fit(df, y).overall_.tolist() == [0.5]


@pytest.mark.parametrize('operation, match', [
    (transformers.OneHot('text', prefix={'nope': 'n'}), 'nope'),
    (transformers.Ordinal('text', categories={'nope': []}), 'nope'),
])
def test_options_are_checked_against_the_columns_of_a_group(df, operation, match):
    with pytest.raises(ValidationError, match=match):
        operation.fit(df)
