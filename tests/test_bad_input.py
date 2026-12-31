"""Data that breaks basic standards is rejected with an error that says what to fix."""

import logging

import numpy as np
import pandas as pd
import pytest

import feature_engineering_tk as fe
from feature_engineering_tk import statistical_utils as su
from feature_engineering_tk.exceptions import DataTypeError, InfiniteValuesError, ValidationError

REPEATED = pd.DataFrame([[1, 2, 0], [3, 4, 1], [5, 6, 0]], columns=['a', 'a', 'y'])


@pytest.mark.parametrize('use', [
    fe.DataAnalyzer, fe.DataPreprocessor, fe.FeatureEngineer, fe.FeatureSelector, fe.quick_analysis,
    lambda df: fe.TargetAnalyzer(df, 'y'),
    lambda df: fe.select_features_auto(df, target_column='y'),
    lambda df: fe.FeaturePipeline([('scale', ['y'], {})]).fit(df),
])
def test_repeated_column_names(use):
    with pytest.raises(ValidationError, match=r"must be unique.*\['a'\].*duplicated\(\)"):
        use(REPEATED)


def test_the_suggested_fix_for_repeated_names_works():
    fixed = REPEATED.loc[:, ~REPEATED.columns.duplicated()]
    assert list(fe.DataAnalyzer(fixed).df.columns) == ['a', 'y']


def test_missing_values_are_normal_input():
    df = pd.DataFrame({'a': [1.0, None, 3.0]})
    assert fe.DataPreprocessor(df).handle_missing_values(strategy='mean')['a'].tolist() == [1, 2, 3]


def test_sparse_columns_are_flagged(caplog):
    with caplog.at_level(logging.WARNING):
        fe.DataAnalyzer(pd.DataFrame({'s': pd.arrays.SparseArray([0, 0, 1]), 'a': [1, 2, 3]}))
    assert "['s']" in caplog.text and 'to_dense' in caplog.text


INFINITE = pd.DataFrame({'ok': np.arange(20.0), 'bad': [np.inf, *range(19)], 'y': [0, 1] * 10})


@pytest.mark.parametrize('use', [
    lambda df: fe.FeatureEngineer(df).scale_features(['ok', 'bad']),
    lambda df: fe.FeatureEngineer(df).create_binning('bad', bins=3),
    lambda df: fe.FeatureEngineer(df).create_binning('bad', bins=3, strategy='uniform'),
    lambda df: fe.FeatureSelector(df, 'y').select_by_importance(k=1),
    lambda df: fe.FeatureSelector(df, 'y').select_by_statistical_test(k=1),
    lambda df: fe.select_features_auto(df, target_column='y'),
    lambda df: fe.FeaturePipeline([('scale', ['bad'], {})]).fit(df),
])
def test_infinite_values(use):
    with pytest.raises(InfiniteValuesError, match="'bad'.*infinite"):
        use(INFINITE)
    assert issubclass(InfiniteValuesError, ValueError), 'code that catches the old error keeps working'


LISTS = pd.DataFrame({'tags': [['x'], ['y'], ['x']]})


@pytest.mark.parametrize('use', [
    lambda df: fe.FeatureEngineer(df).encode_categorical_onehot(['tags']),
    lambda df: fe.FeatureEngineer(df).encode_categorical_ordinal('tags', ['x', 'y']),
    lambda df: fe.DataPreprocessor(df).handle_missing_values(strategy='mode'),
    lambda df: fe.FeaturePipeline([('onehot', ['tags'], {})]).fit(df),
    lambda df: fe.FeaturePipeline([('ordinal', ['tags'], {})]).fit(df),
])
def test_lists_in_cells(use):
    with pytest.raises(DataTypeError, match="'tags'.*single values"):
        use(LISTS.reindex(range(4)))
    assert issubclass(DataTypeError, TypeError), 'code that catches the old error keeps working'


@pytest.mark.parametrize('values', [['a', 'b', 'c', 'd'], pd.date_range('2020', periods=4)], ids=['text', 'dates'])
@pytest.mark.parametrize('use', [
    su.calculate_mean_ci,
    lambda data: su.cohens_d(data[:2], data[2:]),
    lambda data: su.eta_squared([data[:2], data[2:]]),
], ids=['mean_ci', 'cohens_d', 'eta_squared'])
def test_statistics_need_numbers(use, values):
    with pytest.raises(DataTypeError, match="'price'.*numbers"):
        use(pd.Series(values, name='price'))


def test_binning_without_values_or_with_booleans():
    df = pd.DataFrame({'empty': np.full(3, np.nan), 'flag': pd.array([True, None, False], dtype='boolean')})
    with pytest.raises(ValidationError, match="'empty' has no values"):
        fe.FeatureEngineer(df).create_binning('empty', bins=2, strategy='uniform')
    with pytest.raises(DataTypeError, match="'flag'"):
        fe.FeatureEngineer(df).create_binning('flag', bins=2)
