"""Comparing new data with a summary gives what comparing it with the data itself gives."""

import json
import pickle

import joblib
import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import EmptyDataFrameError, ValidationError, compare_datasets, summarize_dataset
from tests.test_compare_datasets import make


def mixed(seed, rows, shift=0.0):
    rng = np.random.default_rng(seed)
    number = rng.normal(shift, 1, rows)
    return pd.DataFrame({
        'number': np.where(rng.random(rows) < 0.1, np.nan, number), 'integer': rng.integers(0, 50, rows),
        'count': rng.poisson(1 + shift, rows).clip(max=6), 'flag': rng.random(rows) < 0.3 + shift / 5, 'nullable': pd.array(number.round(), dtype='Int64'),
        'text': rng.choice(list('abcdef'), rows), 'category': pd.Categorical(rng.choice(['x', 'y'], rows)),
        'date': pd.Timestamp('2024-01-01', tz='UTC') + pd.to_timedelta(rng.integers(0, 365, rows), unit='D'),
        'duration': pd.to_timedelta(rng.exponential(10, rows), unit='h'), 'empty': np.nan, 'constant': 1})


@pytest.mark.parametrize('shift', [0.0, 0.6])
@pytest.mark.parametrize('rows', [30, 400, 1000])
def test_same_result_for_few_rows(rows, shift):
    old, new = mixed(0, rows), mixed(1, 300, shift)
    pd.testing.assert_frame_equal(compare_datasets(summarize_dataset(old), new).table, compare_datasets(old, new).table)


@pytest.mark.parametrize('shift', [0.0, 0.05, 0.6])
def test_almost_the_same_result_for_many_rows(shift):
    old, new = mixed(0, 40_000), mixed(1, 5000, shift)
    exact = compare_datasets(old, new).table.set_index(['column', 'compared'])
    result = compare_datasets(summarize_dataset(old), new).table.set_index(['column', 'compared']).loc[exact.index]
    np.testing.assert_allclose(result['effect_size'], exact['effect_size'], atol=0.0011)
    assert (result['verdict'] == exact['verdict']).all()


def test_ties_at_a_single_value():
    old = pd.DataFrame({'x': np.r_[np.zeros(30_000), np.random.default_rng(0).normal(size=10_000)]})
    assert compare_datasets(summarize_dataset(old), old).table['effect_size'].max() <= 0.001


def test_columns_and_new_categories():
    old, new = make(0).assign(gone=1), make(1).assign(added=1)
    new.loc[:200, 'plan'] = 'trial'
    result = compare_datasets(summarize_dataset(old), new)
    assert (result.reference_rows, result.missing_columns, result.added_columns) == (1000, ['gone'], ['added'])
    assert result.new_categories == {'plan': ['trial']}
    assert set(compare_datasets(summarize_dataset(old), new, columns=['age']).table['column']) == {'age'}


def test_other_kind_of_values():
    result = compare_datasets(summarize_dataset(pd.DataFrame({'x': [1, 2, 3]})), pd.DataFrame({'x': ['a', 'b']}))
    assert result.table.loc[0, 'verdict'] == 'different type'


def test_identifiers_are_not_kept():
    old = pd.DataFrame({'email': [f'person{i}@example.com' for i in range(500)], 'x': 1})
    summary = summarize_dataset(old)
    assert b'person7@' not in pickle.dumps(summary)
    result = compare_datasets(summary, old).table.set_index('column')
    assert result.loc['email', 'verdict'] == 'unknown' and result.loc['x', 'verdict'] == 'stable'


def test_a_saved_summary_is_small(tmp_path):
    data = mixed(0, 100_000)
    joblib.dump(summarize_dataset(data), tmp_path / 'summary.joblib')
    assert (tmp_path / 'summary.joblib').stat().st_size < 100_000
    assert compare_datasets(joblib.load(tmp_path / 'summary.joblib'), data).changed.empty


def test_overview():
    summary = summarize_dataset(mixed(0, 2000))
    table = summary.to_frame().set_index('column')
    assert table.loc['number', 'values_kept'] == 1000 and table.loc['text', 'values_kept'] == 6
    assert table.loc['empty'].tolist() == ['nothing', 2000, 0]
    assert json.loads(json.dumps(summary.to_dict()))['rows'] == 2000
    assert '2000 rows' in str(summary)


def test_errors():
    with pytest.raises(TypeError):
        summarize_dataset([1, 2])
    with pytest.raises(EmptyDataFrameError):
        summarize_dataset(pd.DataFrame({'x': []}))
    with pytest.raises(ValidationError):
        summarize_dataset(pd.DataFrame([[1, 2]], columns=['a', 'a']))
    with pytest.raises(ValidationError, match='in common'):
        compare_datasets(summarize_dataset(pd.DataFrame({'x': [1]})), pd.DataFrame({'y': [1]}))
