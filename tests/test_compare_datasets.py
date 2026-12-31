"""Tests for compare_datasets()."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from feature_engineering_tk import EmptyDataFrameError, ValidationError, compare_datasets
from tests import behavior

ROWS = 1000


def make(seed, shift=0.0, plans=(0.5, 0.3, 0.2), missing=0.1):
    rng = np.random.default_rng(seed)
    age = rng.normal(40 + 10 * shift, 10, ROWS)
    return pd.DataFrame({
        'age': np.where(rng.random(ROWS) < missing, np.nan, age), 'income': rng.lognormal(0, 1, ROWS),
        'plan': rng.choice(['basic', 'plus', 'pro'], ROWS, p=plans), 'visits': rng.poisson(1, ROWS),
        'joined': pd.Timestamp('2024-01-01') + pd.to_timedelta(rng.integers(0, 365, ROWS), unit='D')})


def row(result, column, compared='values'):
    table = result.to_frame()
    found = table[(table['column'] == column) & (table['compared'] == compared)]
    assert len(found) == 1
    return found.iloc[0]


def test_same_source_is_stable():
    result = compare_datasets(make(0), make(1))
    assert (result.to_frame()['verdict'] == 'stable').all()
    assert result.changed.empty
    assert set(result.to_frame()['column']) == {'age', 'income', 'plan', 'visits', 'joined'}


def test_finds_each_kind_of_change():
    new = make(1, shift=0.5, plans=(0.2, 0.3, 0.5), missing=0.4)
    result = compare_datasets(make(0), new)
    assert set(zip(result.changed['column'], result.changed['compared'])) == {
        ('age', 'values'), ('age', 'missing'), ('plan', 'values')}
    assert row(result, 'plan')['verdict'] == 'major change'
    assert row(result, 'age', 'missing')['effect_size'] == pytest.approx(0.3, abs=0.05)
    assert result.to_frame()['effect_size'].is_monotonic_decreasing


def test_tiny_shift_in_many_rows_raises_no_alarm():
    """From the roadmap: 0.01 standard deviations in 500,000 rows is significant, but means nothing."""
    rng = np.random.default_rng(0)
    old, new = pd.DataFrame({'x': rng.normal(0, 1, 500_000)}), pd.DataFrame({'x': rng.normal(0.01, 1, 500_000)})
    result = row(compare_datasets(old, new), 'x')
    assert result['pvalue_corrected'] < 0.001
    assert result['effect_size'] < 0.01
    assert result['verdict'] == 'stable'


def test_numbers_match_scipy():
    old, new = make(0), make(1, shift=0.3)
    result = row(compare_datasets(old, new), 'income')
    expected = stats.ks_2samp(old['income'], new['income'])
    assert result['effect_size'] == pytest.approx(expected.statistic)
    assert result['pvalue'] == pytest.approx(expected.pvalue, rel=1e-6)


def test_categories_match_scipy():
    old, new = make(0), make(1, plans=(0.4, 0.3, 0.3))
    counts = [frame['plan'].value_counts()[['basic', 'plus', 'pro']] for frame in (old, new)]
    result = row(compare_datasets(old, new), 'plan')
    assert result['pvalue'] == pytest.approx(stats.chi2_contingency(counts)[1])
    distance = np.abs(counts[0] / ROWS - counts[1] / ROWS).sum() / 2
    assert result['effect_size'] == pytest.approx(distance, abs=0.02)
    assert result['effect_size'] < distance  # what chance alone would give is taken out


def test_new_and_missing_columns_and_categories():
    old, new = make(0), make(1)
    new.loc[:49, 'plan'] = 'trial'
    result = compare_datasets(old.drop(columns='visits'), new.drop(columns='income'))
    assert (result.missing_columns, result.added_columns) == (['income'], ['visits'])
    assert result.new_categories == {'plan': ['trial']}
    assert '5.0% of rows' in row(result, 'plan')['note']


def test_first_missing_values_are_noted():
    old, new = make(0, missing=0), make(1)
    assert 'none were missing' in row(compare_datasets(old, new), 'age', 'missing')['note'].lower()


def test_changed_type():
    old, new = make(0), make(1)
    new['income'] = new['income'].astype(str)
    result = row(compare_datasets(old, new), 'income')
    assert result['verdict'] == 'different type'
    assert np.isnan(result['pvalue'])


def test_same_values_stored_differently_are_not_a_change():
    old = pd.DataFrame({'n': [0, 1] * 50, 'b': [True, False] * 50, 'd': pd.date_range('2024', periods=100)})
    new = pd.DataFrame({'n': pd.array([0, 1] * 50, dtype='Int64'), 'b': [1, 0] * 50,
                        'd': pd.date_range('2024', periods=100, tz='UTC')})
    assert (compare_datasets(old, new).to_frame()['verdict'] == 'stable').all()


@pytest.mark.parametrize('zone', [None, 'UTC'])
@pytest.mark.parametrize('units', [('ns', 'us'), ('s', 'ns')])
def test_dates_stored_in_other_units_are_not_a_change(units, zone):
    dates, hours = pd.Series(pd.date_range('2024-01-01', periods=100)), pd.Series(pd.to_timedelta(range(100), unit='h'))
    old, new = (pd.DataFrame({'d': dates.astype(f'datetime64[{unit}]').dt.tz_localize(zone),
                              'h': hours.astype(f'timedelta64[{unit}]')}) for unit in units)
    if new['h'].dtype.kind != old['h'].dtype.kind:  # pandas 1.5 turns other units into numbers
        old, new = old[['d']], new[['d']]
    result = compare_datasets(old, new).to_frame()
    assert (result['effect_size'] == 0).all() and (result['verdict'] == 'stable').all()


def test_identifiers_cannot_be_judged():
    old, new = pd.DataFrame({'id': [f'a{i}' for i in range(200)]}), pd.DataFrame({'id': [f'b{i}' for i in range(200)]})
    result = compare_datasets(old, new)
    assert row(result, 'id')['verdict'] == 'unknown'
    assert result.changed.empty


def test_columns_argument():
    result = compare_datasets(make(0), make(1), columns=['age', 'plan'])
    assert set(result.to_frame()['column']) == {'age', 'plan'}


def test_result_as_dict_and_text():
    result = compare_datasets(make(0), make(1, shift=1))
    data = json.loads(json.dumps(result.to_dict()))
    assert data['new_rows'] == ROWS and data['table'][0]['column'] == 'age'
    assert 'age' in str(result) and 'income' not in str(result)
    assert 'No column changed' in str(compare_datasets(make(0), make(1)))


def test_does_not_change_the_data():
    old, new = make(0), make(1)
    copies = old.copy(), new.copy()
    compare_datasets(old, new)
    pd.testing.assert_frame_equal(old, copies[0])
    pd.testing.assert_frame_equal(new, copies[1])


@pytest.mark.parametrize('kind', behavior.make_columns())
def test_every_kind_of_column(kind):
    column = pd.Series(behavior.make_columns()[kind])
    frame = pd.DataFrame({'c': column})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        table = compare_datasets(frame, frame.sample(frac=1, random_state=0)).to_frame()
    assert set(table['verdict']) <= {'stable', 'unknown'}
    assert (table['verdict'] == 'unknown').any() == (kind == 'date_text')


@pytest.mark.parametrize('old, new, error', [
    (pd.DataFrame({'a': [1]}), [1], TypeError),
    (pd.DataFrame({'a': []}), pd.DataFrame({'a': [1]}), EmptyDataFrameError),
    (pd.DataFrame({'a': [1]}), pd.DataFrame({'b': [1]}), ValidationError),
    (pd.DataFrame([[1, 2]], columns=['a', 'a']), pd.DataFrame({'a': [1]}), ValidationError),
])
def test_mistakes(old, new, error):
    with pytest.raises(error):
        compare_datasets(old, new)
