"""Tests for create_time_features(). The main risk is that a feature knows the future."""

import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import (
    ColumnNotFoundError,
    DataTypeError,
    InvalidMethodError,
    ValidationError,
    create_time_features,
)

FUNCTIONS = ['mean', 'median', 'std', 'min', 'max', 'sum', 'count']
OPTIONS = {'columns': ['sales'], 'time': 'date', 'group': 'store', 'lags': [1, 3, '2D', '7D'],
           'windows': [2, 5, '3D', '10D'], 'functions': FUNCTIONS, 'since_last': True, 'events': ['promo']}


@pytest.fixture
def df():
    """Irregular dates in random row order, with missing sales and repeated index labels."""
    rng = np.random.default_rng(0)
    parts = []
    for store in ['a', 'b', 'c']:
        days = np.sort(rng.choice(60, 25, replace=False))
        parts.append(pd.DataFrame({'store': store, 'date': pd.Timestamp('2024-01-01') + pd.to_timedelta(days, unit='D'),
                                   'sales': rng.normal(100, 20, 25), 'promo': rng.random(25) < 0.2}))
    df = pd.concat(parts)
    df.iloc[[3, 30, 31], 2] = np.nan
    return df.sample(frac=1, random_state=1)


def slowly(df):
    """The same features, written so simply that they can't be wrong."""
    rows = []
    for _, row in df.iterrows():
        earlier = df[(df['store'] == row['store']) & (df['date'] < row['date'])].sort_values('date')
        out = {}
        for lag in (1, 3):
            out[f'sales_lag_{lag}'] = earlier['sales'].iloc[-lag] if len(earlier) >= lag else np.nan
        for lag in ('2D', '7D'):
            match = earlier.loc[earlier['date'] == row['date'] - pd.Timedelta(lag), 'sales']
            out[f'sales_lag_{lag}'] = match.iloc[0] if len(match) else np.nan
        for window in (2, 5, '3D', '10D'):
            part = earlier.tail(window) if isinstance(window, int) else \
                earlier[earlier['date'] >= row['date'] - pd.Timedelta(window)]
            for function in FUNCTIONS:
                known = part['sales'].dropna()
                empty = 0.0 if function == 'count' else np.nan
                out[f'sales_{function}_{window}'] = getattr(known, function)() if len(known) else empty
        out['date_since_last'] = (row['date'] - earlier['date'].max()).days if len(earlier) else np.nan
        promos = earlier.loc[earlier['promo'], 'date']
        out['promo_since_last'] = (row['date'] - promos.max()).days if len(promos) else np.nan
        rows.append(out)
    return pd.DataFrame(rows, index=df.index).astype(float)


def test_matches_the_slow_calculation(df):
    result = create_time_features(df, **OPTIONS)
    pd.testing.assert_frame_equal(result[df.columns], df)
    expected = slowly(df)
    assert set(result.columns) == {*df.columns, *expected.columns}
    pd.testing.assert_frame_equal(result[expected.columns], expected, check_exact=False, rtol=1e-9)


def test_changing_later_rows_never_changes_earlier_ones(df):
    before = create_time_features(df, **OPTIONS)
    for cut in df['date'].sort_values().iloc[[5, 30, 60]]:
        changed, later = df.copy(), (df['date'] >= cut).to_numpy()
        changed.loc[later, 'sales'] = 1e6
        changed.loc[later, 'promo'] = True
        after = create_time_features(changed, **OPTIONS)
        known = (df['date'] <= cut).to_numpy()  # not even a row's own value may matter
        new = [column for column in before if column not in df]
        pd.testing.assert_frame_equal(before.loc[known, new], after.loc[known, new], check_exact=False, atol=1e-3)
        # The same without the later rows, as when new data arrives
        alone = create_time_features(df[known], **OPTIONS)
        pd.testing.assert_frame_equal(before.loc[known, new], alone[new])


def test_groups_do_not_mix(df):
    whole = create_time_features(df, **OPTIONS)
    for store in 'abc':
        part = df['store'] == store
        pd.testing.assert_frame_equal(whole[part], create_time_features(df[part], **OPTIONS))


def test_defaults_and_several_groups():
    df = pd.DataFrame({'week': [2, 1, 3, 1], 'shop': [1, 1, 1, 1], 'item': ['x', 'x', 'x', 'y'], 'n': [20, 10, 30, 5]})
    result = create_time_features(df, time='week', group=['shop', 'item'], lags=[1], since_last=True)
    assert list(result) == ['week', 'shop', 'item', 'n', 'n_lag_1', 'week_since_last']
    np.testing.assert_array_equal(result['n_lag_1'], [10, np.nan, 20, np.nan])
    np.testing.assert_array_equal(result['week_since_last'], [1, np.nan, 1, np.nan])


def test_without_groups_and_time_zones():
    df = pd.DataFrame({'t': pd.date_range('2024-03-30', periods=4, freq='12h', tz='Europe/Oslo'), 'x': [1.0, 2, 3, 4]})
    result = create_time_features(df, time='t', lags=['1D'], since_last=True)
    np.testing.assert_array_equal(result['x_lag_1D'], [np.nan, np.nan, 1, 2])
    np.testing.assert_array_equal(result['t_since_last'], [np.nan, 0.5, 0.5, 0.5])


@pytest.mark.parametrize('dtype', ['Int64', 'float32', 'bool'])
def test_kinds_of_numbers(dtype):
    df = pd.DataFrame({'t': [1, 2, 3], 'x': pd.array([1, 0, 1], dtype=dtype)})
    assert create_time_features(df, columns=['x'], time='t', lags=[1])['x_lag_1'].tolist()[1:] == [1.0, 0.0]


def test_does_not_change_the_data(df):
    copy = df.copy()
    create_time_features(df, **OPTIONS)
    pd.testing.assert_frame_equal(df, copy)


@pytest.mark.parametrize('change, options, error, match', [
    ({}, {'time': 'nope'}, ColumnNotFoundError, 'nope'),
    ({}, {'columns': ['nope']}, ColumnNotFoundError, 'nope'),
    ({}, {'columns': ['store']}, DataTypeError, 'store'),
    ({}, {'columns': []}, ValidationError, 'column'),
    ({}, {'lags': [0]}, ValidationError, 'lags'),
    ({}, {'lags': [-1]}, ValidationError, 'future'),
    ({}, {'windows': ['-3D']}, ValidationError, 'windows'),
    ({}, {'windows': ['often']}, ValidationError, 'often'),
    ({}, {'functions': ['guess']}, InvalidMethodError, 'guess'),
    ({}, {'lags': [], 'windows': [], 'since_last': False, 'events': None}, ValidationError, 'lags'),
    ({'date': '2024-01-01'}, {}, DataTypeError, 'to_datetime'),
    ({'date': pd.Timestamp('2024-01-01')}, {}, ValidationError, 'same time'),
    ({'date': pd.NaT}, {}, ValidationError, 'missing'),
    ({'store': None}, {}, ValidationError, 'missing'),
    ({'sales_lag_1': 1}, {}, ValidationError, 'sales_lag_1'),
    ({'date': 5}, {}, ValidationError, 'dates'),
])
def test_mistakes(df, change, options, error, match):
    with pytest.raises(error, match=match):
        create_time_features(df.assign(**change), **{**OPTIONS, **options})
