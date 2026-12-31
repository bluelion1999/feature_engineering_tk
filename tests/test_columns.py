"""Tests for the module that answers questions about a column's values."""

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk._columns import (
    is_infinite,
    is_numeric,
    known_values,
    require_floats,
    to_floats,
    with_fractions,
)
from feature_engineering_tk.exceptions import DataTypeError

try:
    import pyarrow  # noqa: F401
    ARROW = [pd.ArrowDtype] if hasattr(pd, 'ArrowDtype') else []
except ImportError:
    ARROW = []

NUMBERS = {
    'float64': pd.Series([1.0, np.nan, 3.0]),
    'float32': pd.Series([1.0, np.nan, 3.0], dtype='float32'),
    'Int64': pd.Series([1, None, 3], dtype='Int64'),
    'Float64': pd.Series([1.0, None, 3.0], dtype='Float64'),
    'object': pd.Series([1, None, 3], dtype=object),
    'object with pd.NA': pd.Series([1, pd.NA, 3], dtype=object),
    'decimal': pd.Series([Decimal(1), None, Decimal(3)], dtype=object),
    'category': pd.Series([1, None, 3], dtype='category'),
    'sparse': pd.Series(pd.arrays.SparseArray([1.0, np.nan, 3.0])),
}
if ARROW:
    import pyarrow as pa
    NUMBERS['int64[pyarrow]'] = pd.Series([1, None, 3], dtype=pd.ArrowDtype(pa.int64()))
    NUMBERS['double[pyarrow]'] = pd.Series([1.0, None, 3.0], dtype=pd.ArrowDtype(pa.float64()))


@pytest.mark.parametrize('kind', NUMBERS)
def test_every_kind_of_number_becomes_a_plain_float(kind):
    values = NUMBERS[kind].rename('a').set_axis([5, 5, 7])
    expected = pd.Series([1.0, np.nan, 3.0], index=[5, 5, 7], name='a')
    pd.testing.assert_series_equal(to_floats(values), expected)


def test_a_dataframe_becomes_floats_column_by_column():
    df = pd.DataFrame({'a': NUMBERS['Int64'], 'b': NUMBERS['float64'], 'c': [1, 2, 3]})
    expected = pd.DataFrame({'a': [1.0, np.nan, 3.0], 'b': [1.0, np.nan, 3.0], 'c': [1.0, 2.0, 3.0]})
    pd.testing.assert_frame_equal(to_floats(df), expected)
    pd.testing.assert_frame_equal(to_floats(df[['c']]), expected[['c']])


def test_floats_from_booleans_with_a_missing_value():
    for dtype in (object, 'boolean'):
        assert to_floats(pd.Series([True, None, False], dtype=dtype)).fillna(-1).tolist() == [1.0, -1.0, 0.0]


def test_dates_and_words_are_not_floats():
    with pytest.raises((TypeError, ValueError)):
        to_floats(pd.Series(pd.to_datetime(['2024-01-01'])).astype(object))
    with pytest.raises((TypeError, ValueError)):
        to_floats(pd.Series(['red']))


def test_require_floats_rejects_text_even_if_it_looks_like_numbers():
    with pytest.raises(DataTypeError, match='size'):
        require_floats(pd.Series(['1', '2'], name='size'))
    with pytest.raises(DataTypeError):
        require_floats(pd.Series([1 + 2j], name='size'))
    assert require_floats(pd.Series([None, None], dtype=object, name='size')).isna().all()


@pytest.mark.parametrize('dtype', ['float64', 'float32', 'Float64', object, 'category', complex])
def test_infinite_values_are_found_in_every_type(dtype):
    values = pd.Series([1.0, np.inf, -np.inf]).astype(dtype)
    assert is_infinite(values).tolist() == [False, True, True]


@pytest.mark.parametrize('values', [pd.Series([1, 2]), pd.Series(['inf', 'a']), pd.Series([None, None], dtype=object),
                                    pd.Series([[np.inf], [1]]), pd.Series(pd.to_datetime(['2024-01-01', None]))])
def test_other_values_are_not_infinite(values):
    assert is_infinite(values).tolist() == [False, False]


def test_whole_numbers_can_hold_fractions_and_stay_nullable():
    assert with_fractions(pd.Series([1, 2], dtype='int8')).dtype == 'float64'
    assert with_fractions(pd.Series([1, None], dtype='Int8')).dtype == 'Float64'
    assert with_fractions(pd.Series([1.5], dtype='float32')).dtype == 'float32'


def test_booleans_count_as_numbers_unless_asked():
    flags = pd.Series([True, False])
    assert is_numeric(flags) and not is_numeric(flags, booleans=False)
    assert is_numeric(pd.Series([1], dtype='Int64'), booleans=False)


def test_known_values_can_be_subtracted():
    known = known_values(pd.Series([3, 5], dtype='uint8'))
    assert (known[0] - known[1]) == -2
    assert known_values([1, None, 3]).tolist() == [1.0, 3.0]
