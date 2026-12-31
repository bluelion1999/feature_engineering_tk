"""validate_data_quality() reports suspicious values without changing them."""

import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import DataPreprocessor
from feature_engineering_tk.preprocessing import _placeholder_numbers


def quality(**columns):
    df = pd.DataFrame(columns)
    before = df.copy()
    result = DataPreprocessor(df).validate_data_quality()
    pd.testing.assert_frame_equal(df, before)
    return result


@pytest.mark.parametrize('values, expected', [
    ([20, 35, 50, 41, -999, -999], {-999: 2}),
    ([0.2, 0.5, 0.1, 0.4, 9999, 9999], {9999: 2}),
    ([20, 35, 50, 41, 28, -999], {}),                     # once could be a real mistake or value
    ([-1500, -999, -999, -700, 100, 900], {}),            # part of the normal range
    ([990, 995, 999, 999, 1001, 1003], {}),
    ([990.5, 992, 995, 997, 999, 999], {}),
    (['a', 'N/A', 'b', '?', 'n/a', 'NA'], {'N/A': 1, '?': 1, 'n/a': 1, 'NA': 1}),
    (['a', 'unknown', 'b', 'c', 'c', 'other'], {}),        # real categories
])
def test_placeholder_values(values, expected):
    result = quality(c=values)
    assert result['placeholder_values'].get('c', {}) == expected
    assert any('placeholder' in issue for issue in result['issues_found']) == bool(expected)


@pytest.mark.parametrize('values, found', [
    (['1', '2.5', None, '-3'], True), (['1', 'n/a', '3', '4'], True),
    (['01234', '90210', '10001', '10002'], False),         # codes with leading zeros
    (['1', 'b', '3', '4'], False), ([1, 2, 3, 4], False), ([None, None, None, None], False),
    (['0.5', '0', '1', '2'], True), (['nan', 'nan', 'inf', 'nan'], False),
])
def test_numbers_as_text(values, found):
    assert quality(c=values)['numbers_as_text'] == (['c'] if found else [])


def test_placeholders_in_a_sparse_column():
    # Not through validate_data_quality(), because older pandas can't find duplicate rows with sparse columns
    column = pd.Series(pd.arrays.SparseArray([0.0, 1, 2, -999, -999]))
    assert _placeholder_numbers(column) == {-999: 2}


def test_similar_categories():
    result = quality(city=['NYC', 'nyc ', 'Rome', 'new  york', 'New York', None], n=range(6))
    assert result['similar_categories'] == {'city': [['NYC', 'nyc '], ['New York', 'new  york']]}


def test_categorical_and_other_columns():
    result = quality(c=pd.Categorical(['a', 'A', 'b', 'b']), d=pd.date_range('2024', periods=4),
                     flag=[True, False, True, True], tags=[['x'], ['x'], ['y'], ['z']], gone=np.full(4, np.nan))
    assert result['similar_categories'] == {'c': [['A', 'a']]}
    assert result['placeholder_values'] == {} and result['numbers_as_text'] == []
