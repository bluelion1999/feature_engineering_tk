"""Rules that every operation follows, for every kind of column. behavior.py lists both."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from tests import behavior

COLUMNS = behavior.make_columns()
NUMBERS = ['float', 'float32', 'int', 'uint8', 'large_int', 'missing', 'nullable_int', 'nullable_float']

pytestmark = pytest.mark.filterwarnings('ignore')
every_change = pytest.mark.parametrize('name', behavior.CHANGES)
every_kind = pytest.mark.parametrize('kind', COLUMNS)


def outcome(call):
    """Return a result, or the type of the error."""
    try:
        return call(), None
    except Exception as error:
        return None, type(error)


@every_change
def test_changes_leave_the_input_alone_and_agree_with_inplace(name):
    for kind, values in COLUMNS.items():
        df = behavior.make_frame(values)
        before = behavior.describe(df)
        copied, error = outcome(lambda: behavior.change(name, df, 'c'))
        changed, inplace_error = outcome(lambda: behavior.change(name, df, 'c', inplace=True))
        assert error is inplace_error, kind
        assert behavior.describe(df) == before, kind
        if error is None:
            tool, result = copied
            assert behavior.describe(tool.df) == before, kind
            tool, returned = changed
            assert returned is tool, kind
            assert behavior.describe(tool.df) == behavior.describe(result), kind


@every_change
@pytest.mark.parametrize('kind', NUMBERS)
def test_numbers_never_fail(name, kind):
    behavior.change(name, behavior.make_frame(COLUMNS[kind]), 'c')


@every_kind
def test_steps_and_reads_leave_the_input_alone(kind):
    df = behavior.make_frame(COLUMNS[kind])
    before = behavior.describe(df)
    figures = plt.get_fignums()
    for name in behavior.STEPS:
        outcome(lambda: behavior.run_step(name, df, 'c'))
        assert behavior.describe(df) == before, name
    for name, read in behavior.READS.items():
        outcome(lambda: read(df, 'c'))
        assert behavior.describe(df) == before, name
    assert plt.get_fignums() == figures


@pytest.mark.parametrize('name', behavior.CHANGES)
def test_other_columns_keep_their_values(name):
    if name in ('scale_standard', 'constant', 'cardinality'):
        pytest.skip('changes other columns on purpose')
    df = behavior.make_frame(COLUMNS['float'])
    result = behavior.change(name, df, 'c')[1]
    if len(result) == len(df):
        pd.testing.assert_frame_equal(result[['x', 'g', 'y']].reset_index(drop=True),
                                      df[['x', 'g', 'y']].reset_index(drop=True))
