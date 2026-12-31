"""Compare two datasets, such as training data and new data."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from ._columns import countable, is_numeric, to_floats, value_kind
from .constants import (
    ALPHA,
    MAX_COUNTED_VALUES,
    MAX_EXACT_ROWS,
    MIN_EXPECTED_FREQUENCY,
    SHIFT_LIMITS,
)
from .exceptions import EmptyDataFrameError, ValidationError
from .results import DatasetComparison
from .statistical_utils import apply_multiple_testing_correction
from .utils import effect_size_name, require_unique_names, validate_columns

logger = logging.getLogger(__name__)

NUMBER_KINDS = ('integer', 'floating', 'mixed-integer-float', 'boolean', 'decimal')
DATE_KINDS = ('datetime64', 'datetime', 'date')
DURATION_KINDS = ('timedelta64', 'timedelta')
VERDICTS = {'negligible': 'stable', 'small': 'minor change', 'medium': 'major change', 'large': 'major change'}


def _comparable(values: pd.Series) -> Tuple[str, pd.Series]:
    """Return what kind of values a column has, and its known values in a form that can be compared."""
    values = values.dropna()
    if values.empty:
        return 'nothing', values
    kind = 'floating' if is_numeric(values) else value_kind(values)
    if kind in NUMBER_KINDS:
        return 'numbers', to_floats(values)
    if kind == 'period':
        values, kind = pd.Series(pd.PeriodIndex(values).to_timestamp()), 'datetime64'
    if kind in DATE_KINDS:  # without a time zone means UTC
        return 'dates', to_floats(pd.to_datetime(values.astype(object), utc=True).astype('int64'))
    if kind in DURATION_KINDS:
        return 'durations', to_floats(pd.to_timedelta(values.astype(object)).astype('int64'))
    return 'categories', countable(values).astype(object)


def _compare_counts(old: np.ndarray, new: np.ndarray) -> Tuple[float, float]:
    """
    Return the share of rows that differ between two sets of counts, and a p-value.

    Rare categories are counted together, because the chi-square test needs an expected
    count of 5. The share is the total variation distance without the part that chance
    alone would give, which is large if there are many categories.
    """
    old, new = np.asarray(old, dtype=float), np.asarray(new, dtype=float)
    rows = old.sum(), new.sum()
    expected = (old + new) * min(rows) / sum(rows)
    order = np.argsort(expected)
    old, new, expected = old[order], new[order], expected[order]
    rare = np.searchsorted(expected, MIN_EXPECTED_FREQUENCY)
    if rare and len(old) > 2:
        if expected[:rare].sum() < MIN_EXPECTED_FREQUENCY:
            rare += 1
        old, new = (np.append(counts[:rare].sum(), counts[rare:]) for counts in (old, new))
    if len(old) < 2:
        return np.nan, np.nan

    if len(old) == 2 and expected[0] < MIN_EXPECTED_FREQUENCY:
        pvalue = stats.fisher_exact([old, new])[1]
    else:
        pvalue = stats.chi2_contingency([old, new], correction=False)[1]
    pooled = (old + new) / sum(rows)
    chance = np.sqrt(2 / np.pi * pooled * (1 - pooled) * (1 / rows[0] + 1 / rows[1])).sum() / 2
    distance = np.abs(old / rows[0] - new / rows[1]).sum() / 2
    return float(np.sqrt(max(0.0, distance ** 2 - chance ** 2))), float(pvalue)


def _compare_values(old: pd.Series, new: pd.Series, kind: str) -> Tuple[Dict[str, Any], List[Any]]:
    """Return the test of a column's known values, and the categories that only the new data has."""
    counts = pd.concat([old.value_counts(), new.value_counts()], axis=1, keys=['old', 'new'], sort=False).fillna(0)
    if kind != 'categories' and len(counts) > MAX_COUNTED_VALUES:
        method = 'auto' if max(len(old), len(new)) <= MAX_EXACT_ROWS else 'asymp'
        test = stats.ks_2samp(old, new, method=method)
        return {'test_type': 'Kolmogorov-Smirnov', 'effect_size': float(test.statistic),
                'pvalue': float(test.pvalue)}, []

    if len(counts) == 1:  # the same single value in both
        return {'test_type': None, 'effect_size': 0.0, 'pvalue': np.nan}, []
    effect, pvalue = _compare_counts(counts['old'], counts['new'])
    result = {'test_type': 'Chi-square', 'effect_size': effect, 'pvalue': pvalue}
    if np.isnan(effect):
        return {**result, 'test_type': None, 'note': 'Almost every value is different, as in an identifier'}, []
    only_new = counts.index[counts['old'] == 0]
    if kind != 'categories' or not len(only_new):
        return result, []
    share = counts.loc[counts['old'] == 0, 'new'].sum() / len(new)
    return {**result, 'note': f"Has {len(only_new)} new categories, in {share:.1%} of rows"}, list(only_new)


def compare_datasets(reference: pd.DataFrame, new: pd.DataFrame, columns: Optional[List[str]] = None,
                     alpha: float = ALPHA) -> DatasetComparison:
    """
    Find the columns that changed between two datasets, such as training data and new data.

    Every column is compared twice: its known values, and how many are missing. The
    verdict needs a significant difference that is also large enough to matter. With
    many rows, tiny differences are significant and still get the verdict 'stable'.

    The effect size is the share of rows, from 0 to 1, that would have to change to
    make both datasets look the same. 0.08 is small, 0.2 is medium and 0.31 is large,
    which is what Cohen's limits for a shifted mean correspond to.

    Args:
        reference: The data to compare with, such as the training data
        new: The data that may have changed
        columns: Columns to compare. Default: all that both have
        alpha: Significance level, after Benjamini-Hochberg correction for all comparisons

    Returns:
        DatasetComparison. Its to_frame() has one row per comparison, the largest change first:
        - column: The column
        - compared: 'values' or 'missing'
        - test_type: 'Kolmogorov-Smirnov' for numbers and dates, 'Chi-square' for categories, for
          numbers with at most 10 different values, and for missing values (Fisher's exact test if few)
        - effect_size, pvalue, pvalue_corrected: See above
        - verdict: 'stable', 'minor change' (small effect), 'major change' (medium or large),
          'different type' or 'unknown', if almost every value is different
        - note: New categories, for example

    Raises:
        TypeError: If either is not a DataFrame
        EmptyDataFrameError: If either has no rows
        ValidationError: If column names repeat, or there is nothing to compare

    Example:
        >>> changes = compare_datasets(train, new)
        >>> print(changes.changed)
    """
    for data in (reference, new):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Both datasets must be pandas DataFrames")
        require_unique_names(data)
        if not len(data):
            raise EmptyDataFrameError("Both datasets need at least one row")
    if columns is not None:
        reference = reference[validate_columns(reference, columns)]
        new = new[validate_columns(new, columns)]
    shared = [column for column in reference.columns if column in new.columns]
    if not shared:
        raise ValidationError("The datasets have no columns in common")

    rows, new_categories = [], {}
    for column in shared:
        (old_kind, old_values), (new_kind, new_values) = _comparable(reference[column]), _comparable(new[column])
        if 'nothing' not in (old_kind, new_kind):
            if old_kind != new_kind:
                result = {'test_type': None, 'effect_size': np.nan, 'pvalue': np.nan, 'verdict': 'different type',
                          'note': f"Has {new_kind} instead of {old_kind}"}
            else:
                result, only_new = _compare_values(old_values, new_values, old_kind)
                if only_new:
                    new_categories[column] = only_new
            rows.append({'column': column, 'compared': 'values', **result})

        known = np.array([len(old_values), len(new_values)])
        missing = np.array([len(reference), len(new)]) - known
        if missing.any():
            effect, pvalue = _compare_counts([missing[0], known[0]], [missing[1], known[1]]) if known.any() \
                else (0.0, np.nan)
            rows.append({'column': column, 'compared': 'missing', 'test_type': 'Chi-square', 'effect_size': effect,
                         'pvalue': pvalue, 'note': None if missing[0] else 'None were missing before'})

    table = pd.DataFrame(rows, columns=['column', 'compared', 'test_type', 'effect_size', 'pvalue',
                                        'pvalue_corrected', 'verdict', 'note'])
    corrected = apply_multiple_testing_correction(table['pvalue'], alpha=alpha)
    table['pvalue_corrected'] = corrected['corrected_pvalues']
    table['verdict'] = [
        verdict if isinstance(verdict, str) else 'unknown' if np.isnan(effect)
        else VERDICTS[effect_size_name(effect, SHIFT_LIMITS)] if significant else 'stable'
        for verdict, effect, significant in zip(table['verdict'], table['effect_size'], corrected['reject'])]
    for name in ('test_type', 'note'):
        table[name] = table[name].astype(object).where(table[name].notna(), None)
    return DatasetComparison(
        reference_rows=len(reference), new_rows=len(new),
        table=table.sort_values('effect_size', ascending=False, kind='stable', na_position='first', ignore_index=True),
        missing_columns=[column for column in reference.columns if column not in new.columns],
        added_columns=[column for column in new.columns if column not in reference.columns],
        new_categories=new_categories)
