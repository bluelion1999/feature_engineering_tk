"""Compare two datasets, such as training data and new data."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from ._columns import countable, is_numeric, to_floats, to_nanoseconds, value_kind
from .constants import (
    ALPHA,
    MAX_COUNTED_VALUES,
    MAX_EXACT_ROWS,
    MIN_EXPECTED_FREQUENCY,
    SHIFT_LIMITS,
    SUMMARY_VALUES,
)
from .exceptions import ColumnNotFoundError, EmptyDataFrameError, ValidationError
from .results import ColumnSummary, DatasetComparison, DatasetSummary, Overlap
from .statistical_utils import apply_multiple_testing_correction
from .utils import effect_size_name, is_identifier, require_unique_names, validate_columns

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
        return 'dates', pd.Series(to_nanoseconds(values), dtype=float)
    if kind in DURATION_KINDS:
        return 'durations', pd.Series(to_nanoseconds(values), dtype=float)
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


def _summarize(column: pd.Series) -> ColumnSummary:
    """Keep what is needed to compare a column later."""
    kind, values = _comparable(column)
    missing, known = len(column) - len(values), len(values)
    if kind == 'categories' and is_identifier(values):
        return ColumnSummary(kind, missing, known, identifier=True)
    counts = values.value_counts()
    if kind in ('categories', 'nothing') or len(counts) <= MAX_COUNTED_VALUES:
        return ColumnSummary(kind, missing, known, counts=counts)
    values = np.sort(values.to_numpy())
    if known > SUMMARY_VALUES:  # the middle of each of 1,000 equal parts
        values = values[((np.arange(SUMMARY_VALUES) + 0.5) * known / SUMMARY_VALUES).astype(int)]
    return ColumnSummary(kind, missing, known, values=values)


def _compare_numbers(old: pd.Series, new: pd.Series, known: int) -> Dict[str, Any]:
    """Compare two distributions. The old values can stand for more rows, which known says."""
    method = 'auto' if max(known, len(new)) <= MAX_EXACT_ROWS else 'asymp'
    statistic, pvalue = stats.ks_2samp(old, new, method=method)
    if known > len(old):  # the limit distribution, as in SciPy, for the number of rows that the values stand for
        pvalue = stats.kstwo.sf(statistic, np.round(known * len(new) / (known + len(new))))
    return {'test_type': 'Kolmogorov-Smirnov', 'effect_size': float(statistic), 'pvalue': float(pvalue)}


def _compare_with_summary(old: ColumnSummary, new: pd.Series) -> Tuple[Dict[str, Any], List[Any]]:
    """Like _compare_values(), for values that were summarized before."""
    if old.identifier:
        return {'test_type': None, 'effect_size': np.nan, 'pvalue': np.nan,
                'note': 'The summary has no values, because almost every one was different'}, []
    if old.values is not None:
        return _compare_numbers(old.values, new, old.known), []
    return _compare_values(pd.Series(old.counts.index.repeat(old.counts), dtype=new.dtype), new, old.kind)


def _compare_values(old: pd.Series, new: pd.Series, kind: str) -> Tuple[Dict[str, Any], List[Any]]:
    """Return the test of a column's known values, and the categories that only the new data has."""
    counts = pd.concat([old.value_counts(), new.value_counts()], axis=1, keys=['old', 'new'], sort=False).fillna(0)
    if kind != 'categories' and len(counts) > MAX_COUNTED_VALUES:
        return _compare_numbers(old, new, len(old)), []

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


def compare_columns(reference: Union[pd.DataFrame, DatasetSummary], new: pd.DataFrame,
                    columns: List[str]) -> Tuple[List[Dict[str, Any]], Dict]:
    """Return one dictionary per comparison of the columns, and the categories that only the new data has."""
    rows, new_categories = [], {}
    for column in columns:
        new_kind, new_values = _comparable(new[column])
        summary = reference.columns[column] if isinstance(reference, DatasetSummary) else None
        if summary is None:
            old_kind, old_values = _comparable(reference[column])
            old_known, old_missing = len(old_values), len(reference) - len(old_values)
        else:
            old_kind, old_known, old_missing = summary.kind, summary.known, summary.missing
        if 'nothing' not in (old_kind, new_kind):
            if old_kind != new_kind:
                result = {'test_type': None, 'effect_size': np.nan, 'pvalue': np.nan, 'verdict': 'different type',
                          'note': f"Has {new_kind} instead of {old_kind}"}
            else:
                result, only_new = (_compare_values(old_values, new_values, old_kind) if summary is None
                                    else _compare_with_summary(summary, new_values))
                if only_new:
                    new_categories[column] = only_new
            rows.append({'column': column, 'compared': 'values', **result})

        known = np.array([old_known, len(new_values)])
        missing = np.array([old_missing, len(new) - len(new_values)])
        if missing.any():
            effect, pvalue = _compare_counts([missing[0], known[0]], [missing[1], known[1]]) if known.any() \
                else (0.0, np.nan)
            rows.append({'column': column, 'compared': 'missing', 'test_type': 'Chi-square', 'effect_size': effect,
                         'pvalue': pvalue, 'note': None if missing[0] else 'None were missing before'})
    return rows, new_categories


def judge(rows: List[Dict[str, Any]], columns: List[str], alpha: float) -> pd.DataFrame:
    """Correct the p-values of all comparisons together and add verdicts. The largest changes come first."""
    table = pd.DataFrame(rows, columns=[*columns, 'compared', 'test_type', 'effect_size', 'pvalue', 'pvalue_corrected',
                                        'verdict', 'note'])
    if table.empty:
        return table
    corrected = apply_multiple_testing_correction(table['pvalue'], alpha=alpha)
    table['pvalue_corrected'] = corrected['corrected_pvalues']
    table['verdict'] = [
        verdict if isinstance(verdict, str) else 'unknown' if np.isnan(effect)
        else VERDICTS[effect_size_name(effect, SHIFT_LIMITS)] if significant else 'stable'
        for verdict, effect, significant in zip(table['verdict'], table['effect_size'], corrected['reject'])]
    for name in ('test_type', 'note'):
        table[name] = table[name].astype(object).where(table[name].notna(), None)
    return table.sort_values('effect_size', ascending=False, kind='stable', na_position='first', ignore_index=True)


def summarize_dataset(df: pd.DataFrame) -> DatasetSummary:
    """
    Describe a dataset in little space, so that compare_datasets() works without it.

    Save the summary of the training data next to the model. For numbers and dates it keeps
    at most 1,000 values per column, which changes effect sizes by about 0.001 at most. For
    text it keeps every different value with its number of rows. It keeps no values of text
    columns that look like an identifier, such as names or email addresses.

    Args:
        df: The dataset, such as the training data

    Returns:
        DatasetSummary. Pass it to compare_datasets() as the reference

    Raises:
        TypeError: If df is not a DataFrame
        EmptyDataFrameError: If it has no rows
        ValidationError: If column names repeat

    Example:
        >>> joblib.dump((pipeline, summarize_dataset(X_train)), 'model.joblib')
        >>> pipeline, summary = joblib.load('model.joblib')
        >>> print(compare_datasets(summary, X_new).changed)
    """
    _require_rows(df)
    return DatasetSummary(rows=len(df), columns={column: _summarize(df[column]) for column in df.columns})


def _require_rows(data: Any) -> None:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Both datasets must be pandas DataFrames")
    require_unique_names(data)
    if not len(data):
        raise EmptyDataFrameError("Both datasets need at least one row")


def compare_datasets(reference: Union[pd.DataFrame, DatasetSummary], new: pd.DataFrame,
                     columns: Optional[List[str]] = None, alpha: float = ALPHA) -> DatasetComparison:
    """
    Find the columns that changed between two datasets, such as training data and new data.

    Every column is compared twice: its known values, and how many are missing. The
    verdict needs a significant difference that is also large enough to matter. With
    many rows, tiny differences are significant and still get the verdict 'stable'.

    The effect size is the share of rows, from 0 to 1, that would have to change to
    make both datasets look the same. 0.08 is small, 0.2 is medium and 0.31 is large,
    which is what Cohen's limits for a shifted mean correspond to.

    Args:
        reference: The data to compare with, such as the training data, or its summary from
            summarize_dataset()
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
    summarized = isinstance(reference, DatasetSummary)
    for data in [new] if summarized else [reference, new]:
        _require_rows(data)
    old_columns = list(reference.columns)
    if columns is not None:
        old_columns = validate_columns(pd.DataFrame(columns=old_columns) if summarized else reference, columns)
        new = new[validate_columns(new, columns)]
    shared = [column for column in old_columns if column in new.columns]
    if not shared:
        raise ValidationError("The datasets have no columns in common")

    rows, new_categories = compare_columns(reference, new, shared)
    return DatasetComparison(
        reference_rows=reference.rows if summarized else len(reference), new_rows=len(new),
        table=judge(rows, ['column'], alpha),
        missing_columns=[column for column in old_columns if column not in new.columns],
        added_columns=[column for column in new.columns if column not in old_columns],
        new_categories=new_categories)


def find_overlap(train: pd.DataFrame, test: pd.DataFrame, by: Union[str, List[str], None] = None) -> Overlap:
    """
    Find test rows that are also in the training data, which make a model look better than it is.

    Args:
        train: The training data
        test: The test data
        by: Column or columns that identify a customer or patient, for example. Test rows
            of customers that the training data has too are then found. Rows without a value
            in these columns are never counted. Default: compare whole rows, with all columns
            that both have. If there are only a few columns with few values, equal rows can
            be a coincidence

    Returns:
        Overlap with the attributes mask, rows and share, among others

    Raises:
        TypeError: If either is not a DataFrame
        ColumnNotFoundError: If a column in by is missing from either
        ValidationError: If column names repeat, or there are no columns in common

    Example:
        >>> overlap = find_overlap(train, test, by='customer_id')
        >>> clean_test = test[~overlap.mask]
    """
    for data in (train, test):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Both datasets must be pandas DataFrames")
        require_unique_names(data)
    if by is None:
        columns = [column for column in train.columns if column in test.columns]
    else:
        columns = list(by) if isinstance(by, list) else [by]
        for data in (train, test):
            for column in columns:
                if column not in data.columns:
                    raise ColumnNotFoundError(column, available_columns=list(data.columns))
    if not columns:
        raise ValidationError("The datasets have no columns in common")

    codes = np.column_stack([
        pd.factorize(pd.concat([countable(data[column]).astype(object) for data in (train, test)], ignore_index=True))[0]
        for column in columns])  # missing values get the code -1
    row = np.unique(codes, axis=0, return_inverse=True)[1].reshape(-1)
    found = np.isin(row[len(train):], row[:len(train)])
    if by is not None:
        found &= (codes[len(train):] >= 0).all(axis=1)
    return Overlap(by=columns if by is not None else None, count=int(found.sum()),
                   share=float(found.mean()) if len(test) else 0.0, mask=pd.Series(found, index=test.index, dtype=bool),
                   rows=test[found].copy())
