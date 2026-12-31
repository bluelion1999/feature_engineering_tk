"""What the newer analyses return: objects with named attributes, to_frame() and to_dict()."""

from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .utils import to_json_types


@dataclass(frozen=True, eq=False)
class Result:
    """Base class: the outcome of an analysis."""

    def to_frame(self) -> pd.DataFrame:
        """
        Get the main table.

        Returns:
            Copy of the table
        """
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        """
        Get everything as plain Python values, for example for JSON.

        Returns:
            Dictionary with one key per attribute. Tables become lists of rows, and undefined numbers None
        """
        values = {field.name: getattr(self, field.name) for field in fields(self)}
        return to_json_types({name: value.to_dict('records') if isinstance(value, pd.DataFrame) else value
                              for name, value in values.items()})


@dataclass(frozen=True, eq=False)
class GroupComparison(Result):
    """
    Whether groups differ, which ones, and by how much.

    Attributes:
        values: The numeric column that is compared
        by: The column that defines the groups
        test_type: The test for any difference between the groups
        statistic: Its statistic
        pvalue: Its p-value
        effect_size: Eta-squared, or epsilon-squared for the Kruskal-Wallis test
        effect_interpretation: The effect size in words
        detectable_effect: The smallest effect size that this number of rows finds with 80% probability.
            Without a significant result, only larger effects are unlikely. Approximate for Kruskal-Wallis
        assumptions_met: Whether every group is large, looks normal, and has a similar variance
        warnings: What to be careful about
        groups: Rows, mean, median and standard deviation of each group
        pairs_method: The method for the pairs: 'tukey', 'games_howell' or 'dunn'
        pairs: One row per pair of groups, as from statistical_utils.compare_pairs()
    """

    values: str
    by: str
    test_type: str
    statistic: float
    pvalue: float
    effect_size: float
    effect_interpretation: str
    detectable_effect: float
    assumptions_met: bool
    warnings: Optional[str]
    groups: pd.DataFrame
    pairs_method: str
    pairs: pd.DataFrame

    def to_frame(self) -> pd.DataFrame:
        """
        Get the comparison of every pair of groups.

        Returns:
            DataFrame with one row per pair
        """
        return self.pairs.copy()

    def __str__(self) -> str:
        lines: List[str] = [
            f"'{self.values}' by '{self.by}': {self.test_type}, p = {self.pvalue:.3g}, "
            f"{self.effect_interpretation} effect ({self.effect_size:.3f}). Effects from {self.detectable_effect:.3f} are likely to be found",
            self.groups.to_string(index=False), self.pairs.to_string(index=False)]
        return '\n\n'.join(lines + ([f"Warnings: {self.warnings}"] if self.warnings else []))


@dataclass(frozen=True, eq=False)
class DatasetComparison(Result):
    """
    Which columns changed between two datasets, and by how much.

    Attributes:
        reference_rows: Rows in the first dataset
        new_rows: Rows in the second dataset
        table: One row per comparison, as described in compare_datasets()
        missing_columns: Columns that only the first dataset has
        added_columns: Columns that only the second dataset has
        new_categories: For each text column, the categories that only the second dataset has
    """

    reference_rows: int
    new_rows: int
    table: pd.DataFrame
    missing_columns: List[str]
    added_columns: List[str]
    new_categories: Dict[str, List[Any]]

    @property
    def changed(self) -> pd.DataFrame:
        """The comparisons that found a change that matters."""
        return self.table[~self.table['verdict'].isin(['stable', 'unknown'])].reset_index(drop=True)

    def to_frame(self) -> pd.DataFrame:
        """
        Get every comparison.

        Returns:
            DataFrame with the largest changes first
        """
        return self.table.copy()

    def __str__(self) -> str:
        lines = [f"{self.reference_rows} rows compared with {self.new_rows} new rows",
                 'No column changed' if self.changed.empty else self.changed.to_string(index=False)]
        lines += [f"{name}: {columns}" for name, columns in [
            ('Missing columns', self.missing_columns), ('Added columns', self.added_columns)] if columns]
        return '\n\n'.join(lines)


@dataclass(frozen=True, eq=False)
class ColumnSummary:
    """
    What compare_datasets() needs to know about a column.

    Attributes:
        kind: 'numbers', 'dates', 'durations', 'categories', or 'nothing' without known values
        missing: Rows without a value
        known: Rows with a value
        counts: Rows of each value, for categories and for numbers with few different values
        values: Sorted numbers, evenly spread over the rows. None if there are counts
        identifier: Whether nothing is kept because almost every value is different
    """

    kind: str
    missing: int
    known: int
    counts: Optional[pd.Series] = None
    values: Optional[np.ndarray] = None
    identifier: bool = False


@dataclass(frozen=True, eq=False)
class DatasetSummary(Result):
    """
    A small description of a dataset, to compare new data with once the dataset is gone.

    Attributes:
        rows: Rows in the dataset
        columns: A ColumnSummary for each column
    """

    rows: int
    columns: Dict[str, ColumnSummary]

    def to_frame(self) -> pd.DataFrame:
        """
        Get an overview of the columns.

        Returns:
            DataFrame with one row per column: its kind, the rows without a value, and how many values are kept
        """
        return pd.DataFrame([
            {'column': name, 'kind': column.kind, 'missing': column.missing,
             'values_kept': len(column.values if column.counts is None else column.counts) if not column.identifier else 0}
            for name, column in self.columns.items()], columns=['column', 'kind', 'missing', 'values_kept'])

    def to_dict(self) -> Dict[str, Any]:
        """
        Get the overview as plain Python values. Use joblib to save the whole summary.

        Returns:
            Dictionary with the number of rows and the columns
        """
        return to_json_types({'rows': self.rows, 'columns': self.to_frame().to_dict('records')})

    def __str__(self) -> str:
        return f"{self.rows} rows\n\n{self.to_frame().to_string(index=False)}"


@dataclass(frozen=True, eq=False)
class MissingPatterns(Result):
    """
    Whether values are missing more often in some rows than in others.

    Attributes:
        table: One row per pair of columns, as described in DataAnalyzer.analyze_missing_patterns()
        skipped: Columns with too few missing or known values to compare
    """

    table: pd.DataFrame
    skipped: List[str]

    @property
    def related(self) -> pd.DataFrame:
        """The pairs with a relationship that matters."""
        return self.table[~self.table['verdict'].isin(['none', 'unknown'])].reset_index(drop=True)

    def to_frame(self) -> pd.DataFrame:
        """
        Get every pair of columns.

        Returns:
            DataFrame with the strongest relationships first
        """
        return self.table.copy()

    def __str__(self) -> str:
        return 'No pattern found' if self.related.empty else self.related.to_string(index=False)


@dataclass(frozen=True, eq=False)
class Overlap(Result):
    """
    Test rows that are also in the training data.

    Attributes:
        by: The columns that identify a row, or None if whole rows were compared
        count: Number of test rows found
        share: Their share of the test rows
        mask: True for each test row that was found, with the index of the test data
        rows: The test rows that were found
    """

    by: Optional[List[str]]
    count: int
    share: float
    mask: pd.Series
    rows: pd.DataFrame

    def to_frame(self) -> pd.DataFrame:
        """
        Get the test rows that are also in the training data.

        Returns:
            DataFrame with these rows
        """
        return self.rows.copy()

    def __str__(self) -> str:
        what = 'are also in the training data' if self.by is None else f"have values of {self.by} that the training data has too"
        return f"{self.count} test rows ({self.share:.1%}) {what}"


@dataclass(frozen=True, eq=False)
class SelectionStability(Result):
    """
    How often each feature is selected if the data is a little different.

    Attributes:
        method: The selection method
        k: Number of features selected each time
        n_samples: How many random samples were drawn
        table: One row per feature: 'feature' and 'selected', the share of samples that selected it
    """

    method: str
    k: int
    n_samples: int
    table: pd.DataFrame

    def to_frame(self) -> pd.DataFrame:
        """
        Get how often each feature was selected.

        Returns:
            DataFrame with the most stable features first
        """
        return self.table.copy()

    def __str__(self) -> str:
        return f"Top {self.k} by {self.method} in {self.n_samples} samples\n\n{self.table.to_string(index=False)}"
