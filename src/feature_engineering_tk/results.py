"""What the newer analyses return: objects with named attributes, to_frame() and to_dict()."""

from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional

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
            f"{self.effect_interpretation} effect ({self.effect_size:.3f})",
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
