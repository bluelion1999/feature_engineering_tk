import pandas as pd
import numpy as np
import json
import logging
import re
import unicodedata
from typing import List, Optional, Union, Dict, Any, Callable
from datetime import datetime
from itertools import takewhile
from numbers import Number

from .base import FeatureEngineeringBase
from .utils import (
    validate_columns,
    get_numeric_columns,
    validate_numeric_columns,
    get_string_columns,
    countable,
    has_decimals,
    is_infinite,
    to_json_types,
    value_kind
)
from .exceptions import (
    ValidationError,
    InvalidStrategyError,
    InvalidMethodError,
)
from .data_analysis import DataAnalyzer

# Configure logging
logger = logging.getLogger(__name__)

PUNCTUATION = re.compile(r'[^\w\s]+')


def _fill_numbers(df: pd.DataFrame, fill_values: pd.Series) -> None:
    """Fill missing numbers in df, one value per column."""
    for col, value in fill_values.items():
        if not df[col].isna().any() or pd.isna(value):
            continue
        if pd.api.types.is_integer_dtype(df[col]) and value % 1 != 0:
            df[col] = df[col].astype('Float64')  # nullable integers can't hold a fraction
        df[col] = df[col].fillna(value)


def _convert(values: pd.Series, dtype: Any) -> pd.Series:
    """Convert a column, raising ValueError where pandas would change what values mean."""
    if pd.api.types.pandas_dtype(dtype) == np.dtype(bool):
        if values.isna().any():
            raise ValueError("missing values would become True. Fill them first, or use 'boolean'")
        if any(isinstance(value, str) for value in values.astype(object)):
            raise ValueError("any text would become True, even 'False'. Map the text to True and False first")

    with np.errstate(over='ignore', invalid='ignore'):  # both are checked below
        converted = values.astype(dtype)
    if pd.api.types.pandas_dtype(dtype) == np.dtype(str):
        # Before pandas 3, missing values became the text 'nan' or 'None'
        converted = converted.where(values.notna(), np.nan)

    before = _as_numbers(values)
    if pd.api.types.is_float_dtype(converted) and pd.api.types.is_numeric_dtype(before):
        if (_infinite(converted) & ~_infinite(before)).any():
            raise ValueError("some numbers are outside the range of the new type")
    elif pd.api.types.is_integer_dtype(converted) and pd.api.types.is_float_dtype(before):
        change = (converted.astype(float) - before.astype(float)).abs().fillna(0)
        if (change >= 1).any():
            raise ValueError("some numbers are outside the range of the new type")
        if (change > 0).any():
            logger.warning(f"Column '{values.name}' has {int((change > 0).sum())} value(s) with decimals. "
                           f"Converting to {dtype} drops the decimals.")
    elif pd.api.types.is_integer_dtype(converted) and pd.api.types.is_integer_dtype(before):
        if (converted.dropna().astype(object) != before.dropna().astype(object)).any():
            raise ValueError("some numbers are outside the range of the new type")
    return converted


def _as_numbers(values: pd.Series) -> pd.Series:
    """Return a column's values as numbers if they are numbers or text, whatever its dtype."""
    if pd.api.types.is_numeric_dtype(values):
        return values
    values = values.astype(object)
    if all(isinstance(value, (str, Number)) for value in values.dropna()):
        return pd.to_numeric(values, errors='coerce')
    return values


def _infinite(values: pd.Series) -> np.ndarray:
    return np.isinf(values.astype('Float64').to_numpy(dtype=float, na_value=np.nan))


def _lengths(values: pd.Series) -> pd.Series:
    """Return the length of each text or list, and missing for anything else."""
    if not (isinstance(values.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(values)):
        return values.str.len()
    lengths = [len(value) if hasattr(value, '__len__') else np.nan for value in values]
    return pd.Series(lengths, index=values.index, dtype=float if np.nan in lengths else 'int64')


def _text_values(values: pd.Series) -> pd.Series:
    """
    Return the values that are text, indexed by their position in the column.

    They are Python strings, because pyarrow's regular expressions only know ASCII letters.
    """
    values = values.reset_index(drop=True).astype(object)
    return values[[isinstance(value, str) for value in values]]


def _is_mark(character: str) -> bool:
    """Check for a combining mark, such as an accent or an Indic vowel sign, but not an emoji's variation selector."""
    return unicodedata.category(character).startswith('M') and not '\ufe00' <= character <= '\ufe0f'


def _without_punctuation(text: str) -> str:
    """Keep letters, digits, underscores and spaces, and the combining marks that belong to them."""
    def marks(run):
        # \w doesn't match combining marks
        follows_letter = run.start() > 0 and not text[run.start() - 1].isspace()
        return ''.join(takewhile(_is_mark, run.group())) if follows_letter else ''
    return PUNCTUATION.sub('' if text.isascii() else marks, text)


def _with_text(values: pd.Series, text: pd.Series) -> pd.Series:
    """Return a column with its text replaced, given the new text by position."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        values = values.astype(object)
    values = values.copy()
    values.iloc[text.index] = text.to_numpy()
    return values


class DataPreprocessor(FeatureEngineeringBase):
    """
    Data preprocessing class for cleaning and preparing data.

    Provides comprehensive preprocessing capabilities including:
    - Missing value handling (8 strategies)
    - Outlier detection and handling
    - String/text preprocessing and cleaning
    - Data quality validation and reporting
    - Duplicate and constant column removal
    - Type conversions and data filtering

    All transformation methods support inplace=False by default to avoid
    unintended mutations. Set inplace=True to modify the internal dataframe.

    New in v2.2.0:
        - String preprocessing methods (clean_string_columns, handle_whitespace_variants)
        - Data validation methods (validate_data_quality, detect_infinite_values)
        - Missing value indicators (create_missing_indicators)
        - Enhanced error handling and logging across all methods
    """

    # Class constants for thresholds
    DESTRUCTIVE_OPERATION_THRESHOLD = 0.3  # Warn if >30% of data will be removed
    HIGH_CARDINALITY_THRESHOLD = 0.95      # Threshold for high cardinality detection

    def __init__(self, df: pd.DataFrame):
        """
        Initialize DataPreprocessor with a dataframe.

        Args:
            df: Input pandas DataFrame
        """
        super().__init__(df)
        self._operation_history: List[Dict[str, Any]] = []

    def _log_operation(self, method_name: str, parameters: Dict[str, Any],
                       rows_before: int, cols_before: int,
                       rows_after: int, cols_after: int,
                       additional_info: Optional[Dict[str, Any]] = None) -> None:
        """
        Log a preprocessing operation to the history.

        Args:
            method_name: Name of the method that was called
            parameters: Dictionary of parameters passed to the method
            rows_before: Number of rows before operation
            cols_before: Number of columns before operation
            rows_after: Number of rows after operation
            cols_after: Number of columns after operation
            additional_info: Optional dictionary with method-specific info
        """
        operation = {
            'timestamp': datetime.now().isoformat(),
            'method': method_name,
            'parameters': parameters,
            'shape_before': (rows_before, cols_before),
            'shape_after': (rows_after, cols_after),
            'rows_changed': rows_after - rows_before,
            'cols_changed': cols_after - cols_before,
        }

        if additional_info:
            operation['details'] = additional_info

        self._operation_history.append(operation)
        logger.debug(f"Logged operation: {method_name}")

    def handle_missing_values(self, strategy: str = 'drop',
                               columns: Optional[List[str]] = None,
                               fill_value: Any = None,
                               method: Optional[str] = None,
                               inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Handle missing values using various strategies.

        Args:
            strategy: Strategy to use ('drop', 'fill_value', 'mean', 'median',
                     'mode', 'forward_fill', 'backward_fill', 'interpolate')
            columns: List of columns to process. If None, processes all columns.
            fill_value: Value to fill when strategy='fill_value', or a dictionary of
                values by column
            method: Interpolation method when strategy='interpolate'
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            Modified DataFrame if inplace=False, else self for chaining

        Raises:
            ValueError: If invalid strategy or missing required parameters

        Examples:
            >>> preprocessor = DataPreprocessor(df)
            >>> # Fill numeric columns with mean
            >>> df_clean = preprocessor.handle_missing_values(strategy='mean')
            >>>
            >>> # Method chaining with inplace=True
            >>> preprocessor.handle_missing_values(strategy='mean', inplace=True)\
            ...            .remove_duplicates(inplace=True)
            >>>
            >>> # Fill specific columns with a value
            >>> df_clean = preprocessor.handle_missing_values(
            ...     strategy='fill_value',
            ...     columns=['age', 'income'],
            ...     fill_value=0
            ... )
        """
        valid_strategies = ['drop', 'fill_value', 'mean', 'median', 'mode',
                           'forward_fill', 'backward_fill', 'interpolate']
        if strategy not in valid_strategies:
            raise InvalidStrategyError(strategy, valid_strategies)

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        if columns is None:
            columns = df_result.columns.tolist()
        else:
            columns = validate_columns(df_result, columns)

        if not columns:
            logger.warning("No valid columns to process")
            return df_result if not inplace else self

        if strategy == 'drop':
            rows_before = len(df_result)
            df_result = df_result.dropna(subset=columns)
            rows_removed = rows_before - len(df_result)
            if rows_removed > rows_before * self.DESTRUCTIVE_OPERATION_THRESHOLD:
                logger.warning(
                    f"Dropping missing values removed {rows_removed} rows "
                    f"({rows_removed/rows_before*100:.1f}% of data). "
                    f"Consider using an imputation strategy instead."
                )
            elif rows_removed > 0:
                logger.info(f"Dropped {rows_removed} rows with missing values ({rows_removed/rows_before*100:.1f}%)")

        elif strategy == 'fill_value':
            if fill_value is None:
                raise ValueError("fill_value must be provided when using 'fill_value' strategy")
            for col in columns:
                if not isinstance(df_result[col].dtype, pd.CategoricalDtype) or not df_result[col].isna().any():
                    continue
                value = fill_value
                if isinstance(fill_value, (dict, pd.Series)):  # one value per column
                    if col not in fill_value:
                        continue
                    value = fill_value[col]
                if value not in df_result[col].cat.categories:
                    df_result[col] = df_result[col].cat.add_categories([value])
            df_result[columns] = df_result[columns].fillna(fill_value)

        elif strategy == 'mean':
            numeric_cols = get_numeric_columns(df_result, columns)
            if len(numeric_cols) == 0:
                logger.warning("No numeric columns found for mean strategy")
            else:
                means = df_result[numeric_cols].mean()  # Pre-compute once
                _fill_numbers(df_result, means)

        elif strategy == 'median':
            numeric_cols = get_numeric_columns(df_result, columns)
            if len(numeric_cols) == 0:
                logger.warning("No numeric columns found for median strategy")
            else:
                medians = df_result[numeric_cols].median()  # Pre-compute once
                _fill_numbers(df_result, medians)

        elif strategy == 'mode':
            for col in columns:
                mode_val = df_result[col].mode()
                if len(mode_val) > 0:
                    if len(mode_val) > 1:
                        logger.warning(f"Column '{col}' has {len(mode_val)} modes. Using first mode: {mode_val[0]}")
                    df_result[col] = df_result[col].fillna(mode_val[0])

        elif strategy == 'forward_fill':
            # Fixed: Use ffill() instead of deprecated fillna(method='ffill')
            df_result[columns] = df_result[columns].ffill()

        elif strategy == 'backward_fill':
            # Fixed: Use bfill() instead of deprecated fillna(method='bfill')
            df_result[columns] = df_result[columns].bfill()

        elif strategy == 'interpolate':
            numeric_cols = get_numeric_columns(df_result, columns)
            if len(numeric_cols) == 0:
                logger.warning("No numeric columns found for interpolate strategy")
            else:
                df_result[numeric_cols] = df_result[numeric_cols].interpolate(method=method or 'linear')

        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='handle_missing_values',
                parameters={'strategy': strategy, 'columns': columns, 'fill_value': fill_value, 'method': method},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result

    def remove_duplicates(self, subset: Optional[List[str]] = None,
                          keep: str = 'first',
                          inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Remove duplicate rows.

        Args:
            subset: Column or columns to consider for identifying duplicates. If None
                or empty, all columns are considered. If one of them
                doesn't exist, no rows are removed and a warning is logged,
                because the remaining columns could match rows that aren't duplicates.
            keep: Which duplicates to keep ('first', 'last', False)
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame without duplicates
        """
        if keep not in ['first', 'last', False]:
            raise ValueError("keep must be 'first', 'last', or False")

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        if isinstance(subset, str):
            subset = [subset]
        subset = subset or None
        if subset is not None:
            if len(validate_columns(df_result, subset)) < len(subset):
                logger.warning("No duplicates were removed, because the subset has columns that don't exist")
                return self if inplace else df_result

        rows_before_drop = len(df_result)
        counted = countable(df_result)
        if counted is df_result:
            df_result = df_result.drop_duplicates(subset=subset, keep=keep)
        else:  # some columns hold lists, which pandas can't compare
            df_result = df_result[~counted.duplicated(subset=subset, keep=keep)]
        rows_removed = rows_before_drop - len(df_result)

        if rows_removed > 0:
            logger.info(f"Removed {rows_removed} duplicate rows ({rows_removed/rows_before_drop*100:.1f}%)")
        else:
            logger.info("No duplicate rows found")

        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='remove_duplicates',
                parameters={'subset': subset, 'keep': keep},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after,
                additional_info={'rows_removed': rows_removed}
            )
            self.df = df_result
            return self
        return df_result

    def handle_outliers(self, columns: List[str],
                        method: str = 'iqr',
                        action: str = 'remove',
                        multiplier: float = 1.5,
                        threshold: float = 3.0,
                        replace_with: str = 'median',
                        inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Handle outliers using various methods.

        Args:
            columns: List of columns to process
            method: Detection method ('iqr' or 'zscore')
            action: Action to take ('remove', 'cap', or 'replace')
            multiplier: IQR multiplier for IQR method
            threshold: Z-score threshold for zscore method
            replace_with: Value to use when action='replace' ('median', 'mean', or 'nan').
                The mean is that of the values that aren't outliers.
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with outliers handled. With method='iqr', a column whose
            quartiles are equal is left unchanged and a warning is logged.

        Raises:
            ValueError: If invalid method, action, or replace_with value
        """
        if method not in ['iqr', 'zscore']:
            raise InvalidMethodError(method, ['iqr', 'zscore'])
        if action not in ['remove', 'cap', 'replace']:
            raise InvalidMethodError(action, ['remove', 'cap', 'replace'])
        if replace_with not in ['median', 'mean', 'nan']:
            raise ValidationError(f"replace_with must be 'median', 'mean', or 'nan', got '{replace_with}'")
        if multiplier <= 0:
            raise ValueError("multiplier must be positive")
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        if not isinstance(columns, list):
            raise TypeError("columns must be a list")

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        # Validate columns are numeric
        columns = validate_numeric_columns(df_result, columns)
        if not columns:
            logger.warning("No valid numeric columns to process")
            return df_result if not inplace else self

        # Create temporary DataAnalyzer for outlier detection
        analyzer = DataAnalyzer(df_result)

        # Accumulate rows to remove (for 'remove' action)
        rows_to_remove = np.zeros(len(df_result), dtype=bool)

        for col in columns:

            # Use DataAnalyzer's detection methods (return Dict[str, pd.Series])
            if method == 'iqr':
                outlier_dict = analyzer.detect_outliers_iqr([col], multiplier=multiplier)
                if col not in outlier_dict:
                    # No outliers detected or column skipped (e.g., constant values)
                    logger.info(f"No outliers detected in column '{col}'")
                    continue
                outlier_mask = outlier_dict[col]
                # Calculate bounds for capping
                Q1 = df_result[col].quantile(0.25)
                Q3 = df_result[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - multiplier * IQR
                upper_bound = Q3 + multiplier * IQR

            elif method == 'zscore':
                outlier_dict = analyzer.detect_outliers_zscore([col], threshold=threshold)
                if col not in outlier_dict:
                    # No outliers detected or column skipped (e.g., zero std)
                    logger.info(f"No outliers detected in column '{col}'")
                    continue
                outlier_mask = outlier_dict[col]

            # Log outlier detection
            outlier_count = outlier_mask.sum()
            outlier_pct = outlier_count / len(df_result) * 100
            logger.info(f"Detected {outlier_count} outliers in '{col}' ({outlier_pct:.1f}%) using {method} method")

            if action == 'remove':
                # Accumulate rows to remove, by position because index labels can repeat (apply once at end)
                rows_to_remove |= outlier_mask.fillna(False).to_numpy(dtype=bool)
                # Warn if removing too many rows
                if outlier_count > len(df_result) * self.DESTRUCTIVE_OPERATION_THRESHOLD:
                    logger.warning(f"Outliers in '{col}' represent {outlier_pct:.1f}% of data. "
                                 f"Consider using action='cap' or 'replace' instead.")

            elif action == 'cap':
                # Cap bounds are always float; upcast integer columns first so
                # the assignment below doesn't raise (pandas >= 3.0 no longer
                # silently upcasts int64 columns on a float .loc assignment).
                if pd.api.types.is_integer_dtype(df_result[col]):
                    df_result[col] = df_result[col].astype(float)

                if method == 'iqr':
                    df_result.loc[df_result[col] < lower_bound, col] = lower_bound
                    df_result.loc[df_result[col] > upper_bound, col] = upper_bound
                else:  # zscore method
                    # Cap at mean ± threshold * std
                    finite = df_result[col].mask(is_infinite(df_result[col]))
                    mean_val, std_val = finite.mean(), finite.std()
                    lower_cap = mean_val - threshold * std_val
                    upper_cap = mean_val + threshold * std_val
                    df_result.loc[df_result[col] < lower_cap, col] = lower_cap
                    df_result.loc[df_result[col] > upper_cap, col] = upper_cap
                    logger.info(f"Capped outliers in '{col}' using z-score method (threshold={threshold})")

            elif action == 'replace':
                # Replacement values (median/mean) are always float, and 'nan'
                # requires float too; upcast integer columns first so the
                # assignment below doesn't raise (pandas >= 3.0 no longer
                # silently upcasts int64 columns on a float .loc assignment).
                if pd.api.types.is_integer_dtype(df_result[col]):
                    df_result[col] = df_result[col].astype(float)

                if replace_with == 'median':
                    df_result.loc[outlier_mask, col] = df_result[col].median()
                elif replace_with == 'mean':
                    df_result.loc[outlier_mask, col] = df_result.loc[~outlier_mask, col].mean()
                elif replace_with == 'nan':
                    df_result.loc[outlier_mask, col] = np.nan

        # Apply row removal once at end (if action='remove')
        if action == 'remove' and rows_to_remove.any():
            df_result = df_result[~rows_to_remove]

        if inplace:
            df_result = df_result.reset_index(drop=True)
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='handle_outliers',
                parameters={'columns': columns, 'method': method, 'action': action,
                           'multiplier': multiplier, 'threshold': threshold, 'replace_with': replace_with},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result.reset_index(drop=True)

    def convert_dtypes(self, dtype_map: Dict[str, str], inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Convert column data types.

        Args:
            dtype_map: Dictionary mapping column names to target dtypes. Converting
                decimals to integers drops the decimals, with a warning.
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with converted dtypes

        Raises:
            ValidationError: If a column can't be converted, a number doesn't fit the
                new type, or text or missing values would become True or False.
                No column is changed.
        """
        if not isinstance(dtype_map, dict):
            raise TypeError("dtype_map must be a dictionary")

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        # Validate columns exist
        valid_cols = validate_columns(df_result, list(dtype_map.keys()))

        converted = {}
        for col in valid_cols:
            dtype = dtype_map[col]
            try:
                if dtype == 'datetime':
                    converted[col] = pd.to_datetime(df_result[col])
                else:
                    converted[col] = _convert(df_result[col], dtype)
            except Exception as e:
                raise ValidationError(f"Could not convert column '{col}' to {dtype}: {e}") from e

        for col, values in converted.items():
            df_result[col] = values

        # Fixed: Update self.df when inplace=True
        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='convert_dtypes',
                parameters={'dtype_map': dtype_map},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result

    def clip_values(self, column: str, lower: Optional[float] = None,
                    upper: Optional[float] = None,
                    inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Clip values in a column to specified range.

        Args:
            column: Column name to clip
            lower: Lower bound (None for no lower bound)
            upper: Upper bound (None for no upper bound)
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with clipped values
        """
        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        # Validate column exists and is numeric
        valid_cols = validate_numeric_columns(df_result, [column])
        if not valid_cols:
            return df_result if not inplace else self

        # Validate lower < upper
        if lower is not None and upper is not None and lower >= upper:
            raise ValueError(f"lower bound ({lower}) must be less than upper bound ({upper})")

        values = df_result[column]
        if pd.api.types.is_integer_dtype(values) and pd.api.types.is_extension_array_dtype(values.dtype) \
                and any(bound is not None and bound % 1 != 0 for bound in (lower, upper)):
            values = values.astype('Float64')  # nullable integers can't hold a fractional bound
        df_result[column] = values.clip(lower=lower, upper=upper)
        logger.info(f"Clipped '{column}' to range [{lower}, {upper}]")

        # Fixed: Update self.df when inplace=True
        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='clip_values',
                parameters={'column': column, 'lower': lower, 'upper': upper},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result

    def remove_constant_columns(self, inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Remove columns with constant values.

        Args:
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame without constant columns
        """
        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        # dropna=True (pandas default): a column with a single non-null value
        # (e.g. [5, 5, NaN]) is treated as constant regardless of missingness.
        # Keep this in sync with the constant_columns check in
        # validate_data_quality() below so both methods agree on what counts
        # as "constant".
        # Without rows, nothing is known about any column.
        constant_cols = [col for col in df_result.columns if len(df_result) and countable(df_result[col]).nunique() <= 1]

        if constant_cols:
            logger.info(f"Removing {len(constant_cols)} constant columns: {constant_cols}")
            df_result = df_result.drop(columns=constant_cols)

        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='remove_constant_columns',
                parameters={},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after,
                additional_info={'columns_dropped': constant_cols}
            )
            self.df = df_result
            return self
        return df_result

    def remove_high_cardinality_columns(self, threshold: float = 0.95,
                                         inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Remove columns with very high cardinality, such as identifiers.

        Decimal numbers are kept, because almost every measurement is distinct.

        Args:
            threshold: Cardinality ratio threshold (unique/total)
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame without high cardinality columns

        Raises:
            ValueError: If threshold not in (0, 1]
        """
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in range (0, 1]")

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        high_card_cols = []
        for col in df_result.columns:
            if len(df_result) > 0 and not has_decimals(df_result[col]):
                cardinality_ratio = countable(df_result[col]).nunique() / len(df_result)
                if cardinality_ratio >= threshold:
                    high_card_cols.append(col)

        if high_card_cols:
            logger.info(f"Removing {len(high_card_cols)} high cardinality columns: {high_card_cols}")
            df_result = df_result.drop(columns=high_card_cols)

        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='remove_high_cardinality_columns',
                parameters={'threshold': threshold},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after,
                additional_info={'columns_dropped': high_card_cols}
            )
            self.df = df_result
            return self
        return df_result

    def filter_rows(self, condition: Union[pd.Series, Callable],
                    inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Filter rows based on a condition.

        Args:
            condition: Boolean mask or callable that takes DataFrame and returns mask
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            Filtered DataFrame
        """
        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        try:
            if callable(condition):
                mask = condition(df_result)
            else:
                mask = condition

            if not isinstance(mask, pd.Series):
                raise TypeError("Condition must evaluate to a boolean Series")
            if not pd.api.types.is_bool_dtype(mask) and value_kind(mask) not in ('boolean', 'empty'):
                raise TypeError(f"Condition must evaluate to a boolean Series, got {mask.dtype}")

            df_result = df_result[mask]
        except Exception as e:
            logger.error(f"Error applying filter: {e}")
            raise

        if inplace:
            df_result = df_result.reset_index(drop=True)
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='filter_rows',
                parameters={'condition': 'custom_condition'},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result.reset_index(drop=True)

    def drop_columns(self, columns: List[str], inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Drop specified columns.

        Args:
            columns: List of column names to drop
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame without specified columns
        """
        if not isinstance(columns, list):
            raise TypeError("columns must be a list")

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        # Validate columns exist
        existing_cols = validate_columns(df_result, columns)

        if existing_cols:
            df_result = df_result.drop(columns=existing_cols)

        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='drop_columns',
                parameters={'columns': columns},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after,
                additional_info={'columns_dropped': existing_cols}
            )
            self.df = df_result
            return self
        return df_result

    def rename_columns(self, rename_map: Dict[str, str], inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Rename columns.

        Args:
            rename_map: Dictionary mapping old names to new names
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with renamed columns

        Raises:
            ValidationError: If two columns would get the same name
        """
        if not isinstance(rename_map, dict):
            raise TypeError("rename_map must be a dictionary")

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        validate_columns(df_result, list(rename_map))  # warns about unknown names
        new_names = pd.Index([rename_map.get(col, col) for col in df_result.columns])
        repeated = list(new_names[new_names.duplicated()].unique())
        if repeated and df_result.columns.is_unique:
            raise ValidationError(f"Renaming would give several columns the same name: {repeated}")
        df_result = df_result.rename(columns=rename_map)

        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='rename_columns',
                parameters={'rename_map': rename_map},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result

    def reorder_columns(self, column_order: List[str], inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Reorder columns.

        Args:
            column_order: Desired column order (columns not listed will be appended)
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with reordered columns
        """
        if not isinstance(column_order, list):
            raise TypeError("column_order must be a list")

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        # Validate columns exist
        column_order = list(dict.fromkeys(validate_columns(df_result, column_order)))

        other_cols = [col for col in df_result.columns if col not in column_order]
        final_order = column_order + other_cols

        df_result = df_result[final_order]

        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='reorder_columns',
                parameters={'column_order': column_order},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result

    def apply_custom_function(self, column: str, func: Callable,
                               new_column: Optional[str] = None,
                               inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Apply a custom function to a column.

        Args:
            column: Column to apply function to
            func: Function to apply (must be callable)
            new_column: Name for new column (None to replace original)
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with function applied

        Raises:
            TypeError: If func is not callable
        """
        if not callable(func):
            raise TypeError("func must be callable")

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        # Validate column exists
        valid_cols = validate_columns(df_result, [column])
        if not valid_cols:
            return df_result if not inplace else self

        target_col = column if new_column is None else new_column
        try:
            df_result[target_col] = df_result[column].apply(func)
        except Exception as e:
            logger.error(f"Error applying function to column '{column}': {e}")
            raise

        # Fixed: Update self.df when inplace=True
        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='apply_custom_function',
                parameters={'column': column, 'func': getattr(func, '__name__', repr(func)),
                           'new_column': new_column},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result

    def reset_index_clean(self, inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Reset index and drop the old index.

        Args:
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with reset index
        """
        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        df_result = df_result.reset_index(drop=True)

        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='reset_index_clean',
                parameters={},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result

    def sample_data(self, n: Optional[int] = None, frac: Optional[float] = None,
                    random_state: Optional[int] = None,
                    inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Sample data from the dataframe.

        Args:
            n: Number of samples (mutually exclusive with frac)
            frac: Fraction of samples (mutually exclusive with n)
            random_state: Random seed for reproducibility
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            Sampled DataFrame

        Raises:
            ValueError: If both n and frac are specified, or neither
        """
        if n is not None and frac is not None:
            raise ValueError("Cannot specify both n and frac")
        if n is None and frac is None:
            raise ValueError("Specify n or frac")
        if n is not None and n <= 0:
            raise ValueError("n must be positive")
        if frac is not None and not 0 < frac <= 1:
            raise ValueError("frac must be in range (0, 1]")

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        # Validate n <= len(df)
        if n is not None and n > len(df_result):
            raise ValidationError(f"Cannot sample {n} rows from DataFrame with {len(df_result)} rows. "
                                f"Use n <= {len(df_result)} or use frac parameter instead.")

        df_result = df_result.sample(n=n, frac=frac, random_state=random_state)
        logger.info(f"Sampled {len(df_result)} rows from DataFrame")

        if inplace:
            df_result = df_result.reset_index(drop=True)
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='sample_data',
                parameters={'n': n, 'frac': frac, 'random_state': random_state},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result.reset_index(drop=True)

    # ==================== String/Text Preprocessing ====================

    def clean_string_columns(self, columns: List[str],
                             operations: Optional[List[str]] = None,
                             inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Clean string columns with common operations. Values that aren't text are kept.

        Args:
            columns: String columns to clean
            operations: List of operations to apply. Defaults to ['strip', 'lower']
                if not provided:
                - 'strip': Remove leading/trailing whitespace
                - 'lower': Convert to lowercase
                - 'upper': Convert to uppercase
                - 'title': Title case
                - 'remove_punctuation': Remove punctuation
                - 'remove_digits': Remove numeric characters
                - 'remove_extra_spaces': Collapse multiple spaces
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with cleaned strings

        Raises:
            TypeError: If columns or operations is not a list
            InvalidMethodError: If invalid operation specified

        Example:
            >>> preprocessor.clean_string_columns(['name', 'city'], ['strip', 'lower'])
        """
        if not isinstance(columns, list):
            raise TypeError("columns must be a list")
        if operations is None:
            operations = ['strip', 'lower']
        if not isinstance(operations, list):
            raise TypeError("operations must be a list")

        valid_ops = ['strip', 'lower', 'upper', 'title',
                     'remove_punctuation', 'remove_digits', 'remove_extra_spaces']
        invalid_ops = [op for op in operations if op not in valid_ops]
        if invalid_ops:
            raise InvalidMethodError(f"Invalid operations: {invalid_ops}", valid_ops)

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        # Validate columns are string type
        columns = get_string_columns(df_result, columns)
        if not columns:
            logger.warning("No valid string columns to process")
            return df_result if not inplace else self

        for col in columns:

            text = _text_values(df_result[col])
            if text.empty:
                continue
            # Apply operations in order
            for op in operations:
                if op == 'strip':
                    text = text.str.strip()
                elif op == 'lower':
                    text = text.str.lower()
                elif op == 'upper':
                    text = text.str.upper()
                elif op == 'title':
                    text = text.str.title()
                elif op == 'remove_punctuation':
                    text = text.map(_without_punctuation)
                elif op == 'remove_digits':
                    text = text.str.replace(r'\d+', '', regex=True)
                elif op == 'remove_extra_spaces':
                    text = text.str.replace(r'\s+', ' ', regex=True)

            df_result[col] = _with_text(df_result[col], text)
            logger.info(f"Applied {len(operations)} string operations to column '{col}'")

        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='clean_string_columns',
                parameters={'columns': columns, 'operations': operations},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result

    def handle_whitespace_variants(self, columns: List[str],
                                    inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Standardize whitespace variants in categorical columns.

        Handles cases like 'New York', ' New York', 'New York ', '  New York  '
        All become 'New York'

        Args:
            columns: Columns to standardize
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with standardized strings

        Example:
            >>> preprocessor.handle_whitespace_variants(['city', 'category'])
        """
        if not isinstance(columns, list):
            raise TypeError("columns must be a list")

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        # Validate columns are string type
        columns = get_string_columns(df_result, columns)
        if not columns:
            logger.warning("No valid string columns to process")
            return df_result if not inplace else self

        for col in columns:

            before_unique = countable(df_result[col]).nunique()
            text = _text_values(df_result[col])
            if text.empty:
                continue
            df_result[col] = _with_text(df_result[col], text.str.strip().str.replace(r'\s+', ' ', regex=True))
            after_unique = countable(df_result[col]).nunique()

            if before_unique != after_unique:
                logger.info(f"Standardized '{col}': {before_unique} -> {after_unique} unique values")

        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='handle_whitespace_variants',
                parameters={'columns': columns},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result

    def extract_string_length(self, columns: List[str],
                              suffix: str = '_length',
                              inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Create length features from string columns.

        Args:
            columns: String columns to measure
            suffix: Suffix for length column names
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with added length columns

        Example:
            >>> preprocessor.extract_string_length(['name', 'description'])
            # Creates 'name_length' and 'description_length' columns
        """
        if not isinstance(columns, list):
            raise TypeError("columns must be a list")

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        # Validate columns are string type
        columns = get_string_columns(df_result, columns)
        if not columns:
            logger.warning("No valid string columns to process")
            return df_result if not inplace else self

        for col in columns:

            new_col = f"{col}{suffix}"
            df_result[new_col] = _lengths(df_result[col]).array  # by position, as index labels can repeat
            logger.info(f"Created length feature '{new_col}'")

        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='extract_string_length',
                parameters={'columns': columns, 'suffix': suffix},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result

    # ==================== Data Validation Methods ====================

    def validate_data_quality(self) -> Dict[str, Any]:
        """
        Comprehensive data quality validation report.

        Returns:
            Dictionary with validation results:
                - shape: DataFrame dimensions
                - missing_values: Columns with missing data
                - duplicate_rows: Count of duplicates
                - constant_columns: Columns with single value
                - high_cardinality_columns: Columns with >95% unique values, except decimal numbers
                - infinite_values: Columns with inf/-inf values
                - issues_found: List of detected issues

        Example:
            >>> quality = preprocessor.validate_data_quality()
            >>> print(quality['issues_found'])
        """
        validation = {
            'shape': self.df.shape,
            'missing_values': {},
            'duplicate_rows': 0,
            'constant_columns': [],
            'high_cardinality_columns': [],
            'infinite_values': {},
            'issues_found': []
        }

        # Missing values
        missing = self.df.isnull().sum()
        validation['missing_values'] = {
            col: int(count) for col, count in missing.items() if count > 0
        }
        if validation['missing_values']:
            validation['issues_found'].append(
                f"{len(validation['missing_values'])} columns have missing values"
            )

        # Duplicates
        validation['duplicate_rows'] = int(countable(self.df).duplicated().sum())
        if validation['duplicate_rows'] > 0:
            validation['issues_found'].append(
                f"{validation['duplicate_rows']} duplicate rows found"
            )

        # Constant columns
        # dropna=True (pandas default) to match remove_constant_columns(): a
        # column with a single non-null value (e.g. [5, 5, NaN]) is still
        # considered constant regardless of missingness, so the two methods
        # agree on what gets flagged/dropped.
        validation['constant_columns'] = [
            col for col in self.df.columns
            if len(self.df) and countable(self.df[col]).nunique() <= 1
        ]
        if validation['constant_columns']:
            validation['issues_found'].append(
                f"{len(validation['constant_columns'])} constant columns found"
            )

        # High cardinality columns
        for col in self.df.columns:
            if len(self.df) <= 10 or has_decimals(self.df[col]):
                continue
            if countable(self.df[col]).nunique() / len(self.df) > self.HIGH_CARDINALITY_THRESHOLD:
                validation['high_cardinality_columns'].append(col)
        if validation['high_cardinality_columns']:
            validation['issues_found'].append(
                f"{len(validation['high_cardinality_columns'])} high cardinality columns (>95% unique)"
            )

        # Infinite values
        numeric_cols = get_numeric_columns(self.df)
        for col in numeric_cols:
            inf_count = np.isinf(self.df[col]).sum()
            if inf_count > 0:
                validation['infinite_values'][col] = int(inf_count)
        if validation['infinite_values']:
            validation['issues_found'].append(
                f"{len(validation['infinite_values'])} columns have infinite values"
            )

        if not validation['issues_found']:
            validation['issues_found'].append("No major data quality issues detected")

        logger.info(f"Data quality validation complete: {len(validation['issues_found'])} findings")
        return validation

    def detect_infinite_values(self, columns: Optional[List[str]] = None) -> Dict[str, int]:
        """
        Detect infinite values (np.inf, -np.inf) in numeric columns.

        Args:
            columns: Specific columns to check (None = all numeric columns)

        Returns:
            Dictionary mapping column names to count of infinite values

        Example:
            >>> inf_counts = preprocessor.detect_infinite_values()
            >>> print(inf_counts)
        """
        if columns is None:
            columns = get_numeric_columns(self.df)
        else:
            if not isinstance(columns, list):
                raise TypeError("columns must be a list")
            # Validate columns are numeric
            columns = validate_numeric_columns(self.df, columns)

        infinite_counts = {}
        for col in columns:

            inf_count = np.isinf(self.df[col]).sum()
            if inf_count > 0:
                infinite_counts[col] = int(inf_count)
                logger.info(f"Column '{col}' has {inf_count} infinite values")

        if not infinite_counts:
            logger.info("No infinite values detected")

        return infinite_counts

    def create_missing_indicators(self, columns: List[str],
                                   suffix: str = '_was_missing',
                                   inplace: bool = False) -> Union[pd.DataFrame, 'DataPreprocessor']:
        """
        Create binary indicator columns for missing values.

        Args:
            columns: Columns to create indicators for
            suffix: Suffix for indicator column names
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with added indicator columns (0/1)

        Example:
            >>> preprocessor.create_missing_indicators(['age', 'income'])
            # Creates 'age_was_missing' and 'income_was_missing' columns
        """
        if not isinstance(columns, list):
            raise TypeError("columns must be a list")

        # Capture shape before operation
        rows_before, cols_before = self.df.shape

        df_result = self.df if inplace else self.df.copy()

        # Validate columns exist
        columns = validate_columns(df_result, columns)
        if not columns:
            logger.warning("No valid columns to process")
            return df_result if not inplace else self

        for col in columns:

            new_col = f"{col}{suffix}"
            df_result[new_col] = df_result[col].isnull().astype(int)

            missing_count = df_result[new_col].sum()
            if missing_count > 0:
                logger.info(f"Created indicator '{new_col}' ({missing_count} missing values)")
            else:
                logger.info(f"Created indicator '{new_col}' (no missing values)")

        if inplace:
            rows_after, cols_after = df_result.shape
            self._log_operation(
                method_name='create_missing_indicators',
                parameters={'columns': columns, 'suffix': suffix},
                rows_before=rows_before,
                cols_before=cols_before,
                rows_after=rows_after,
                cols_after=cols_after
            )
            self.df = df_result
            return self
        return df_result

    # ==================== Operation History & Summary ====================

    def get_preprocessing_summary(self) -> str:
        """
        Get a formatted summary of all preprocessing operations.

        Returns a visually organized summary with:
        - Overview section showing total impact
        - Timeline visualization of all operations
        - Shape changes shown with arrows

        Returns:
            Formatted string summary of preprocessing history

        Example:
            >>> summary = preprocessor.get_preprocessing_summary()
            >>> print(summary)
        """
        if not self._operation_history:
            return "No preprocessing operations have been performed yet."

        total_ops = len(self._operation_history)
        initial_shape = self._operation_history[0]['shape_before']
        final_shape = self._operation_history[-1]['shape_after']
        total_rows_changed = final_shape[0] - initial_shape[0]
        total_cols_changed = final_shape[1] - initial_shape[1]

        # Calculate percentages
        rows_pct = abs(total_rows_changed) / initial_shape[0] * 100 if initial_shape[0] > 0 else 0
        cols_pct = abs(total_cols_changed) / initial_shape[1] * 100 if initial_shape[1] > 0 else 0

        lines = []

        # Header
        lines.append("=" * 80)
        lines.append("                      PREPROCESSING PIPELINE SUMMARY")
        lines.append("=" * 80)
        lines.append("")

        # Overview section
        lines.append("OVERVIEW")
        lines.append(f"  Operations:     {total_ops}")
        lines.append(f"  Initial Shape:  {initial_shape[0]:,} rows x {initial_shape[1]} columns")
        lines.append(f"  Final Shape:    {final_shape[0]:,} rows x {final_shape[1]} columns")

        # Data change summary
        data_changes = []
        if total_rows_changed != 0:
            direction = "removed" if total_rows_changed < 0 else "added"
            data_changes.append(f"{abs(total_rows_changed):,} rows {direction} ({rows_pct:.1f}%)")
        if total_cols_changed != 0:
            direction = "removed" if total_cols_changed < 0 else "added"
            data_changes.append(f"{abs(total_cols_changed)} columns {direction} ({cols_pct:.1f}%)")

        if data_changes:
            lines.append(f"  Data Changed:   {', '.join(data_changes)}")
        else:
            lines.append("  Data Changed:   No net change in shape")

        lines.append("")
        lines.append("-" * 80)
        lines.append("")

        # Timeline section
        lines.append("TIMELINE")
        lines.append("")

        for i, op in enumerate(self._operation_history, 1):
            is_first = i == 1
            is_last = i == total_ops

            # Determine tree character
            if total_ops == 1:
                tree_char = "---"
            elif is_first:
                tree_char = "+-"
            elif is_last:
                tree_char = "`-"
            else:
                tree_char = "|-"

            # Operation header
            lines.append(f"  {tree_char} Operation {i}: {op['method']}")

            # Continuation character
            cont_char = "  " if is_last else "| "

            # Shape change with arrow
            shape_before = op['shape_before']
            shape_after = op['shape_after']
            rows_diff = shape_after[0] - shape_before[0]
            cols_diff = shape_after[1] - shape_before[1]

            shape_line = f"     {cont_char} {shape_before[0]:,} x {shape_before[1]}  --->  {shape_after[0]:,} x {shape_after[1]}"

            # Add change indicators
            changes = []
            if rows_diff != 0:
                changes.append(f"{rows_diff:+,} rows")
            if cols_diff != 0:
                changes.append(f"{cols_diff:+} cols")

            if changes:
                shape_line += f"  ({', '.join(changes)})"

            lines.append(shape_line)

            # Parameters (condensed)
            if op['parameters']:
                param_parts = []
                for key, value in op['parameters'].items():
                    if value is not None:
                        if isinstance(value, list):
                            if len(value) <= 3:
                                val_str = str(value)
                            else:
                                val_str = f"[{len(value)} items]"
                        else:
                            val_str = str(value)
                        param_parts.append(f"{key}={val_str}")

                if param_parts:
                    params_str = ", ".join(param_parts[:3])
                    if len(param_parts) > 3:
                        params_str += f", +{len(param_parts) - 3} more"
                    lines.append(f"     {cont_char} Params: {params_str}")

            # Add details if significant
            if 'details' in op:
                for key, value in list(op['details'].items())[:2]:
                    lines.append(f"     {cont_char} {key}: {value}")

            lines.append(f"     {cont_char}")

        lines.append("")
        lines.append("=" * 80)

        return "\n".join(lines)

    def export_summary(self, filepath: str, format: str = 'markdown') -> None:
        """
        Export preprocessing summary to a file.

        Args:
            filepath: Path to save the summary file
            format: Export format ('text', 'markdown', or 'json')

        Raises:
            ValueError: If invalid format specified
            ValidationError: If no operations to export

        Example:
            >>> preprocessor.export_summary('preprocessing_report.md', format='markdown')
        """
        valid_formats = ['text', 'markdown', 'json']
        if format not in valid_formats:
            raise ValueError(f"format must be one of {valid_formats}, got '{format}'")

        if not self._operation_history:
            raise ValidationError("No preprocessing operations to export")

        if format == 'json':
            summary = json.dumps(to_json_types({
                'operations': self._operation_history,
                'summary': {
                    'total_operations': len(self._operation_history),
                    'initial_shape': self._operation_history[0]['shape_before'],
                    'final_shape': self._operation_history[-1]['shape_after'],
                }
            }), indent=2)
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(summary)
            logger.info(f"Exported preprocessing summary to {filepath} (JSON format)")

        elif format == 'markdown':
            lines = ["# Preprocessing Summary\n"]
            lines.append(f"**Total Operations:** {len(self._operation_history)}\n")
            lines.append(f"**Initial Shape:** {self._operation_history[0]['shape_before']}\n")
            lines.append(f"**Final Shape:** {self._operation_history[-1]['shape_after']}\n")
            lines.append("\n## Operations\n")

            for i, op in enumerate(self._operation_history, 1):
                lines.append(f"### {i}. {op['method']}\n")
                lines.append(f"- **Timestamp:** {op['timestamp']}")
                lines.append(f"- **Shape:** {op['shape_before']} → {op['shape_after']}")
                lines.append(f"- **Rows changed:** {op['rows_changed']:+d}")
                lines.append(f"- **Columns changed:** {op['cols_changed']:+d}")

                if op['parameters']:
                    lines.append("- **Parameters:**")
                    for key, value in op['parameters'].items():
                        if value is not None:
                            lines.append(f"  - `{key}`: {value}")

                if 'details' in op:
                    lines.append("- **Details:**")
                    for key, value in op['details'].items():
                        lines.append(f"  - {key}: {value}")

                lines.append("")  # Blank line

            with open(filepath, 'w', encoding='utf-8') as f:
                f.write('\n'.join(lines))
            logger.info(f"Exported preprocessing summary to {filepath} (Markdown format)")

        else:  # text format
            summary_text = self.get_preprocessing_summary()
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(summary_text)
            logger.info(f"Exported preprocessing summary to {filepath} (text format)")
