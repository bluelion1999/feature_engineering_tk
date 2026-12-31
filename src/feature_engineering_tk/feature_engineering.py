import copy
import logging
from functools import reduce
from itertools import combinations
from operator import mul
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type, Union

import joblib
import numpy as np
import pandas as pd

from ._columns import holds_numbers, is_boolean, is_date, is_extension, is_integer, is_numeric, require_floats
from ._encoders import (
    ObjectOrdinalEncoder,
    TextLabelEncoder,
    TextOneHotEncoder,
    _as_number,
    _as_objects,
    _as_text,
)
from ._operations import DATETIME_PARTS, SCALERS, aggregation_name, datetime_features
from .base import FeatureEngineeringBase
from .constants import BIN_LABELS, BINNING_STRATEGIES, HIGH_CARDINALITY_COUNT, POLYNOMIAL_DEGREE, RATIO_EPSILON
from .exceptions import (
    ConstantColumnError,
    DataTypeError,
    EmptyDataFrameError,
    InvalidMethodError,
    TransformerNotFittedError,
    ValidationError,
)
from .transformers import ColumnFunction, Log, Power, Scale, Sqrt
from .utils import (
    require_finite,
    require_list,
    require_single_values,
    validate_columns,
    validate_numeric_columns,
    warn_about_4_0,
)

# Configure logging
if TYPE_CHECKING:
    from .pipeline import FeaturePipeline

logger = logging.getLogger(__name__)


def _without_overflow(df: pd.DataFrame, columns: List[str]) -> List[pd.Series]:
    """
    Return the columns in types that can hold their product.

    Integers wrap around when a result doesn't fit. Integer columns are returned
    as 64-bit integers if their product fits, and as floats if it doesn't. List a
    column more than once to allow for its powers.
    """
    whole = [is_integer(df[col]) for col in columns]
    largest = 1
    for col, integer in zip(columns, whole):
        if integer:
            values = df[col].dropna()
            largest *= max(abs(int(values.min())), abs(int(values.max())), 1) if len(values) else 1
    dtype = 'int64' if largest <= np.iinfo('int64').max else 'float64'

    widened = []
    for col, integer in zip(columns, whole):
        values = df[col]
        if integer:
            nullable = is_extension(values)
            values = values.astype(dtype.capitalize() if nullable else dtype)
        widened.append(values)
    return widened


def flag_values(values: pd.Series, condition: Any) -> pd.Series:
    """Return 1 where a value matches the condition, a value or a function, and 0 elsewhere."""
    if not callable(condition):
        return ((values == condition) & values.notna()).astype(int)
    if (values.isna().any() and is_extension(values)
            and not is_date(values)):
        # A comparison with pd.NA has no truth value, unlike one with NaN
        values = pd.Series([np.nan if value is pd.NA else value for value in values], index=values.index, dtype=object)
    matches = values.apply(condition)
    undefined = matches.isna() & values.isna()
    if undefined.any():
        matches = matches.astype(object).mask(undefined, False)
    return matches.astype(int)  # raises if the function returns nothing for a known value


SAVED_TRANSFORMERS = ("save_transformers() and load_transformers() will be gone, because loaded encoders and scalers are not "
                      "applied to new data. Save a FeaturePipeline instead. to_pipeline() makes one from your steps")


class FeatureEngineer(FeatureEngineeringBase):
    """
    Feature engineering class for transforming and creating features.

    All transformation methods support inplace=False by default to avoid
    unintended mutations. Set inplace=True to modify the internal dataframe.

    To apply the same steps to new data, call to_pipeline() after running them with
    inplace=True. Fitted encoders and scalers are also in the attributes encoders and scalers.
    """

    # Class constants for thresholds
    HIGH_CARDINALITY_WARNING_THRESHOLD = HIGH_CARDINALITY_COUNT  # Warn if cardinality exceeds this value

    def __init__(self, df: pd.DataFrame):
        """
        Initialize FeatureEngineer with a dataframe.

        Args:
            df: Input pandas DataFrame
        """
        super().__init__(df)
        self.encoders = {}
        self.scalers = {}
        self._steps: List[Tuple] = []  # what to_pipeline() returns

    def _finish(self, df_result: pd.DataFrame, inplace: bool, step: Tuple = ()) -> Any:
        """End a method that changes data, and remember the FeaturePipeline step that repeats it."""
        if inplace and step and step[1]:
            name, columns, *options = step
            self._steps.append(copy.deepcopy((name, list(dict.fromkeys(columns)), *options)))
        return super()._finish(df_result, inplace)

    def to_pipeline(self) -> 'FeaturePipeline':
        """
        Get the operations so far as a FeaturePipeline, to fit on training data and apply to new data.

        Only calls with inplace=True count. The pipeline isn't fitted yet. Changes made to
        df directly are not part of it, and neither are those of other classes.

        The results are the same, with one exception: a bin without a name is
        a number instead of an interval.

        Returns:
            New FeaturePipeline. Its steps are in the attribute steps, where you can edit them

        Raises:
            ValidationError: If no operation was called with inplace=True

        Example:
            >>> engineer = FeatureEngineer(df)
            >>> engineer.create_log_transform(['income'], inplace=True)
            >>> pipeline = engineer.to_pipeline().fit(X_train)
        """
        from .pipeline import FeaturePipeline  # pipeline.py imports this module
        if not self._steps:
            raise ValidationError("There are no steps yet. Only methods called with inplace=True become steps")
        return FeaturePipeline(copy.deepcopy(self._steps))

    def encode_categorical_label(self, columns: List[str], inplace: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Encode categorical columns using label encoding.

        Codes follow the sorted values: numeric order for numbers, and
        alphabetical order for everything else.

        Missing values (NaN) are preserved rather than being encoded as a
        literal 'nan' category: only non-null values are fit/transformed, and
        NaN positions remain NaN in the result. Because NaN cannot be
        represented in an integer dtype, the resulting column is upcast to
        float64 (matching pandas' own behavior when a column contains NaN).

        Args:
            columns: List of columns to encode
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with label-encoded columns
        """
        require_list('columns', columns)

        df_result = self.df if inplace else self.df.copy()

        # Use shared validation utility
        valid_cols = validate_columns(df_result, columns)

        for col in valid_cols:
            encoder = TextLabelEncoder()
            non_null_mask = df_result[col].notna()
            has_nan = not non_null_mask.all()
            non_null_values = df_result.loc[non_null_mask, col]
            if getattr(non_null_values.dtype, 'kind', None) in ('M', 'm'):
                # As objects, dates are written the way the stored encoder writes them
                non_null_values = non_null_values.astype(object)
            non_null_values = non_null_values.astype(str)

            num_classes = 0
            if len(non_null_values) > 0:
                encoder.fit(non_null_values)
                encoder.numeric = holds_numbers(df_result.loc[non_null_mask, col])
                if encoder.numeric:
                    # As text, 10 would come before 2
                    encoder.classes_ = np.array(sorted(encoder.classes_, key=_as_number), dtype=encoder.classes_.dtype)
                encoded_values = encoder.transform(non_null_values)
                num_classes = len(encoder.classes_)
            else:
                encoded_values = np.array([], dtype='int64')

            if has_nan:
                # NaN can't be represented in an integer dtype, so upcast to
                # float64 (matching pandas' own behavior) and leave the
                # originally-null positions as NaN rather than a fake category.
                encoded = pd.Series(index=df_result.index, dtype='float64')
                encoded.loc[non_null_mask] = encoded_values.astype('float64')
                df_result[col] = encoded
            else:
                # No missing values: preserve the historical integer dtype.
                encoded = pd.Series(encoded_values, index=df_result.index[non_null_mask])
                df_result[col] = encoded

            self.encoders[f"{col}_label"] = encoder
            logger.info(f"Label encoded column '{col}' with {num_classes} unique values")

        return self._finish(df_result, inplace, ('ordinal', valid_cols))

    def encode_categorical_onehot(self, columns: List[str], drop_first: bool = False,
                                  prefix: Optional[Dict[str, str]] = None,
                                  dummy_na: bool = False,
                                  inplace: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Encode categorical columns using one-hot encoding.

        The resulting columns/values are produced by `pandas.get_dummies()` to
        preserve this method's existing output naming/dtype behavior. In
        addition, a `sklearn.preprocessing.OneHotEncoder` is independently
        fit on each column and stored in `self.encoders` (keyed
        `f"{col}_onehot"`), matching the fit/store contract used by
        `encode_categorical_label()`/`encode_categorical_ordinal()` and
        enabling `save_transformers()`/`load_transformers()` plus consistent
        handling of unseen categories at inference time via the stored
        encoder's `handle_unknown='ignore'` setting. The encoder produces the
        same columns in the same order as this method. Give it a DataFrame with
        the original column. Numbers are matched by value, so 1 and 1.0 are the
        same category.

        Args:
            columns: List of columns to encode
            drop_first: Drop first category to avoid multicollinearity
            prefix: Dictionary mapping column names to prefixes for encoded columns
            dummy_na: If True, adds a column to indicate missing values (NaNs)
                instead of silently encoding them as an all-zero row. Default False
                (matches historical behavior).
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with one-hot encoded columns

        Raises:
            ValidationError: If a new column would have the name of another column
        """
        require_list('columns', columns)

        df_result = self.df if inplace else self.df.copy()

        if prefix is None:
            prefix = {col: col for col in columns}

        # Use shared validation utility
        valid_cols = validate_columns(df_result, columns)

        encoders = {}
        for col in valid_cols:
            require_single_values(df_result[col], col)
            unique_count = df_result[col].nunique()
            if unique_count > self.HIGH_CARDINALITY_WARNING_THRESHOLD:
                logger.warning(f"Column '{col}' has {unique_count} unique values. "
                             "Consider using other encoding methods for high cardinality.")

            dummies = pd.get_dummies(
                df_result[col],
                prefix=prefix.get(col, col),
                drop_first=drop_first,
                dummy_na=dummy_na,
                dtype=int
            )

            taken = list(df_result.columns.drop(col)) + list(dummies.columns)
            clashes = [name for name in dummies.columns if taken.count(name) > 1]
            if clashes:
                raise ValidationError(f"Encoding column '{col}' would repeat the column names {clashes}. "
                                      "Rename those columns, or pass another prefix.")

            # get_dummies() defines the returned columns. The encoder stored for
            # save_transformers() is given the same categories in the same order,
            # so that it reproduces them.
            text = _as_text(df_result[[col]])
            categories = [str(value) for value in pd.Categorical(df_result[col]).categories]
            if dummy_na:
                categories.append('nan')
            encoders[f"{col}_onehot"] = None
            values = dummies.columns[:-1]  # the last one is for missing values
            if dummy_na and is_numeric(df_result[col]) and len(values) and all(str(name).endswith('.0') for name in values):
                warn_about_4_0(f"the new columns of '{col}' will have names such as '{col}_1' instead of '{col}_1.0'. For "
                               "the new names, convert whole numbers with astype('Int64') first")
            if categories:
                encoder = TextOneHotEncoder(
                    categories=[np.array(categories, dtype=object)],
                    drop='first' if drop_first else None,
                    handle_unknown='ignore',
                    sparse_output=False
                )
                encoder.numeric = holds_numbers(df_result[col])
                encoders[f"{col}_onehot"] = encoder.fit(text)
            else:
                logger.warning(f"Column '{col}' has no values, so no encoder is stored for it")

            df_result = pd.concat([df_result, dummies], axis=1)
            df_result = df_result.drop(columns=[col])
            logger.info(f"One-hot encoded column '{col}' into {len(dummies.columns)} columns")

        for name, encoder in encoders.items():
            self.encoders.pop(name, None)
            if encoder is not None:
                self.encoders[name] = encoder

        given = {column: name for column, name in prefix.items() if column in valid_cols and name != column}
        return self._finish(df_result, inplace, ('onehot', valid_cols, {
            'drop_first': drop_first, 'dummy_na': dummy_na, 'prefix': given or None}))

    def encode_categorical_ordinal(self, column: str, categories: List[Any],
                                    inplace: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Encode categorical column with ordinal relationship.

        Missing values stay missing. Values that are not in categories become
        -1, with a warning. The stored encoder treats new data the same way.

        Args:
            column: Column name to encode
            categories: Ordered list of categories
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with ordinally encoded column
        """
        if not isinstance(categories, list):
            raise TypeError("categories must be a list")
        if len(categories) == 0:
            raise ValueError("categories cannot be empty")

        df_result = self.df if inplace else self.df.copy()

        # Use shared validation utility
        valid_cols = validate_columns(df_result, [column])
        if not valid_cols:
            return df_result if not inplace else self

        known = np.empty(len(categories), dtype=object)
        known[:] = categories
        if not pd.isna(known).any():
            # A missing category is encoded as NaN instead of as an unknown value
            known = np.append(known, np.nan)
        require_single_values(df_result[column], column)
        encoder = ObjectOrdinalEncoder(
            categories=[known],
            handle_unknown='use_encoded_value',
            unknown_value=-1
        )
        encoder.fit(_as_objects(df_result[[column]]))
        encoded = np.asarray(encoder.transform(df_result[[column]]))[:, 0]
        unknown = encoded == -1
        if unknown.any():
            examples = list(df_result.loc[unknown, column].unique())[:5]
            logger.warning(f"Column '{column}' has {int(unknown.sum())} row(s) with values that are not in "
                           f"categories, such as {examples}. They are encoded as -1.")
        df_result[column] = encoded
        self.encoders[f"{column}_ordinal"] = encoder
        logger.info(f"Ordinal encoded column '{column}' with {len(categories)} categories")

        return self._finish(df_result, inplace, ('ordinal', [column], {'categories': {column: categories}}))

    def _scaler_key(self, method: str, columns: List[str]) -> str:
        """Return the storage key for a scaler, reusing the key already held by the same columns."""
        base_key = key = f"{method}_scaler"
        suffix = 1
        while key in self.scalers:
            if list(getattr(self.scalers[key], 'feature_names_in_', [])) == list(columns):
                break
            suffix += 1
            key = f"{base_key}_{suffix}"
        return key

    def scale_features(self, columns: List[str], method: str = 'standard',
                       inplace: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Scale numeric features using specified method.

        The fitted scaler is stored in `self.scalers` as '{method}_scaler'.
        Scaling different columns with the same method stores further scalers
        as '{method}_scaler_2', '{method}_scaler_3', and so on; scaling the
        same columns again replaces their scaler. Each scaler's
        `feature_names_in_` lists the columns it was fitted on.

        Args:
            columns: List of columns to scale
            method: Scaling method ('standard', 'minmax', or 'robust')
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with scaled features if inplace=False, else self for chaining

        Raises:
            ValueError: If invalid method specified
            EmptyDataFrameError: If the DataFrame has no rows (a fitted scaler
                is meaningless/undefined with zero samples)
            ValidationError: If a column has no values
            InfiniteValuesError: If a column has infinite values

        Examples:
            >>> engineer = FeatureEngineer(df)
            >>> # Standard scaling (zero mean, unit variance)
            >>> df_scaled = engineer.scale_features(['age', 'income'], method='standard')
            >>>
            >>> # MinMax scaling (0-1 range)
            >>> df_scaled = engineer.scale_features(['price'], method='minmax')
            >>>
            >>> # Robust scaling (handles outliers better)
            >>> engineer.scale_features(['salary'], method='robust', inplace=True)
        """
        require_list('columns', columns)

        if self.df.empty:
            raise EmptyDataFrameError(
                "Cannot fit a scaler on an empty DataFrame (0 rows)"
            )

        if method not in SCALERS:
            raise InvalidMethodError(method, list(SCALERS))

        # Use shared validation utilities
        valid_cols = list(dict.fromkeys(validate_numeric_columns(self.df, columns)))

        if not valid_cols:
            return self if inplace else self.df.copy()

        scale = Scale(valid_cols, method=method)
        df_result = scale.fit_transform(self.df)
        self.scalers[self._scaler_key(method, valid_cols)] = scale.scaler_
        logger.info(f"Scaled {len(valid_cols)} columns using {method} method")

        return self._finish(df_result, inplace, ('scale', valid_cols, {'method': method}))

    def create_polynomial_features(self, columns: List[str], degree: int = POLYNOMIAL_DEGREE,
                                    interaction_only: bool = False,
                                    inplace: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Create polynomial and interaction features.

        Args:
            columns: List of columns to create polynomial features from
            degree: Polynomial degree (2 or 3). Integer columns give 64-bit
                integers, or floats if a result is too large for them.
            interaction_only: If True, only create interaction terms (no powers).
                For degree=2, this means pairwise products `{col1}_x_{col2}` for
                every 2-column combination (no squared terms). For degree=3, this
                means three-way products `{col1}_x_{col2}_x_{col3}` for every
                3-column combination (no squared/cubed terms, and no pairwise
                products) - requires at least 3 valid numeric columns; with
                fewer, no features are created and a warning is logged.
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with polynomial features

        Raises:
            ValueError: If degree not in (2, 3) or invalid parameters
        """
        require_list('columns', columns)
        if degree not in [2, 3]:
            raise ValueError("degree must be 2 or 3")

        df_result = self.df if inplace else self.df.copy()

        # Use shared validation utilities
        valid_cols = validate_numeric_columns(df_result, columns)

        if not valid_cols:
            return df_result if not inplace else self

        products = {}  # the columns to multiply, by the name of the result
        if degree == 2:
            if not interaction_only:
                products.update({f"{col}_squared": [col] * 2 for col in valid_cols})
            products.update({f"{col1}_x_{col2}": [col1, col2] for col1, col2 in combinations(valid_cols, 2)})
        elif interaction_only:
            if len(valid_cols) < 3:
                logger.warning(
                    "degree=3 with interaction_only=True requires at least 3 "
                    f"valid numeric columns, got {len(valid_cols)}. No features created."
                )
            products = {'_x_'.join(map(str, cols)): list(cols) for cols in combinations(valid_cols, 3)}
        else:
            for col in valid_cols:
                products.update({f"{col}_squared": [col] * 2, f"{col}_cubed": [col] * 3})

        overwritten = [name for name in products if name in df_result.columns]
        if overwritten:
            warn_about_4_0(f"create_polynomial_features() will raise an error instead of replacing the columns "
                           f"{overwritten}. Rename or drop them first")
        for name, factors in products.items():
            values = _without_overflow(df_result, factors)
            df_result[name] = values[0] ** len(values) if len(set(factors)) == 1 else reduce(mul, values)

        logger.info(f"Created {len(products)} polynomial features")

        if not products:
            valid_cols = []
        return self._finish(df_result, inplace, ('polynomial', valid_cols, {
            'degree': degree, 'interaction_only': interaction_only}))

    def create_binning(self, column: str, bins: Union[int, List[float]],
                       labels: Union[List[str], str, None] = None,
                       strategy: str = 'quantile',
                       inplace: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Bin continuous features into discrete intervals.

        Args:
            column: Column name to bin
            bins: Number of bins or list of bin edges. Each bin includes its upper
                edge but not its lower one. Values outside the edges become
                missing, with a warning.
            labels: A list with a name for each bin, 'intervals' for the range of each bin, or
                'numbers' for 0, 1, 2 and so on, as the 'bin' step of FeaturePipeline returns.
                The default is 'intervals', and 'numbers' from version 4.0 on
            strategy: Binning strategy ('quantile' or 'uniform')
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with binned column

        Raises:
            ValueError: If invalid strategy or parameters
            ConstantColumnError: If strategy='quantile' and the column has
                zero variance (a single distinct value). Quantile binning is
                undefined on a constant column - pandas.qcut() silently
                collapses every bin edge to the same value and, with
                duplicates='drop', returns an all-NaN column with no warning
                at all. Use strategy='uniform' instead, which produces a
                single degenerate-but-valid bin for constant data.
            ValidationError: If the column has no values
            InfiniteValuesError: If bins is a number and the column has infinite values
        """
        if strategy not in BINNING_STRATEGIES:
            raise ValueError("strategy must be 'quantile' or 'uniform'")
        if isinstance(labels, str) and labels not in BIN_LABELS:
            raise InvalidMethodError(labels, BIN_LABELS)
        if labels is None:
            warn_about_4_0("create_binning() will number the bins unless you pass labels. Pass labels='intervals' to keep "
                           "today's result, or labels='numbers' for the new one")
        names = None if labels is None or isinstance(labels, str) else labels
        given = False if labels == 'numbers' else names  # pandas numbers the bins if labels is False

        df_result = self.df if inplace else self.df.copy()

        # Use shared validation utilities
        valid_cols = validate_numeric_columns(df_result, [column])
        if not valid_cols:
            return df_result if not inplace else self

        counted = isinstance(bins, (int, np.integer))
        values = df_result[column]
        if values.isna().all():
            raise ValidationError(f"Column '{column}' has no values to bin")
        if is_boolean(values) and values.isna().any():
            raise DataTypeError(column, 'numeric', str(values.dtype))
        if counted:
            require_finite(values, column)
        if strategy == 'quantile' and counted and df_result[column].nunique(dropna=True) == 1:
            raise ConstantColumnError(column, 'quantile binning')

        new_col_name = f"{column}_binned"

        try:
            if counted:
                if strategy == 'quantile':
                    df_result[new_col_name] = pd.qcut(
                        df_result[column],
                        q=bins,
                        labels=given,
                        duplicates='drop'
                    )
                else:
                    df_result[new_col_name] = pd.cut(
                        df_result[column],
                        bins=bins,
                        labels=given
                    )
            else:
                df_result[new_col_name] = pd.cut(
                    df_result[column],
                    bins=bins,
                    labels=given
                )
                outside = int((df_result[new_col_name].isna() & df_result[column].notna()).sum())
                if outside:
                    logger.warning(f"Column '{column}' has {outside} value(s) outside the bin edges. They are "
                                   f"missing in '{new_col_name}'. The lowest edge itself is not in any bin.")
            if given is False:
                df_result[new_col_name] = df_result[new_col_name].astype(float)  # missing values need it
            logger.info(f"Binned column '{column}' into '{new_col_name}'")
        except Exception as e:
            logger.error(f"Error binning column '{column}': {e}")
            raise

        return self._finish(df_result, inplace, ('bin', [column], {'bins': bins, 'strategy': strategy, 'labels': names}))

    def create_log_transform(self, columns: List[str], inplace: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Apply log transformation to features.

        Columns with values of 0 or less are shifted first, so that the lowest becomes 1.

        Args:
            columns: List of columns to transform
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with log-transformed columns

        Raises:
            ValidationError: If a column has no values
            InfiniteValuesError: If a column has infinite values
        """
        require_list('columns', columns)
        return self._add_function(Log, validate_numeric_columns(self.df, columns), inplace)

    def create_sqrt_transform(self, columns: List[str], inplace: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Apply square root transformation to features.

        Columns with negative values are skipped, with a warning.

        Args:
            columns: List of columns to transform
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with sqrt-transformed columns

        Raises:
            ValidationError: If a column has no values
            InfiniteValuesError: If a column has infinite values
        """
        require_list('columns', columns)
        valid_cols = validate_numeric_columns(self.df, columns)
        negative = [column for column in valid_cols if (require_floats(self.df[column]) < 0).any()]
        if negative:
            logger.warning(f"Skipping columns with negative values, which have no square root: {negative}")
        return self._add_function(Sqrt, [column for column in valid_cols if column not in negative], inplace)

    def create_power_transform(self, columns: List[str], inplace: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Make skewed features more symmetric with the Yeo-Johnson transformation, as '{column}_power'.

        Unlike the logarithm and the square root, it accepts negative values.

        Args:
            columns: List of columns to transform
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with the transformed columns added

        Raises:
            ValidationError: If a column has no values, or needs scaling first
            InfiniteValuesError: If a column has infinite values
        """
        require_list('columns', columns)
        return self._add_function(Power, validate_numeric_columns(self.df, columns), inplace)

    def _add_function(self, function: Type[ColumnFunction], columns: List[str], inplace: bool) -> Any:
        """Add a column with a function of each column. A column that has the name of a new one is replaced."""
        df_result = self.df.copy()
        for column in columns:
            name = f"{column}_{function.name}"
            df_result[name] = function([column]).fit_transform(df_result[[column]])[name]
            logger.info(f"Created column '{name}'")
        return self._finish(df_result, inplace, (function.name, columns))

    def create_datetime_features(self, column: str, features: Optional[List[str]] = None,
                                  inplace: bool = False, cyclical: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Extract datetime features from a datetime column.

        Args:
            column: Column name containing datetime data
            features: List of features to extract (default: common features)
            inplace: If True, modifies internal dataframe. Default False.
            cyclical: If True, parts that repeat, such as the month, become a sine
                and a cosine column, so that December is next to January

        Returns:
            DataFrame with extracted datetime features

        Raises:
            InvalidMethodError: If a feature name is unknown
            ValidationError: If the column can't be converted to datetime
        """
        df_result = self.df if inplace else self.df.copy()

        # Use shared validation utility
        valid_cols = validate_columns(df_result, [column])
        if not valid_cols:
            return df_result if not inplace else self

        if features is None:
            features = ['year', 'month', 'day', 'dayofweek', 'hour', 'minute', 'quarter']

        for feature in features:
            if feature not in DATETIME_PARTS:
                raise InvalidMethodError(feature, list(DATETIME_PARTS))

        if not is_date(df_result[column]):
            if holds_numbers(df_result[column]):
                logger.warning(f"Column '{column}' holds numbers, which are read as nanoseconds since 1970. For years or "
                               "dates such as 20240115, convert it with pd.to_datetime() and a format or unit first.")
            try:
                df_result[column] = pd.to_datetime(df_result[column])
            except Exception as e:
                raise ValidationError(f"Could not convert column '{column}' to datetime: {e}") from e
            logger.info(f"Converted column '{column}' to datetime")

        for name, values in datetime_features(df_result[column], column, features, cyclical).items():
            df_result[name] = values

        logger.info(f"Created {len(features)} datetime features from column '{column}'")

        return self._finish(df_result, inplace, ('datetime', [column], {'features': features, 'cyclical': cyclical}))

    def create_aggregations(self, group_by: Union[str, List[str]],
                            agg_column: str,
                            agg_funcs: Optional[List[str]] = None,
                            inplace: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Create aggregation features based on grouping.

        Args:
            group_by: Column(s) to group by
            agg_column: Column to aggregate
            agg_funcs: List of aggregation functions. Defaults to
                ['mean', 'sum', 'std', 'min', 'max'] if not provided.
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with aggregation features

        Raises:
            ValidationError: If an aggregation function is unknown or fails
        """
        if agg_funcs is None:
            agg_funcs = ['mean', 'sum', 'std', 'min', 'max']

        df_result = self.df if inplace else self.df.copy()

        if not isinstance(group_by, list):
            group_by = [group_by]

        # Use shared validation utilities
        all_cols = group_by + [agg_column]
        valid_cols = validate_columns(df_result, all_cols)
        if len(valid_cols) != len(all_cols):
            return df_result if not inplace else self

        # Validate agg_column is numeric
        numeric_cols = validate_numeric_columns(df_result, [agg_column])
        if not numeric_cols:
            return df_result if not inplace else self

        aggregated = {}
        for func in agg_funcs:
            agg_name = aggregation_name(agg_column, group_by, func)
            try:
                aggregated[agg_name] = df_result.groupby(group_by)[agg_column].transform(func)
            except Exception as e:
                raise ValidationError(f"Could not aggregate '{agg_column}' with '{func}': {e}") from e

        for agg_name, values in aggregated.items():
            df_result[agg_name] = values

        logger.info(f"Created {len(aggregated)} aggregation features")

        return self._finish(df_result, inplace, ('aggregate', [agg_column], {'group_by': group_by, 'agg_funcs': agg_funcs}))

    def create_ratio_features(self, numerator: str, denominator: str,
                               name: Optional[str] = None,
                               epsilon: float = RATIO_EPSILON,
                               inplace: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Create ratio features from two numeric columns.

        Args:
            numerator: Numerator column name
            denominator: Denominator column name
            name: Name for ratio feature (auto-generated if None)
            epsilon: Small value to add to denominator to avoid division by zero
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with ratio feature
        """
        df_result = self.df if inplace else self.df.copy()

        # Use shared validation utilities
        valid_cols = validate_numeric_columns(df_result, [numerator, denominator])
        if len(valid_cols) != 2:
            return df_result if not inplace else self

        if name is None:
            name = f"{numerator}_to_{denominator}_ratio"

        n_zero = int((df_result[denominator] == 0).sum())
        if n_zero:
            logger.warning(
                f"Denominator '{denominator}' is zero in {n_zero} row(s). Their ratio is "
                f"numerator / epsilon ({epsilon}), which can be extremely large."
            )

        # Fixed: Division by zero protection with configurable epsilon
        divisor = df_result[denominator] + epsilon
        cancelled = (divisor == 0).fillna(False).astype(bool)
        if cancelled.any():  # the denominator is exactly -epsilon, so it is safe as it is
            divisor = divisor.mask(cancelled, df_result[denominator])
        df_result[name] = df_result[numerator] / divisor
        logger.info(f"Created ratio feature '{name}'")

        return self._finish(df_result, inplace, ('ratio', [numerator, denominator], {'name': name, 'epsilon': epsilon}))

    def create_flag_features(self, column: str, condition: Any,
                             flag_name: Optional[str] = None,
                             inplace: bool = False) -> Union[pd.DataFrame, 'FeatureEngineer']:
        """
        Create binary flag features based on conditions.

        Args:
            column: Column to evaluate condition on
            condition: One value to match, or a function that takes a value and
                returns True or False. Missing values of nullable columns are
                passed as NaN, so test for them with pd.isna()
            flag_name: Name for flag column (auto-generated if None)
            inplace: If True, modifies internal dataframe. Default False.

        Returns:
            DataFrame with flag feature

        Raises:
            ValidationError: If condition is a list, array or Series
        """
        if pd.api.types.is_list_like(condition):
            raise ValidationError("condition must be one value or a function. To match several values, "
                                  "use a function that checks for them.")

        df_result = self.df if inplace else self.df.copy()

        # Use shared validation utility
        valid_cols = validate_columns(df_result, [column])
        if not valid_cols:
            return df_result if not inplace else self

        if flag_name is None:
            flag_name = f"{column}_flag"

        try:
            df_result[flag_name] = flag_values(df_result[column], condition)
            logger.info(f"Created flag feature '{flag_name}'")
        except Exception as e:
            logger.error(f"Error creating flag feature: {e}")
            raise

        return self._finish(df_result, inplace, ('flag', [column], {'condition': condition, 'flag_name': flag_name}))

    def save_transformers(self, filepath: Union[str, Path]) -> None:
        """
        Save fitted encoders and scalers to file. Version 4.0 removes this, so save a FeaturePipeline instead.

        Args:
            filepath: Path to save transformers (should end in .pkl or .joblib)

        Raises:
            ValueError: If no transformers have been fitted
        """
        if not self.encoders and not self.scalers:
            raise TransformerNotFittedError("encoder or scaler")
        warn_about_4_0(SAVED_TRANSFORMERS)

        transformers = {
            'encoders': self.encoders,
            'scalers': self.scalers
        }

        try:
            joblib.dump(transformers, filepath)
            logger.info(f"Saved {len(self.encoders)} encoders and {len(self.scalers)} scalers to {filepath}")
        except Exception as e:
            logger.error(f"Error saving transformers: {e}")
            raise

    def load_transformers(self, filepath: Union[str, Path]) -> None:
        """
        Load fitted encoders and scalers from file, without applying them. Version 4.0 removes this.

        Args:
            filepath: Path to load transformers from

        Raises:
            FileNotFoundError: If filepath doesn't exist
        """
        warn_about_4_0(SAVED_TRANSFORMERS)
        try:
            transformers = joblib.load(filepath)
            self.encoders = transformers.get('encoders', {})
            self.scalers = transformers.get('scalers', {})
            logger.info(f"Loaded {len(self.encoders)} encoders and {len(self.scalers)} scalers from {filepath}")
        except Exception as e:
            logger.error(f"Error loading transformers: {e}")
            raise
