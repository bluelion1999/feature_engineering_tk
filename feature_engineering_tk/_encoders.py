"""The encoders FeatureEngineer stores. They extend scikit-learn's to accept columns as they are."""

from decimal import Decimal, InvalidOperation
from typing import Any, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder


def _as_objects(X: pd.DataFrame) -> pd.DataFrame:
    """Return X as Python objects, with every kind of missing value as NaN."""
    return X.astype(object).where(X.notna(), np.nan)


def _as_text(X: pd.DataFrame) -> pd.DataFrame:
    """Return X as text, with missing values as 'nan'."""
    return X.astype(object).where(X.notna(), 'nan').astype(str)


def _holds_numbers(values: pd.Series) -> bool:
    """Check whether a column's values are numbers, whatever its dtype. Text such as '1' is not."""
    kind = pd.api.types.infer_dtype(values.astype(object), skipna=True)
    return kind in ('integer', 'floating', 'mixed-integer-float')


def _as_number(text: str) -> Optional[Decimal]:
    # Decimal is exact, so large identifiers stay distinct
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _match_numbers(values: pd.Series, categories: List[str]) -> pd.Series:
    """Rewrite numbers, given as text, the way the category with the same value is written."""
    written = {_as_number(category): category for category in categories if category != 'nan'}
    names = {value: value if value in categories else written.get(_as_number(value), value)
             for value in values.unique()}
    return values.map(names)


class TextOneHotEncoder(OneHotEncoder):
    """
    One-hot encoder for one column, fitted on its values as text.

    Missing values are the text 'nan'. If the column held numbers, `numeric` is
    set and they are matched by value, because integers become floats in pandas
    as soon as one value is missing, and 1.0 is not the same text as 1.
    """

    numeric = False

    def transform(self, X: Any) -> Any:
        if isinstance(X, pd.DataFrame):
            X = _as_text(X)
            if self.numeric and X.shape[1] == 1:
                X = X.apply(_match_numbers, categories=list(self.categories_[0]))
        return super().transform(X)


class TextLabelEncoder(LabelEncoder):
    """
    Label encoder fitted on a column's values as text.

    transform() accepts the column as it is. If it held numbers, `numeric` is
    set and they are matched by value, as in TextOneHotEncoder.
    """

    numeric = False

    def transform(self, y: Any) -> Any:
        if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
            y = y.iloc[:, 0]
        if np.ndim(y) == 1 and len(y) > 0:
            text = _as_text(pd.DataFrame({'y': y}))['y']
            y = _match_numbers(text, list(self.classes_)) if self.numeric else text
            y = y.to_numpy(dtype=object)
        return super().transform(y)


class ObjectOrdinalEncoder(OrdinalEncoder):
    """
    Ordinal encoder fitted on Python objects.

    scikit-learn looks up values in a numeric column by assuming the categories
    are sorted, which would give wrong codes for an order such as [3, 1, 2].
    """

    def transform(self, X: Any) -> Any:
        return super().transform(_as_objects(X) if isinstance(X, pd.DataFrame) else X)
