import logging
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    chi2,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.inspection import permutation_importance

from ._columns import is_numeric, to_floats
from ._operations import assign_folds, detect_task
from .base import FeatureEngineeringBase
from .constants import (
    CROSS_VALIDATION_FOLDS,
    FEATURES_TO_KEEP,
    FOREST_TREES,
    HIGH_CORRELATION,
    MIN_THREADED_ROWS,
    PERMUTATION_REPEATS,
    RANDOM_STATE,
    RANKING_METHODS,
    STABILITY_SAMPLES,
    STABILITY_SHARE,
    TASKS,
)
from .exceptions import ColumnNotFoundError, DataTypeError, InsufficientDataError, InvalidMethodError
from .results import SelectionStability
from .utils import (
    check_whole_number,
    encode_categories,
    get_feature_columns,
    get_numeric_columns,
    require_finite,
    warn_about_4_0,
)

# Configure logging
logger = logging.getLogger(__name__)


def _eta_squared(feature: pd.Series, groups: pd.Series) -> float:
    """Share of the feature's variance explained by the groups; NaN if undefined."""
    known = feature.notna() & groups.notna()
    values = to_floats(feature[known])
    if values.empty:
        return np.nan

    with np.errstate(invalid='ignore', divide='ignore'):
        deviations = values - values.mean()
        total = (deviations ** 2).sum()
        if not total > 0:
            return np.nan
        by_group = deviations.groupby(groups[known], observed=True)
        return float((by_group.size() * by_group.mean() ** 2).sum() / total)


def _impute_medians(X: pd.DataFrame) -> pd.DataFrame:
    """Fill missing numeric values with column medians (0 if a column has no values)."""
    for col in X.columns:
        require_finite(X[col], col)
    missing = [col for col in X.columns if X[col].isna().any()]
    if not missing:
        return X

    logger.warning(f"Filling missing values with the column median, for scoring only: {missing}")
    filled = to_floats(X[missing])
    X = X.copy()
    X[missing] = filled.fillna(filled.median()).fillna(0.0)
    return X


def _check_task(task: str) -> None:
    if task not in TASKS:
        raise InvalidMethodError(task, TASKS)


def _forest(task: str, n_estimators: int, random_state: Optional[int]) -> Any:
    """Return an unfitted random forest for the task."""
    forest = RandomForestClassifier if task == 'classification' else RandomForestRegressor
    return forest(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)


def _with_scores(scores: Dict[str, float]) -> List[str]:
    """Return the features that have a score. Constant features often have none."""
    undefined = [col for col, score in scores.items() if pd.isna(score)]
    if undefined:
        logger.warning(f"Not selecting features whose score is undefined: {undefined}")
    return [col for col in scores if col not in undefined]


class FeatureSelector(FeatureEngineeringBase):
    """
    Feature selection class for identifying and selecting relevant features.

    Provides multiple feature selection methods including variance-based,
    correlation-based, statistical tests, and tree-based importance.
    Supports both supervised and unsupervised feature selection approaches.

    Attributes:
        df (pd.DataFrame): Internal copy of the DataFrame
        target_column (Optional[str]): Target column for supervised selection methods
        selected_features (List[str]): List of currently selected feature names
        feature_scores (Dict[str, Dict[str, float]]): Dictionary of feature scores from selection methods

    Example:
        >>> selector = FeatureSelector(df, target_column='target')
        >>> selected = selector.select_by_variance(threshold=0.1)
        >>> selected = selector.select_by_target_correlation(k=10)
        >>> selected_df, auto_selector = select_features_auto(df, 'target', task='classification')
    """

    def __init__(self, df: pd.DataFrame, target_column: Optional[str] = None):
        """
        Initialize FeatureSelector with a DataFrame.

        Args:
            df: Input pandas DataFrame
            target_column: Optional target column name for supervised feature selection.
                          If None, only unsupervised methods can be used.

        Raises:
            TypeError: If df is not a pandas DataFrame
        """
        super().__init__(df)
        self.target_column = target_column
        self.selected_features: List[str] = []
        self.feature_scores: Dict[str, Dict[str, float]] = {}

    def _with_target(self, exclude_columns: Optional[Union[str, List[str]]]) -> List[str]:
        """Return the columns to exclude as a list that includes the target."""
        if exclude_columns is None:
            exclude_columns = []
        excluded = [exclude_columns] if isinstance(exclude_columns, str) else list(exclude_columns)
        if self.target_column is not None and self.target_column not in excluded:
            excluded.append(self.target_column)
        return excluded

    def _store_scores(self, score_type: str, scores: Dict[str, float]) -> None:
        """Store a method's scores as the latest ones, also if the method ran before."""
        self.feature_scores.pop(score_type, None)
        self.feature_scores[score_type] = scores

    def select_by_variance(self, threshold: float = 0.0,
                           exclude_columns: Optional[List[str]] = None) -> List[str]:
        """
        Select numeric features whose variance is above a threshold.

        Variance depends on a column's units, so a threshold above 0 can drop
        useful features that are measured on a small scale.

        Args:
            threshold: Features with variance at or below this are dropped. The
                default of 0 drops only constant features.
            exclude_columns: Columns to exclude from consideration (target is
                always excluded automatically)

        Returns:
            List of selected feature names, empty if no feature passes
        """
        exclude_columns = self._with_target(exclude_columns)

        feature_cols = get_feature_columns(self.df, exclude_columns, numeric_only=True)

        if not feature_cols:
            logger.warning("No numeric features available for variance-based selection")
            self.selected_features = []
            return []

        for col in feature_cols:
            require_finite(self.df[col], col)

        selector = VarianceThreshold(threshold=threshold)
        try:
            selector.fit(self.df[feature_cols])
            support = selector.get_support()
        except ValueError:
            # scikit-learn raises when no feature passes, after computing the
            # variances. Any other error comes before that.
            if not hasattr(selector, 'variances_'):
                raise
            logger.warning(f"No numeric feature has variance above {threshold}")
            support = [False] * len(feature_cols)

        selected = [col for col, selected in zip(feature_cols, support) if selected]
        self.selected_features = selected

        # Population variance, which is what the threshold is compared with
        self._store_scores('variance', dict(zip(feature_cols, self.df[feature_cols].var(ddof=0))))

        return selected

    def _target_strength(self, feature_cols: List[str], method: str,
                         task: Optional[str]) -> pd.Series:
        """
        Measure how strongly each numeric feature relates to the target.

        Uses eta-squared for a classification task or a non-numeric target, and
        absolute correlation otherwise. Undefined strengths are returned as -1.
        """
        target = self.df[self.target_column]

        if task == 'classification' or not is_numeric(target, booleans=False):
            strength = pd.Series({col: _eta_squared(self.df[col], target) for col in feature_cols})
        else:
            strength = to_floats(self.df[feature_cols]).corrwith(to_floats(target), method=method).abs()

        # Rounding keeps floating point noise from deciding between equal features
        return strength.astype(float).round(10).fillna(-1.0)

    def select_by_correlation(self, threshold: float = HIGH_CORRELATION,
                               method: str = 'pearson',
                               exclude_columns: Optional[List[str]] = None,
                               task: Optional[str] = None) -> List[str]:
        """
        Remove highly correlated numeric features, keeping the most useful ones.

        Features are considered from the most to the least strongly related to
        the target, and each is kept unless its absolute correlation with an
        already kept feature is above the threshold. Ties, and all features when
        there is no target, are considered in column order.

        Args:
            threshold: Maximum absolute correlation allowed between kept features
            method: Correlation method ('pearson', 'spearman' or 'kendall')
            exclude_columns: Columns to exclude from consideration (target is
                always excluded automatically)
            task: 'classification' or 'regression'. Pass 'classification' when a
                numeric target holds class codes, so that strength is measured by
                eta-squared (how well the classes separate the feature) instead of
                by correlation with the codes. Non-numeric targets always use
                eta-squared.

        Returns:
            List of selected feature names, in column order
        """
        if task is not None:
            _check_task(task)
        exclude_columns = self._with_target(exclude_columns)

        feature_cols = get_feature_columns(self.df, exclude_columns, numeric_only=True)

        if len(feature_cols) < 2:
            logger.warning("Not enough features for correlation-based selection")
            self.selected_features = feature_cols
            return feature_cols

        too_similar = (self.df[feature_cols].corr(method=method).abs() > threshold).to_numpy()

        order = list(range(len(feature_cols)))
        if self.target_column is not None and self.target_column in self.df.columns:
            strength = self._target_strength(feature_cols, method, task).to_numpy()
            order.sort(key=lambda i: -strength[i])  # stable, so ties stay in column order

        kept: List[int] = []
        for i in order:
            if not too_similar[i, kept].any():
                kept.append(i)

        selected = [feature_cols[i] for i in sorted(kept)]
        self.selected_features = selected

        return selected

    def select_by_target_correlation(self, k: int = FEATURES_TO_KEEP,
                                      method: str = 'pearson',
                                      exclude_columns: Optional[List[str]] = None) -> List[str]:
        """
        Select top k features most correlated with target.

        Args:
            k: Number of features to select. Features whose correlation is undefined,
                such as constant ones, are never selected.
            method: 'pearson', 'spearman' or 'kendall'
            exclude_columns: Columns to leave out. The target is always left out.

        Returns:
            List of selected feature names, strongest first

        Raises:
            ValueError: If target_column is not set
            ValidationError: If k is not a whole number from 0 up
            ColumnNotFoundError: If target_column is not found in the dataframe
            DataTypeError: If target_column is not numeric (correlation requires a
                numeric target; use select_by_statistical_test with chi2 or
                mutual_info_classif for categorical targets instead)
        """
        check_whole_number('k', k, 0)
        if self.target_column is None:
            raise ValueError("target_column must be specified for this method")

        if self.target_column not in self.df.columns:
            raise ColumnNotFoundError(self.target_column, available_columns=list(self.df.columns))

        if not is_numeric(self.df[self.target_column]):
            raise DataTypeError(
                self.target_column,
                'numeric',
                str(self.df[self.target_column].dtype)
            )

        exclude_columns = self._with_target(exclude_columns)

        feature_cols = get_feature_columns(self.df, exclude_columns, numeric_only=True)

        if not feature_cols:
            logger.warning("No numeric features available for correlation-based selection")
            self.selected_features = []
            return []

        correlations = to_floats(self.df[feature_cols]).corrwith(to_floats(self.df[self.target_column]), method=method).abs()
        correlations = correlations.sort_values(ascending=False)

        selected = _with_scores(correlations.to_dict())[:k]
        self.selected_features = selected
        self._store_scores('correlation_with_target', correlations.to_dict())

        return selected

    def _labelled_rows(self, feature_cols: List[str]) -> Tuple[pd.DataFrame, pd.Series]:
        """Return the features and target for the rows where the target is known."""
        X = self.df[feature_cols]
        y = self.df[self.target_column]

        known = y.notna()
        if not known.all():
            logger.warning(f"Ignoring {int((~known).sum())} rows with a missing target for scoring")
            # Without its missing values an object target may be plain bool or int
            X, y = X[known], y[known].infer_objects()

        return X, y

    def select_by_statistical_test(self, k: int = FEATURES_TO_KEEP,
                                    task: str = 'classification',
                                    score_func: Optional[Union[str, Callable]] = None,
                                    exclude_columns: Optional[List[str]] = None) -> List[str]:
        """
        Select features using statistical tests.

        For scoring only, rows with a missing target are ignored and missing
        feature values are filled with the column median, with a warning.

        Args:
            k: Number of top features to select. Features whose score is undefined,
                such as constant ones, are never selected.
            task: 'classification' or 'regression'. Determines the default score_func
                when score_func is not provided.
            score_func: A callable scoring function, or one of the recognized string
                keys ('f_classif', 'f_regression', 'mutual_info_classif',
                'mutual_info_regression', 'chi2'). If None, defaults to f_classif for
                classification or f_regression for regression.
            exclude_columns: Columns to exclude from consideration (target is
                always excluded automatically)

        Returns:
            List of selected feature names

        Raises:
            ValueError: If target_column is not set
            ValidationError: If k is not a whole number from 0 up
            ColumnNotFoundError: If target_column is not found in the dataframe
            InvalidMethodError: If task or score_func is not recognized
            Exception: Errors from the scoring function are not caught, such as
                a ValueError for infinite values or for negative values with chi2
        """
        check_whole_number('k', k, 0)
        _check_task(task)
        if self.target_column is None:
            raise ValueError("target_column must be specified for this method")

        if self.target_column not in self.df.columns:
            raise ColumnNotFoundError(self.target_column, available_columns=list(self.df.columns))

        exclude_columns = self._with_target(exclude_columns)

        feature_cols = get_feature_columns(self.df, exclude_columns, numeric_only=True)

        if not feature_cols:
            logger.warning("No numeric features available for statistical test selection")
            self.selected_features = []
            return []

        if score_func is None:
            if task == 'classification':
                score_func = f_classif
            else:
                score_func = f_regression
        else:
            score_func_map = {
                'f_classif': f_classif,
                'f_regression': f_regression,
                # Unseeded, these draw from (and advance) the global numpy random state
                'mutual_info_classif': partial(mutual_info_classif, random_state=RANDOM_STATE),
                'mutual_info_regression': partial(mutual_info_regression, random_state=RANDOM_STATE),
                'chi2': chi2
            }
            if isinstance(score_func, str):
                if score_func not in score_func_map:
                    raise InvalidMethodError(score_func, list(score_func_map.keys()))
                score_func = score_func_map[score_func]

        top_k = min(k, len(feature_cols))
        selector = SelectKBest(score_func=score_func, k=top_k)

        X, y = self._labelled_rows(feature_cols)
        selector.fit(_impute_medians(X), y)

        scores = dict(zip(feature_cols, selector.scores_))
        scored = _with_scores(scores)
        selected = [col for col, chosen in zip(feature_cols, selector.get_support()) if chosen and col in scored]
        self._store_scores('statistical_test', scores)
        self.selected_features = selected

        return selected

    def select_by_importance(self, k: int = FEATURES_TO_KEEP,
                             task: str = 'classification',
                             n_estimators: int = FOREST_TREES,
                             random_state: Optional[int] = RANDOM_STATE,
                             exclude_columns: Optional[List[str]] = None,
                             include_categorical: bool = False) -> List[str]:
        """
        Select features using random forest feature importance.

        For scoring only, rows with a missing target are ignored and missing
        numeric values are filled with the column median, with a warning.

        Args:
            k: Number of top features to select
            task: 'classification' or 'regression', which decides the model used
            n_estimators: Number of trees in the forest
            random_state: Seed for the forest
            exclude_columns: Columns to exclude from consideration (target is
                always excluded automatically)
            include_categorical: If True, string, categorical and boolean columns
                compete with the numeric ones. They are turned into integer codes
                for scoring only, with missing values as a category of their own.
                Columns with a single value are left out, and so, with a warning,
                are dates and times, unhashable values, and columns that look like
                identifiers (more than 20 distinct values, making up over half of
                the non-missing values).

        Returns:
            List of selected feature names, most important first

        Raises:
            ValueError: If target_column is not set
            ValidationError: If k is not a whole number from 0 up
            ColumnNotFoundError: If target_column is not found in the dataframe
            InfiniteValuesError: If a feature has infinite values
            Exception: Errors from the model are not caught, such as a ValueError
                for text labels with task='regression'
        """
        check_whole_number('k', k, 0)
        _check_task(task)
        X, y = self._model_data(exclude_columns, include_categorical)
        if X.columns.empty:
            return self._select_best({}, 'importance', k)

        model = _forest(task, n_estimators, random_state).fit(X, y)
        return self._select_best(dict(zip(X.columns, model.feature_importances_)), 'importance', k)

    def select_by_permutation(self, k: int = FEATURES_TO_KEEP,
                              task: str = 'classification',
                              n_estimators: int = FOREST_TREES,
                              random_state: Optional[int] = RANDOM_STATE,
                              exclude_columns: Optional[List[str]] = None,
                              include_categorical: bool = False,
                              groups: Optional[str] = None,
                              folds: int = CROSS_VALIDATION_FOLDS,
                              n_repeats: int = PERMUTATION_REPEATS) -> List[str]:
        """
        Select features by how much worse a random forest predicts without them.

        A forest learns from some of the rows. Then one feature at a time is shuffled
        in the other rows, and its score is how much worse the predictions become.
        select_by_importance() is faster, but overrates features with many different
        values, even noise. This method doesn't.

        The scores are the loss of ROC AUC for classification and of R-squared for
        regression. A score near 0 means that the feature doesn't help. Features that
        say the same share their importance, so remove copies first, for example with
        select_by_correlation().

        Missing values are treated as in select_by_importance().

        Args:
            k: Number of top features to select
            task: 'classification' or 'regression', which decides the model used
            n_estimators: Number of trees in each forest
            random_state: Seed for the folds, the forests and the shuffling
            exclude_columns: Columns to exclude. The target and groups are always excluded
            include_categorical: As in select_by_importance()
            groups: A column whose rows with the same value stay in the same fold, such as a
                customer number, if several rows belong to one customer
            folds: How many parts to split the rows into. Each is held out once
            n_repeats: How often to shuffle each feature per fold

        Returns:
            List of selected feature names, most important first

        Raises:
            ValueError: If target_column is not set
            ValidationError: If k, folds or n_repeats is not a valid whole number
            ColumnNotFoundError: If the target or groups column is not in the dataframe
            InsufficientDataError: If a class or the groups can't be split into folds
            InfiniteValuesError: If a feature has infinite values

        Example:
            >>> selector = FeatureSelector(df, 'churned')
            >>> selector.select_by_permutation(k=10, groups='customer_id')
            >>> selector.get_feature_importance_df()
        """
        check_whole_number('k', k, 0)
        _check_task(task)
        check_whole_number('folds', folds, 2)
        check_whole_number('n_repeats', n_repeats, 1)
        if groups is not None:
            if groups not in self.df.columns:
                raise ColumnNotFoundError(groups, available_columns=list(self.df.columns))
            exclude_columns = [*self._with_target(exclude_columns), groups]
        X, y = self._model_data(exclude_columns, include_categorical)
        if X.columns.empty:
            return self._select_best({}, 'permutation', k)

        labels = pd.factorize(y)[0] if task == 'classification' else None
        group_values = None if groups is None else self.df.loc[self.df[self.target_column].notna(), groups]
        numbers = assign_folds(len(X), folds, random_state, labels, group_values)
        target = to_floats(y).to_numpy() if labels is None else labels
        scoring = 'r2' if labels is None else 'roc_auc' if labels.max() < 2 else 'roc_auc_ovr'

        losses = []
        for fold in range(folds):
            held_out = numbers == fold
            if labels is not None and any(len(np.unique(part)) <= labels.max() for part in (
                    labels[held_out], labels[~held_out])):
                continue  # ROC AUC needs every class
            model = _forest(task, n_estimators, random_state).fit(X[~held_out], target[~held_out])
            model.set_params(n_jobs=1)  # many small predictions: starting threads for each takes longer
            with parallel_backend('threading'):  # processes would each need a copy of the data
                result = permutation_importance(model, X[held_out], target[held_out], scoring=scoring,
                                                n_repeats=n_repeats, random_state=random_state,
                                                n_jobs=-1 if held_out.sum() >= MIN_THREADED_ROWS else 1)
            losses.append(result.importances_mean)
        if not losses:
            raise InsufficientDataError(f"{folds} folds that all hold every class of '{self.target_column}'",
                                        required=folds, actual=int(np.bincount(labels).min()))
        if len(losses) < folds:
            logger.warning(f"Only {len(losses)} of {folds} folds hold every class. The scores come from those")
        return self._select_best(dict(zip(X.columns, np.mean(losses, axis=0).tolist())), 'permutation', k)

    def _model_data(self, exclude_columns: Optional[List[str]],
                    include_categorical: bool) -> Tuple[pd.DataFrame, pd.Series]:
        """Return the features as numbers, for scoring only, and the target, for the rows where it is known."""
        if self.target_column is None:
            raise ValueError("target_column must be specified for this method")

        if self.target_column not in self.df.columns:
            raise ColumnNotFoundError(self.target_column, available_columns=list(self.df.columns))

        exclude_columns = self._with_target(exclude_columns)

        numeric_cols = get_feature_columns(self.df, exclude_columns, numeric_only=True)
        candidates = numeric_cols
        if include_categorical:
            candidates = [col for col in self.df.columns if col not in exclude_columns]

        X, y = self._labelled_rows(candidates)
        encoded = encode_categories(X[[col for col in candidates if col not in numeric_cols]])
        feature_cols = [col for col in candidates if col in numeric_cols or col in encoded.columns]

        if not feature_cols:
            logger.warning("No usable features available for importance-based selection")
            return X[[]], y
        return pd.concat([_impute_medians(X[numeric_cols]), encoded], axis=1)[feature_cols], y

    def _select_best(self, scores: Dict[str, float], score_type: str, k: int) -> List[str]:
        """Store the scores and select the k features with the highest ones."""
        self._store_scores(score_type, scores)
        self.selected_features = sorted(scores, key=lambda col: scores[col], reverse=True)[:k]
        return self.selected_features

    def check_stability(self, method: str = 'importance', k: int = FEATURES_TO_KEEP,
                        n_samples: int = STABILITY_SAMPLES, random_state: int = RANDOM_STATE,
                        **options: Any) -> SelectionStability:
        """
        Find out how much a selection depends on which rows happen to be in the data.

        Repeats the selection on random halves of the rows. A feature that is chosen in
        almost every half is a safe choice. One that is chosen in some could be noise, or
        interchangeable with a similar feature.

        The stored scores and selected features don't change.

        Args:
            method: 'importance', 'permutation', 'target_correlation' or 'statistical_test'
            k: Number of features to select each time
            n_samples: How many halves to draw
            random_state: Seed for drawing them
            **options: Other options of the selection method, such as task='regression'

        Returns:
            SelectionStability. Its to_frame() has the columns 'feature' and 'selected', the
            share of halves in which the feature was selected

        Raises:
            InvalidMethodError: If method is unknown
            ValidationError: If n_samples is not a whole number from 1 up
            Exception: Errors from the selection method are not caught

        Example:
            >>> selector.check_stability('importance', k=5, task='classification').to_frame()
        """
        if method not in RANKING_METHODS:
            raise InvalidMethodError(method, RANKING_METHODS)
        check_whole_number('n_samples', n_samples, 1)
        random = np.random.RandomState(random_state)
        rows = max(1, int(len(self.df) * STABILITY_SHARE))
        counts: Dict[str, int] = {}
        for _ in range(n_samples):
            sample = FeatureSelector(self.df.iloc[random.permutation(len(self.df))[:rows]], self.target_column)
            selected = getattr(sample, f'select_by_{method}')(k=k, **options)
            for feature in next(reversed(sample.feature_scores.values()), {}):
                counts[feature] = counts.get(feature, 0) + (feature in selected)
        table = pd.DataFrame({'feature': list(counts), 'selected': [count / n_samples for count in counts.values()]})
        return SelectionStability(method=method, k=k, n_samples=n_samples, table=table.sort_values(
            'selected', ascending=False, kind='stable', ignore_index=True))

    def select_by_missing_values(self, threshold: float = 0.5,
                                  exclude_columns: Optional[List[str]] = None) -> List[str]:
        """
        Select features with missing values below threshold.

        Args:
            threshold: Maximum share of missing values, between 0 and 1
            exclude_columns: Columns to leave out. The target is always left out.

        Returns:
            List of selected feature names
        """
        exclude_columns = self._with_target(exclude_columns)

        feature_cols = [col for col in self.df.columns if col not in exclude_columns]

        # Without rows, nothing is missing
        missing_ratios = self.df[feature_cols].isnull().sum() / max(len(self.df), 1)
        selected = missing_ratios[missing_ratios <= threshold].index.tolist()

        self.selected_features = selected
        self._store_scores('missing_ratios', missing_ratios.to_dict())

        return selected

    def get_feature_importance_df(self, sort: bool = True) -> pd.DataFrame:
        """
        Get a dataframe of feature scores from the last selection method.

        Args:
            sort: If True, highest score first

        Returns:
            DataFrame with feature, score and score_type, empty if nothing was scored
        """
        if not self.feature_scores:
            logger.warning("No feature scores available. Run a selection method first")
            return pd.DataFrame()

        latest_score_type = next(reversed(self.feature_scores))
        scores = self.feature_scores[latest_score_type]

        df_scores = pd.DataFrame({
            'feature': scores.keys(),
            'score': scores.values(),
            'score_type': latest_score_type
        })

        if sort:
            df_scores = df_scores.sort_values('score', ascending=False)

        return df_scores.reset_index(drop=True)

    def apply_selection(self, selected_features: Optional[List[str]] = None,
                        keep_target: bool = True) -> pd.DataFrame:
        """
        Return a copy of the dataframe with only the selected features.

        Args:
            selected_features: Columns to keep. An empty list keeps no features.
                If None, the result of the last selection is used, and if that is
                empty the whole dataframe is returned with a warning.
            keep_target: If True, the target column is kept as well

        Returns:
            DataFrame with the selected columns; names not found are ignored
        """
        if selected_features is None:
            selected_features = self.selected_features
            if not selected_features:
                logger.warning("No features selected. Returning original dataframe")
                return self.df.copy()

        cols_to_keep = selected_features.copy()

        if keep_target and self.target_column is not None:
            if self.target_column not in cols_to_keep:
                cols_to_keep.append(self.target_column)

        valid_cols = [col for col in cols_to_keep if col in self.df.columns]

        return self.df[valid_cols].copy()

    def get_selected_features(self) -> List[str]:
        """Return the list of selected features."""
        return self.selected_features.copy()


def select_features_auto(df: pd.DataFrame,
                          target_column: str,
                          task: Optional[str] = None,
                          max_features: int = 20,
                          variance_threshold: float = 0.0,
                          correlation_threshold: float = 0.9,
                          include_categorical: bool = True) -> Tuple[pd.DataFrame, 'FeatureSelector']:
    """
    Automatically select features using a 3-step pipeline: variance
    thresholding, correlation filtering, and importance-based selection.

    The first two steps apply to numeric features only. Categorical and boolean
    features join at the importance step.

    Args:
        df: Input pandas DataFrame
        target_column: Name of the target column (must exist in df)
        task: 'classification' or 'regression'. Decides how features are related
            to the target in step 2 and which model is used in step 3. The default
            is 'classification'. Version 4.0 will decide from the target
        max_features: Maximum number of features to keep after the final
            importance-based selection step, numeric and categorical combined
        variance_threshold: Numeric features with variance at or below this are
            dropped in step 1. The default of 0 drops only constant features;
            higher values make the result depend on the features' units
        correlation_threshold: Maximum pairwise correlation allowed between
            two numeric features. Above it, step 2 keeps the one more strongly
            related to the target
        include_categorical: If True, string, categorical and boolean columns
            compete in step 3, except constant, datetime and identifier-like
            ones (see FeatureSelector.select_by_importance). If False, they are
            dropped

    Returns:
        A 2-tuple ``(result_df, selector)``:
            - ``result_df`` (pd.DataFrame): DataFrame containing only the
              finally selected features plus the target column. Values are as in
              df, including rows with a missing target, which are only left out
              of scoring
            - ``selector`` (FeatureSelector): The FeatureSelector instance
              used for the final (importance) step, so callers can inspect
              ``selector.selected_features`` / ``selector.feature_scores``
              after the pipeline runs

    Raises:
        ColumnNotFoundError: If target_column is not found in df
        Exception: Errors from the variance step or the model are not caught,
            such as a ValueError for infinite values

    Example:
        >>> selected_df, selector = select_features_auto(df, 'target', task='classification')
        >>> selector.selected_features
        ['feature1', 'feature3', 'feature7']
    """
    check_whole_number('max_features', max_features, 0)
    selector = FeatureSelector(df, target_column)
    if task is None:
        task = 'classification'
        if detect_task(df[target_column].dropna()) != task:
            warn_about_4_0("select_features_auto() will use regression for this target, unless you pass "
                           "task='classification'. Pass the task to get the same result in both versions")
    _check_task(task)

    logger.info("Step 1: Removing low variance features...")
    variance_features = selector.select_by_variance(threshold=variance_threshold)
    logger.info(f"  - {len(variance_features)} features passed variance threshold")

    logger.info("Step 2: Removing highly correlated features...")
    df_variance = selector.apply_selection(variance_features, keep_target=True)
    selector_corr = FeatureSelector(df_variance, target_column)
    correlation_features = selector_corr.select_by_correlation(
        threshold=correlation_threshold, task=task
    )
    logger.info(f"  - {len(correlation_features)} features after correlation filtering")

    logger.info("Step 3: Selecting top features by importance...")
    candidates = correlation_features
    if include_categorical:
        dropped = set(get_numeric_columns(selector.df)) - set(correlation_features)
        candidates = [col for col in selector.df.columns if col not in dropped and col != target_column]
    df_candidates = selector.apply_selection(candidates, keep_target=True)
    selector_final = FeatureSelector(df_candidates, target_column)
    final_features = selector_final.select_by_importance(
        k=max_features, task=task, include_categorical=include_categorical
    )
    logger.info(f"  - {len(final_features)} final features selected")

    logger.info("Final selected features:")
    for i, feat in enumerate(final_features, 1):
        logger.info(f"  {i}. {feat}")

    unusable = [column for column in final_features if not is_numeric(selector.df[column])]
    if unusable:
        warn_about_4_0(f"select_features_auto() will return columns that a model can use instead of {unusable}. "
                       "Encode them before the selection, or pass include_categorical=False")
    result_df = selector_final.apply_selection(final_features, keep_target=True)
    return result_df, selector_final
