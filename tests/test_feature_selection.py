"""
Tests for feature_selection module.

Covers FeatureSelector's variance/correlation/target-correlation filtering,
statistical tests, tree-based importance, missing-value filtering, and the
select_features_auto() convenience pipeline. Includes regression tests for
bugs found during a dedicated audit of this previously-untested file:

- select_features_auto() type hint/docstring vs. actual tuple return
- select_by_missing_values() mutating the caller's exclude_columns list
- select_by_target_correlation() crashing with a raw pandas ValueError on
  non-numeric (classification) targets instead of raising a project exception
- select_by_statistical_test() silently falling back to f_classif for an
  unrecognized score_func string instead of raising InvalidMethodError
"""

import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import FeatureSelector, select_features_auto
from feature_engineering_tk.exceptions import ColumnNotFoundError, DataTypeError, InvalidMethodError


@pytest.fixture
def classification_df():
    """Numeric features + a numeric binary target, with some redundancy."""
    np.random.seed(42)
    n = 200
    feature1 = np.random.randn(n)
    df = pd.DataFrame({
        'feature1': feature1,
        # near-duplicate of feature1 -> highly correlated pair
        'feature1_dup': feature1 + np.random.randn(n) * 0.01,
        'feature2': np.random.randn(n),
        'constant': np.full(n, 5.0),  # zero variance
        'target': (feature1 + np.random.randn(n) * 0.1 > 0).astype(int),
    })
    return df


@pytest.fixture
def regression_df():
    np.random.seed(0)
    n = 150
    feature1 = np.random.randn(n)
    feature2 = np.random.randn(n)
    df = pd.DataFrame({
        'feature1': feature1,
        'feature2': feature2,
        'noise': np.random.randn(n),
        'target': feature1 * 3 + feature2 * 0.5 + np.random.randn(n) * 0.1,
    })
    return df


class TestSelectByVariance:
    """Tests for select_by_variance()."""

    def test_removes_constant_columns(self, classification_df):
        selector = FeatureSelector(classification_df, target_column='target')
        selected = selector.select_by_variance(threshold=0.01)

        assert 'constant' not in selected
        assert 'feature1' in selected
        assert 'target' not in selected  # target always excluded

    def test_target_automatically_excluded(self, classification_df):
        selector = FeatureSelector(classification_df, target_column='target')
        selected = selector.select_by_variance(threshold=0.0)
        assert 'target' not in selected

    def test_updates_selected_features_and_scores(self, classification_df):
        selector = FeatureSelector(classification_df, target_column='target')
        selected = selector.select_by_variance(threshold=0.0)

        assert selector.selected_features == selected
        assert 'variance' in selector.feature_scores

    def test_no_numeric_features_returns_empty(self):
        df = pd.DataFrame({'cat': ['a', 'b', 'c'], 'target': [0, 1, 0]})
        selector = FeatureSelector(df, target_column='target')
        selected = selector.select_by_variance()
        assert selected == []

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        selector = FeatureSelector(df, target_column=None)
        selected = selector.select_by_variance()
        assert selected == []

    def test_no_feature_passes_returns_empty(self):
        df = pd.DataFrame({'c1': [1.0] * 5, 'c2': [2] * 5, 'target': [0, 1, 0, 1, 0]})
        selector = FeatureSelector(df, target_column='target')
        assert selector.select_by_variance() == []
        assert set(selector.feature_scores['variance']) == {'c1', 'c2'}

    def test_infinite_values_still_raise(self):
        df = pd.DataFrame({'x': [1.0, np.inf, 2.0], 'target': [0, 1, 0]})
        with pytest.raises(ValueError, match="'x'.*infinite"):
            FeatureSelector(df, target_column='target').select_by_variance()

    def test_no_target_column_still_works(self, classification_df):
        df = classification_df.drop(columns=['target'])
        selector = FeatureSelector(df, target_column=None)
        selected = selector.select_by_variance(threshold=0.01)
        assert 'constant' not in selected
        assert 'feature1' in selected


class TestSelectByCorrelation:
    """Tests for select_by_correlation()."""

    def test_drops_one_of_highly_correlated_pair(self, classification_df):
        selector = FeatureSelector(classification_df, target_column='target')
        selected = selector.select_by_correlation(threshold=0.9)

        # feature1 and feature1_dup are ~perfectly correlated; only one survives
        assert not ({'feature1', 'feature1_dup'} <= set(selected))
        assert 'feature2' in selected

    def test_keeps_correlated_feature_more_related_to_target(self):
        """The more predictive of a correlated pair is kept, wherever it sits."""
        rng = np.random.RandomState(0)
        strong = rng.normal(size=300)
        df = pd.DataFrame({
            'weak': strong + rng.normal(size=300) * 0.3,
            'strong': strong,
            'target': strong * 2 + rng.normal(size=300) * 0.1,
        })
        for columns in (['weak', 'strong', 'target'], ['strong', 'weak', 'target']):
            selector = FeatureSelector(df[columns], target_column='target')
            assert selector.select_by_correlation(threshold=0.9) == ['strong']
            assert selector.selected_features == ['strong']

    def test_no_target_keeps_earlier_column(self, classification_df):
        df = classification_df.drop(columns=['target', 'constant'])
        selector = FeatureSelector(df)
        assert selector.select_by_correlation(threshold=0.9) == ['feature1', 'feature2']

    def test_rescaled_duplicate_is_a_tie_broken_by_column_order(self):
        """Rounding noise in the strengths must not decide between equals."""
        rng = np.random.RandomState(3)
        a = rng.normal(size=101)
        y = a + rng.normal(size=101)
        for scale in (0.1, 0.3, 3.7, 1e-6, -7.1):
            for target, task in ((y, None), ((y > 0).astype(int), 'classification')):
                df = pd.DataFrame({'a': a, 'b': a * scale, 'target': target})
                selector = FeatureSelector(df, target_column='target')
                assert selector.select_by_correlation(threshold=0.9, task=task) == ['a']

    @pytest.fixture
    def class_code_df(self):
        """'separates' splits the classes best, but not linearly in their codes."""
        rng = np.random.RandomState(0)
        code = np.repeat([0, 1, 2], 100)
        separates = np.array([0.0, 5.0, 0.0])[code] + rng.normal(size=300) * 0.1
        return pd.DataFrame({
            'linear_in_code': separates + 0.4 * code + rng.normal(size=300) * 0.8,
            'separates': separates,
            'target': code,
        })

    def test_classification_codes_use_eta_squared(self, class_code_df):
        selector = FeatureSelector(class_code_df, target_column='target')
        assert selector.select_by_correlation(threshold=0.8, task='classification') == ['separates']
        assert selector.select_by_correlation(threshold=0.8) == ['linear_in_code']

    def test_string_target_uses_eta_squared(self, class_code_df):
        df = class_code_df.assign(target=class_code_df['target'].map({0: 'x', 1: 'y', 2: 'z'}))
        selector = FeatureSelector(df, target_column='target')
        assert selector.select_by_correlation(threshold=0.8) == ['separates']

    def test_greedy_keeps_feature_only_correlated_with_a_dropped_one(self):
        rng = np.random.RandomState(1)
        a, c = rng.normal(size=(2, 2000))
        df = pd.DataFrame({'a': a, 'middle': a + c, 'c': c, 'target': a + 0.9 * c})
        # middle correlates ~0.7 with both, and is the strongest
        selector = FeatureSelector(df, target_column='target')
        assert selector.select_by_correlation(threshold=0.6) == ['middle']
        # without a target, c is correlated only with the already dropped middle
        selector = FeatureSelector(df.drop(columns='target'))
        assert selector.select_by_correlation(threshold=0.6) == ['a', 'c']

    def test_undefined_target_strength_ranks_last(self):
        """'early' never overlaps a known target, so its strength is NaN."""
        rng = np.random.RandomState(0)
        x = rng.normal(size=100)
        df = pd.DataFrame({'early': x, 'full': x, 'target': x})
        df.loc[50:, 'early'] = np.nan
        df.loc[:49, 'target'] = np.nan
        for task in (None, 'classification'):
            data = df if task is None else df.assign(target=(df['target'] > 0).where(df['target'].notna()))
            selector = FeatureSelector(data, target_column='target')
            assert selector.select_by_correlation(threshold=0.9, task=task) == ['full']

    def test_target_excluded_from_correlation_check(self, classification_df):
        selector = FeatureSelector(classification_df, target_column='target')
        selected = selector.select_by_correlation(threshold=0.5)
        assert 'target' not in selected

    def test_fewer_than_two_features_returns_as_is(self):
        df = pd.DataFrame({'feature1': [1, 2, 3, 4], 'target': [0, 1, 0, 1]})
        selector = FeatureSelector(df, target_column='target')
        selected = selector.select_by_correlation()
        assert selected == ['feature1']

    def test_no_correlated_pairs_keeps_all(self, regression_df):
        df = regression_df.drop(columns=['target'])
        selector = FeatureSelector(df, target_column=None)
        selected = selector.select_by_correlation(threshold=0.99)
        assert set(selected) == set(df.columns)


class TestSelectByTargetCorrelation:
    """Tests for select_by_target_correlation(), including bug #3 regression."""

    def test_selects_top_k_by_absolute_correlation(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        selected = selector.select_by_target_correlation(k=2)

        assert len(selected) == 2
        assert 'feature1' in selected  # strongest signal by construction

    def test_no_target_column_set_raises(self, regression_df):
        selector = FeatureSelector(regression_df, target_column=None)
        with pytest.raises(ValueError, match="target_column must be specified"):
            selector.select_by_target_correlation()

    def test_target_not_in_dataframe_raises(self, regression_df):
        """Regression test: this used to raise a plain ValueError; it now
        raises ColumnNotFoundError (NOT a ValueError subclass), a breaking
        change for anyone catching ValueError specifically here."""
        selector = FeatureSelector(regression_df, target_column='does_not_exist')
        with pytest.raises(ColumnNotFoundError, match="not found in dataframe"):
            selector.select_by_target_correlation()

    def test_non_numeric_target_raises_datatype_error(self, classification_df):
        """Regression test for bug #3: string-label target used to crash with
        a raw pandas ValueError from corrwith(); it must now raise the
        project's DataTypeError with a clear message instead."""
        df = classification_df.copy()
        df['target'] = df['target'].map({0: 'no', 1: 'yes'})

        selector = FeatureSelector(df, target_column='target')
        with pytest.raises(DataTypeError):
            selector.select_by_target_correlation()

    def test_k_larger_than_available_features_returns_all(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        selected = selector.select_by_target_correlation(k=1000)
        assert len(selected) == 3  # feature1, feature2, noise

    def test_feature_scores_recorded(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        selector.select_by_target_correlation(k=2)
        assert 'correlation_with_target' in selector.feature_scores


class TestSelectByStatisticalTest:
    """Tests for select_by_statistical_test(), including bug #4 regression."""

    def test_classification_default_score_func(self, classification_df):
        selector = FeatureSelector(classification_df, target_column='target')
        selected = selector.select_by_statistical_test(k=2, task='classification')
        assert len(selected) == 2
        assert 'statistical_test' in selector.feature_scores

    def test_regression_default_score_func(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        selected = selector.select_by_statistical_test(k=2, task='regression')
        assert len(selected) == 2

    def test_valid_score_func_string(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        selected = selector.select_by_statistical_test(k=2, score_func='f_regression')
        assert len(selected) == 2

    def test_invalid_score_func_string_raises(self, regression_df):
        """Regression test for bug #4: a typo'd score_func used to silently
        fall back to f_classif instead of raising."""
        selector = FeatureSelector(regression_df, target_column='target')
        with pytest.raises(InvalidMethodError):
            selector.select_by_statistical_test(k=2, score_func='f_clasif')

    def test_invalid_score_func_message_lists_valid_options(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        with pytest.raises(InvalidMethodError, match="f_regression"):
            selector.select_by_statistical_test(k=2, score_func='not_a_real_func')

    def test_callable_score_func_accepted(self, regression_df):
        from sklearn.feature_selection import f_regression
        selector = FeatureSelector(regression_df, target_column='target')
        selected = selector.select_by_statistical_test(k=2, score_func=f_regression)
        assert len(selected) == 2

    def test_no_target_column_raises(self, regression_df):
        selector = FeatureSelector(regression_df, target_column=None)
        with pytest.raises(ValueError, match="target_column must be specified"):
            selector.select_by_statistical_test()

    def test_target_not_found_raises(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='missing')
        with pytest.raises(ColumnNotFoundError, match="not found in dataframe"):
            selector.select_by_statistical_test()


class TestSelectByImportance:
    """Tests for select_by_importance()."""

    def test_classification_importance(self, classification_df):
        selector = FeatureSelector(classification_df, target_column='target')
        selected = selector.select_by_importance(k=2, task='classification', n_estimators=10)
        assert len(selected) == 2
        assert 'importance' in selector.feature_scores

    def test_regression_importance(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        selected = selector.select_by_importance(k=2, task='regression', n_estimators=10)
        assert len(selected) == 2
        # feature1 should dominate by construction
        assert 'feature1' in selected

    def test_no_target_column_raises(self, regression_df):
        selector = FeatureSelector(regression_df, target_column=None)
        with pytest.raises(ValueError, match="target_column must be specified"):
            selector.select_by_importance()

    def test_target_not_found_raises(self, regression_df):
        """Regression test: this used to raise a plain ValueError; it now
        raises ColumnNotFoundError (NOT a ValueError subclass), a breaking
        change for anyone catching ValueError specifically here."""
        selector = FeatureSelector(regression_df, target_column='missing')
        with pytest.raises(ColumnNotFoundError, match="not found in dataframe"):
            selector.select_by_importance()

    def test_k_larger_than_features_returns_all(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        selected = selector.select_by_importance(k=100, task='regression', n_estimators=10)
        assert len(selected) == 3


class TestMissingDataInScoring:
    """Missing values in the target or features for the scoring methods."""

    METHODS = ['select_by_statistical_test', 'select_by_importance']

    @pytest.mark.parametrize('method', METHODS)
    @pytest.mark.parametrize('task', ['classification', 'regression'])
    def test_missing_target_and_feature_values(self, regression_df, method, task, caplog):
        df = regression_df.copy()
        if task == 'classification':
            df['target'] = (df['target'] > 0).astype(float)
        df.loc[0, 'target'] = np.nan
        df.loc[5:9, 'feature1'] = np.nan
        before = df.copy()
        selector = FeatureSelector(df, target_column='target')

        with caplog.at_level('WARNING'):
            selected = getattr(selector, method)(k=1, task=task)

        assert selected == ['feature1']
        assert 'missing target' in caplog.text
        assert 'median' in caplog.text
        # imputation is for scoring only
        pd.testing.assert_frame_equal(selector.df, before)
        pd.testing.assert_frame_equal(df, before)

    @pytest.mark.parametrize('method', METHODS)
    def test_complete_data_logs_no_warning(self, regression_df, method, caplog):
        selector = FeatureSelector(regression_df, target_column='target')
        with caplog.at_level('WARNING'):
            getattr(selector, method)(k=1, task='regression')
        assert caplog.text == ''

    @pytest.mark.parametrize('method', METHODS)
    def test_nullable_and_all_missing_features(self, method):
        x = np.arange(60)
        df = pd.DataFrame({
            'nullable': pd.array(x, dtype='Int64'),
            'empty': np.full(60, np.nan),
            'target': (x > 29).astype(int),
        })
        df.loc[3, 'nullable'] = pd.NA  # odd count left; even counts give x.5 medians
        df.loc[4, 'nullable'] = pd.NA
        selector = FeatureSelector(df, target_column='target')
        assert getattr(selector, method)(k=1) == ['nullable']

    @pytest.mark.parametrize('method', METHODS)
    @pytest.mark.parametrize('labels', [(True, False), ('yes', 'no'), (1, 0)])
    def test_object_target_with_missing_label(self, method, labels):
        x = np.arange(60)
        target = pd.Series([labels[0] if v > 29 else labels[1] for v in x], dtype=object)
        target[0] = None
        df = pd.DataFrame({'x': x, 'target': target})
        selector = FeatureSelector(df, target_column='target')
        assert getattr(selector, method)(k=1) == ['x']

    @pytest.mark.parametrize('method', METHODS)
    def test_integer_column_names_with_missing_values(self, method):
        x = np.arange(60.0)
        df = pd.DataFrame({1: x, 2: (x > 29).astype(int)})
        df.loc[3, 1] = np.nan
        assert getattr(FeatureSelector(df, target_column=2), method)(k=1) == [1]

    @pytest.mark.parametrize('method', METHODS)
    def test_estimator_errors_propagate(self, regression_df, method):
        df = regression_df.copy()
        df['target'] = 'label'
        df.loc[::2, 'target'] = 'other'
        selector = FeatureSelector(df, target_column='target')
        with pytest.raises((ValueError, TypeError)):  # type depends on the scorer
            getattr(selector, method)(task='regression')

    @pytest.mark.parametrize('method', METHODS)
    def test_all_target_values_missing_raises(self, regression_df, method):
        df = regression_df.assign(target=np.nan)
        with pytest.raises(ValueError):
            getattr(FeatureSelector(df, target_column='target'), method)(task='regression')


class TestImportanceWithCategoricals:
    """Tests for select_by_importance(include_categorical=True)."""

    @pytest.fixture
    def categorical_df(self):
        rng = np.random.RandomState(0)
        n = 200
        target = rng.randint(0, 2, n)
        colour = np.where(target == 1, rng.choice(['red', 'blue'], n), rng.choice(['green', 'grey'], n))
        return pd.DataFrame({
            'noise': rng.normal(size=n),
            'colour': colour,
            'target': target,
        })

    def test_categoricals_ignored_by_default(self, categorical_df):
        selector = FeatureSelector(categorical_df, target_column='target')
        assert selector.select_by_importance() == ['noise']

    @pytest.mark.parametrize('dtype', [object, 'category', 'string'])
    def test_categorical_scored(self, categorical_df, dtype):
        df = categorical_df.astype({'colour': dtype})
        selector = FeatureSelector(df, target_column='target')
        assert selector.select_by_importance(k=1, include_categorical=True) == ['colour']
        assert set(selector.feature_scores['importance']) == {'noise', 'colour'}
        # the original column comes back, not its codes
        pd.testing.assert_series_equal(selector.apply_selection()['colour'], df['colour'])

    @pytest.mark.parametrize('dtype', ['bool', 'boolean'])
    def test_boolean_scored(self, categorical_df, dtype):
        df = categorical_df.assign(flag=(categorical_df['target'] == 1).astype(dtype))
        selector = FeatureSelector(df.drop(columns='colour'), target_column='target')
        assert selector.select_by_importance(k=1, include_categorical=True) == ['flag']

    @pytest.mark.parametrize('dtype', [object, 'category', 'string'])
    def test_missing_category_gets_its_own_code(self, dtype):
        """Only missingness separates the classes here."""
        rng = np.random.RandomState(0)
        target = rng.randint(0, 2, 200)
        cat = pd.Series(['a'] * 200, dtype=object)
        cat[target == 1] = None
        df = pd.DataFrame({'noise': rng.normal(size=200), 'cat': cat.astype(dtype), 'target': target})
        selector = FeatureSelector(df, target_column='target')
        assert selector.select_by_importance(k=1, include_categorical=True) == ['cat']
        assert selector.feature_scores['importance']['cat'] > 0.9

    def test_datetime_and_id_columns_skipped_with_warning(self, categorical_df, caplog):
        n = len(categorical_df)
        dates = pd.date_range('2024-01-01', periods=n)
        ids = pd.Series([f'id{i}' for i in range(n)])
        df = categorical_df.assign(
            when=dates,
            when_tz=dates.tz_localize('UTC'),
            month=dates.to_period('M'),
            day_object=pd.Series([pd.Timestamp('2024-01-01').date()] * n, dtype=object),
            id_str=ids,
            id_cat=ids.astype('category'),
            id_sparse=ids.where(ids.index % 4 == 0),
        )
        selector = FeatureSelector(df, target_column='target')
        with caplog.at_level('WARNING'):
            selected = selector.select_by_importance(k=50, include_categorical=True)
        assert set(selected) == {'noise', 'colour'}
        for column in ('when', 'when_tz', 'month', 'day_object', 'id_str', 'id_cat', 'id_sparse'):
            assert f"'{column}'" in caplog.text

    def test_few_distinct_values_not_treated_as_id(self):
        df = pd.DataFrame({'cat': [f'v{i}' for i in range(20)], 'target': [0, 1] * 10})
        selector = FeatureSelector(df, target_column='target')
        assert selector.select_by_importance(include_categorical=True) == ['cat']

    def test_unhashable_values_skipped_with_warning(self, categorical_df, caplog):
        df = categorical_df.assign(lists=[[i] for i in range(len(categorical_df))])
        selector = FeatureSelector(df, target_column='target')
        with caplog.at_level('WARNING'):
            selected = selector.select_by_importance(include_categorical=True)
        assert set(selected) == {'noise', 'colour'}
        assert "'lists'" in caplog.text

    def test_excluded_categorical_not_scored(self, categorical_df):
        selector = FeatureSelector(categorical_df, target_column='target')
        selected = selector.select_by_importance(include_categorical=True, exclude_columns=['colour'])
        assert selected == ['noise']


class TestSelectByMissingValues:
    """Tests for select_by_missing_values(), including bug #2 regression."""

    @pytest.fixture
    def missing_df(self):
        return pd.DataFrame({
            'low_missing': [1, 2, np.nan, 4, 5],       # 20% missing
            'high_missing': [1, np.nan, np.nan, np.nan, 5],  # 60% missing
            'no_missing': [1, 2, 3, 4, 5],
            'target': [0, 1, 0, 1, 0],
        })

    def test_filters_by_threshold(self, missing_df):
        selector = FeatureSelector(missing_df, target_column='target')
        selected = selector.select_by_missing_values(threshold=0.5)

        assert 'low_missing' in selected
        assert 'high_missing' not in selected
        assert 'no_missing' in selected

    def test_exclude_columns_not_mutated(self, missing_df):
        """Regression test for bug #2: calling the method twice with the same
        exclude_columns list object must not grow that list via .append()."""
        selector = FeatureSelector(missing_df, target_column='target')
        exclude = ['no_missing']

        selector.select_by_missing_values(threshold=0.5, exclude_columns=exclude)
        assert exclude == ['no_missing']

        selector.select_by_missing_values(threshold=0.5, exclude_columns=exclude)
        assert exclude == ['no_missing']

    def test_target_excluded_by_default(self, missing_df):
        selector = FeatureSelector(missing_df, target_column='target')
        selected = selector.select_by_missing_values(threshold=1.0)
        assert 'target' not in selected

    def test_no_features_survive_returns_empty(self, missing_df):
        selector = FeatureSelector(missing_df, target_column='target')
        selected = selector.select_by_missing_values(threshold=0.0)
        # high_missing (60%) and low_missing (20%) both exceed a 0.0 threshold
        assert 'high_missing' not in selected
        assert 'low_missing' not in selected
        assert 'no_missing' in selected

    def test_feature_scores_recorded(self, missing_df):
        selector = FeatureSelector(missing_df, target_column='target')
        selector.select_by_missing_values(threshold=0.5)
        assert 'missing_ratios' in selector.feature_scores


class TestGetFeatureImportanceDf:
    """Tests for get_feature_importance_df()."""

    def test_no_scores_returns_empty_dataframe(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        result = selector.get_feature_importance_df()
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_returns_latest_score_type_sorted(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        selector.select_by_variance(threshold=0.0)
        selector.select_by_target_correlation(k=3)

        result = selector.get_feature_importance_df(sort=True)

        assert list(result.columns) == ['feature', 'score', 'score_type']
        assert (result['score_type'] == 'correlation_with_target').all()
        # Sorted descending by score
        assert result['score'].is_monotonic_decreasing

    def test_unsorted_preserves_dict_order(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        selector.select_by_variance(threshold=0.0)
        result = selector.get_feature_importance_df(sort=False)
        assert set(result['feature']) == {'feature1', 'feature2', 'noise'}


class TestApplySelection:
    """Tests for apply_selection()."""

    def test_applies_stored_selected_features(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        selector.select_by_target_correlation(k=1)
        result = selector.apply_selection()

        assert 'target' in result.columns
        assert len(result.columns) == 2  # 1 feature + target

    def test_applies_explicit_features_arg(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        result = selector.apply_selection(['feature1', 'feature2'], keep_target=False)
        assert set(result.columns) == {'feature1', 'feature2'}

    def test_no_target_kept_when_keep_target_false(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        result = selector.apply_selection(['feature1'], keep_target=False)
        assert 'target' not in result.columns

    def test_explicit_empty_selection_returns_only_target(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        result = selector.apply_selection(selected_features=[])
        assert list(result.columns) == ['target']
        assert len(result) == len(regression_df)

        assert list(selector.apply_selection([], keep_target=False).columns) == []
        assert list(FeatureSelector(regression_df).apply_selection([]).columns) == []

    def test_nothing_selected_yet_returns_original_df(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        result = selector.apply_selection()
        assert list(result.columns) == list(regression_df.columns)

    def test_invalid_columns_silently_dropped(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        result = selector.apply_selection(['feature1', 'nonexistent_col'], keep_target=False)
        assert list(result.columns) == ['feature1']

    def test_returns_copy_not_view(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        result = selector.apply_selection(['feature1'], keep_target=False)
        result['feature1'] = 0
        assert not (selector.df['feature1'] == 0).all()


class TestGetSelectedFeatures:
    """Tests for get_selected_features()."""

    def test_returns_empty_list_before_selection(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        assert selector.get_selected_features() == []

    def test_returns_copy_not_reference(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        selector.select_by_variance(threshold=0.0)

        result = selector.get_selected_features()
        result.append('mutated')

        assert 'mutated' not in selector.selected_features

    def test_matches_last_selection_call(self, regression_df):
        selector = FeatureSelector(regression_df, target_column='target')
        selector.select_by_target_correlation(k=1)
        assert len(selector.get_selected_features()) == 1


class TestSelectFeaturesAuto:
    """Tests for select_features_auto(), including bug #1 regression."""

    def test_returns_tuple_of_dataframe_and_selector(self, regression_df):
        """Regression test for bug #1: the function's type hint used to claim
        -> pd.DataFrame while the body actually returned a 2-tuple. Verify the
        real (documented) contract: (DataFrame, FeatureSelector)."""
        result = select_features_auto(regression_df, target_column='target', task='regression')

        assert isinstance(result, tuple)
        assert len(result) == 2

        result_df, selector = result
        assert isinstance(result_df, pd.DataFrame)
        assert isinstance(selector, FeatureSelector)

    def test_selector_exposes_selected_features_and_scores(self, regression_df):
        _, selector = select_features_auto(regression_df, target_column='target', task='regression')

        assert selector.selected_features
        assert 'importance' in selector.feature_scores

    def test_result_df_contains_target(self, regression_df):
        result_df, _ = select_features_auto(regression_df, target_column='target', task='regression')
        assert 'target' in result_df.columns

    def test_respects_max_features(self, regression_df):
        result_df, selector = select_features_auto(
            regression_df, target_column='target', task='regression', max_features=1
        )
        assert len(selector.selected_features) <= 1

    def test_classification_task(self, classification_df):
        result_df, selector = select_features_auto(
            classification_df, target_column='target', task='classification', max_features=2
        )
        assert isinstance(result_df, pd.DataFrame)
        assert 'target' in result_df.columns

    def test_removes_constant_and_correlated_features(self, classification_df):
        result_df, selector = select_features_auto(
            classification_df,
            target_column='target',
            task='classification',
            variance_threshold=0.01,
            correlation_threshold=0.9,
        )
        assert 'constant' not in result_df.columns
        # Only one of the near-duplicate pair should survive the pipeline
        assert not ({'feature1', 'feature1_dup'} <= set(result_df.columns))

    def test_small_scale_predictor_and_perfect_categorical_survive(self):
        """Units must not decide selection, and categoricals must compete."""
        rng = np.random.RandomState(0)
        n = 300
        target = rng.randint(0, 2, n)
        df = pd.DataFrame({
            'ratio': target * 0.05 + rng.normal(size=n) * 0.01,
            'noise': rng.normal(size=n) * 100,
            'plan': np.where(target == 1, 'paid', 'free'),
            'target': target,
        })
        result_df, selector = select_features_auto(df, 'target', max_features=2)
        assert set(selector.selected_features) == {'ratio', 'plan'}
        assert set(selector.feature_scores['importance']) == {'ratio', 'noise', 'plan'}
        assert set(result_df.columns) == {'ratio', 'plan', 'target'}
        pd.testing.assert_series_equal(result_df['plan'], df['plan'])

        result_df, _ = select_features_auto(df, 'target', include_categorical=False)
        assert set(result_df.columns) == {'ratio', 'noise', 'target'}

    def test_max_features_covers_numeric_and_categorical_combined(self, classification_df):
        df = classification_df.assign(cat=np.where(classification_df['target'] == 1, 'a', 'b'))
        _, selector = select_features_auto(df, 'target', max_features=1)
        assert len(selector.selected_features) == 1

    def test_id_and_constant_categoricals_not_selected(self, classification_df):
        n = len(classification_df)
        df = classification_df.assign(
            user_id=[f'u{i}' for i in range(n)],
            country='US',
            all_missing=pd.Series([None] * n, dtype=object),
            always=True,
        )
        result_df, _ = select_features_auto(df, 'target')
        assert not {'user_id', 'country', 'all_missing', 'always', 'constant'} & set(result_df.columns)

    def test_missing_target_value_does_not_select_everything(self, classification_df):
        df = classification_df.astype({'target': float})
        df.loc[0, 'target'] = np.nan
        result_df, selector = select_features_auto(df, 'target', max_features=1)
        assert len(selector.selected_features) == 1
        assert list(result_df.columns) == selector.selected_features + ['target']
        assert len(result_df) == len(df)

    def test_only_categorical_features(self):
        df = pd.DataFrame({'cat': ['a', 'b'] * 20, 'flat': 1.0, 'target': [0, 1] * 20})
        for data in (df, df.drop(columns='flat')):
            result_df, _ = select_features_auto(data, 'target')
            assert list(result_df.columns) == ['cat', 'target']

    def test_nothing_usable_returns_only_target(self):
        df = pd.DataFrame({'flat': [1.0] * 40, 'name': 'x', 'target': [0, 1] * 20})
        result_df, selector = select_features_auto(df, 'target')
        assert list(result_df.columns) == ['target']
        assert selector.selected_features == []
        assert selector.feature_scores['importance'] == {}
        assert selector.get_feature_importance_df().empty

    def test_correlation_step_uses_task(self):
        """Numeric class codes: keep the feature that separates the classes."""
        rng = np.random.RandomState(0)
        code = np.repeat([0, 1, 2], 100)
        separates = np.array([0.0, 5.0, 0.0])[code] + rng.normal(size=300) * 0.1
        df = pd.DataFrame({
            'linear_in_code': separates + 0.4 * code + rng.normal(size=300) * 0.8,
            'separates': separates,
            'target': code,
        })
        _, selector = select_features_auto(df, 'target', correlation_threshold=0.8)
        assert selector.selected_features == ['separates']
