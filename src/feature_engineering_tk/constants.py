"""
Every threshold, default and list of choices that the toolkit uses.

A number belongs here if it is a decision: a cutoff, a default or a limit. Numbers
that are part of a formula stay in the formula. This module imports nothing from
the package, so every other module can use it.
"""

# Randomness
RANDOM_STATE = 42
MUTUAL_INFORMATION_NEIGHBORS = 3  # as in scikit-learn

# Statistics
ALPHA = 0.05
CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_SAMPLES = 1000
POWER = 0.8  # Chance to find an effect of the size that detectable_effect() returns
PAIR_METHODS = ['tukey', 'games_howell', 'dunn']
RANGE_POINTS = 8  # Critical values computed exactly before the others are interpolated
MAX_COMPARED_GROUPS = 20  # More have over 190 pairs, which is slow and hard to read
SUMMARY_VALUES = 1000  # How many values of a numeric column summarize_dataset() keeps
MAX_COUNTED_VALUES = 10  # Numbers with at most this many different values are compared like categories
MIN_MISSING_ROWS = 5  # Fewer missing values can't show a pattern
MAX_EXACT_ROWS = 1000  # Exact Kolmogorov-Smirnov p-values are slow for more rows, and no better
MIN_NORMALITY_ROWS = 3  # Shapiro-Wilk needs three values
MAX_SHAPIRO_ROWS = 5000  # Shapiro-Wilk p-values are unreliable for more rows
MIN_GROUP_SIZE = 30  # From this size, group means are treated as approximately normal
MIN_EXPECTED_FREQUENCY = 5  # Cochran's rule for chi-square tests...
MAX_PERCENT_LOW_EXPECTED = 20  # ...allows fewer than this percentage of cells below it

# Effect sizes: where small, medium and large begin (Cohen, 1988)
EFFECT_SIZE_NAMES = ('negligible', 'small', 'medium', 'large')
COHENS_D_LIMITS = (0.2, 0.5, 0.8)
VARIANCE_EXPLAINED_LIMITS = (0.01, 0.06, 0.14)  # Eta-squared and epsilon-squared
CRAMERS_V_LIMITS = {1: (0.10, 0.30, 0.50), 2: (0.07, 0.21, 0.35), 3: (0.06, 0.17, 0.29)}  # By min(rows, columns) - 1
CLIFFS_DELTA_LIMITS = (0.147, 0.33, 0.474)  # Romano et al. (2006), matching the limits of Cohen's d
SHIFT_LIMITS = (0.08, 0.2, 0.31)  # Share of rows that differ if a normal mean shifts by the limits of Cohen's d
CORRELATION_LIMITS = (0.0, 0.3, 0.5)  # Correlations are never called negligible

# Outliers
OUTLIER_METHODS = ['iqr', 'zscore']
OUTLIER_ACTIONS = ['remove', 'cap', 'replace']
IQR_MULTIPLIER = 1.5
ZSCORE_THRESHOLD = 3.0

# Transformations
AGGREGATIONS = ['mean', 'median', 'std', 'var', 'min', 'max', 'sum', 'count', 'nunique']
WINDOW_FUNCTIONS = ['mean', 'median', 'std', 'min', 'max', 'sum', 'count']
BIN_LABELS = ['intervals', 'numbers']
BINNING_STRATEGIES = ['quantile', 'uniform']
MISSING_INDICATOR_SUFFIX = '_was_missing'
RATIO_EPSILON = 1e-8
POLYNOMIAL_DEGREE = 2

# Tasks and targets
TASKS = ['classification', 'regression']
TASK_OPTIONS = ['auto', *TASKS]
MAX_NUMERIC_CLASSES = 20  # Numeric targets with more distinct values are treated as regression
LOW_UNIQUE_RATIO = 0.05  # Whole-number targets below this share of distinct values may be class codes
MODERATE_IMBALANCE_RATIO = 1.5
SEVERE_IMBALANCE_RATIO = 3

TEXT_OPERATIONS = ['strip', 'lower', 'upper', 'title', 'remove_punctuation', 'remove_digits', 'remove_extra_spaces']

# Feature selection
FEATURES_TO_KEEP = 10
HIGH_CORRELATION = 0.7
SELECTION_METHODS = ['variance', 'correlation', 'importance', 'permutation']
CROSS_VALIDATION_FOLDS = 5
PERMUTATION_REPEATS = 5
RANKING_METHODS = ['importance', 'permutation', 'target_correlation', 'statistical_test']
STABILITY_SAMPLES = 20
STABILITY_SHARE = 0.5  # Half the rows, as in stability selection (Meinshausen and Buehlmann, 2010)
FOREST_TREES = 100
MIN_THREADED_ROWS = 1000  # Shuffling features in parallel is slower for fewer rows

# Data quality
ID_MIN_DISTINCT = 20  # A text column with more distinct values than this, and with more than...
ID_DISTINCT_RATIO = 0.5  # ...this share of its values distinct, looks like an identifier
HIGH_CARDINALITY_RATIO = 0.95
HIGH_CARDINALITY_COUNT = 100
DESTRUCTIVE_SHARE = 0.3  # Warn when an operation removes more than this share of the rows
HIGH_MISSING_PERCENT = 50
HIGH_VIF = 10
REPORT_FEATURES = 10  # Listed in a report
PLOT_FEATURES = 6
PLOT_DPI = 100
LEAKAGE_CORRELATION = 0.99  # Pearson or Spearman, for numeric targets
LEAKAGE_EFFECT_SIZE = 0.8  # Eta-squared or Cramer's V, for classes
LEAKAGE_PVALUE = 1e-10

PLACEHOLDER_NUMBERS = [-999, -9999, -99999, 999, 9999, 99999]  # Often typed in for a missing number
PLACEHOLDER_TEXT = ['', '?', '-', '--', 'n/a', '#n/a', 'na', 'nan', 'null', 'none', 'missing']  # In lowercase
MIN_PLACEHOLDER_COUNT = 2  # A number that occurs once could be real

# Suggestions
NONLINEAR_IMPROVEMENT = 1.2  # A squared term must explain 20% more variance than a line
CURVATURE_ALPHA = 0.01  # Significance level for the squared term
BINNING_ALPHA = 0.01  # False discovery rate for suggesting that a feature is binned
NONLINEAR_CORRELATION_GAP = 0.2  # Between Pearson and Spearman
LOW_CARDINALITY = 5
MEDIUM_CARDINALITY = 15
SMALL_DATASET_ROWS = 1000
CHECK_ROWS = 20000  # Used to check whether suggested steps help
SUGGESTED_DATE_PARTS = ['year', 'month', 'day', 'dayofweek', 'hour']
LARGE_DATASET_ROWS = 50000
MANY_FEATURES = 50

MAX_DESCRIPTION = 100  # Characters, for what a pipeline step learned
SMALLEST_SPREAD = 1e-9  # Below this share of the values' size, rounding errors hide the differences

# Reports
REPORT_WIDTH = 80

# The oldest versions that 4.0 will support
NEXT_PYTHON = (3, 11)
NEXT_PANDAS = (2, 2)
