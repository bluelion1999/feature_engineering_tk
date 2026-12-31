"""
Feature Engineering Toolkit - A comprehensive Python library for feature engineering and data analysis

Provides intelligent automation for ML workflows including preprocessing, feature engineering,
statistical analysis, and model recommendations.
"""

from . import statistical_utils, transformers
from .base import FeatureEngineeringBase
from .comparison import compare_datasets, find_overlap, summarize_dataset
from .data_analysis import DataAnalyzer, quick_analysis
from .exceptions import (
    ColumnNotFoundError,
    ConstantColumnError,
    DataTypeError,
    EmptyDataFrameError,
    InfiniteValuesError,
    InsufficientDataError,
    InvalidMethodError,
    InvalidStrategyError,
    MLToolkitError,
    TransformerNotFittedError,
    ValidationError,
)
from .feature_engineering import FeatureEngineer
from .feature_selection import FeatureSelector, select_features_auto
from .pipeline import FeaturePipeline
from .preprocessing import DataPreprocessor
from .target_analyzer import TargetAnalyzer
from .time_features import create_time_features
from .utils import _check_versions

__version__ = '3.5.0'

_check_versions()

__all__ = [
    # Main Classes
    'DataAnalyzer',
    'TargetAnalyzer',
    'FeatureEngineer',
    'DataPreprocessor',
    'FeatureSelector',
    'FeaturePipeline',
    'FeatureEngineeringBase',
    # Helper Functions
    'quick_analysis',
    'compare_datasets',
    'find_overlap',
    'summarize_dataset',
    'create_time_features',
    'select_features_auto',
    # Exceptions
    'MLToolkitError',
    'ValidationError',
    'ColumnNotFoundError',
    'InvalidStrategyError',
    'InvalidMethodError',
    'DataTypeError',
    'InfiniteValuesError',
    'EmptyDataFrameError',
    'InsufficientDataError',
    'TransformerNotFittedError',
    'ConstantColumnError',
    # Statistical Utilities
    'statistical_utils',
    # Operations as scikit-learn transformers
    'transformers',
]
