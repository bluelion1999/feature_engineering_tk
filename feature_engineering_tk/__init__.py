"""
Feature Engineering Toolkit - A comprehensive Python library for feature engineering and data analysis

Provides intelligent automation for ML workflows including preprocessing, feature engineering,
statistical analysis, and model recommendations.
"""

from .data_analysis import DataAnalyzer, quick_analysis
from .target_analyzer import TargetAnalyzer
from .feature_engineering import FeatureEngineer
from .preprocessing import DataPreprocessor
from .feature_selection import FeatureSelector, select_features_auto
from .pipeline import FeaturePipeline
from .base import FeatureEngineeringBase
from .exceptions import (
    MLToolkitError,
    ValidationError,
    ColumnNotFoundError,
    InvalidStrategyError,
    InvalidMethodError,
    DataTypeError,
    InfiniteValuesError,
    EmptyDataFrameError,
    InsufficientDataError,
    TransformerNotFittedError,
    ConstantColumnError,
)
from . import statistical_utils

__version__ = '3.2.1'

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
]
