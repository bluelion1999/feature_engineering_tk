"""
Every kind of column and every operation, for checking behavior as a whole.

test_contract.py checks that each combination follows the library's rules. Run
this file to compare the code with another version, such as before a refactoring:

    git worktree add ../before master
    python -m tests.behavior ../before
"""

import functools
import logging
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import feature_engineering_tk as fe
from feature_engineering_tk import statistical_utils as su

ROWS = 60


def make_columns():
    """Return one column of each kind, by name."""
    rng = np.random.default_rng(1)
    numbers, whole = rng.normal(size=ROWS), rng.integers(0, 9, ROWS)
    text = rng.choice(list('abc'), ROWS)
    dates = pd.date_range('2020-01-30', periods=ROWS)
    columns = {
        'float': numbers,
        'float32': numbers.astype('float32'),
        'int': whole,
        'uint8': whole.astype('uint8'),
        'large_int': whole + 2 ** 40,
        'bool': numbers > 0,
        'missing': np.where(numbers > 1, np.nan, numbers),
        'infinite': np.where(numbers > 1.5, np.inf, numbers),
        'all_missing': np.full(ROWS, np.nan),
        'constant': np.full(ROWS, 1.1),
        'nullable_int': pd.array([None, *whole[1:]], dtype='Int64'),
        'nullable_float': pd.array([None, *numbers[1:]], dtype='Float64'),
        'nullable_bool': pd.array([None, *(numbers[1:] > 0)], dtype='boolean'),
        'object_numbers': pd.Series(list(numbers), dtype=object),
        'object_bool': pd.Series([None, *(numbers[1:] > 0)], dtype=object),
        'sparse': pd.arrays.SparseArray(np.abs(numbers)),
        'text': text,
        'text_missing': pd.Series([None, *text[1:]], dtype=object),
        'category': pd.Categorical(text),
        'category_numbers': pd.Categorical(whole),
        'date': dates,
        'date_timezone': dates.tz_localize('UTC'),
        'date_text': dates.strftime('%Y-%m-%d'),
        'duration': pd.to_timedelta(whole, unit='h'),
        'period': pd.period_range('2020', periods=ROWS, freq='D'),
        'mixed': pd.Series([1, 'a'] * (ROWS // 2), dtype=object),
        'lists': pd.Series([[1]] * ROWS, dtype=object),
    }
    try:
        import pyarrow as pa
    except ImportError:
        return columns
    for name, source, dtype in [('arrow_text', 'text', pa.string()), ('arrow_float', 'missing', pa.float64()),
                                ('arrow_bool', 'bool', pa.bool_()), ('arrow_date', 'date', pa.timestamp('ns'))]:
        columns[name] = pd.Series(list(pd.Series(columns[source])), dtype=pd.ArrowDtype(dtype))
    return columns


def make_frame(column, name='c'):
    """Return the column with a number 'x', a group 'g', a target 'y' and repeated index labels."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=ROWS)
    df = pd.DataFrame({name: column, 'x': x, 'g': rng.choice(['u', 'v'], ROWS), 'y': (x > 0).astype(int)})
    df.index = [0, 0, *range(2, ROWS)]
    return df


def is_large(value):
    return value > 1


# Methods with an inplace option: class, method, arguments. {c} stands for the column.
CHANGES = {
    'label': (fe.FeatureEngineer, 'encode_categorical_label', [['{c}']], {}),
    'onehot': (fe.FeatureEngineer, 'encode_categorical_onehot', [['{c}']], {}),
    'onehot_options': (fe.FeatureEngineer, 'encode_categorical_onehot', [['{c}']], {
        'drop_first': True, 'dummy_na': True}),
    'ordinal': (fe.FeatureEngineer, 'encode_categorical_ordinal', ['{c}', [3, 1, 2]], {}),
    'scale_standard': (fe.FeatureEngineer, 'scale_features', [['{c}', 'x']], {}),
    'scale_minmax': (fe.FeatureEngineer, 'scale_features', [['{c}']], {'method': 'minmax'}),
    'scale_robust': (fe.FeatureEngineer, 'scale_features', [['{c}']], {'method': 'robust'}),
    'polynomial': (fe.FeatureEngineer, 'create_polynomial_features', [['{c}', 'x']], {}),
    'polynomial_cubed': (fe.FeatureEngineer, 'create_polynomial_features', [['{c}', 'x']], {'degree': 3}),
    'bin_quantile': (fe.FeatureEngineer, 'create_binning', ['{c}'], {'bins': 3}),
    'bin_uniform': (fe.FeatureEngineer, 'create_binning', ['{c}'], {'bins': 3, 'strategy': 'uniform'}),
    'bin_edges': (fe.FeatureEngineer, 'create_binning', ['{c}'], {'bins': [-1, 0, 5], 'labels': ['low', 'high']}),
    'log': (fe.FeatureEngineer, 'create_log_transform', [['{c}']], {}),
    'sqrt': (fe.FeatureEngineer, 'create_sqrt_transform', [['{c}']], {}),
    'datetime': (fe.FeatureEngineer, 'create_datetime_features', ['{c}'], {}),
    'datetime_all': (fe.FeatureEngineer, 'create_datetime_features', ['{c}', [
        'second', 'dayofyear', 'weekofyear', 'is_weekend', 'is_month_start', 'is_month_end']], {}),
    'aggregate': (fe.FeatureEngineer, 'create_aggregations', ['g', '{c}'], {}),
    'aggregate_by': (fe.FeatureEngineer, 'create_aggregations', [['{c}', 'g'], 'x'], {'agg_funcs': ['mean', 'count']}),
    'ratio': (fe.FeatureEngineer, 'create_ratio_features', ['x', '{c}'], {}),
    'flag': (fe.FeatureEngineer, 'create_flag_features', ['{c}', 1], {}),
    'flag_function': (fe.FeatureEngineer, 'create_flag_features', ['{c}', is_large], {}),
    'missing_indicator': (fe.DataPreprocessor, 'create_missing_indicators', [['{c}']], {}),
    'duplicates': (fe.DataPreprocessor, 'remove_duplicates', [], {'subset': ['{c}']}),
    'clip': (fe.DataPreprocessor, 'clip_values', ['{c}'], {'lower': 0, 'upper': 1}),
    'constant': (fe.DataPreprocessor, 'remove_constant_columns', [], {}),
    'cardinality': (fe.DataPreprocessor, 'remove_high_cardinality_columns', [], {}),
    'clean_text': (fe.DataPreprocessor, 'clean_string_columns', [['{c}'], [
        'strip', 'upper', 'remove_punctuation']], {}),
    'to_text': (fe.DataPreprocessor, 'convert_dtypes', [{'{c}': 'str'}], {}),
    'to_float': (fe.DataPreprocessor, 'convert_dtypes', [{'{c}': 'float'}], {}),
}
for _strategy in ('drop', 'mean', 'median', 'mode', 'forward_fill', 'backward_fill', 'interpolate', 'fill_value'):
    _options = {'strategy': _strategy, 'columns': ['{c}'], **({'fill_value': 0} if _strategy == 'fill_value' else {})}
    CHANGES[f'missing_{_strategy}'] = (fe.DataPreprocessor, 'handle_missing_values', [], _options)
for _method in ('iqr', 'zscore'):
    for _action in ('cap', 'remove', 'replace'):
        CHANGES[f'outliers_{_method}_{_action}'] = (
            fe.DataPreprocessor, 'handle_outliers', [['{c}']], {'method': _method, 'action': _action})

STEPS = {
    'impute': {}, 'indicate_missing': {}, 'cap_outliers': {}, 'onehot': {}, 'ordinal': {}, 'group_rare': {},
    'target_encode': {}, 'scale': {}, 'log': {}, 'sqrt': {}, 'power': {}, 'frequency_encode': {}, 'bin': {}, 'polynomial': {},
    'clean_text': {}, 'select': {'method': 'variance'},
    'aggregate': {'group_by': 'g'}, 'datetime': {}, 'flag': {'condition': 1}, 'drop': {},
}

# Read-only calls on a frame and the name of its column
READS = {
    'outliers_iqr': lambda d, c: fe.DataAnalyzer(d).detect_outliers_iqr([c]),
    'outliers_zscore': lambda d, c: fe.DataAnalyzer(d).detect_outliers_zscore([c], threshold=1),
    'quality': lambda d, c: fe.DataPreprocessor(d).validate_data_quality(),
    'vif': lambda d, c: fe.DataAnalyzer(d).calculate_vif(),
    'correlations': lambda d, c: fe.DataAnalyzer(d).get_high_correlations(threshold=0.1),
    'numeric_summary': lambda d, c: fe.DataAnalyzer(d).get_numeric_summary(),
    'categorical_summary': lambda d, c: fe.DataAnalyzer(d).get_categorical_summary(),
    'misclassified': lambda d, c: fe.DataAnalyzer(d).detect_misclassified_categorical(),
    'suggest_binning': lambda d, c: fe.DataAnalyzer(d).suggest_binning(),
    'select_auto': lambda d, c: fe.select_features_auto(d, target_column='y')[0],
    'relationship': lambda d, c: fe.TargetAnalyzer(
        d, 'y').analyze_feature_target_relationship(report_effect_sizes=True),
    'report_classes': lambda d, c: fe.TargetAnalyzer(d, 'y').generate_full_report(),
    'report_numbers': lambda d, c: fe.TargetAnalyzer(d, 'x', task='regression').generate_full_report(),
    'suggestions_classes': lambda d, c: fe.TargetAnalyzer(d, 'y').suggest_feature_engineering(),
    'suggestions_numbers': lambda d, c: fe.TargetAnalyzer(d, 'x', task='regression').suggest_feature_engineering(),
    'summary_classes': lambda d, c: fe.TargetAnalyzer(d, 'y').generate_summary_report(),
    'summary_numbers': lambda d, c: fe.TargetAnalyzer(d, 'x', task='regression').generate_summary_report(),
    'models': lambda d, c: fe.TargetAnalyzer(d, 'y').recommend_models(),
    'normality': lambda d, c: su.check_normality(d[c]),
    'cohens_d': lambda d, c: su.cohens_d(d[c][:30], d[c][30:]),
    'eta_squared': lambda d, c: su.eta_squared([d[c][:30], d[c][30:]]),
    'mean_ci': lambda d, c: su.calculate_mean_ci(d[c]),
}


def fill_in(value, column):
    """Replace '{c}' with the column's name in arguments."""
    if isinstance(value, dict):
        return {fill_in(key, column): fill_in(item, column) for key, item in value.items()}
    if isinstance(value, list):
        return [fill_in(item, column) for item in value]
    return column if isinstance(value, str) and value == '{c}' else value


def change(name, df, column, inplace=False):
    """Run one of CHANGES. Return the object and what the method returned."""
    cls, method, args, options = CHANGES[name]
    tool = cls(df)
    return tool, getattr(tool, method)(*fill_in(args, column), **fill_in(options, column), inplace=inplace)


def run_step(name, df, column):
    """Fit a pipeline step on the first rows and apply it to all of them."""
    pipe = fe.FeaturePipeline([(name, [column], STEPS[name])])
    return pipe.fit(df.iloc[:40], df['y'].iloc[:40]).transform(df)


def describe(result):
    """Write a result as text, with numbers rounded to the precision that all systems agree on."""
    if isinstance(result, (pd.DataFrame, pd.Series)):
        types = list(map(str, result.dtypes)) if isinstance(result, pd.DataFrame) else str(result.dtype)
        return f"{result.to_csv(float_format='%.8g')}{types}"
    if isinstance(result, dict):
        return str({key: describe(value) for key, value in result.items()})
    if isinstance(result, (list, tuple)):
        return str([describe(value) for value in result])
    return f'{result:.8g}' if isinstance(result, (float, np.floating)) else str(result)


class _Messages(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(f'{record.levelname} {record.getMessage()}')


def snapshot():
    """Print one line per combination: its result or error, and what was logged."""
    messages = _Messages()
    logging.getLogger('feature_engineering_tk').addHandler(messages)
    logging.getLogger('feature_engineering_tk').setLevel(logging.INFO)
    for kind, values in make_columns().items():
        df = make_frame(values)
        calls = {f'change {name}': functools.partial(change, name, df, 'c') for name in CHANGES}
        calls.update({f'step {name}': functools.partial(run_step, name, df, 'c') for name in STEPS})
        calls.update({f'read {name}': functools.partial(call, df, 'c') for name, call in READS.items()})
        for name, call in calls.items():
            messages.lines = []
            try:
                result = call()
                text = describe(result[1] if name.startswith('change') else result)
            except Exception as error:
                text = f'{type(error).__name__}: {error}'
            plt.close('all')
            text = re.sub(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+', 'NOW', text)  # when a report was written
            print(f'{kind} | {name} ||', repr((text, messages.lines)))


def compare(other):
    """Print the combinations that behave differently in another copy of the library."""
    here = Path(__file__).resolve().parents[1]
    outputs = []
    for folder in (Path(other).resolve(), here):
        source = folder / 'src' if (folder / 'src').is_dir() else folder  # up to 3.2.1 there was no src
        # The other version may not have this file, so both are run from here with their own library
        code = f"import sys; sys.path[:0] = [{str(source)!r}, {str(here)!r}]; import tests.behavior as b; b.snapshot()"
        environment = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
        done = subprocess.run([sys.executable, '-W', 'ignore', '-c', code], cwd=source, env=environment,
                              stdout=subprocess.PIPE, check=True, encoding='utf-8')
        outputs.append(dict(line.split(' || ', 1) for line in done.stdout.splitlines()))
    before, after = outputs
    different = [name for name in {**before, **after} if before.get(name) != after.get(name)]
    for name in different:
        print(f'{name}\n  before: {before.get(name, "")[:300]}\n  after:  {after.get(name, "")[:300]}')
    print(f'{len(different)} of {len(after)} combinations differ')
    return len(different)


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(1 if compare(sys.argv[1]) else 0)
