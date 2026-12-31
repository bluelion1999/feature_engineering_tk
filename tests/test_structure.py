"""Checks that every function, constant and calculation is written once."""

import ast
from collections import defaultdict
from pathlib import Path

import pytest

PACKAGE = Path(__file__).parents[1] / 'src' / 'feature_engineering_tk'
MODULES = {path.relative_to(PACKAGE).as_posix(): ast.parse(path.read_text(encoding='utf-8'))
           for path in sorted(PACKAGE.rglob('*.py'))}
REPEATED_LINES = 8  # Shorter runs of equal lines are usually signatures and guards


def functions():
    """Yield (module, function) for every function and method."""
    for module, tree in MODULES.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                yield module, node


def code_lines(function):
    """Return a function's code without its docstring, in a standard layout."""
    body = function.body[1:] if ast.get_docstring(function) else function.body
    return [line for node in body for line in ast.unparse(node).splitlines()]


def repeated(places):
    return {key: found for key, found in places.items() if len(found) > 1}


def test_no_code_is_repeated():
    places = defaultdict(set)
    for module, function in functions():
        lines = code_lines(function)
        for start in range(len(lines) - REPEATED_LINES + 1):
            block = '\n'.join(line.strip() for line in lines[start:start + REPEATED_LINES])
            places[block].add(f'{module}:{function.name}')
    assert not repeated(places), 'Move the shared code to one function'


def test_functions_have_one_definition():
    places = defaultdict(list)
    for module, tree in MODULES.items():
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                places[node.name].append(module)
    assert not repeated(places)


def test_constants_are_defined_in_one_module():
    scattered = []
    for module, tree in MODULES.items():
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef)) and module != 'constants.py':
                scattered += [f'{module}: {ast.unparse(item)}' for item in node.body
                              if isinstance(item, ast.Assign) and isinstance(item.value, ast.Constant)
                              and isinstance(item.value.value, (int, float))
                              and not isinstance(item.value.value, bool)]
    assert not scattered, 'Define numbers in constants.py'


def test_shared_defaults_are_constants():
    places = defaultdict(set)
    for module, function in functions():
        arguments = function.args.args
        for argument, default in zip(arguments[len(arguments) - len(function.args.defaults):], function.args.defaults):
            if isinstance(default, ast.Constant) and type(default.value) in (int, float) and default.value:
                places[(argument.arg, default.value)].add(f'{module}:{function.name}')
    assert not repeated(places), 'Give a default that two functions share a name in constants.py'


@pytest.mark.parametrize('module', sorted(set(MODULES) - {'constants.py'}))
def test_choices_are_not_repeated(module):
    from feature_engineering_tk import constants
    choices = [tuple(value) for value in vars(constants).values()
               if isinstance(value, (list, tuple)) and value and all(isinstance(item, str) for item in value)]
    copies = [f'line {node.lineno}: {ast.unparse(node)}' for node in ast.walk(MODULES[module])
              if isinstance(node, (ast.List, ast.Tuple))
              and tuple(getattr(item, 'value', None) for item in node.elts) in choices]
    assert not copies, 'Use the list in constants.py'


@pytest.mark.parametrize('module', sorted(set(MODULES) - {'_columns.py'}))
def test_only_the_column_module_inspects_types(module):
    allowed = ('pd.api.types.is_list_like', 'pd.api.types.pandas_dtype')  # these read arguments, not columns
    found = []
    for node in ast.walk(MODULES[module]):
        code = ast.unparse(node) if isinstance(node, (ast.Attribute, ast.Call)) else ''
        is_check = code.startswith('pd.api.types.') and not code.startswith(allowed)
        if is_check or (code.startswith('isinstance(') and '.dtype,' in code):
            found.append(f'line {node.lineno}: {code}')
    assert not found, 'Use or add a function in _columns.py'
