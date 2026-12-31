# Feature Engineering Toolkit

Python library (`feature-engineering-tk` on PyPI, imported as `feature_engineering_tk`) that prepares pandas DataFrames for machine learning. The default branch is `master`.

This file holds what every session needs. Read the linked page before working in its area.

## Where to look

| Working on | Read |
|---|---|
| Any code change | [conventions](docs/development/conventions.md) |
| Where code belongs, stored state | [architecture](docs/development/architecture.md) |
| Existing helpers, dependencies | [code map](docs/development/code-map.md) |
| Tests | [testing](docs/development/testing.md) |
| Statistics, choice of test | [statistics guide](docs/guides/statistics.md) |
| Docs | [documentation](docs/development/documentation.md) |
| Branches, pull requests, releases | [CONTRIBUTING](CONTRIBUTING.md) |
| Method names and parameters | [API reference](docs/api.md) |
| What to build next | [roadmap](docs/roadmap.md) |
| Past changes | [CHANGELOG](CHANGELOG.md) |

## Commands

```bash
pip install -e ".[dev]"
pytest tests/                                  # everything
ruff check .                                   # style and unused code, --fix sorts imports
pytest tests/test_preprocessing.py -k outlier  # part of it
python docs/generate_api.py                    # after changing a public method or docstring
python docs/generate_code_map.py               # after adding a module or a shared function
```

## Rules

1. **Copy, don't mutate.** Classes copy the DataFrame they are given. `inplace` defaults to `False`.
2. **`inplace=True` assigns `self.df` and returns `self`** on every path, early returns included. In `DataPreprocessor`, also call `_log_operation()`.
3. **Raise, don't hide.** Never catch a failure and return an empty result. For an unknown column, log a warning and continue.
4. **Use `logger`, not `print()`**, and exceptions from `exceptions.py` for invalid values.
5. **Use `_columns.py` for anything about a column's type or values**, and `utils.py` to choose and validate columns. Don't inspect dtypes elsewhere; pandas 3, nullable and PyArrow types all differ.
6. **Expect missing values, constant columns and zero variance.** Undefined statistics stay NaN. Reject data without a clear meaning, such as repeated column names, instead of working around it ([rule](docs/development/conventions.md#bad-data)).
7. **Seed anything random**, and never touch NumPy's global random state.
8. **New statistics need a simulation** in `tests/test_calibration.py` showing a nominal error rate or coverage.
9. **Support Python 3.9** and the minimum versions in `pyproject.toml`.
10. **Test first**, and see the test fail for the right reason.
11. **Write everything once.** Look in the code map before adding a helper, and put thresholds in `constants.py`.
12. **Warn before you change or remove something public** ([how](docs/development/conventions.md#changing-or-removing-something-public)).

## When you finish a change

- Add an entry under `[Unreleased]` in `CHANGELOG.md`.
- Update the guide in `docs/guides/` if users would notice. Its examples are run by the tests.
- Keep testing and development details out of `README.md`.
- Don't bump the version, tag or publish unless asked. CONTRIBUTING section 5.2 says where the version is.

## Easy to get wrong

- `select_features_auto()` returns `(DataFrame, FeatureSelector)`, and the DataFrame can contain unencoded text columns.
- `load_transformers()` restores fitted objects but doesn't apply them, and is going away in 4.0. `FeaturePipeline` is the way to transform new data.
- Group comparisons can report ANOVA, Welch's ANOVA or Kruskal-Wallis as `test_type`.
- Pushing a `v*` tag publishes to PyPI at once. Always ask first.
- Close figures in tests with `plt.close(fig)`.
- Running the notebooks writes files into `examples/`. Run copies elsewhere.
