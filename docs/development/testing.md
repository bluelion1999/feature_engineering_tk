# Testing

```bash
pip install -e ".[dev]"
pytest tests/
pytest tests/ --cov=feature_engineering_tk --cov-report=term-missing
```

To check the oldest supported versions, which often behave differently from current ones:

```bash
uv venv --python 3.9 .venv39
uv pip install --python .venv39 --resolution lowest-direct -e ".[dev]"
```

Then run `pytest` with that environment's Python.

## What to test

- Write the test first and see it fail for the reason you expect.
- Cover `inplace=True` and `inplace=False`, missing values, constant columns, an empty DataFrame and missing columns.
- **Statistics need a simulation** in `test_calibration.py`: a test must reject at its nominal rate when there is no effect, and an interval must cover the truth at its nominal rate. Running without an error doesn't show that a statistic is right.
- Use fixed seeds.

## Checks for the whole library

| File | Checks |
|---|---|
| `behavior.py` | Not a test: a list of operations and about 30 kinds of column, which the contract test uses |
| `test_contract.py` | Every operation leaves its input alone, gives the same result with `inplace=True`, and works with every kind of number |
| `test_structure.py` | Code, constants and choices are written once |
| `test_warnings_for_4_0.py` | Everything that 4.0 changes warns, and the suggested code doesn't |

Before changing how something works inside, keep a copy of the current code. Afterwards, compare the results, errors and log messages of all combinations:

```bash
git worktree add ../before master
python -m tests.behavior ../before
```

## Documentation

`test_docs.py` runs every Python example in `README.md` and `docs/guides/`, runs both notebooks, checks relative links, and checks that `docs/api.md` and the [code map](code-map.md) are current.

Running the notebooks writes output files next to them. Run copies outside the repository.
