# Documentation

Each fact has one home. Link to it from anywhere else.

| Content | Home |
|---|---|
| What the package is, installation, a first example | `README.md` |
| How to do a task | `docs/guides/` |
| Methods and parameters | Docstrings, which generate `docs/api.md` |
| What changed in a release | `CHANGELOG.md` |
| What is planned | `docs/roadmap.md`. Remove an item when it ships |
| What users must change after a release, or before the next major one | `docs/upgrading.md` |
| How the code is organized and written | `docs/development/` |
| Git, pull requests and releases | `CONTRIBUTING.md` |
| Rules an AI assistant needs in every session | `CLAUDE.md` |
| Why something was decided | Dated files in `docs/superpowers/` |

## Rules

- After changing a public method or its docstring summary, run `python docs/generate_api.py`.
- After adding a module or a shared function, run `python docs/generate_code_map.py`.
- Guide examples and notebooks must run from top to bottom. Tests check this.
- Examples must not use anything that gives a `FutureWarning` from this package. Tests check this too.
- Don't mark anything as new, or give test counts. Both go out of date.
- `README.md` is for users: no testing or development details. It is also the PyPI page, so its links must be full URLs.
- `CLAUDE.md` is loaded in every session, so keep it under 100 lines. If a rule only matters for some tasks, put it in `docs/development/` and link to it.
- Split a guide when it covers a second task, not when it reaches a certain length.
