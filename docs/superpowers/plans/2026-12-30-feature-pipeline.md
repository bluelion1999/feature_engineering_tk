# FeaturePipeline Implementation Plan

**Goal:** a scikit-learn transformer that learns feature steps from training data and applies them to new data.

**Spec:** [the design](../specs/2026-12-30-feature-pipeline-design.md). Its tables fix the step names, options and errors.

**Execution:** in one session, test-first. The steps share one interface, so splitting them up gains little.

## Structure

- `feature_engineering_tk/_pipeline_steps.py`: one class per step, and `STEPS` (name to class).
  - `Step(columns, **options)` checks its options. `required` lists the columns it reads.
  - `fit(X)` stores learned values. `apply(X)` returns `Changes(new, replaced, removed)`.
- `feature_engineering_tk/pipeline.py`: `FeaturePipeline(steps)`. It checks input, runs the steps, applies
  their changes and rejects a new column whose name is taken.
- `tests/test_pipeline.py`

## Decisions the spec left open

- Categories and groups are matched with Python equality, so `1`, `1.0` and `True` are the same.
- `polynomial`, `ratio` and `datetime` call `FeatureEngineer`, after input checks that make failures raise.
- A failed `fit` leaves an earlier fit untouched.
- `datetime` gets a `format` option. Without one, pandas guesses the format of text dates from each batch,
  so `01/02` could mean different days in training and new data.

## Review focus

1. A single new row whose value is `None`, which pandas types as `object`: treated as missing.
2. Nullable `Int64` with missing values: same result as floats.
3. A repeated index: rows stay aligned.
4. A test fold without one of the training categories: same columns.
5. The caller's DataFrame: never modified.

## Tasks

- [ ] 1. Tests for the spec's proof section, new-data table and errors; see them fail. Then the code.
- [ ] 2. Guide, API reference, architecture page, changelog.
- [ ] 3. Replace the hand-written pipeline in the in-depth notebook, and run it on a copy.
- [ ] 4. Full suite on current versions, and on Python 3.8 with minimum versions.
