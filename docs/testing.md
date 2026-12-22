# Development checks and qualification

Run commands from ANYgeometry, using the development environment with
`pip install -e '.[dev,planar]'`. No additional test-runner dependency is needed.

```console
python tools/dev_checks.py --scope smoke
python tools/dev_checks.py --scope coordinates
python tools/dev_checks.py --scope intersections
python tools/dev_checks.py --plan
python tools/dev_checks.py --report /path/outside/checkout/development.json
python tools/dev_checks.py --scope full
```

The default compares committed changes against `origin/main`, then includes staged,
unstaged and untracked files. Fetch the base first; use `--base <ref>` for another
review base. A missing base is an error, never an empty successful selection.
Artifact-heavy checkouts can conservatively select the full suite because of
untracked outputs. Use explicit scopes or a clean worktree for focused feedback;
the selector does not silently discard unfamiliar inputs.
Explicit scopes are convenient development probes. They do not claim complete
coverage of every dependency of a module. Automatic selection currently focuses
only coordinate/automation and serialization changes, plus changed test files.
Unknown source, tooling, packaging, shared fixtures and deleted tests require the
full kernel suite. New test files are included. Markdown-only changes run
`git diff --check`; this establishes no numerical or public-contract acceptance.
Reports record the selection, interpreter, command, duration and exit status;
pytest retains ordinary output and prints the slowest 20 tests. Save reports
outside the checkout so they do not become inputs to subsequent selection.

Measured before main moved to Python 3.14, on local Windows/Python 3.13, smoke passed 102 tests
in 1.21 seconds (2.78 seconds including startup); the full kernel passed 1,099
in 184.87 seconds. These scopes establish different coverage. Smoke deliberately
excludes release-authority mutation fixtures, which remain in full kernel CI.

## Full suite on a Windows machine

The parallel planning tests need the native planning core, which CI builds and an
ordinary checkout lacks. Build it in the worktree under test (Visual Studio Build
Tools with C++), then run the suite with a base interpreter, not a virtual
environment: there `python.exe` is a launcher and the planner's worker PID check
declines. In PowerShell:

```powershell
$env:ANYGEOMETRY_REQUIRE_PLANNING_NATIVE = "1"
python setup.py build_ext --inplace
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
python -m pytest -q --junitxml=../full.xml
```

The pytest header states whether the core is built. Without it about 170 planning tests
fail; those failures say nothing about a change under test, and they hide what the same
tests would find. In a deep checkout the tests use the system temporary directory,
because Git for Windows cannot write paths near 260 characters.

## Automatic development CI

The **Development feedback** workflow (`.github/workflows/development.yml`) runs on
pull requests and on pushes to main. Its one automatic test job runs the curated
`unit` profile (`python tools/ci_isolated_tests.py --profile unit`; the seven modules
listed in `tools/ci_test_profiles.py`) on Ubuntu with Python 3.14 under a ten-minute
cap. The **Development gate** passes when that job passes. This is quick feedback
only; it is not release acceptance.

When the Development workflow is dispatched by hand (`workflow_dispatch`), it also
calls the **Integration and installed artifact gates** workflow (`integration.yml`):
change classification, the integration profile in eight shards each on Ubuntu and
Windows (Python 3.14), a **Development kernel shards complete** job that checks from
each shard's report that every selected test was assigned to exactly one shard and
reported by it, one candidate
wheel and installed-wheel and mesher consumer checks. The gate then also requires
the integration jobs. Pull-request and push runs skip them.

For a prose-only follow-up inside a runtime PR, CI can reuse a complete successful
development run. It checks the same PR/base, every job of `integration.yml` and the Git
delta from the recorded run head to the actual checkout (including the base merge).
Any source, test, workflow, packaging or packaged-license change prevents reuse.
Skipped, failed, missing or inaccessible evidence never qualifies. The lookup is
bounded to five recent successful runs; no usable evidence means ordinary checks.
The retained plan identifies the reused run, source SHA and exact prose delta.
This applies only to development evidence; scientific/release qualification is
not reused or granted by this mechanism.
The lookup is inactive at present: `integration.yml` passes an empty base, and
pull-request runs of the Development workflow do not run the integration jobs.


## Test tiers, shards and the duration table

`reports/ci/durations.json` records per-test CI durations (tests of at least 1 s on
either platform, the rest at their mean) from one CI run. `tests/conftest.py` marks
every test of at least 10 s on the Windows runner `slow` (`pytest -m slow`, `pytest -m
"not slow"`; together exactly the full suite) and, with `ANYGEOMETRY_TEST_SHARD=k/N`,
keeps shard `k` of the selected tests: longest first onto the least loaded shard, by
the recorded Windows durations. `ANYGEOMETRY_SHARD_REPORT=<file>` records a shard's
tests for the completeness check (`tools/ci_shards.py verify`). Each kernel shard adds
its 20 slowest tests to the job summary (`tools/ci_durations.py summary`; a soft
120 s budget per test is reported, not enforced). Refresh the table when tests become
slower or new slow tests appear (the shards job reports them), from the JUnit results
of a green run on main that ran the integration jobs (a dispatched Development or
Tests run), which retain eight `development-kernel-<os>-<k>` artifacts per platform:

```console
gh run download <run-id> --repo audunarn/ANYgeometry --pattern 'development-kernel-*' --dir runs
w=runs/development-kernel-windows-latest
u=runs/development-kernel-ubuntu-latest
python tools/ci_durations.py build --run <run-id> \
    "windows=$(for k in 1 2 3 4 5 6 7 8; do printf '%s,' "$w-$k/kernel-results.xml"; done | sed 's/,$//')" \
    "ubuntu=$(for k in 1 2 3 4 5 6 7 8; do printf '%s,' "$u-$k/kernel-results.xml"; done | sed 's/,$//')"
```

Each platform takes its shards' JUnit files, comma-separated (merged before use).
`check` confirms the table reproduces the run's totals.

## Full qualification

The **Tests** workflow (`ci.yml`) is the final path and the only automatic run of the
full suite. It runs weekly on main (Monday 03:00 UTC) and is dispatched for the exact
review branch/head before a release or whenever full qualification is needed. All its
lanes use Python 3.14. The full profile runs in sixteen duration-balanced shards each
on Ubuntu, macOS 15 Apple silicon and macOS 15 Intel, and in sixty-four qualified
shards on Windows; **pytest shards complete** proves every lane ran every test exactly
once:

```console
gh workflow run ci.yml --repo audunarn/ANYgeometry --ref <review-branch>
```

It also runs the minimum-dependency, planar-absence, wheel, installed-wheel and
consumer jobs and calls `integration.yml`. The split into development feedback and
full qualification did not change its native fixtures, timeouts, scientific
tolerances, source pins or retained evidence. Intel macOS downstream
native support remains unqualified. Release and support claims require applicable
full qualification and normal release authority; a green development gate alone
is insufficient. Numerical/topology changes require their applicable scientific
and native-consumer gates before acceptance. Dependency or platform changes need
the affected matrix lanes. Reuse evidence only when the changed inputs cannot
invalidate it, documenting the impact decision in the living task record.

This split changes when expensive jobs run. It neither changes their acceptance
criteria nor renews a consumed diagnostic budget. Preserve failed evidence; do not
rerun a failed scientific case merely to obtain a green result. Qualification and
release ledgers remain immutable. Consumer defects stay with their owners.

## Runner images

Workflows use the `*-latest` labels plus `macos-15` and `macos-15-intel`, so Linux
follows GitHub's current image (Ubuntu 26 from 2026-10-19). Pinning a version (for
example `ubuntu-24.04`) changes the job names: update `DEVELOPMENT_JOBS` in
`tools/dev_checks.py` and any required status checks in the same change. Actions are
pinned to commit SHAs; all run on Node 24.

## Known local failures

A full local run on Windows (`python -m pytest tests`, Python 3.14) has 15-16 failures that
CI does not have. They are environmental, not product failures; any other failure is new.

- Nine or ten `tests/test_import_boundaries_cli.py` release-authority tests (usually
  `test_release_authority_neutralizes_external_git_configuration[*]`, six cases, and
  `test_release_authority_rejects_mutation[...]`, three or four cases; which ones varies):
  a `git push` into the test's temporary repository fails during the full run
  (`CalledProcessError`). The file passes when run on its own.
- Six native runtime tests read the workflows' `env:` block and fail with a `KeyError`
  without it: the thread settings `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
  `MKL_NUM_THREADS` set to `1`, and the `*_RUNTIME_EVIDENCE` output files (copy the
  `env:` block of `.github/workflows/development.yml` to run them locally):
  `test_native_arc_parameter_maps.py::test_effective_source_runtime`,
  `test_native_arc_station_incidence.py::test_effective_source_runtime`,
  `test_native_attachment_reference_scope.py::test_source_runtime`,
  `test_native_curved_planar_material_scope.py::test_runtime`,
  `test_native_material_reference_scope.py::test_source_runtime`,
  `test_preparation_epoch.py::test_runtime`.

On a busy machine (observed 2026-12-08 with two full suites and another test job running)
these multi-process planning tests have failed
(`assert 'serial' == 'parallel'`, `DID NOT RAISE PlannerCancelled`):
`test_planning_cancellation_process.py` (three cases), `test_planning_memory_process.py::test_two_worker_geometry_under_explicit_tree_cap[False]`,
`test_planning_r8_integration.py::test_public_eight_worker_canary_matches_serial[True]`.
All five passed when rerun alone. The cause of the serial fallback was not established.
