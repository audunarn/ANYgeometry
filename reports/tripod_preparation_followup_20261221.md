# Tripod preparation after PR #90

21 December 2026 · ANYgeometry · Python backend

The uninstrumented ANYfem preparation test reached mesh generation in **16 min 16 s**, down from **25 min 41 s** on PR #90. The saving was 9 min 25 s (36.7%, 1.58×). The [earlier measurement](tripod_preparation_performance_20261221.md) before PR #90 was 65 min 13 s. The combined reduction from that measurement is 75.0%. Preparation remains well above the approximately two minutes mentioned in the test. This test stops at the mesh-generation callback.

## What changed

- Canonical interval multiplication, division and squaring use integer numerators and denominators to round the same extreme products or quotients outwards. The series for arctangent, sine and cosine and the quadratic support forms can work on the existing integer grid. They retain each operation charge and the original fallback.
- Ordered interval products use the signs to select the extreme corners. A cylinder with zero band, positive radius and a strictly separated angle inside a half turn can prove clearance directly after the chart-copy checks. This uses the same pi enclosure.
- The local chart projection of a published point and the minimum and maximum squared radii of a straight span use exact integer arithmetic for native rational inputs. The original evaluation still supplies the square root and published widening. Repeated coordinate checks share the module-level NumPy import.
- The series reuse check still compares the original namespace entries by identity. No memoization policy, numerical tolerance, planner pin or publication format changed. An experimental rewrite of projection memo keys was removed after both clearance trials were slower.

## Matched preparation results

The reference is `1c60b43` (PR #90). The measured tree before this report was added is `fa20e14151dfa8ff47f4805517b966ae47d42a66`. Five of 394 geometry Python files changed. The 1,484 consumer source and test files matched by SHA-256. The uninstrumented figures use the ANYfem pytest call duration with identical settings on both versions. The two complete test processes took 1,555.93 and 989.18 seconds.

| Scope | PR #90 | Follow-up | Elapsed reduction |
|---|---:|---:|---:|
| Uninstrumented pytest call | 1,541.48 s | 976.50 s | 36.7% |
| Monitored structural connectivity | 1,428.80 s | 566.02 s | 60.4% |
| Intersection planning | 1,410.65 s | 551.71 s | 60.9% |
| 3,671 pair calls | 602.77 s | 220.14 s | 63.5% |
| 462 face arrangements | 807.13 s | 328.75 s | 59.3% |
| Twelve previously slow arrangements | 621.67 s | 236.19 s | 62.0% |
| Applying the plan | 18.14 s | 14.17 s | 21.9% |

The stage measurements overlap. All 37 blocks of consecutive pair calls and all 12 previously slow arrangements improved. Of the 462 arrangements, 57 were slower by 0.40 s in total. The separate source-edge path lookup after connectivity took 2.52 s versus 1.86 s with identical paths. Ten arrangements still exceeded ten seconds, with face 353 the slowest at 30.01 s.

These are individual observations on a shared Windows machine. The uninstrumented processes consumed 1,550.95 and 985.45 CPU seconds, with median system CPU usage of 17.7% and 6.2% and peak committed job memory of 1,193 and 1,188 MiB respectively. The stage comparison uses PR #90's retained monitored pytest run and a direct invocation of the same test body with stage monitoring on the follow-up. Their median system loads were 18.0% and 6.0%. A short same-process replay after loading the ANYfem test setup found the Qt import hook active and both measured arrangements slower, by 9% and 28%. The arithmetic optimizations remained active. The source of the full timing difference between the direct and pytest routes has not been isolated.

## Equivalence and coverage

Both monitored runs produced 987 connections, 1,017 working faces, 2,097 edges and 1,082 vertices. The retained PR #90 pytest passed. Its original comparison wrapper exited on the fresh model ID and a separate check verified the three dependent checksums. For this follow-up, the comparison verified the source checksum, the identity on 453 operand handles, and the plan content and route checksums with the run's own model ID. It then rebound those identity-dependent fields to the reference ID. The resulting 4,697,967 canonical bytes matched, including the geometry, report, pairs, arrangements, both mappings and edge paths. SHA-256 was `d9f726559a0e48b305d6ce8329c7719674b7e23c268bb26ed3c3afce1a5d5f6a`. The older `ff37b48` result differs in its path count at pair 2,030, so it is excluded from the speed comparison.

- In the isolated replay, 108 wide pairs, 11 mixed pairs, six arrangements and 576 root queries matched their original outcomes and cancellation counts. Times fell by 52.8%, 45.3%, 44.6% and 55.5%, respectively. Four alternating processes with the same 24 ordinary queries gave identical answers and a median of 121.53 ms per batch versus 183.11 ms.
- Differential checks covered 34,500 arithmetic cases and 5,190 series cases, including 450 budget cutoffs. Further comparisons covered 112 support-form cutoffs, 1,078 arctangent cutoffs and 16,400 segment-radius checks around the operation limit.
- All 70 planner pins matched. Rings8 `930925cb0953487d` and pipes6 `e3075f70e029fb9d` matched. Sector60 matched with 97 faces, 223 edge paths and model, report and bindings prefixes `d0210aec`, `14cfc07f` and `813c0a4e`.
- The impact suite covered 4,202 distinct tests across 141 modules, including all 102 R4 modules. Of these, 4,185 passed, nine were expected failures and eight were existing failures. All 3,392 previously compared IDs had unchanged outcomes, including the eight failure signatures. All 810 additional tests passed. This is an impact comparison. The entire repository suite was not run.
- The installed wheel passed 696 tests with all 394 installed Python files matching the measured tree. The Windows parallel-planning check used two workers per stage and the same native resource helper on an otherwise identical Python export.

The added tests cover [canonical arithmetic](../tests/test_tripod_canonical_arithmetic.py), [interval products](../tests/test_r4_tripod_interval.py), [angular clearance](../tests/test_r4_tripod_projection.py), [support forms](../tests/test_r4_tripod_form.py) and [chart-local bounds](../tests/test_r4_tripod_local.py).

## Full GUI mesh

**The mesh was admitted. The GUI test failed its time limit.** The ANYfem clock read 3,714.0 s (61 min 54 s) against the unchanged 1,000 s limit. Its final assertion was the only failure. The first and only attempt selected `quad_first`. S3 recorded `ADMITTED`, 972 qualified element IDs and `legacy_fallback=FORBIDDEN`. The 972 IDs belong to the S3 qualification record. No solve was attempted.

The observed mesh job took 3,713.51 s, including 713.38 s for structural connectivity and 2,999.94 s after connectivity. The GUI clock also includes work outside the mesh job. It used the default automatic policy on a host proposing 16 workers. The supervised process tree peaked at two processes. The whole test process took 3,726.72 s with 3,710.81 CPU seconds, 6.0% median system CPU use and 1,951 MiB peak job commitment. The owner test included stage monitoring and main-thread stack sampling. There is no completed PR #90 GUI measurement for comparison.

| Phase of this job | Wall time | Estimated share in angular trim classification during projection |
|---|---:|---:|
| Submission and structural preparation | 713.57 s | — |
| Generation setup, trimmed charts, bindings and domains | 182.51 s | — |
| Face seeding | 1,594.08 s | 91.5% |
| Quality repair | 406.51 s | 84.7% |
| Publication before S3 | 0.03 s | — |
| S3 qualification | 809.20 s | 85.2% |
| After S3 | 7.60 s | — |

The stage times come from observed entries, returns and progress events. For the percentages, each main-thread sample represents the time to the next sample, clipped to the phase. Counting samples without time weighting gives 90.7%, 86.4% and 85.6%. These are estimates of inclusive time. The longest sampling gap in these stages was 5.78 s.

Boundary station batches during seeding, chart coordinates used in quality repair, and shell centroid projections in S3 all reached `GeometryModel._project_builtin_face_many`, `MaterialDomain.contains_uv` and `AngularLoop._classify`. Across those stages this path accounted for about 2,492 sampled seconds, or 83% of the time after structural preparation. Observers counted 1,017 boundary projection loops and 65,253 normal evaluations over two shell authority passes. These are calls, including repeated work.

The next useful comparison is to replay these three projection workloads separately and time span enclosures, angular lifts and boundary tests. Require identical projections, trim decisions, refusals, operation limits and cancellation behavior before another full run. The time after connectivity alone is about three times the cap, so preparation improvements alone cannot meet it.

## Reproduction

Use CPython 3.14.2, NumPy 2.4.6, pytest 9.0.3, the Python geometry backend, serial exact planning with `ring_split`, and the fixed consumer sources from the PR #90 comparison. The SHA-256 of `ANYfem/tests/test_tripod_example.py` is `9fce09004e60de01b1604263241145f96ccaf8571b42bb57e13c03d0f495fcce`. Run these tests separately from ANYfem with the selected ANYgeometry source first on the Python path. The GUI route uses Qt 6.12.0 offscreen, size 0.5, linear elements, automatic execution, method recovery enabled and the default 1,000-second cap. Leave `ANYFEM_TRIPOD_MESH_CAP` unset.

```powershell
$env:PYTHONHASHSEED = "0"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:BLIS_NUM_THREADS = "1"
$env:VECLIB_MAXIMUM_THREADS = "1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:ANYFEM_RUN_TRIPOD_PREPARATION = "1"
python -m pytest -x -q -s -p no:cacheprovider -o junit_duration_report=call --durations=0 --junitxml=tripod-prep.xml tests/test_tripod_example.py::test_tripod_structural_preparation_completes
$env:QT_QPA_PLATFORM = "offscreen"
$env:ANYFEM_RUN_TRIPOD_MESH = "1"
python -m pytest -x -q -s -p no:cacheprovider -o junit_duration_report=call --durations=0 --junitxml=tripod-mesh.xml tests/test_tripod_example.py::test_tripod_example_meshes_through_the_gui_route_with_method_recovery_on
```
