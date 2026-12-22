# Tripod cylinder projections and certified chart queries

## Scope

These changes reduce the cost of cylinder projection and chart qualification on the Python backend. They apply to standard and free-threaded Python. The changes leave public settings, tolerances, refusal handling, published widths and planner pins as they were.

* In `exact_predicates.py`, sine and cosine argument reduction and terminal padding use the native integer grid. The path preserves each outward rounding, quadrant decision, charge and limit boundary. Unsupported values or changed arithmetic keep the original calculation.
* In `r4_angular_loop.py`, completed ellipse stations can be reused within the existing setup proof. A hit checks the input and memo state, restores the entries and replays the operation charges. The proof retains at most 64 ellipse stations per span and 256 in total.
* The cylinder line calculation combines grid operations when the line, chart and arithmetic match the original statements. For a witnessed midpoint on an eligible full turn, a strict axial bound can establish both boundary exclusion and clearance. It charges the trigonometric work of both decisions. Inconclusive cases and tight budgets keep the original decisions.
* For eligible elliptic arcs, integer numerators over common denominators preserve the original interval endpoints. The calculation retains the trigonometric and square-root calls, sign-based extrema, zero-crossing square rule, clamps, and the subsequent published widening. The point and radius steps check the native arithmetic separately, including after the memo lookup.

The comparison base is main `5744de4`, including the station decisions in PR 99 and the Python class metadata changes in PR 100. The same decisions and metadata policy apply to both versions. The tested implementation and test tree was `319c534a4f0ed1ea9a27aa055379a952c442516c`.

## Paired projection measurements

Each comparison ran 111 groups of real tripod requests in separate CPython 3.14.2 interpreters on the same logical CPU, with NumPy 2.4.6 and BLAS limited to one thread. Order alternated by group and was reversed in the second comparison. Timings exclude model restoration and the independent checks. The Windows host was shared.

| Phase | Calls | Points | Main A (s) | Candidate A (s) | Main B (s) | Candidate B (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seeding | 33 | 973 | 24.8692 | 15.5225 | 23.9905 | 15.2481 |
| Repair | 450 | 450 | 4.3722 | 3.4707 | 4.8327 | 3.6783 |
| S3 normals | 660 | 660 | 7.7060 | 6.8591 | 8.1801 | 7.1759 |
| **Total** | 1,143 | 2,083 | 36.9474 | 25.8523 | 37.0033 | 26.1023 |

Elapsed time fell by **30.03%** and **29.46%**. The candidate was faster in 105 and 104 of 111 groups. All 1,143 replies and 2,083 walks matched in each comparison. The seeding groups use cylindrical faces 454, 455, 477, 502, 550, 697, 745, 892 and 987. Repair used five sets of 90. S3 used six sets of 110.

### Free-threaded Python

Each reader replayed the same 1,143 calls and 2,083 walks using CPython 3.14.10t with the GIL disabled. The two-reader checks confirmed distinct thread IDs and 58.983 s of real overlap on main and 41.110 s on the candidate. Both readers matched the reference.

| Concurrent readers | Main wall (s) | Candidate wall (s) | Reduction |
| --- | ---: | ---: | ---: |
| One | 42.180 | 27.875 | 33.91% |
| Two | 59.150 | 41.187 | 30.37% |

### Ellipse calculation in isolation

The following incremental check used the earlier base `98bfe1a` before the independent station update, with the same two projection files. Using the same candidate with only the final ellipse arithmetic left out as the control, qualification of 24 actual cylinder charts took 8.2512 vs 7.6689 s and 8.2799 vs 7.5857 s. All twelve timed groups of four faces improved across both orders. The answer checksums and polling counts matched. This step saved 7.1% and 8.4% on the chart queries. Its incremental effect on the projection workload was small, 1.16% and 0.14%.

## Evidence

* On 20 real chart faces, all 7,928 observed ellipse enclosures with operation counts, 80 walks and 15,514 cancellation polls matched the prior implementation on both Python builds.
* The grid comparison covered 14,580 cases per build, including 6,875 limit cases, plus nine hook substitutions. All 1,088 budget and cancellation cases matched, including 1,018 returns, 16 `DegenerateWithinBound`, 36 `TrimMembershipRefusal` and 18 deliberate interruptions.
* All 70 planner pins matched. Rings8 and pipes6 returned `930925cb0953487d` and `e3075f70e029fb9d` on both builds. The sector60 model, report and bindings returned `d0210aec`, `14cfc07f` and `813c0a4e`.

## Full tripod GUI test

The final comparison used ANYgeometry `5744de4` plus this patch, ANYmesher [#54](https://github.com/audunarn/ANYmesher/commit/0c69a90c344acecc3ff7f3e199617cf9826c5be0) and ANYfem [#83](https://github.com/audunarn/ANYfem/commit/2f74a182d6a5c145b6a4cc0f0a9482aafa138c10). Follow the [worker settings and offscreen GUI test](https://github.com/audunarn/ANYmesher/blob/026a160bea20411d1816763f9e8d1f681f5f79ae/docs/TRIPOD_PROJECTION_BATCHES.md) with those versions. The unchanged 1,000 s GUI limit includes structural preparation. Process wall time also includes startup, setup and shutdown.

| Workers per phase | GUI wall (s) | Planner (s) | Process wall (s) | System CPU median | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Four, direct | 1,075.5 | 267.40 | 1,097.588 | 53.4% | Cap exceeded |
| Eight, profiled | 856.8 | 243.62 | 872.156 | 50.3% | Passed |

In the eight-worker profile, structural preparation took 266.57 s including the planner. Chart qualification took 142.46 s, binding and seeding 211.53 s, repair 75.64 s and qualified S3 142.98 s. The profile finished 143.2 s under the cap.

The runs adopted the same free-threaded plan, selected quad-first on the first attempt and admitted qualified S3 with legacy fallback forbidden. Planning finished before the three projection pools ran in succession. The eight-worker profile reproduced 86,339 calls and 103,185 walks including local charges. Of 12,865,695 bytes in 17 published fields, only 29 bytes in the fresh source project identifier differed. The comparison verified the identifier and revision against the live models before substituting the original ID in the evidence only.

The earlier measurements with the same projection changes on `0bb7d24`, ANYmesher [#51](https://github.com/audunarn/ANYmesher/pull/51) and ANYfem `a63e4f2` gave a direct four-to-eight comparison. Wall time fell from 1,199.3 to 923.5 s (23.0%). The separate eight-worker profile took 971.4 s. Host load varied. These numbers describe the measured runs and do not guarantee the cap on every machine.

## Planner comparison on all 453 tripod inputs before PR 100

This part used the original base `0bb7d24` and the projection tree `c8f05bed`. It replayed the captured plan and applied it to the same source model in a fresh free-threaded process per run. Both source versions ran on CPython 3.14.10t with the GIL disabled. Dispatch was either off or set to eight workers for the pair and face stages.

The two serial replays matched in all 4,124 tasks and 15,932 walks, including every local operation count. Appending the 103,185 independently verified walks from the mesher reproduced the earlier 119,117-row serial stream byte for byte. All four replays yielded the same plan, the same 20 public counters and the same three ordered diagnostic records after excluding clock fields. Each produced the same applied model with 1,017 faces and 2,097 edges.

### First use on shared faces

As in [the earlier planner comparison](tripod_angular_projection_20261222.md), the internal `engine.operations` value at return depends on the order of first access to shared setup entries. A strict comparison of the unconstrained runs found the following differences. All occurred in pair tasks. Every other observed field matched.

| Comparison | Walks with different counts | Pair tasks affected |
| --- | ---: | ---: |
| Main serial to main eight threads | 297 | 227 |
| Candidate serial to candidate eight threads | 274 | 209 |
| Main eight threads to candidate eight threads | 216 | 181 |

A diagnostic replay held overlapping pairs in the dispatcher's existing cost order per face. Unrelated pairs could still run concurrently. Four workers overlapped in each execution. All 3,671 pair tasks and 453 face tasks matched between implementations, with **zero differences in all 15,932 walks including local charges**. Changing the reference order alone moved charges in 12 walks across six faces, with no net change for any of these faces. This check leaves production scheduling untouched.

These replays collect evidence while they run. Serial process wall times were 855.687 s on main and 762.998 s on the candidate. At eight workers the candidate took 285.184 s against 270.308 s on main, with median system CPU at 89.2% and 84.3% respectively. A single instrumented comparison under different load does not establish an eight-thread planner speedup.

## Verification

Run the following from a source checkout with the test dependencies installed. Repeat the targeted tests with the supported free-threaded interpreter and confirm that the GIL stays disabled.

```powershell
python -m pytest -x -q tests/test_tripod_grid.py tests/test_r4_ellipse_stations.py tests/test_r4_cylinder_line.py tests/test_r4_station_decisions.py tests/test_r4_elliptic_domain_reuse.py
python tools/planning_source_pins.py
```

An isolated wheel built with the final production code passed the same **1,931 tests from 20 modules on each interpreter**. All 393 planning and manifest tests passed on the combined source, including the previously intermittent function-cache test. The combined checks also covered 93 focused projection cases. ANYmesher passed 499 focused checks, including 383 also checked on free-threaded Python. Counts across the different checks overlap.

### Full suite and targeted comparisons

The standard Windows suite ran once with two pytest workers and BLAS limited to one thread. The run used the original projection test set and the same production patch on `0bb7d24` before PR 100 merged. The two suites below were run independently on the shared machine. The main comparison used the full results on the exact parent, matched by test ID.

| Source | Passed | Failed | Skipped | Expected failures |
| --- | ---: | ---: | ---: | ---: |
| Main `0bb7d24` | 17,277 | 141 | 16 | 21 |
| Projection patch, tree `c8f05bed` | 17,757 | 178 | 16 | 21 |

All 517 added test IDs passed in the complete run. All 141 existing failures recurred. They had the same assertions after accounting for object addresses, file paths, line numbers and printed times. They include the pipe in the base plane of a wall, process-planner checks and 128 cases sensitive to earlier class metadata reads.

The additional **37 failing IDs** all passed in focused candidate checks. The complete run took 8,951.105 s and remains recorded as failed.

* **28 release CLI cases** failed while pushing to their own temporary Git repositories. A read of the same temporary remote failed inside the sandbox and succeeded outside. All 28 test IDs passed outside the sandbox.
* **Eight fold-station checks** passed in a fresh process. The earlier hydrostatics test `test_fa_events_of_the_design_are_refused_or_answered_as_listed` sets the global mpmath precision to 30 digits. The fold reference sets 60 digits when its module is imported and uses steps of 1e-12 for finite differences. Running the hydrostatics case first reproduced all eight failures on both main and the candidate. The parameter, derivative, axis, both interval endpoints, reference value and slack matched the full-run failure for every ID.
* **One planner function-cache case** hit its 100 s internal deadline. It also timed out in a separate group on the candidate and in isolation on unchanged main, in different planner phases. It passed in isolation on the candidate with the original deadline.

### Integration on PR 100

Applying PR 100 and the projection patch in either order produced the same tree. The production edits in both projection files matched the earlier patch.

The first combined test flagged a stale test assumption. PR 100 recognizes an empty Python annotation cache as legitimate. The new tests use a foreign entry for the invalid case and check empty-cache behavior separately against the existing gate. All 553 cases from the five affected test modules passed on each Python build before and after integrating PR 100. The checks read the annotations first and verified restoration of the same metadata objects after every test. All 162 focused metadata and related tests and all 605 tests in the three previously order-sensitive modules passed on the combined source. The full-suite figures above apply to the earlier base only. The integrated tree received targeted checks, installed wheel tests and complete GUI runs.
