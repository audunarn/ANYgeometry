# Tripod projection and free-threaded planning

**The GUI mesh still exceeds the 1,000 s limit.** With serial planning, the instrumented ANYfem test went from **3,928.3 to 3,050.2 s**, saving 878.2 s (22.4%). The existing two-worker planning route took **2,726.4 s** for the same job. Its preparation took 39.4% less time than the serial candidate. Enabling the route saved another 323.8 s (10.6%) over the whole job in this run. Process tree CPU time rose 3.1% relative to the serial candidate.

The control is a fresh run of [PR #92](https://github.com/audunarn/ANYgeometry/pull/92) at `74105c2`. The tested code at `8bde501b4581` is based on [PR #91](https://github.com/audunarn/ANYgeometry/pull/91) at `75317b3`. Its Git tree was `71100f4344bdaaa57334817ee406ff23ab39ef99`. The smaller matched projection comparisons below isolate this change from PR #91. The GUI figures are one observed run per configuration on a shared host. They do not establish a guaranteed speedup.

## Complete GUI job

| Seconds unless specified | PR #92 serial | Candidate serial | Candidate with 3.14t child |
|---|---:|---:|---:|
| **ANYfem wall time** | 3,928.3 | 3,050.2 | 2,726.4 |
| Preparation | 810.1 | 743.5 | 450.3 |
| After preparation | 3,117.4 | 2,305.9 | 2,275.3 |
| ↳ Trimmed charts | 164.1 | 164.9 | 159.8 |
| ↳ Seeding | 1,661.7 | 1,263.1 | 1,278.7 |
| ↳ Quality repair | 412.0 | 265.6 | 266.7 |
| ↳ S3 qualification | 839.0 | 575.9 | 532.7 |
| Full test process | 3,942.3 | 3,064.6 | 2,741.4 |
| Process tree CPU seconds | 3,926.1 | 3,047.8 | 3,143.0 |
| Median system CPU (%) | 6.6 | 6.3 | 6.7 |

The ANYfem clock includes thawing the snapshot and running the mesh job. Stage rows cover selected parts of the job. The automatic execution policy allowed 16 workers in all three runs. All three selected `quad_first` on the first attempt with default recovery enabled. S3 reported `ADMITTED`, 972 element IDs and `FORBIDDEN` for legacy fallback. Each mesh had 63,813 nodes, 63,309 quads and 972 triangles. Each test failed only its final wall-time assertion. No solver ran.

After preparation, the serial job fell from 3,117.4 to 2,305.9 s (26.0%). Seeding fell 24.0%, repair 35.6% and S3 qualification 31.4%. Stack samples attribute about 1,696 s of the candidate’s 2,105 s across these three stages to angular classification in face projection, down from 2,591 s on the control. With the 3.14t child, classification still accounted for about 1,712 s after preparation. In the serial candidate the largest remaining component was enclosing spans (about 550 s, including 382 s in seeding), followed by lifting the angle (391 s) and evaluating the patch (317 s). With threaded planning the estimates were 572, 412 and 313 s. Each estimate weights samples by their time intervals within a stage. Span enclosure during seeding is the next place to profile.

### Geometry and proof comparison

All 86,339 projection calls, inputs and results matched byte for byte. The serial candidate also matched all 119,117 ordered trim records, including operation counts. The threaded parent matched the 103,185 records outside planning. Its child ran with the GIL off, returned a plan in 424.3 s and the parent applied it once. The GUI observer could not see inside that child. A separate two-worker replay of the exact submitted document issued the same plan as the adopted packet. All 15,932 trim decisions in the replay matched by task, including the input, result, visit count and depth. A strict comparison also found differences in the local operation count. The [task-order check](#task-order-and-internal-operation-counts) below explains the scope of those differences.

The raw mesh comparison found one difference. ANYfem creates a fresh project and `GeometryModel` assigns a new UUID on each run. Sixteen fields matched directly. In the seventeenth, all differing bytes were in the 36-byte `qualified_s3.authority_model.source_model_id` field. Comparing with only that ID rebound in memory matched all 12,865,695 bytes, including source revision 3,385, prepared revision 2 and the normals. The serial traces retained the ID in S3 alone. In the threaded job the submitted model, returned mesh and S3 record independently agreed on the ID. These checks used copies of the evidence and left production identities untouched.

## What changed

- For a native cylinder, a point's transverse coordinates determine the lifted angle. The next height on the same transverse interval can reuse the lift. The patch calculation can also reuse sine and cosine at the same angular interval. Height and radial tests still run.
- On the existing integer grid, the arctangent stop test bounds the positive tail by 1/16 of a grid unit. Closing the interval therefore adds one unit outwards on each side for a nonzero tail, and zero for a zero tail. The tiny first-term case must pass the same stop test. It accounts for all 11 operations. General inputs use the existing evaluation.
- Straight published spans with ordinary finite binary64 coordinates use the native endpoint slots. Other types, replaced helpers, subclasses and oversized coordinates retain the general path.
- A model retains one completed setup proof for the most recent eligible full-turn cylindrical face, with at most 64 line stations. Eligibility requires a committed model, one loop with two straight and two to four elliptical edges, and an undisturbed domain build. The next domain is built afresh. Its inputs, seam, chart, engine state and closure band must match before reuse. The replay charges each operation through the engine. A budget that does not fit takes the original path.
- For overlapping readers on a shared angular loop, memo expiry now iterates a snapshot. Each reader registers before filling the seam or replaying setup. A second engine invalidates capture on that bound loop. The walk checks again after copying each completed proof. The marker stores an engine ID without retaining the engine and never enters a proof key. The implementation adds no global cache or thread pool.

## Matched projection timings

The control was `75317b3` (PR #91). Two fresh interpreters on the same logical CPU alternated 111 blocks, then repeated the comparison with the opposite starting order. Each interpreter kept its own model. The timed region includes replaying the public calls and checking their outputs. There was no stack sampler in those blocks. The figures below are the mean totals of the two orders on a shared Windows host.

| Projection sample | Calls | Points | Control | Candidate | Time saved | Faster blocks |
|---|---:|---:|---:|---:|---:|---:|
| Face seeding | 33 | 973 | 32.094 s | 24.736 s | 22.9% | 65/66 |
| Quality repair | 450 | 450 | 8.225 s | 4.993 s | 39.3% | 52/54 |
| S3 qualification | 660 | 660 | 13.741 s | 8.789 s | 36.0% | 96/102 |
| **Total** | **1,143** | **2,083** | **54.059 s** | **38.519 s** | **28.7%** | **213/222** |

The two orders saved 29.3% and 28.2%. Seeding used all cylinder calls on faces 454, 455, 477, 502, 550, 697, 745, 892 and 987. Repair used five evenly spaced groups of 90 calls, S3 six groups of 110. The ordered calls, results and 2,083 classification records matched byte for byte in a separate instrumented replay. The full trace contained 99,667 classifications in these phases and 99,337 distinct face and UV pairs, with no repeats across phases. This limits the benefit of caching entire point queries.

## Free-threaded Python

The existing `ANYGEOMETRY_PLANNING_THREADS` switch selects parallel intersection planning. The projection methods use the same implementations when called from threads. The default remains serial. In ANYfem the opt-in child plans on free-threaded CPython. The parent validates and adopts the plan and applies it to its own geometry. This switch does not parallelize later GUI meshing stages.

Adjacent trials comparing `75317b3` with this candidate on CPython 3.14.10t used one model per reader and the same trace and observers for both versions. Each reader verified all 1,143 calls and all 2,083 walks. Two readers do twice the work. The candidate's two readers overlapped for 58.40 s. The GIL was disabled before and after the calls. Median system CPU load was 37.2% on the control and 34.7% on the candidate.

| Readers | Control wall | Candidate wall | Time saved | Control CPU | Candidate CPU | Combined points/s |
|---|---:|---:|---:|---:|---:|---:|
| One | 59.860 s | 41.512 s | 30.7% | 59.625 s | 41.312 s | 34.8 → 50.2 |
| Two | 82.048 s | 58.537 s | 28.7% | 160.469 s | 114.328 s | 50.8 → 71.2 |

On a shared model and on separate models, seven trials matched a serial reference across results, operation counts, refusals and cancellations. Both shared readers reached the accelerated implementations. The existing threaded planner exercised two workers for pair and face tasks with both `ring_split` and `baseline` on both interpreters. A forced refusal produced the same typed error and message after the serial retry.

The original threaded tripod run exposed a dictionary-size exception while a second reader filled a memo. The regression tests cover closure and fold expiry. During development, contested first-use proofs also undercharged a later walk, sometimes despite recording the right setup count. Nine scheduled overlaps on each interpreter now preserve all 6,084 operations and 48 visits on the later walk. These tests use independent arithmetic engines per reader. Concurrent edits to a model are outside this contract.

## Task order and internal operation counts

The serial observations matched the control exactly, including local operation counts. A strict comparison between serial planning and unconstrained threaded replay **failed on that field** in 101 of 15,932 walks (64 pair tasks). The same comparison on `75317b3` with just the memo expiry repair found 100 differences (54 pair tasks). The two unconstrained threaded replays differed from each other in 113 walks. All differences were confined to `engine.operations` at return. The result, UV inputs, visit count, depth, flags and presence of a cached π matched in every row.

The serial planner walks pairs in enumeration order. The existing [thread dispatcher](../src/anygeometry/_planning_threads.py) takes tasks in decreasing cost order. Pairs can share a face and its stored seam, span and closure entries. The operation counter of the engine that first builds an entry includes that work. Which pair encounters it first can change. Concurrent readers can both perform the work before the result becomes available. The published plan, all 20 deterministic counters, three runtime records and applied model were identical between replays. Planning with a predicate or pair budget or a cancellation callback stays serial. A plain geometry refusal during threaded planning triggers the existing serial retry.

To test the effect of access order, a diagnostic observer delayed a pair at entry until all earlier pairs using either face had returned, in the dispatcher's actual cost order. Unrelated pairs could still overlap. Both versions used two workers in each stage and the same 453-operand GUI document. Every one of the 15,932 per-task records, including its local count, then matched between the two versions. Compared with serial order, both moved exactly 12 counts across the same six faces. Each increase was offset by the same decrease on that face. For instance, pair 1/151 built face 1’s entries first and consumed 5,208 more operations, while pair 1/2 consumed 5,208 fewer. The diagnostic changed scheduling and was excluded from speed measurements.

To isolate the interpreter, a further replay used the same submitted document and model UUID on CPython 3.14.10t with the GIL disabled and dispatch off. It reproduced all 15,932 serial records including every operation count. Combined with the 103,185 observed parent records, this **serial replay** reproduced the 119,117-record control stream byte for byte. It also matched the two-worker plan, applied model, 20 public counters and three ordered diagnostic records with clock fields excluded.

## Preparation and plan adoption

The untouched ANYfem preparation test passed. Its pytest call took **953.907 s** on this tree and **976.496 s** in the [PR #92 comparison](tripod_preparation_followup_20261221.md). That is 22.589 seconds (2.3%) less on this run. The complete test processes took 967.265 s and 989.18 s, respectively. The candidate used 961.313 CPU seconds with 6.3% median system load. The test ends at the mesh generation callback.

The independent, instrumented preparation comparison called the same test body directly. It is a separate timing series. All 1,484 consumer inputs matched by SHA-256. Each ANYgeometry export contained 394 Python files. Seven differed from the PR #92 control, including the intervening floating-envelope change from PR #91.

| Direct test body or stage | PR #92 serial | Candidate serial | Candidate with 3.14t child |
|---|---:|---:|---:|
| Whole test body | 568.795 s | 579.757 s | 459.572 s |
| Structural connectivity | 566.018 s | 576.866 s | 458.291 s |
| Serial planning | 551.713 s | 557.507 s | Child job 440.851 s |
| Parent application | 14.171 s | 19.186 s | 12.272 s |

The child duration includes job overhead. The observers differ between the serial and child runs. The owner received 453 operands, checked and adopted the plan, applied it once and completed without a serial retry. After verifying the original identities and checksums and binding both runs to the same model ID, 4,697,967 bytes of serial evidence matched. The 4,632,309 bytes available in both publications matched, including 987 connections, 1,385 edge paths, geometry, report and two source mappings. The worker comparison checked all 3,671 pair records, 453 main face arrangements and nine arrangements nested in pair work.

### Isolating the planning timings

PR #92 failed its first free-threaded attempt after 619 pair returns with `RuntimeError: dictionary changed size during iteration`. The same problem reproduced on the newer base. The direct two-worker timing controls therefore include only the memo expiry fix, a 20-line addition and eight-line deletion in `r4_angular_loop.py`. None of the controls for projection timing or serial preparation needed this fix.

- Unrestricted CPU placement gave 431.850 s for PR #92 with that fix and 448.567 s for the candidate (+3.9%). Median system load was 11.6% and 21.7%.
- On the same two physical cores, using `75317b3` plus that fix (tree `8d35441cfe265f81923521815f3d97404c9dcc62`), the two orders gave 306.504 → 313.034 s and 307.955 → 305.299 s. The mean planning difference was +0.63%. Pair time rose 6.3%, face time fell 3.5% and application after planning rose from 13.631 s to 18.329 s on average.
- In a separate diagnostic with per-task clocks, the control and candidate took 310.134 s and 288.305 s to plan. Worker times fell 5.1% for pairs and 8.4% for the main face tasks. Application took 13.481 s and 11.858 s respectively. The control spent 1.720 s of that application in garbage collection. The candidate had no collection there. This observation does not explain every earlier difference. **No consistent change in planning speed was established.**

Both versions issued the same 2,177,294-byte plan. During an instrumented reapplication on both trees the only changed function entered was the model constructor, twice. Its local type annotation changed. Its executable instructions, names and constants matched. Both versions produced the same applied document, SHA-256 `0f633a1e2fc30150238370b3fd44454c9028cfaf6e2b86e083e22d02922e2131`.

To separate application from the preceding workload, each of eight fresh processes adopted that same packet with the owner API, on a single logical CPU. All 3,898,091 bytes matched across every process, including on unmodified `75317b3`. The two orders gave means of 11.860 → 10.850 s on standard Python and 13.049 → 13.022 s on 3.14t. The large increase after planning did not recur in isolation.

## Correctness and limits

- The 1,088 budget and cancellation comparisons matched the saved control. They included 1,018 returns, 16 `DegenerateWithinBound`, 36 `TrimMembershipRefusal` and 18 cancellations. Tests check the original operation that refuses, polling, subsequent recovery, changed storage and replaced arithmetic helpers. No tolerances changed.
- All 70 active planner pins matched the updated manifest. The deliberately excluded historical, platform and diagnostic entries remain excluded. Rings8 `930925cb0953487d` and pipes6 `e3075f70e029fb9d` matched both serially and with two free-threaded workers in both stages. Serial sector60 had 97 faces, 223 edge paths and matching model, report and binding prefixes `d0210aec`, `14cfc07f` and `813c0a4e`.
- The standard Python impact comparison covered 4,988 distinct IDs in 152 modules including all 108 R4 modules. There were 4,971 passes, nine expected failures and eight existing failures. All 4,202 previous outcomes including the eight failure signatures matched. All 786 additional IDs passed. One known failure concerns nearby concentric cylinders in `test_r4_coincident_cylinders.py` and seven concern the refusal reason in `test_fold_contact_corner_witness.py`. The first projection run could not import `examples` because the supervisor omitted the export root from the module path. With that path corrected, all 93 tests in that group passed. This was a targeted comparison. The repository-wide suite was not run.
- Free-threaded testing passed 1,853 distinct IDs. These included 1,408 tests from all 16 modules touched by this campaign, 421 checks of canonical function and π reuse, including contention, 22 planner tests and two further concurrency tests for checked evaluation and surface memoization. The same 1,408 IDs passed against the installed 0.4.7 wheel on each interpreter outside the checkout. The wheel hash was `99da9d8b14ea1d84f930054715e082b0c4bf8e461ed5b8b87f714371755cf951`. The 1,408 comprise 14 from PR #85, five from #88, 135 from #90, 561 from #92 and 693 from this change. The wheel and source counts overlap.
- All 24 ordinary member queries at `1e-9` matched the stored `883dd2a` answers in every batch. For each interpreter, four fresh processes in control, candidate, candidate, control order ran six batches on the same logical CPU. The median of the ten warm batches per version was 111.89 → 111.80 ms (-0.1%) on standard Python and 122.51 → 121.29 ms (-1.0%) on 3.14t. This checks the ordinary route for regressions and does not time the separate checked point evaluator.
- An adverse timing in the impact group warranted a separate comparison. One rounded-slot boundary query on the same logical CPU took 183.305 s on the control and 187.889 s here (+2.5%). Points, parameters, distances and five walk decisions matched. The membership work took 0.116 s and 0.115 s. The remaining time was in boundary search, with 448/449 and 459/459 samples in unchanged `project_analytic_curve`. No speedup is claimed for that case.

The focused tests cover [axis-aligned lift and patch reuse](../tests/test_r4_axial_projection.py), [setup and invalidation](../tests/test_r4_elliptic_domain_reuse.py), [angle enclosures](../tests/test_r4_near_zero_lift.py), [station charges and contested captures](../tests/test_r4_projection_stations.py), [line publication](../tests/test_r4_published_line_fast.py) and [concurrent memo expiry](../tests/test_r4_shared_angular_memo.py).

## Reproducing the checks

Use the [tripod setup and both ANYfem test commands](tripod_preparation_followup_20261221.md#reproduction) with the intended ANYgeometry source first on the Python path. The consumer test file has SHA-256 `9fce09004e60de01b1604263241145f96ccaf8571b42bb57e13c03d0f495fcce`. Use a fresh process per run. Leave `ANYFEM_TRIPOD_MESH_CAP` unset. The standard comparison leaves the thread settings unset too.

The opt-in comparison uses the same route as these process settings, with the runtime root adjusted for the machine. The measurements used `thread_route.configure` in the test process and checked the child identity, adoption and GIL state. The parent can fall back to serial planning if the child is unavailable. A successful test alone cannot establish that dispatch took place.

```powershell
$env:ANYFEM_THREAD_ROUTE = "1"
$env:ANYFEM_THREAD_COUNT = "2"
$env:ANYGEOMETRY_THREAD_RUNTIME = "C:\Python\anyfem-314t"
```

In standalone ANYgeometry, set `ANYGEOMETRY_PLANNING_THREADS=2` in the process that calls `plan_intersections` on an eligible job. ANYfem sets this variable for its own child. The patch leaves ANYfem, ANYmesher, package pins and persistent environment settings unchanged.

For the six new modules, the ten earlier performance modules and the planner checks, run these commands from the ANYgeometry root in each test environment. In the free-threaded environment, verify that `sys._is_gil_enabled()` remains false after imports and at the end of the tests. Use a fresh shell with the opt-in settings unset for tests that check the default route.

```powershell
python -m pytest -x -q -p no:cacheprovider `
    tests/test_r4_axial_projection.py tests/test_r4_elliptic_domain_reuse.py `
    tests/test_r4_near_zero_lift.py tests/test_r4_projection_stations.py `
    tests/test_r4_published_line_fast.py tests/test_r4_shared_angular_memo.py
python -m pytest -x -q -p no:cacheprovider `
    tests/test_coons_corner_contact.py tests/test_nonparallel_cylinder_coprime.py `
    tests/test_r4_tripod_angular.py tests/test_r4_tripod_branch.py `
    tests/test_r4_tripod_clearance.py tests/test_r4_tripod_form.py `
    tests/test_r4_tripod_interval.py tests/test_r4_tripod_local.py `
    tests/test_r4_tripod_projection.py tests/test_tripod_canonical_arithmetic.py
python -m pytest -x -q -p no:cacheprovider tests/test_planning_threads.py
```

The host ran Windows build 26300 on 16 physical cores with 32 logical processors. The runs used the Python geometry backend, CPython 3.14.2 and free-threaded 3.14.10, NumPy 2.4.6, pytest 9.0.3, hash seed 0 and BLAS limited to one thread. The offscreen GUI used Qt 6.12.0 and the unchanged automatic meshing policy. Timings on this shared host include background load. Sampling and trace collection add work to the observed GUI tests.
