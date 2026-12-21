# Tripod structural preparation

21 December 2026 · ANYgeometry · Python backend

**Tripod preparation took 25 min 41 s, down from 65 min 13 s**, with stage monitoring disabled. This saved 39 min 32 s (60.6%, 2.54×). Both builds reached the mesh-generation callback. The separate GUI mesh test and its 1,000 s guard remain unmeasured.

## Complete consumer test

The reference was `883dd2a`, the exact Git tree merged as `291d97d` in #89. The measured candidate was `e78137a`. Both include #88 and the face 51 station correction. All 1,484 consumer source and test files matched by SHA-256. Four of 394 geometry Python files changed, including one updated source pin.

| Measured scope | Reference | Candidate | Change |
| --- | ---: | ---: | ---: |
| ANYfem test call without stage timers | 3,913.27 s | 1,541.48 s | 60.6% |
| ANYfem test call with stage timers | 2,785.09 s | 1,431.41 s | 48.6% |
| Intersection planning | 2,767.07 s | 1,410.65 s | 49.0% |
| ↳ 3,671 pair calls | 721.88 s | 602.77 s | 16.5% |
| ↳ 462 arrangements | 2,045.57 s | 807.13 s | 60.5% |
| Applying the plan | 16.86 s | 18.14 s | 7.6% slower |

The stage times come from the second row. The indented rows are included in planning. Face arrangement accounted for 91.5% of the monitored saving. The six slowest reference arrangements took 1,035.33 s in total and the same six took 376.64 s on the candidate. The other 456 fell from 1,010.24 s to 430.49 s.

Each test ran in a fresh process on the same shared Windows workstation. The monitored runs used reference then candidate. The unmonitored runs reversed that order. Each setup has one observation per build. System load varied, so the difference between rows cannot be attributed solely to monitoring.

| Setup | Median system CPU use | Job CPU time | Peak job committed memory |
| --- | ---: | ---: | ---: |
| Reference, no timers | 19.6% | 3,904.55 s | 1,092 MiB |
| Candidate, no timers | 17.7% | 1,550.95 s | 1,193 MiB |
| Reference, monitored | 6.5% | 2,782.80 s | 1,093 MiB |
| Candidate, monitored | 18.0% | 1,440.27 s | 1,194 MiB |

**Remaining cost.** Twelve face arrangements still exceeded ten seconds each. They line up at the same four positions on each arm, faces 51–52, 101–102, 202–203, 252–253, 353–354 and 403–404. Together they took 621.67 s, or 77.0% of arrangement time and 43.4% of the monitored test. These faces and the 602.77 s pair scan are the largest remaining targets.

## Attribution

The following comparisons add one optimization at a time. Each row covers the workload named in the first column. Percentages use the preceding implementation for that workload.

| Added change | Before | After | Reduction |
| --- | ---: | ---: | ---: |
| Clearance reuse on face 51 | 59.85 s | 37.73 s | 37.0% |
| Angular classification on face 51 | 37.73 s | 33.88 s | 10.2% |
| Branch-band reuse on face 382 | 19.46 s | 2.96 s | 84.8% |

1. [Boundary clearance](../src/anygeometry/r4_angular_loop.py) reuses exact segment boxes within one probe step and completed lifts for the same bound span, point, chart inputs, grid and pi state. The walk still computes point enclosures, visits its boxes, checks for cancellation and charges the engine. Face 51 kept 122,242 checks.
2. Angular classification uses a strict axial separation bound for cylinders. Ambiguous gaps and unsupported cases take the original distance test. Successful patch projections reuse immutable enclosures. Projections that first compute π or exceed the operation limit stay out of the cache. The intermediate build took 27.02 s across 108 cylinder–plane pairs.
3. [Branch-band proofs](../src/anygeometry/r4_legacy_member_support.py) share ruling and coefficient enclosures on one box and precision level. Eligible affine plane proofs reuse only completed walks within one [arrangement attempt](../src/anygeometry/material_arrangement.py). Every poll and subdivision remains in order. A changed key resumes direct computation. On face 382 each long walk visited 1,002 boxes and 1,543 precision steps. Coefficient formations fell from 5,964 to 1,543 on the first walk and to zero on both repeats.

## Isolated checks against the reference

| Workload | Reference | Candidate | Reduction |
| --- | ---: | ---: | ---: |
| Six selected faces | 91.20 s | 39.15 s | 57.1% |
| 108 cylinder–plane pairs across three arms | 29.66 s | 23.36 s | 21.2% |
| 11 mixed pairs | 23.11 s | 17.18 s | 25.7% |
| 576 root queries | 30.56 s | 19.95 s | 34.7% |

The isolated timings exclude fixture loading and result hashing. The six face replays compared serialized arrangements, curves, cell topology, ownership, orientation, area and poll counts. Pair and root replays compared ordered answers and polling evidence where available.

For the 24 ordinary member queries used in #89, the median warm batch took 0.2486 s on the reference and 0.2535 s on the candidate (2.0% slower). Four process pairs ran in both orders, with one warm-up and five measured batches per process. The paired candidate/reference ratios ranged from 0.967 to 1.102, so the small change is inconclusive on this shared machine. All 1,152 answers matched the stored #89 results, including warm-ups.

Separate call traces showed that these ordinary queries used neither the new band cache nor the body of the changed cancellation wrapper. Each query made 904–916 internal checks, below the unchanged polling interval of 1,024 in this mode.

## Correctness and scope

- Preparation produced 987 connections, 1,017 working faces, 2,097 edges and 1,082 vertices. After separating fresh model IDs from the captures, the report, pair and face records, both source mappings and edge paths matched byte for byte.
- The geometry differed in exactly three planning checksums. The source document carries the working model UUID, all 453 operand handles carry it in the plan content, and the route binds the content checksum. A separate production run verified both original document checksums and reproduced all three publication checksums for each original UUID. Rebinding to the same identity gave byte-identical complete payloads in both directions. No geometry values, tolerances or proof fields were ignored.
- All 70 source pins matched. The only pin updated was for `anygeometry.material_arrangement`. The rings8 and pipes6 digests remained `930925cb0953487d` and `e3075f70e029fb9d`. Sector60 retained model, report and binding prefixes `d0210aec`, `14cfc07f` and `813c0a4e`, 97 faces, 223 edge paths and a successful proof.
- The targeted sweep covered 3,392 distinct tests across 126 modules, including all 98 R4 test modules. It recorded 3,375 passes, nine expected failures and eight pre-existing failures. One cylinder-coincidence test and seven folded-contact witness tests failed with the same IDs and diagnostics on both builds. No tests or scientific tolerances were relaxed. Full repository qualification remains outside this sweep.
- The installed wheel matched all 394 Python source files and passed 133 new regressions. Two more shared-lift cases checked exact-limit and one-operation-short execution with nested accounting. See the [clearance](../tests/test_r4_tripod_clearance.py), [classification](../tests/test_r4_tripod_angular.py) and [branch](../tests/test_r4_tripod_branch.py) regressions.

## Reproduction and evidence quality

Use CPython 3.14.2, NumPy 2.4.6, pytest 9.0.3, one BLAS thread, the exact Python route, serial planning and `ring_split`. Keep the ANYfem and ANYmesher sources fixed. From ANYfem with the selected ANYgeometry on the import path, set `PYTHONHASHSEED=0`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` and `ANYFEM_RUN_TRIPOD_PREPARATION=1`. Run the consumer test with

```text
python -m pytest -x -q -s -p no:cacheprovider -o junit_duration_report=call --durations=0 --junitxml=tripod.xml tests/test_tripod_example.py::test_tripod_structural_preparation_completes
```

The measured fixture has 453 source faces, size 0.5 and linear elements. The test stops on entry to mesh generation. Stage timers used Python monitoring events at function entry and return.

All four pytest calls passed. Both unmonitored processes exited successfully. The two monitored wrappers subsequently exited with code 1 after saving all outputs. The reference wrapper mistook a pytest argument for the comparison path. The candidate wrapper fixed that argument handling and flagged the three checksum differences above. Independent checks verified each JUnit result, 504 ordered stage records per monitored run and all seven component hashes against the saved bytes. The timed code was identical between monitored wrappers. The additional identity verification run is excluded from the timing table.
