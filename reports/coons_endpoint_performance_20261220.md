# Endpoint contacts and bounded Coons inversion

## Correctness change

On the 100×100 grid from `benchmarks/kernel_benchmarks.py`, moving vertex 5101 to (50, 50, 0.125) deforms four faces. Edge 4949 ends at (49, 49, 0), a corner of face 4950. The previous query gave a complete `DISJOINT` certificate even though the last of 65 samples had zero residual. All the signed normal distances were zero. Midpoint refinement could discard the contact, and the three-sample minimum check only considered interior samples.

The endpoint fix retains a one-sided minimum within tolerance when it is also at least as good as the refined candidate. Comparing with the refined candidate prevents an extra witness at a shallow crossing near an endpoint. For topology Coons faces the construction UV loop spans the closed unit square. The endpoint check includes its upper and right sides, which ray parity alone can exclude. It retains the hole exclusions. Interior crossings and general trim boundary conventions are outside this change.

The original query now gives one `TOUCH_POINT` at edge parameter 1, UV (0, 0), zero residual and the expected witness. The separated control, edge 4848 against face 4950, remains disjoint. On a 20×20 grid, all 11 corner pairs identified by the earlier audit had one complete endpoint contact at the expected parameter and position with zero residual under the default qualification policy.

## Measured cost of inversion

The control is commit `819253a`, with both endpoint corrections. The candidate adds an exact fixed-point exit to the private support inverse. Eligibility requires a committed, built-in model with a topology Coons face and a single built-in straight edge per side. An outward step can have a large norm even when clamping leaves both parameters unchanged. With identical parameter bits, including signs of zero, the next iteration on this deterministic patch has the same inputs and repeats the step. The public surface protocol retains its iteration behavior. No approximation threshold or persistent cache was added.

One observation per workload and revision on the same shared Windows machine, Python 3.14.2, NumPy 2.4.6, Python geometry backend, one BLAS thread, no allocation tracing. Each row times calls in seconds and excludes setup. The two edge queries shared one process per revision. Median host CPU load during the audit was 7.7% in both runs. These results measure this fixture and do not predict a whole-suite gain.

| Workload | Control | Candidate | Speedup | Time saved |
|---|---:|---:|---:|---:|
| 756 support inversions | 3.409 | 0.817 | 4.17× | 76.0% |
| Corner query | 13.271 | 3.896 | 3.41× | 70.6% |
| Separated query | 13.031 | 2.921 | 4.46× | 77.6% |
| 20×20 changed-region audit | 553.682 | 148.042 | 3.74× | 73.3% |

The 756 output UV pairs were byte-identical. The two full query representations and the changed-region report matched after normalizing only the generated model UUID. The audit still withheld certification. It examined 1,348 pairs, classified 1,272 and left 76 unclassified. Both versions reported 11,416 boxes and 4,096 subdivisions.

## Reproduction

Run each workload in a fresh process from its own checkout with `src` and `benchmarks` on the import path. Use `kernel_benchmarks.grid(n, n)`, move vertex `h*(n+1)+h+1` to `(h, h, 0.125)` where `h = n//2`, and time only the following operations with a monotonic wall clock.

* On n = 100, call `query_intersection` with edge and face handles for 4949/4950, then 4848/4950. Use `DEFAULT_INTERSECTION_QUALIFICATION_POLICY`.
* On n = 20, call `audit_changed_region(model, model.last_change_set)` immediately after the move.
* On n = 4, set the center height successively to 0.125, −0.25 and 0.003. At each height call `model.face_support_local_uv(6, point)` on the same 252 points. Generate 192 points with `np.random.default_rng(937426).uniform((-2., -2., -1.), (5., 5., 1.), (192, 3))` and append the Cartesian product of x = (0, 1, 1+2⁻⁵², 1.5, 2, 3), y = (0, 1, 1.5, 2, 3), z = (−0.0, 0.125). Sum the three call-loop times, excluding the moves.

[Regression tests](../tests/test_coons_corner_contact.py) cover endpoint orientation, tolerance, shallow crossings, closed sides, trimmed material, bit identity, rollback, edits, subclass behavior and callback interruption.
