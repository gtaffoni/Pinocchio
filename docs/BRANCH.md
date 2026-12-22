# Branch: `feature/frag-omp-subbox`

Every development branch carries its own `docs/BRANCH.md`. This file describes
the branch you have checked out — what it is for, what state it is in, and what
has to be true before it can be merged.

---

## Purpose

Make fragmentation scale with OpenMP threads the way it already scales with MPI
ranks, so that a run can use one rank per GPU or per socket without paying for
it in wall-clock time.

The target is a single equivalence:

> **`R` ranks × `T` threads must produce the same output, and take the same
> time, as `R·T` ranks × 1 thread.**

Equality of output is not negotiable and is checked bit by bit. Equality of
time is the engineering goal.

## Approach

The sub-box decomposition that MPI already performs is extended to threads: a
run with `R` ranks and `T` threads factorises the box into `R·T` sub-boxes in
one go, and rank `r` owns the contiguous range `[r·T, (r+1)·T)`. Each thread
works on one sub-box, with its own arena, and never touches another's. The
causal order inside a sub-box is preserved exactly, which is what makes the
results identical rather than merely similar.

The design and the per-site details are in `OPENMP_FRAGMENTATION.md`.

## Status

Validated on 512³ with 32 sub-boxes, 32 cores, splits `(32,1)` `(16,2)` `(8,4)`
`(4,8)` `(2,16)` `(1,32)`:

- **Output.** Catalogues and mass functions byte-identical across every split
  with more than one rank; per-sub-box checksums (`FRAG_OMP_DUMP_SUBBOX=1`)
  identical field by field at all three dump points.
- **Time.** `Fragmentation` between 34.6 s and 36.4 s from `(32,1)` to
  `(2,16)`, with no trend.
- **Single-rank case.** `(1,32)` reproduces the same halo catalogues but a
  different `histories` hash. The per-sub-box dumps localise the difference to
  the `Fmax` values themselves, upstream of fragmentation, with identical
  particle sets and identical peak counts; the cause inside `compute_fmax` has
  not been established.

See `release/frag-omp-2026.12` for the tagged state and the numbers it was
validated with.

## Known limitations

- **`compute_fmax` does not thread.** Whole-run wall-clock still grows when
  ranks are traded for threads, because the FFTs and `generate_densities()` are
  effectively single-threaded per rank. Out of scope for this branch; the
  intended answer is the GPU path.
- **`FRAG_INSTRUMENT` forces the sub-box walks back to serial.** The
  instrumentation keeps rank-wide counters in plain globals. An instrumented
  run is therefore not a measurement of the threaded path.
- **GPUDirect stays out of the parameter file** pending an open MPI bug.
- **About 2.5 s of `fragment()` at 512³ has no timer.** It is flat in the
  thread count, so it is not a scaling problem, but it is not accounted for
  either.

## Merge criteria

1. `validate_run.py --level exact` green against a golden regenerated from this
   branch with `FRAG_OMP=NO`, on every split.
2. `validate_run.py --level physical` green against the production baseline.
3. No change to the output of a `FRAG_OMP=NO` build — the threaded path is
   additive and must leave the serial path exactly as it was.

## Lineage

- Branches from the production baseline `ed390cc`; see
  `CHANGES_SINCE_BASELINE.md` for everything that happened in between.
- Earlier attempts at parallelising fragmentation are preserved as annotated
  tags and are **not** to be built on: `archive/parallel-radix-sort`,
  `archive/omp_parallel_groups`, `archive/fastfrag-subvolume`. Each failed on
  the same point in a different disguise — causality across sub-box boundaries.
  The post-mortems are kept with the test harness, not here.

  ```sh
  git branch feature/<name> archive/<name>   # to recover one
  ```
