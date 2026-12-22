# Changes since the production baseline

**Baseline:** commit `ed390cc`, *"baseline: import Tiago Leonardo working
version (src_Leonardo)"*, 12 June 2026 — the production version of PINOCCHIO
V5.1 as it was handed over, with `qsort` in fragmentation and heFFTe for the
FFTs. Every statement below is relative to that commit.

**Reading note.** *Bit-identical* means verified with
`scripts/validate_run.py --level exact` against a stored golden run, which
compares SHA-256 digests of the catalogues, mass function, merger histories,
past light-cone and `nz`. Where a change moves floating-point noise and nothing
else, the gate is `--level physical` and that is said explicitly.

---

## 1. Sorting — parallel radix sort replaces `qsort`

`7e92087` · `Makefile`, `fragment.c`, `parallel_sort.c/.h` (new, 561 lines),
`pinocchio.h`

`qsort()` with a function-pointer comparator is not portable to a GPU, so it
was replaced by a parallel radix sort at the three call sites in `fragment.c`:
the two sorts by `Fmax` and the one by position.

The sort by `Fmax` is a **stable two-pass sort** — first by `frag_pos`
ascending, then by `Fmax` descending. This reproduces the tie-break of
`index_compare_F` exactly, which is required for correctness under
`RECOMPUTE_DISPLACEMENTS`: two particles with equal `Fmax` must be ordered by
Lagrangian position, or the displacement recomputation picks a different
representative.

`build_groups.c` was not touched. Result: about **2.6× faster**, bit-identical
at `np` = 1, 2, 4 and `OMP_NUM_THREADS` = 1, 2, 8.

> **Trap.** The scratch buffer must **not** be added as a seventh `FRAGFIELDS`
> entry. `FRAGFIELDS` is the denominator of `Nalloc`; a seventh field cuts the
> particle budget by roughly 5 % and aborts at 128³ on two ranks. Use a
> transient allocation outside the arena.

## 2. Memory safety — two defects fixed

`300b79b`, `bb09ed3`, `c09a209` · `allocations.c`, `build_groups.c`

**Fragmentation arena overflow.** The arena budget did not account for the
`ALIGN` padding of its sub-buffers, and `create_map()` memset past the end of
the arena. Confirmed as a heap-buffer-overflow with AddressSanitizer. The
padding was missing from **two** sources, not one: `frag_prods` and
`frag_arrays`. The fix enlarges the arena; it moves no offset and does not
change `Nalloc`.

**Two fields never initialised.** `merged_with` and `mass_at_merger` are
assigned only inside the merge path, and `groups[]` is not zeroed, so every
branch that never merged wrote uninitialised memory into `histories` — 59 % of
branches at 128³. `mass_at_merger` is cosmetic. `merged_with` is not: a stale
value above `FILAMENT` would index `groups[]` with an arbitrary integer, which
is a wrong merger tree in the output. Never observed to happen, but that is a
property of the allocator, not of the code.

Both fixes verified to have **no effect on any output**.

## 3. Fragmentation — one optimisation, one negative result

`4a6275f`, `998c263`

**O(1) neighbour lookup.** The `bsearch` in `find_location()` was replaced by a
dense inverse map of `sorted_pos`, rebuilt in `sort_and_organize`. Costs
`subbox.Npart × 4` bytes, about 0.7 % of the arena. Bit-identical, 14 cases out
of 14.

**Read-only / mutating split in `build_groups`.** Per-particle growth weights
precomputed in OpenMP batches, written to measure how much of the causal loop
is genuinely offloadable. The result was negative and is the important one: the
bit-identical offloadable fraction is about **5 %**, not the ~90 % estimated
earlier. The earlier estimate counted `set_obj` and `virial`, which read the
mutating group state and cannot be precomputed.

## 4. GPU — device residency for `compute_fmax`

`246ea6a`, `129a5d0`, `48f86b0`, `7e73d15` · all under `GPU_OMP_FULL`

The goal was to remove pointless host↔device transfers before fragmentation.
This is not a port of fragmentation.

| commit | change | measured, 128³, np=1 |
|---|---|---|
| `246ea6a` | one D→H transfer of the collapse-time products instead of one per radius | bit-identical |
| `129a5d0` | `kdensity` device-resident (allocate, upload once, free) | bit-identical |
| `48f86b0` | k-space multiplication of the second derivatives on the device; FFT round-trips and the per-radius re-upload removed | fmax 3.99 → 2.39 s; Derivatives −75 %; collapse transfers → 0 |
| `7e73d15` | same path for the displacements (Zel'dovich + 2LPT/3LPT) | fmax 2.39 → **1.55 s**; LPT −55 % |

The mechanism is a runtime flag `kspace_device_path`, raised **only** inside
`compute_second_derivatives`. `ScaleDep.order == 0` cannot be used as the
discriminator because `order` is reused — `LPT.c:51` zeroes it for the 3LPT
sources — and a version that did so was caught in review before it ran.

Numerically these are almost invisible: `246ea6a` and `129a5d0` are
bit-identical to the baseline; `48f86b0` introduces **one ULP on one branch out
of 14 777** (field `zap`); `7e73d15` adds nothing further. Catalogues, mass
function, light-cone and `nz` are unchanged throughout. From `48f86b0` onwards
the correct gate for `histories` is `--level physical --profile gpu-fp`, not
`exact`.

> **Multi-GPU finding.** Without GPUDirect, heFFTe is not GPU-aware and stages
> the whole volume D2H → MPI → H2D at every reshape. Enabling it, together with
> per-rank device binding, cuts the per-FFT time by 5.5× at np=2. It needs a
> wrapper that sets `CUDA_VISIBLE_DEVICES` per rank: `initialization.c:101`
> only directs OpenMP, no `cudaSetDevice` aligns the CUDA runtime, and without
> binding rank 1 dies with `CUDA_ERROR_INVALID_CONTEXT`. An MPI bug in
> GPUDirect is still open, so the option deliberately stays out of the
> parameter file.

## 5. Instrumentation and timers

`699995c`, `46c6f37`, `910d920`

`FRAG_INSTRUMENT` (default off, empty translation unit when disabled):
histogram of `Fmax`, conflict-free fraction against window size, read-only /
mutating split with an Amdahl ceiling, later extended with locality metrics in
Mpc/h — capture radius, Eulerian and Lagrangian extent per event and per final
halo.

**The light-cone timer was rewritten.** The old one was mislabelled *and*
aliased with the I/O timer: it measured the *span* of the PLC-active phase, not
its cost. A production log printed `Groups PLC 302 s (98.5%)` inside a
`Groups total` of 70 s — the child four times the parent. There are now two
quantities, `cputime.plc` (cost) and `cputime.plc_span`, plus a four-way
breakdown: MPI synchronisation, I/O, the per-particle crossing test, and the
final scan. It appears in the standard summary; no instrumented build needed.
Timing-only change: bit-identical, 11 cases out of 11.

## 6. Validation infrastructure (new — there was none)

`9db5091`, `28c969a`, `1189813`, `73f3002`, `15a96b7`

**`scripts/validate_run.py`** — three-level regression comparison
(`exact` / `reorder` / `physical`): halo-by-halo matching through the `name` of
the Lagrangian peak, ΔNpart, periodic |Δx|, |Δv|, halo mass function in units
of σ_Poisson, and merger histories. Threshold profiles `gpu-fp` and
`algo-approx`. Exit codes 0/1/2.

One check deserves singling out because it is nearly free and catches a whole
class of bug: **Δposin**, the initial Lagrangian position in cell fractions. It
intercepts frame errors — the exact failure mode that killed the sub-volume
attempt. It is not required to be exactly zero, since it carries
cross-compiler floating-point noise.

**`scripts/diff_histories.py`** — compares `histories` field by field instead
of by hash, and distinguishes three cases: uninitialised `mass_at_merger`,
redshift noise within ULP tolerance, and a genuine structural difference. Only
the third exits non-zero. It exists because the first version of the check
raised a false alarm on that single ULP.

**Goldens** were regenerated from the baseline plus the two memory-safety
patches, one CPU and one GPU. The unmodified baseline was verified to reproduce
the historical golden byte for byte, which confirms after the fact that the
radix sort really was bit-identical to `qsort`.

## 7. Threaded fragmentation

`981e2b7` … `3845456`, branch `feature/frag-omp-subbox`

The MPI sub-box decomposition extended to OpenMP threads, so that `R` ranks ×
`T` threads gives the same answer and the same wall-clock as `R·T` ranks × 1
thread. Described in `OPENMP_FRAGMENTATION.md`; branch status in `BRANCH.md`.

## 8. Build and tooling

`02502c3` — `SYSTYPE` blocks for base / Marconi100 / Pleiadi in the Makefile.
`9b80eab`, `ea60e62` — post-processing scripts and their documentation.
