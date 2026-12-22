# PINOCCHIO V5.1 — code architecture

How the code is laid out and what happens when it runs. The physics and the
reference papers are in the top-level `README.md`; this document is about the
implementation: the execution path, the data structures, the parallel
decomposition, and where the wall-clock time goes.

---

## 1. The two halves

A PINOCCHIO run has two parts that share almost nothing except one array:

| | what it computes | dominant cost |
|---|---|---|
| **`compute_fmax`** | the inverse collapse time `F = 1 + z_c` and the LPT displacements, per particle | FFTs |
| **`fragment`** | groups collapsed particles into haloes, builds merger histories, writes catalogues | the causal walk over collapsed particles |

The hand-off is the `products` array, one `product_data` record per particle of
the rank's slab:

```c
typedef struct {
  int      Rmax;              /* smoothing radius at which Fmax was attained */
  PRODFLOAT Fmax;             /* 1 + z_c                                     */
  PRODFLOAT Vel[3];           /* Zel'dovich displacement                     */
  PRODFLOAT Vel_2LPT[3];      /* 2LPT term                                   */
  PRODFLOAT Vel_3LPT_1[3];    /* 3LPT, first term                            */
  PRODFLOAT Vel_3LPT_2[3];    /* 3LPT, second term                           */
} product_data __attribute__((aligned(ALIGN)));
```

`PRODFLOAT` is `float` unless `DOUBLE_PRECISION_PRODUCTS` is set. The record is
padded to the `ALIGN` boundary (32 bytes), so `sizeof(product_data)` is 64 with
single-precision products.

Everything downstream of `compute_fmax` reads this array and nothing else from
the first half. That is why `DumpProducts` / `ReadProductsFromDumps` can
checkpoint between the two halves, and why the two halves can be debugged
independently.

---

## 2. Execution path

`main()` in `pinocchio.c` is a thin driver. A second command-line argument
selects one of several short-circuit modes (collapse-time table, density field,
snapshot); the production path is the one with no second argument.

```
main()                                  pinocchio.c
├── MPI_Init_thread(MPI_THREAD_FUNNELED)
├── initialization()                    initialization.c
│   ├── read_parameter_file()           ReadParamfile.c
│   ├── set_grids() / plan FFTs
│   ├── initialize_cosmology()          cosmo.c
│   ├── generate_densities()            GenIC.c      <- "Density in PS" timer
│   └── allocations                     allocations.c
├── compute_fmax()                      fmax.c
│   ├── for each smoothing radius:
│   │   ├── compute_second_derivatives()  fmax-heffte.c   <- FFTs
│   │   └── compute_collapse_times()      collapse_times.c
│   └── compute_displacements()           LPT.c + FFTs
└── fragment()                          fragment.c
    ├── create_map() / update_map()     build_groups.c, fragment.c
    ├── frag_distribute_subboxes()      distribute.c    <- "Redistribution"
    ├── sort_and_organize()             fragment.c + parallel_sort.c
    ├── build_groups()                  build_groups.c  <- "Groups"
    └── write_catalogues()              write_halos.c
```

`MPI_THREAD_FUNNELED` is the contract the whole code is written against: only
the thread that entered a parallel region may call MPI. No MPI call appears
inside any OpenMP region.

---

## 3. `compute_fmax` — collapse times and displacements

The linear density field is generated once in Fourier space by `GenIC_large()`
(`GenIC.c`), then the code loops over smoothing radii. For each radius it
computes the six second derivatives of the potential with an FFT per component,
feeds them to the ellipsoidal-collapse solver, and keeps the largest `F` seen so
far for each particle. At `R = 0` it computes the LPT displacement fields.

The FFT backend is selected at build time. On the development clusters the unit
compiled is `fmax-heffte.c`, which calls heFFTe (`heffte_plan_create_r2c`) with
the FFTW backend underneath; `fmax-fftw.c` and `fmax-pfft.c` are alternatives
and are not in the default build.

**Threading status.** This half is MPI-parallel but effectively
single-threaded per rank: `fftw_plan_with_nthreads()` is called only in
`fmax-pfft.c`, which is not the compiled backend, so the FFTs run on one thread
regardless of `OMP_NUM_THREADS`. The consequence is visible in any scaling
measurement — trading MPI ranks for OpenMP threads at constant core count makes
`compute_fmax` slower roughly in proportion to the slab size per rank.
`generate_densities()` behaves the same way, for a different reason: it is a
strictly sequential GSL random-number chain over the local Fourier grid.

Collapse times can also be offloaded to a GPU (`collapse_times_GPU.c`, under
`GPU_OMP` / `GPU_OMP_FULL`). That path keeps the k-space work device-resident
so the derivative fields are not shuttled host↔device per smoothing radius.

---

## 4. `fragment` — from collapsed particles to haloes

### 4.1 Sub-boxes

Fragmentation does not work on the rank's FFT slab. It works on a **sub-box**:
a cubic region of the Lagrangian grid plus a *boundary layer* of width
`BoundaryLayerFactor` times the typical halo radius, thick enough that a halo
forming near the face has its particles available locally.

The decomposition is a factorisation of the number of sub-boxes into
`nbox[3]`, chosen by `set_subboxes()` to keep the boundary-layer overhead
within the memory budget. Particles are redistributed from the FFT slab layout
to the sub-box layout by `distribute.c`.

### 4.2 The two turns

```c
for (int turn = START_TURN; turn < 2; turn++)
```

- **turn 0 — quick fragmentation.** A cheap pass whose only purpose is to find
  where the haloes are, so the code knows which boundary particles it will
  actually need. Velocities are not updated. It ends by calling `update_map()`,
  which marks the extra particles to request.
- **turn 1 — full fragmentation.** The real run: the redshift interval is cut
  into segments, and for each segment the causal loop walks the collapsed
  particles in order of decreasing `Fmax` (that is, forward in time), accreting
  them onto groups or merging groups, and writes the outputs that fall due.

`CLASSIC_FRAGMENTATION` skips turn 0 and requests the full boundary layer up
front.

### 4.3 Why the order matters

The causal loop is the reason fragmentation is hard to parallelise. Particles
must be processed in collapse-time order: whether a particle accretes onto a
halo or triggers a merger depends on the state of the groups *at that instant*,
which depends on every particle processed before it. Any scheme that processes
two regions independently and stitches the results afterwards has thrown away
the temporal context, and the error it makes is not random — it is biased
towards large haloes, which are the ones most likely to straddle a boundary.

This is the wall that the colour-tiling and sub-volume approaches both hit. The
decomposition that does work keeps the causal order intact *within* each
sub-box and treats the sub-box as the unit of independence; see
`OPENMP_FRAGMENTATION.md`.

### 4.4 Timers

`fragment()` reports four lines. They are **not** nested, and the printed
`Sorting` overlaps the other two:

```
Fragmentation  = Redistribution + Groups + peaks loop + untimed residual
```

- `Redistribution` (`cputime.distr`) — the sub-box exchanges in `distribute.c`.
- `Groups` (`cputime.group`) — the quick pass plus the per-segment causal loops.
- `Sorting` (`cputime.sort`) — the longest of the per-sub-box sorts in the peaks
  loop, plus the sort wall-clock inside `frag_distribute_subboxes`. The second
  contribution is **inside** the window already charged to `Redistribution`, so
  adding `Sorting` to the other two double-counts it.
- The peaks loop and a residual of roughly 2.5 s at 512³ have no timer of their
  own.

When reconstructing a budget, use the stage prints (`Re-distribution ... done,
cputime`, `Quick fragmentation done`, `Fragmentation done to redshift`,
`[FRAG_OMP] peaks loop`), which are disjoint wall-clock regions and reproduce
`cputime.distr` and `cputime.group` exactly.

---

## 5. Source map

| file | lines | role |
|---|---|---|
| `pinocchio.c` | 364 | `main()`, run modes, the timing summary |
| `initialization.c` | 2540 | parameter file, grids, FFT plans, sub-box geometry, allocation |
| `GenIC.c` | 1260 | linear density field in Fourier space |
| `cosmo.c` | 2776 | cosmology, growth factors, splines and their accelerators |
| `fmax.c` | 793 | the smoothing-radius loop |
| `fmax-heffte.c` | 1036 | FFT backend in production |
| `fmax-fftw.c`, `fmax-pfft.c` | 342, 804 | alternative FFT backends, not in the default build |
| `collapse_times.c` | 1298 | ellipsoidal collapse |
| `collapse_times_GPU.c` | 1062 | the same, offloaded |
| `LPT.c` | 261 | displacement fields |
| `fragment.c` | 2305 | the fragmentation driver, the two turns, sub-box arenas |
| `build_groups.c` | 3194 | the causal loop: accretion, merging, merger histories |
| `distribute.c` | 2878 | particle exchange between layouts |
| `parallel_sort.c` | 475 | the radix sort used in fragmentation |
| `allocations.c` | 1350 | the single memory arena and its sub-buffers |
| `write_halos.c` | 1459 | catalogues, mass function, merger histories |
| `write_snapshot.c` | 1035 | snapshots |
| `write_mass_maps.c` | 3882 | mass maps |
| `frag_instrument.c` | 963 | optional instrumentation, off by default |
| `run_planner.c` | 417 | memory and decomposition planning |

`fragment.new.c` is not compiled; it is kept as a reference copy of the
pre-sub-box driver.

---

## 6. Memory

All large arrays live in one arena allocated once at start-up
(`allocations.c`). `MaxMemPerParticle` in the parameter file is the budget per
particle; the code derives `Nalloc` from it and refuses to start if the
decomposition does not fit.

Two consequences worth knowing:

- **Scratch buffers must not be declared as arena fields.** Adding one as a
  `FRAGFIELDS` entry puts it in the denominator of `Nalloc`, shrinking the
  particle budget by a few per cent — enough to abort at 128³ on two ranks. Use
  a transient `malloc` instead.
- **Sub-buffer alignment is part of the budget.** Each sub-buffer is aligned to
  `ALIGN`; the padding has to be counted, or a write near the end of the last
  buffer runs past the arena and corrupts whatever follows it inside the same
  allocation — invisible to AddressSanitizer, because the arena itself is a
  valid block.

---

## 7. Build-time options

Every option, what it enables and which ones conflict: `BUILDING.md`. The two
that change what this document describes are `FRAG_OMP` (threaded
fragmentation, `OPENMP_FRAGMENTATION.md`) and `CLASSIC_FRAGMENTATION` (skips
the quick first turn of §4.2).

One point belongs here rather than there, because it is an architectural
property and not a build detail: `DOUBLE_PRECISION_PRODUCTS` changes
`sizeof(product_data)`, and therefore the memory budget of §6 and the on-disk
layout of the dumps. A golden run and a candidate must agree on it.

---

## 8. Validation

Any change to this code is expected to be checked with
`scripts/validate_run.py` against a stored golden run, at the strictest level
the change allows: `exact` for a change that must not move a bit, `physical`
for one that may only move floating-point noise. See
`VALIDATION.md`.
