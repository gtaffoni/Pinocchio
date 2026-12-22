# Threaded fragmentation (`FRAG_OMP`)

How fragmentation is parallelised over OpenMP threads, why it is built this way
rather than any of the obvious alternatives, and what it costs.

Build with `make OMP=YES FRAG_OMP=YES`. Default is off; with `FRAG_OMP=NO` the
code is the serial path, unchanged.

---

## 1. The problem

Fragmentation walks collapsed particles in order of decreasing `Fmax`, that is
forward in collapse time. Whether a particle accretes onto a halo or triggers a
merger depends on the state of every group at that instant, which depends on
every particle already processed. The loop is a causal chain, and a causal
chain does not parallelise by cutting it into pieces.

Three earlier attempts cut it in different places and all failed the same way:

- **Colour tiling.** Phase 2 grows boundary particles using the *final* group
  masses, which is a causality violation. Catalogues became dependent on
  `OMP_NUM_THREADS` — reproducibility gone.
- **Sub-volume stitching with 8 passes.** Haloes are finalised by a *geometric*
  criterion (far enough from the sub-volume face), which cannot know that a
  halo declared complete will later accrete material from a neighbouring
  sub-volume. On top of that it multiplies the fragmentation work by eight.
- **Offloading the loop body.** Measurement killed this one: the fraction of
  the loop that can be precomputed without reading the mutating group state is
  about 5 %, not the 90 % originally estimated.

The failure is always the same: **causality across a boundary**. Any scheme
that has to reconcile two regions after the fact has already lost.

## 2. The idea

Do not cut the causal chain. Cut the *box*, exactly as MPI already does, and
give each piece to a thread.

MPI fragmentation already works on sub-boxes: a cubic region plus a boundary
layer thick enough that a halo forming near a face has its particles locally
available. Two MPI sub-boxes are independent by construction, and PINOCCHIO has
always accepted the boundary-layer approximation that makes them so.

`FRAG_OMP` extends that decomposition to threads. The key decision is that the
factorisation happens **once**, not hierarchically:

> A run with `R` ranks and `T` threads splits the box into `R·T` sub-boxes in a
> single factorisation. Rank `r` owns the contiguous range
> `[r·T, (r+1)·T)`, one sub-box per thread.

Because the geometry is the same function of `R·T` either way, `(R, T)` and
`(R·T, 1)` produce **the same sub-boxes**, in the same places, with the same
boundary layers. Each sub-box is then fragmented by exactly the serial code,
in exactly the serial order. The outputs are therefore not approximately equal
but bit-identical, and the equivalence is a property of the construction rather
than something to be tested for and hoped about.

The rule that follows is worth stating plainly, because it is the one users get
wrong: **what has to match between two runs is `R × T`, not `R`.**

## 3. Implementation

### 3.1 Per-sub-box arenas

Fragmentation state — `frag`, `groups`, `group_ID`, `linking_list`,
`frag_pos`, `indices`, `indicesY`, `sorted_pos`, `pos_index`, `frag_map`,
`frag_map_update`, `wheretoplace_mycat`, and under `PLC` also `plcgroups` — is
replicated `NFragThreads` times inside the existing single arena. Each replica
is a `frag_arena_data`.

The pointers that the rest of the code uses are `threadprivate`. Binding a
thread to a sub-box is one call:

```c
void bind_subbox_arena(int t);   /* allocations.c */
void save_subbox_arena(int t);
```

`bind_subbox_arena(t)` points the calling thread's pointers at arena `t`,
restores that sub-box's `subbox` descriptor, `ngroups` and light-cone state,
and sets `frag_current_sub = t`. After that call **every function in
`fragment.c` and `build_groups.c` operates on sub-box `t` with no further
change**. That is the whole trick: the physics code was not rewritten, it was
re-pointed.

`frag_current_sub` is not bookkeeping. `BG_STATE()` in `build_groups.c`
resolves to `frag_arenas[frag_current_sub].bg`, which holds the causal loop's
cursor, output index, counters and weight cache. Leaving it stale makes the
loop read one sub-box's cursor while writing another's particles. It is
therefore set first, before any pointer.

`save_subbox_arena(t)` writes the evolving state back. It is needed only when
one thread walks several sub-boxes in sequence; a thread that owns one sub-box
for the whole run never loses it.

### 3.2 The macros

```c
#define FRAG_NSUB    (NFragThreads)       /* 1 when FRAG_OMP is off */
#define FRAG_ISUB    (frag_current_sub)
#define FRAG_BIND(t) bind_subbox_arena(t)
#define FRAG_SAVE(t) save_subbox_arena(t)

#define FRAG_WALK_PARALLEL (NFragThreads > 1)
```

With `FRAG_OMP` off they collapse to a single iteration and empty statements,
so the serial build is textually the code it was before. `FRAG_WALK_PARALLEL`
is one macro rather than a repeated condition specifically so that the two
sub-box walks — the quick pass and the causal loop — can never disagree about
whether they are threaded.

### 3.3 The loop shape

Every threaded site in `fragment.c` has the same form:

```c
#pragma omp parallel for num_threads(NFragThreads) schedule(static, 1) \
    reduction(+ : err) if (NFragThreads > 1)
for (int isub = 0; isub < FRAG_NSUB; isub++)
{
  FRAG_BIND(isub);
  err += (work_on_this_subbox() != 0);
  FRAG_SAVE(isub);
}
if (err)
  return 1;
```

`schedule(static, 1)` pins sub-box `i` to thread `i`, so a thread keeps the
same arena — and the same memory — for the whole run. `if (NFragThreads > 1)`
keeps the single-thread case out of a parallel region entirely.

Errors leave through a reduction because `return` from inside a parallel region
is not allowed. The threaded sites are:

| line | work |
|---|---|
| `fragment.c:147` | local half of the redistribution |
| `fragment.c:227` | second per-sub-box redistribution loop |
| `fragment.c:752` | `create_map()` — mark the well-resolved region |
| `fragment.c:784` | `update_map()` — mark the boundary particles to request |
| `fragment.c:967` | the peaks loop, including the per-sub-box sort |
| `fragment.c:1165` | the quick fragmentation pass |
| `fragment.c:1315` | per-segment redistribution |
| `fragment.c:1414` | the causal loop and the output writes |

Loops that stay serial, and why: `fragment.c:191` calls `distribute_remote()`,
which is MPI and therefore forbidden under `MPI_THREAD_FUNNELED`;
`fragment.c:272` is the `CLASSIC_FRAGMENTATION` branch; `fragment.c:578` is
inside `FRAG_INSTRUMENT`.

### 3.4 Cross-sub-box quantities

Anything that has to be summed across sub-boxes is summed as an **integer**, so
the result cannot depend on the order the threads finish in. `update_map()`
returns its two counters by argument and they are accumulated in an OpenMP
reduction:

```c
unsigned long long add_needed = 0, add_beyond = 0;
#pragma omp parallel for ... reduction(+ : add_needed, add_beyond) ...
...
nadd[0] = (unsigned int)add_needed;
nadd[1] = (unsigned int)add_beyond;
```

Scalars rather than `nadd[0]`/`nadd[1]` because a reduction on an array element
requires OpenMP 4.5. The cast back reproduces the previous arithmetic bit for
bit: a wider sum truncated mod 2³² is what accumulation into an `unsigned int`
does in the first place.

### 3.5 Light-cone state

`plc` is `threadprivate`, and on a non-initial thread its copy is *unspecified*
without `copyin`. Each arena is therefore seeded on first bind from
`plc_master`, the copy `set_plc()` set aside — otherwise `Fstart`, `Fstop`,
`repls` and `Nmax` would be zero on every thread but the master and that
sub-box's light-cone would not be built at all. The evolving counters
(`Nstored`, `Nstored_last`) are zero in the master copy, which is the correct
starting point for a new sub-box.

`plc.nz` remains a pointer to a shared histogram. Until that is made
thread-safe, a guard refuses to run the light-cone with `NFragThreads > 1`.

## 4. Timing

The timers in `fragment()` are **not nested**, and the printed `Sorting`
overlaps `Redistribution`:

```
Fragmentation = Redistribution + Groups + peaks loop + untimed residual
```

`cputime.sort` receives the longest of the `T` per-sub-box sorts in the peaks
loop — the critical path of that loop, which is what the loop actually waits
for — plus the sort wall-clock inside `frag_distribute_subboxes`, which is
already inside the window charged to `Redistribution`. The per-sub-box sum is
printed beside it (`[FRAG_OMP] sort: X s wall-clock, Y s summed over N
sub-boxes`) and accumulated nowhere, so that the summary cannot be misread as
thread time.

### Measured

512³, 32 sub-boxes in every split, 32 cores, one node per run:

| split | Fragmentation | Redistribution | Groups | peaks loop | residual |
|---|---|---|---|---|---|
| (32,1) | 35.16 | 8.96 | 19.78 | 3.92 | 2.50 |
| (16,2) | 36.09 | 9.87 | 19.77 | 3.89 | 2.56 |
| (8,4)  | 36.42 | 10.18 | 19.83 | 3.97 | 2.44 |
| (4,8)  | 34.55 | 8.06 | 20.10 | 3.92 | 2.47 |
| (2,16) | 35.18 | 8.01 | 20.48 | 4.08 | 2.61 |
| (1,32) | 38.98 | 8.02 | 23.12 | 5.17 | 2.67 |

Flat from `(32,1)` to `(2,16)`: the decomposition costs the same however the 32
sub-boxes are split between ranks and threads. `(1,32)` is 3.8 s above
`(2,16)`, all of it in `Groups` and the peaks loop — one rank spanning two
sockets with no binding.

Each point is a single sample on a different node; roughly 0.2 s of the spread
is measurement noise.

### One trap worth recording

`create_map()` and `update_map()` were walked one sub-box at a time on the
master thread, in the only stretch of `fragment()` that no timer covers — it
sits before the `Redistribution` clock starts. The cost was about 0.26 s per
extra sub-box, so `Fragmentation` grew with the thread count while
`Redistribution`, `Sorting` and `Groups` all stayed flat, and no timer showed
where it went. Threading the two loops removed it.

The lesson generalises: when a total grows and none of its parts do, the
missing time is in a region with no clock on it.

## 5. Validation

The design intends bit-identity, so that is what is checked.

- `validate_run.py` on every split. Catalogues and mass function byte-identical;
  all global counters identical.
- `FRAG_OMP_DUMP_SUBBOX=1` prints a per-sub-box checksum at three points
  (`turn=0 after-peaks`, `turn=0 after-quick`, `turn=1 after-peaks`): 96 lines
  per run at 32 sub-boxes, hashing `Fmax` and `frag_pos` over the canonical
  Fmax-descending order, and `sorted_pos` over the position-ascending one.
  Hashing in arrival order would prove nothing, because the arrival order of
  the payloads legitimately differs between `(R, T)` and `(R·T, 1)`.

  Across `(16,2)`, `(8,4)`, `(4,8)` and `(2,16)` against `(32,1)`: zero
  differences in 96 lines, every field.

- `Requesting N particles from the boundary layer` is identical in every split,
  which is the one printed number that exercises the integer reduction.

### The single-rank case

At `(1,32)` the catalogues and mass function still match, but `histories`
differs. The per-sub-box dumps localise this precisely: in all 96 lines the
**only** field that differs is the `Fmax` checksum. Particle sets, peak counts
and good-peak counts are identical.

Same particles, different `Fmax` values: the difference is born in
`compute_fmax`, before fragmentation starts. heFFTe taking a different path
with no reshapes at `np = 1` is the hypothesis; the dumps do not prove it, and
it has not been investigated further.

## 6. Limitations

- `FRAG_INSTRUMENT` forces the sub-box walks back to serial. The
  instrumentation keeps rank-wide counters, records and z-slices in plain
  globals, which `T` threads would corrupt. An instrumented run therefore does
  not measure the threaded path.
- The light-cone is not thread-safe (`plc.nz` is shared); `PLC=YES` with
  `NFragThreads > 1` is refused.
- `compute_fmax` does not thread at all, so the *whole-run* wall-clock still
  grows when ranks are traded for threads. That is a separate problem with a
  separate answer.
