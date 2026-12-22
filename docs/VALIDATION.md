# Regression validation

How a change to PINOCCHIO is proved not to have broken the physics. The tool
is `scripts/validate_run.py`; this document explains what it compares, at which
level, and how to read its verdict.

---

## 1. The principle

**Counting haloes is not validation.** A real case: a sub-volume
implementation produced the right number of haloes and a mass function
compatible with the reference, while *every* halo position was wrong — written
in the sub-volume frame instead of the global one. A test based on counts and
on the halo mass function would have passed a broken code.

Validation is therefore **halo by halo**, and the aggregate counts are a
necessary sanity check, never a sufficient one.

## 2. The pivot: the Lagrangian ID

Every PINOCCHIO halo carries a `name`: the grid index of the Lagrangian
position of the collapse peak that generated the group. It is

- an integer (`int64` in the catalogue, `uint64` in histories and light-cone),
- deterministic, independent of write order, of the number of writing tasks,
  and of the order of parallel operations,
- the same for the same physical object in two runs with the same initial
  conditions.

That makes a **one-to-one match** between reference and candidate possible with
no spatial heuristic. Every metric above the byte level is built on this match.

## 3. Three levels

| level | question | passes when |
|---|---|---|
| `exact` | are the files identical? | SHA-256 of catalogues, mass function, histories, light-cone and `nz` all match |
| `reorder` | same objects, written in a different order? | identical after sorting by `name` |
| `physical` | same universe within tolerance? | every metric in §4 inside its threshold |

**Rule of engagement.** Use the strictest level the change allows, and say in
advance which one you expect:

- A change that must not move a bit — a refactor, a timer, a different sort
  with the same ordering — is gated at `exact`. If it fails, the change is
  wrong; do not relax the level.
- A change that reorders floating-point operations — GPU offload, a different
  reduction order, a different compiler — is gated at `physical` with
  `--profile gpu-fp`.
- A change that approximates the algorithm is gated at `physical` with
  `--profile algo-approx`, and the tolerance it consumes is a result to be
  reported, not a knob to be turned until it passes.

Moving to a looser level is a decision that needs a reason written down.

## 4. What is measured

**Integrity (a gate, not a metric).** Both runs must be complete and
self-consistent before anything is compared.

**Per-redshift, on matched haloes:**

| metric | meaning |
|---|---|
| `f_match_all`, `f_match_core` | fraction of haloes matched by `name`, all and above `core_npart` particles |
| `f_mass_unmatched` | mass fraction in unmatched haloes |
| `n_large_unmatched` | unmatched haloes above `max_unmatched_npart` particles |
| `frac_dnpart_zero`, `p99_dnpart_rel` | particle-count agreement |
| `median_dx_cells`, `p99_dx_cells` | positions, periodic distance in grid cells |
| `p99_dv_kms` | velocities |
| `dposin` | **initial Lagrangian position**, in cell fractions |

**Halo mass function:** bin by bin, in units of the Poisson σ, plus the
fraction of bins with a positive deviation — a value far from 0.5 means a
systematic bias rather than noise.

**Merger histories:** `merger_flip_rate` and the fraction of trees with the
same number of branches. `scripts/diff_histories.py` compares histories field
by field rather than by hash, and distinguishes uninitialised
`mass_at_merger`, redshift noise within ULP tolerance, and a genuine structural
difference; only the last is an error.

**Light cone**, when built.

### Why `dposin` earns its own line

It is nearly free to compute and it catches an entire class of bug. A frame or
indexing error moves the initial Lagrangian position by **whole cells** —
orders of magnitude above any tolerance — while leaving counts and the mass
function untouched. This is exactly how the sub-volume attempt failed, and the
check exists because of it.

It is not required to be exactly zero: it carries cross-compiler
floating-point noise, around 1e-5 cells at grid 64, growing slowly with grid
size and halo size because the centre-of-mass sum accumulates.

## 5. Running it

```sh
python3 scripts/validate_run.py \
    --reference GOLDEN/golden_cpu_noplc_np32 \
    --candidate run_R2_T16 \
    --level exact
```

| option | |
|---|---|
| `--reference`, `--candidate` | the two run directories (required) |
| `--level` | `exact` \| `reorder` \| `physical` (default `physical`) |
| `--profile` | `gpu-fp` \| `algo-approx` (default `gpu-fp`) |
| `--thresholds` | an alternative threshold file |
| `--calibrate` | measure the spread of a known-good pair instead of judging |
| `--make-golden OUTDIR` | freeze a run as a reference |
| `--report FILE` | write the report to a file |
| `--plots PLOTDIR` | diagnostic plots |

Exit codes: **0** pass, **1** fail, **2** broken — the comparison could not be
made (missing or inconsistent inputs). A `2` is not a soft failure; it means
the question was not answered.

Thresholds live in `scripts/thresholds.json`, in two profiles. The values are
starting points: calibrate with `--calibrate` on a pair that is known to be
equivalent (for instance np=1 against np=2 of the same code) before trusting
them on a new machine or a much larger grid.

## 6. Expected differences, and alarms

**Expected** when comparing across GPU, compiler or MPI decomposition:
floating-point reordering at the ULP level in collapse redshifts; halo
positions differing by far less than a cell; a handful of haloes near a
threshold changing their particle count by one.

**Alarms** — investigate, do not recalibrate:

- `dposin` of order one cell or more → a frame or indexing error.
- Mass-function deviations with a sign fraction far from 0.5 → a systematic
  bias, typically truncated haloes being accepted.
- Large haloes unmatched → objects lost or split, not noise.
- A metric that passes only after a threshold is widened.

## 7. What this does not guarantee

The test compares two runs of the same configuration. It does not establish
that the physics is right, only that it has not changed. It does not cover
configurations it was not run on: a change validated at one grid size, one
decomposition and one set of build options is validated *there*.

Before a production campaign, run the matrix that matters: the decompositions
you will use, with and without the feature under test, at a grid size close to
production, and regenerate the goldens from the code you are actually going to
run.
