# Building PINOCCHIO V5.1

What every build option does, and how to pick the ones you need. All builds are
driven by `src/Makefile`; there is no `configure` step.

```sh
cd src
make SYSTYPE=<machine> [VAR=VALUE ...] -j8
```

The default target is `pinocchio`. The executable name comes from `EXEC`,
default `PinocchioFinal_GPU.x` — the name is historical and says nothing about
whether the binary uses a GPU. `make clean` removes objects and the executable.

---

## 1. Two kinds of option

The distinction matters, because it decides whether you can change something
from the command line or have to edit a file.

| | where | how |
|---|---|---|
| **Make variables** | passed to `make` | `make FRAG_OMP=YES ...` |
| **Feature defines** | `OPTIONS += -D...` lines in the Makefile | edit the Makefile |

A handful of defines are reachable from a make variable (`PLC`, `GPU`,
`FULL_GPU`, `DEBUG`, `FRAG_OMP`, `FRAG_INSTRUMENT`, `CHECK_INDEX`, `SCOREP`,
`ENERGY_*`); everything else is an `OPTIONS` line you comment or uncomment.

> **Rebuild scope.** The pattern rule is
> `%.o: %.c Makefile pinocchio.h def_splines.h`. Touching the Makefile or
> `pinocchio.h` rebuilds every object, which is what you want — these options
> change struct layouts and inline code, and a partial rebuild would link
> mismatched objects.

---

## 2. Make variables

| variable | default | effect |
|---|---|---|
| `SYSTYPE` | `docker` | selects the machine block: compilers, library paths. **Always set it.** |
| `EXEC` | `PinocchioFinal_GPU.x` | output file name |
| `COMPILER_CC` / `COMPILER_CPP` | `mpicc` / `mpic++` | compiler, usually set by the `SYSTYPE` block |
| `OMP` | `YES` | OpenMP. Adds `-fopenmp` (or `-mp=multicore,gpu` with a GPU build) and links `-lfftw3_omp` |
| `PLC` | `YES` | past light-cone: defines `-DPLC` |
| `DEBUG` | `NO` | `CDEBUG` flags instead of `COPTIMIZED`, plus `-DMPI_ATTACH_DEBUGGER` |
| `GPU` | `NO` | collapse times on the device: `-DGPU_OMP`, `-gpu=ccnative -target=gpu` |
| `FULL_GPU` | `NO` | the wider device-resident path: `-DGPU_OMP_FULL` |
| `NSIGHT` | `NO` | GPU build with `lineinfo` for Nsight |
| `FRAG_OMP` | `NO` | one OpenMP thread per fragmentation sub-box. **Requires `OMP=YES`** |
| `FRAG_INSTRUMENT` | `NO` | fragmentation diagnostics |
| `CHECK_INDEX` | `NO` | verification build for the redistribution index arithmetic |
| `SCOREP` | `NO` | build under the Score-P wrapper, `-D_SCOREP` |
| `ENERGY_CPU` | `NO` | CPU power via RAPL counters |
| `ENERGY_GPU` | `NO` | NVIDIA GPU power |

Two combinations are rejected by the Makefile itself:

- `MASS_MAPS` without `PLC` — `make` stops with an error.
- `SCOREP=YES` together with either `ENERGY_CPU=YES` or `ENERGY_GPU=YES` —
  Score-P and PMT are mutually exclusive.

Either `ENERGY_*` also adds `-D_ENERGY_PMT_` and **switches the link step to the
C++ compiler**, because the PMT library is C++.

---

## 3. Feature defines

### 3.1 On by default

These are the `OPTIONS` lines active in the repository as it stands. If you are
reproducing a result, this is the profile unless the run says otherwise.

| define | what it turns on |
|---|---|
| `TWO_LPT` | second-order LPT displacement term |
| `THREE_LPT` | third-order LPT term (costs more FFTs) |
| `PLC` | past light-cone geometry and basis vectors (from `PLC=YES`) |
| `ELL_CLASSIC` | classic ellipsoidal collapse |
| `SNAPSHOT` | populate `products[]` — `z_acc`, `group_ID`, displacements |
| `LONGIDS` | 64-bit particle IDs |
| `USE_DISTRIBUTE_ALLTOALL` | all-to-all variant of the forward product redistribution |
| `RECOMPUTE_DISPLACEMENTS` | keep previous/current segment fields; needed for light-cone crossings |
| `NORADIATION` | neglect the radiation component |

### 3.2 Physics and model

| define | effect | notes |
|---|---|---|
| `ELL_CLASSIC` | classic ellipsoidal collapse | pick exactly one of the three |
| `ELL_SNG` | spherical, no gravity | |
| `TABULATED_CT` | collapse times read from a table | |
| `SCALE_DEPENDENT` | k-dependent growth; an FFT per segment | for massive neutrinos |
| `READ_PK_TABLE` | read an external P(k) table | implies scale dependence |
| `READ_HUBBLE_TABLE` | read an H(z) table for precise distances | |
| `MOD_GRAV_FR`, `FR0=<value>` | f(R) modified gravity and its parameter | |
| `WHITENOISE` | white-noise initial conditions | single grid only |
| `NORADIATION` | drop the radiation term | |

### 3.3 Fragmentation

| define | effect |
|---|---|
| `CLASSIC_FRAGMENTATION` | the classic path: skips the quick first turn and requests the full boundary layer up front |
| `FRAG_OMP` | sub-box decomposition over OpenMP threads — see `OPENMP_FRAGMENTATION.md` |
| `FRAG_INSTRUMENT` | diagnostic instrumentation: `Fmax` histogram, conflict-free fraction, read-only/mutating split, locality metrics. Writes `pinocchio.<RunFlag>.{fraginstr,locality}.out`. Purely diagnostic — with the flag off the translation unit is empty and the catalogues are bit-identical |
| `FRAG_CHECK_INDEX` | both the new and the old index formulas are evaluated in `fft_space_index()` and `subbox_space_index()`, aborting on the first disagreement. Puts the divisions back, twice; much slower, same results, not for production |

> **`FRAG_INSTRUMENT` and `FRAG_OMP` interact.** The instrumentation keeps
> rank-wide counters in plain globals, so when it is on the sub-box walks are
> forced back to serial. An instrumented run therefore does not measure the
> threaded path.

### 3.4 Output and products

| define | effect |
|---|---|
| `SNAPSHOT` | populate `products[]`; required by `MASS_MAPS_FILTER_UNCOLLAPSED` |
| `LIGHT_OUTPUT` | smaller output footprint |
| `LONGIDS` | 64-bit particle IDs |
| `DOUBLE_PRECISION_PRODUCTS` | store `products[]` in double. Changes `sizeof(product_data)` and therefore the memory budget |
| `DISP_HISTOGRAM` | displacement-magnitude histograms, for QA |

### 3.5 Mass maps

All of these require `PLC`.

| define | effect |
|---|---|
| `MASS_MAPS` | per-segment HEALPix maps counting light-cone entries |
| `HAVE_CFITSIO` | write FITS output; needs CFITSIO |
| `MASS_MAPS_FILTER_UNCOLLAPSED` | keep only entries with `Z_PLC > Z_ACC`; requires `SNAPSHOT` |
| `MASS_MAPS_THREAD_ACCUM` | per-thread HEALPix accumulators, fewer atomics |
| `MASS_MAPS_CAP_DIAG=1` | cap-prefix diagnostics for aperture QA |
| `MASS_MAPS_MATCH_DIAG` | extra cross-matching diagnostics |

### 3.6 Profiling, energy, debugging

| define | set by | effect |
|---|---|---|
| `_SCOREP` | `SCOREP=YES` | build under the Score-P wrapper |
| `_ENERGY_RAPL_` | `ENERGY_CPU=YES` | CPU power from RAPL |
| `_ENERGY_NVIDIA_` | `ENERGY_GPU=YES` | NVIDIA GPU power |
| `_ENERGY_AMD_` | manual | AMD GPU power |
| `_ENERGY_PMT_` | either `ENERGY_*` | use the PMT library; links with C++ |
| `MPI_ATTACH_DEBUGGER` | `DEBUG=YES` | spin at start-up so a debugger can attach to a multi-rank run |
| `CUSTOM_INTERPOLATION` | manual | CPU-only; used by default when running the GPU path |

---

## 4. Machine blocks

`SYSTYPE` selects a block that sets the compilers, optimisation flags and
library paths. Available blocks:

`docker` (default) · `base` · `Pleiadi` · `Magellanus` · `gen10` ·
`Marconi100` · `LeonardoBoost` · `LeonardoDCGP`

Each block provides the paths a build needs:

| variable | library |
|---|---|
| `FFTW_INCL`, `FFTW_LIBR` | FFTW 3 — MPI and, with `OMP=YES`, the OpenMP flavour |
| `GSL_INCL`, `GSL_LIBR` | GSL |
| `HEFF_INCL`, `HEFF_LIBR`, `HEFFTE_DIR` | heFFTe |
| `CFITSIO_*`, `HEALPIX_*` | only for FITS / mass maps |
| `PMT_*` | only for the energy builds |

To add a machine, copy the nearest block and set those variables. Several
blocks read them from environment modules — `Pleiadi` takes everything from a
Spack view through `$SPACK_ENV`, so the environment must be loaded before
`make`.

> **FFT backend.** The compiled unit is `fmax-heffte.o`: heFFTe is the backend
> in every default build, with FFTW underneath. `fmax-fftw.c` and
> `fmax-pfft.c` exist but are not in the `OBJECTS` list; the PFFT variant
> appears only in a commented alternative kept for LeonardoDCGP. This matters
> for threading: `fftw_plan_with_nthreads()` is called only in `fmax-pfft.c`,
> so in a normal build the FFTs are single-threaded whatever
> `OMP_NUM_THREADS` says.

---

## 5. Recipes

**Production CPU run with the light-cone**

```sh
make SYSTYPE=Pleiadi OMP=YES PLC=YES -j8
```

**Threaded fragmentation, the acceptance configuration**

```sh
make SYSTYPE=Pleiadi OMP=YES PLC=NO FRAG_OMP=YES -j8
```

`PLC=NO` is not optional here: the light-cone keeps shared per-sub-box state
and the code refuses to run it with more than one fragmentation thread.

**The reference build for a `FRAG_OMP` comparison**

```sh
make SYSTYPE=Pleiadi OMP=YES PLC=NO FRAG_OMP=NO EXEC=Pinocchio_NOFRAGOMP.x -j8
```

Use `EXEC` to keep the two binaries side by side.

**GPU collapse times**

```sh
make SYSTYPE=LeonardoBoost OMP=YES GPU=YES -j8
make SYSTYPE=LeonardoBoost OMP=YES FULL_GPU=YES -j8     # device-resident k-space
```

**Debug, multi-rank**

```sh
make SYSTYPE=base DEBUG=YES OMP=YES -j8
```

**Instrumented fragmentation** — diagnostics only, and serial sub-box walks

```sh
make SYSTYPE=gen10 OMP=YES FRAG_INSTRUMENT=YES -j8
```

---

## 6. After the build

The link rule runs `ldd` on the executable. Read it: a build that picked up the
wrong FFTW or MPI from a stale module will link and then behave strangely at
run time, and this is where it shows.

Then validate. A build whose options differ from the golden's is not a valid
comparison — regenerate the golden instead of relaxing the threshold. See
`VALIDATION.md`.

`make run_planner` builds a helper that reports the memory and decomposition a
given configuration would need, without running the code.
