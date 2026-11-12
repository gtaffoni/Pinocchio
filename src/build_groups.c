/*****************************************************************
 *                        PINOCCHIO  V5.1                        *
 *  (PINpointing Orbit-Crossing Collapsed HIerarchical Objects)  *
 *****************************************************************

 This code was written by
 Pierluigi Monaco, Tom Theuns, Giuliano Taffoni, Marius Lepinzan,
 Chiara Moretti, Luca Tornatore, David Goz, Tiago Castro
 Copyright (C) 2025

 github: https://github.com/pigimonaco/Pinocchio
 web page: http://adlibitum.oats.inaf.it/monaco/pinocchio.html

 This program is free software; you can redistribute it and/or modify
 it under the terms of the GNU General Public License as published by
 the Free Software Foundation; either version 2 of the License, or
 (at your option) any later version.
 This program is distributed in the hope that it will be useful,
 but WITHOUT ANY WARRANTY; without even the implied warranty of
 MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 GNU General Public License for more details.
 You should have received a copy of the GNU General Public License
 along with this program; if not, write to the Free Software
 Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA
*/

/*
   from the list of collapsed particles.
   to determine which part of the boundary region should be
   communicated to perform group construction.
*/

#include "pinocchio.h"
#include <gsl/gsl_sf.h>

#ifdef FRAG_INSTRUMENT
#include "frag_instrument.h"
#endif

#define NCOUNTERS 15

unsigned long long int particle_name;
int good_particle;
pos_data obj1, obj2;
#ifdef FRAG_OMP
/* STEP 6b.  These four are the per-PARTICLE scratch of the walk, not state of
   the rank: obj1/obj2 are the two pos_data that the accretion and merging
   logic fills for the candidate pair (set_obj/set_point, then update()), and
   particle_name/good_particle identify the particle being examined.  Left
   shared, one thread per sub-box would have two walks overwriting each
   other's candidate between set_obj() and update() -- halos built from half
   of one particle and half of another, with no crash to say so.  They were
   invisible to the step-2 audit because that one looked for `static`, and
   these are plain file-scope globals. */
#pragma omp threadprivate(particle_name, good_particle, obj1, obj2)
#endif

void set_weight(pos_data *);

/* ====================================================================== *
 *  STEP 2 of the GPU re-engineering: read-only / mutant split.
 *
 *  The serial group-building loop repeatedly builds the "particle side"
 *  pos_data via set_point(i,j,k,ind,F,&obj) using F = frag[ind].Fmax (the
 *  particle's OWN collapse time).  Everything set_point writes is a PURE
 *  per-particle function of (Lagrangian cell, LPT displacement vectors,
 *  Fmax) and of the current fragmentation segment ScaleDep.myseg; it does
 *  NOT depend on the mutating group state.  The only EXPENSIVE part is the
 *  interpolation weight set (w, w2, w31, w32) computed by set_weight()
 *  through the growth-factor splines; the q[] and v*[] fields are trivial
 *  loads.
 *
 *  We therefore precompute, once per segment, the four growth weights for
 *  every stored particle at its own Fmax, in an order-independent OpenMP
 *  batch, and let the serial apply read them back.  This is the offloadable
 *  "read-only pure" kernel that STEP 3 will move to the GPU.
 *
 *  Bit-identical guarantees:
 *   - The weights are a deterministic function of z = Fmax-1 only (in the
 *     scale-independent build myk = params.k_for_GM is constant and the
 *     growth interpolation ignores k), evaluated on the same read-only
 *     SPLINE[] tables with the same my_spline_eval extrapolation rule, so
 *     the precomputed value equals exactly what set_weight() would produce
 *     inline.
 *   - set_point() uses the cached weights ONLY when the requested F equals
 *     frag[ind].Fmax exactly (the common case).  The filament-accretion
 *     path (build_groups.c case 4) calls set_point on a NEIGHBOUR particle
 *     ind with F = frag[iz].Fmax of a DIFFERENT particle; there F !=
 *     frag[ind].Fmax in general, so set_point falls back to the inline
 *     set_weight() and correctness is preserved.
 *
 *  This is enabled only for the scale-independent growth build.  Under
 *  SCALE_DEPENDENT the per-object myk interpolation differs between the
 *  particle side (set_point) and is not covered by this precompute, so the
 *  code keeps the original inline path unchanged.
 * ====================================================================== */
#if !defined(SCALE_DEPENDENT)
#define FRAG_PRECOMPUTE_WEIGHTS

#include <gsl/gsl_spline.h>
#include "def_splines.h" /* SP_GROW1/2/31/32 indices into SPLINE[] */

/* frag_weight_t is declared in pinocchio.h: the cache is part of the
   per-sub-box state (bg_state_data). */

/* The weight cache and the build_groups loop state live in bg_state_data, one
   instance per sub-box (see pinocchio.h).  BG_STATE() yields the instance of
   the sub-box this thread is currently bound to; without FRAG_OMP there is a
   single instance and the behaviour is exactly the former `static` one. */
#ifdef FRAG_OMP
#define BG_STATE() (&frag_arenas[frag_current_sub].bg)
#else
static bg_state_data bg_single_state = { .weights_seg = -1 };
#define BG_STATE() (&bg_single_state)
#endif

/* The caller (fragment.c) drives the walk of the T sub-boxes and has to read
   their progress -- why each one stopped, and how far its output index got.
   It cannot use BG_STATE(), which resolves through the thread's current
   binding; it needs the state of a NAMED sub-box, whichever one is bound. */
bg_state_data *bg_state_of(int isub)
{
#ifdef FRAG_OMP
  return &frag_arenas[isub].bg;
#else
  (void)isub;
  return &bg_single_state;
#endif
}

#define frag_weights       (BG_STATE()->weights)
#define frag_weights_cap   (BG_STATE()->weights_cap)
#define frag_weights_n     (BG_STATE()->weights_n)
#define frag_weights_valid (BG_STATE()->weights_valid)
#define frag_weights_seg   (BG_STATE()->weights_seg)

#ifdef FRAG_INSTRUMENT
#include "frag_instrument.h"
/* extra timers/quotas for the pure read-only batch (STEP 2) */
uint64_t fragi_t_precompute_ns = 0;   /* wall time of the OpenMP batch          */
uint64_t fragi_t_peak_ro_ns = 0;      /* serial peak-scan read-only time        */
uint64_t fragi_n_setpoint = 0;        /* set_point calls served from cache      */
uint64_t fragi_n_setpoint_inline = 0; /* set_point calls that fell back inline  */
size_t   fragi_precompute_bytes = 0;  /* memory cost of the weight cache        */
#endif

/* Thread-safe evaluation of a single growth spline at redshift z, using a
   caller-private GSL accelerator.  This replicates my_spline_eval() exactly
   (same linear extrapolation beyond the table range, same gsl_spline_eval in
   between).  SPLINE[] is read-only and shared; only the private accel is
   mutated, and gsl_spline_eval returns a value independent of the accel
   state, so the result is bit-identical to the global-accel evaluation while
   being free of data races. */
static inline double frag_spline_eval_ts(gsl_spline *spline, double x,
                                         gsl_interp_accel *accel)
{
  if (x < spline->x[0])
    return spline->y[0] + (x - spline->x[0]) *
                              (spline->y[1] - spline->y[0]) /
                              (spline->x[1] - spline->x[0]);
  else if (x > spline->x[spline->size - 1])
    return spline->y[spline->size - 1] +
           (x - spline->x[spline->size - 1]) *
               (spline->y[spline->size - 1] - spline->y[spline->size - 2]) /
               (spline->x[spline->size - 1] - spline->x[spline->size - 2]);
  else
    return gsl_spline_eval(spline, x, accel);
}

/* Thread-safe replicas of GrowingMode* for the scale-independent build.
   InterpolateGrowth() ignores k when !SCALE_DEPENDENT, so these depend on z
   only and reproduce cosmo.c exactly. */
static inline double frag_GrowingMode_ts(double z, gsl_interp_accel *a)
{
  return pow(10., frag_spline_eval_ts(SPLINE[SP_GROW1], -log10(1. + z), a));
}
#ifdef TWO_LPT
static inline double frag_GrowingMode_2LPT_ts(double z, gsl_interp_accel *a)
{
  return pow(10., frag_spline_eval_ts(SPLINE[SP_GROW2], -log10(1. + z), a));
}
#ifdef THREE_LPT
static inline double frag_GrowingMode_3LPT_1_ts(double z, gsl_interp_accel *a)
{
  return -pow(10., frag_spline_eval_ts(SPLINE[SP_GROW31], -log10(1. + z), a));
}
static inline double frag_GrowingMode_3LPT_2_ts(double z, gsl_interp_accel *a)
{
  return pow(10., frag_spline_eval_ts(SPLINE[SP_GROW32], -log10(1. + z), a));
}
#endif
#endif

/* Build the per-particle growth-weight cache for the CURRENT segment.
   Order-independent: each particle's weights depend only on its own Fmax and
   on the (segment-constant) denominators, so the loop parallelises trivially.

   The segment-boundary growth values (the denominators / interpolation
   anchors) are identical for every particle, so they are computed ONCE here
   reusing the production GrowingMode* functions (serial, exact), and only the
   per-particle numerator at z = Fmax-1 is evaluated inside the parallel loop
   with thread-private accelerators. */
static void frag_precompute_weights(int nstored)
{
  if (nstored <= 0)
  {
    frag_weights_n = 0;
    frag_weights_valid = 1;
    frag_weights_seg = ScaleDep.myseg;
    return;
  }

  /* (re)allocate the cache if needed */
  if (frag_weights_cap < nstored)
  {
    free(frag_weights);
    frag_weights = (frag_weight_t *)malloc((size_t)nstored * sizeof(frag_weight_t));
    if (frag_weights == NULL)
    {
      /* graceful fallback: disable the cache, the apply path computes inline */
      frag_weights_cap = 0;
      frag_weights_valid = 0;
      if (!ThisTask)
        printf("[%s] [STEP2] WARNING: could not allocate %zu bytes for weight "
               "cache; using inline set_weight()\n",
               fdate(), (size_t)nstored * sizeof(frag_weight_t));
      return;
    }
    frag_weights_cap = nstored;
  }
#ifdef FRAG_INSTRUMENT
  fragi_precompute_bytes = (size_t)frag_weights_cap * sizeof(frag_weight_t);
  uint64_t t0 = fragi_now_ns();
#endif

  const int seg = ScaleDep.myseg;
  const double k = params.k_for_GM; /* unused by the scale-independent splines */
  (void)k;

  /* segment-constant denominators / interpolation anchors (computed once,
     serially, with the production functions -> exact) */
  const double zseg = ScaleDep.z[seg];
  const double D_seg = GrowingMode(zseg, k);
  const double Dprev = (seg ? GrowingMode(ScaleDep.z[seg - 1], k) : 0.0);
#ifdef TWO_LPT
  const double D2_seg = GrowingMode_2LPT(zseg, k);
  const double D2prev = (seg ? GrowingMode_2LPT(ScaleDep.z[seg - 1], k) : 0.0);
#ifdef THREE_LPT
  const double D31_seg = GrowingMode_3LPT_1(zseg, k);
  const double D31prev = (seg ? GrowingMode_3LPT_1(ScaleDep.z[seg - 1], k) : 0.0);
  const double D32_seg = GrowingMode_3LPT_2(zseg, k);
  const double D32prev = (seg ? GrowingMode_3LPT_2(ScaleDep.z[seg - 1], k) : 0.0);
#endif
#endif

  /* Hoist frag out of the parallel region.  Under FRAG_OMP the global frag is
     threadprivate, so a worker thread entering this region would see ITS OWN
     copy -- which is uninitialised, because only the thread that owns the
     sub-box ever binds it.  Reading it through a shared local keeps every
     thread on the sub-box being precomputed.  Harmless without FRAG_OMP.
     Any future parallel region in the fragmentation must do the same for the
     threadprivate state it touches. */
  const product_data *const frag_loc = frag;

  /* The SAME reason, for the WRITE target -- and this one actually bit.  Under
     FRAG_OMP frag_weights is BG_STATE()->weights, i.e.
     frag_arenas[frag_current_sub].bg.weights, and frag_current_sub is
     threadprivate: a worker thread therefore writes into ANOTHER sub-box's
     cache, which is NULL until that sub-box runs its own precompute.  With
     OMP_NUM_THREADS>1 thread k faulted at k*(Nstored/T)*sizeof(frag_weight_t)
     -- exactly the segmentation fault seen on gen10-01 on 11 November 2026 at
     T=2, 4 and 8.  The acceptance test could not see it: it pins
     OMP_NUM_THREADS=1, and then this region has one thread, the master, which
     IS bound.  Hoisting the pointer puts every thread on the sub-box being
     precomputed, which is the only sub-box this call is about. */
  frag_weight_t *const w_loc = frag_weights;

  /* STEP 6b: when the causal loop runs one thread per sub-box, this call is
     already inside a parallel region and must NOT open a nested one -- T
     outer threads would ask for T teams each.  Each thread then precomputes
     its own sub-box serially, and the wall time of the batch is that of ONE
     sub-box, which is exactly what the pure-MPI reference spends.  The `if`
     is on omp_in_parallel() rather than on a global max-active-levels: with
     T==1 the sub-box loop opens no active region, so this one keeps all the
     threads it has today and the T==1 timing is unchanged. */
#pragma omp parallel if (!omp_in_parallel())
  {
    /* thread-private GSL accelerators -> no race on the shared global ACCEL[] */
    gsl_interp_accel *a1 = gsl_interp_accel_alloc();
#ifdef TWO_LPT
    gsl_interp_accel *a2 = gsl_interp_accel_alloc();
#ifdef THREE_LPT
    gsl_interp_accel *a31 = gsl_interp_accel_alloc();
    gsl_interp_accel *a32 = gsl_interp_accel_alloc();
#endif
#endif

#pragma omp for schedule(static)
    for (int ind = 0; ind < nstored; ind++)
    {
      const double z = (double)frag_loc[ind].Fmax - 1.0;

      double Dz = frag_GrowingMode_ts(z, a1);
      if (!seg)
        w_loc[ind].w = (PRODFLOAT)(Dz / D_seg);
      else
        w_loc[ind].w = (PRODFLOAT)((Dz - Dprev) / (D_seg - Dprev));
#ifdef TWO_LPT
      double D2z = frag_GrowingMode_2LPT_ts(z, a2);
      if (!seg)
        w_loc[ind].w2 = (PRODFLOAT)(D2z / D2_seg);
      else
        w_loc[ind].w2 = (PRODFLOAT)((D2z - D2prev) / (D2_seg - D2prev));
#ifdef THREE_LPT
      double D31z = frag_GrowingMode_3LPT_1_ts(z, a31);
      double D32z = frag_GrowingMode_3LPT_2_ts(z, a32);
      if (!seg)
      {
        w_loc[ind].w31 = (PRODFLOAT)(D31z / D31_seg);
        w_loc[ind].w32 = (PRODFLOAT)(D32z / D32_seg);
      }
      else
      {
        w_loc[ind].w31 = (PRODFLOAT)((D31z - D31prev) / (D31_seg - D31prev));
        w_loc[ind].w32 = (PRODFLOAT)((D32z - D32prev) / (D32_seg - D32prev));
      }
#endif
#endif
    }

    gsl_interp_accel_free(a1);
#ifdef TWO_LPT
    gsl_interp_accel_free(a2);
#ifdef THREE_LPT
    gsl_interp_accel_free(a31);
    gsl_interp_accel_free(a32);
#endif
#endif
  } /* omp parallel */

  frag_weights_n = nstored;
  frag_weights_valid = 1;
  frag_weights_seg = seg;
#ifdef FRAG_INSTRUMENT
  fragi_t_precompute_ns += fragi_now_ns() - t0;
#endif
}

void frag_precompute_weights_free(void)
{
  free(frag_weights);
  frag_weights = NULL;
  frag_weights_cap = 0;
  frag_weights_valid = 0;
  frag_weights_seg = -1;
}
#endif /* !SCALE_DEPENDENT */

#ifdef PLC
const gsl_root_fsolver_type *brent;
gsl_root_fsolver *solver;
gsl_function cPLC;
int thisgroup;
int replicate[3];
double brent_err;
#define SAFEPLC 3

double condition_PLC(PRODFLOAT);
double condition_F(double, void *);
int store_PLC(PRODFLOAT);
double find_brent(double, double);
#endif

int build_groups(int Npeaks, double zstop)
{

  /* The algorithm for group construction runs as follows:
     loop on all collapsed particle
     + for each particle check its neighbours
     + if it is a peak of Fmax, make it a one-particle halo
     + if it touches only one halo:
       -> check if it should be accreted
       -> if it should, accrete it
       -> otherwise, tag it as filament
     + if it touches more than one halo:
       -> check if it should be accreted to one halo
       -> if it should, choose the one it gets nearest to
       -> then check if all the halo pairs should merge
       -> if they should, merge them
       -> if the particle was not accreted before, re-check it
       -> otherwise, tag it as filament
     + if it touches only filaments, tag it as filament
   */

  int merge[NV][NV], neigh[NV], fil_list[NV][4];
  /* The loop cursor, the output index, the counters and the PLC schedule used
     to be `static` locals.  They are per-SUB-BOX progress, so they now live in
     bg_state_data, which travels with the arena.  The aliases below keep the
     body of the function unchanged; they are #undef'd at the end of the
     function so the rest of the file is unaffected. */
#define iout            (BG->iout)
#define nstep           (BG->nstep)
#define nstep_p         (BG->nstep_p)
#define last_z          (BG->last_z)
#define counters        (BG->counters)
#define started         (BG->started)
#define pause_reason    (BG->pause_reason)
#ifdef PLC
#define plc_started     (BG->plc_started)
#define last_check_done (BG->last_check_done)
#define NextF_PLC       (BG->NextF_PLC)
#define DeltaF_PLC      (BG->DeltaF_PLC)
#define plc_span_start  (BG->plc_span_start)
#endif
  bg_state_data *const BG = BG_STATE();

  int nn, ifil, this_z, neigrp, nf, pos;
  int iz, i1, j1, k1, skip;
  int ig3, small, large, to_group, accgrp, ig1, ig2;
  int accrflag, nmerge, peak_cond;
  double ratio, best_ratio, d2, r2, cputmp;
  int merge_flag;
  int ibox, jbox, kbox;


  /*
    counters of various events:
    0 number of peaks
    i number of particles with i neighbours (i<=6)
    7 number of accretion events
    8 number of accretion events before checking a merger
    9 number of accretion events after checking a merger
    10 number of merging events
    11 number of major mergers
    12 number of filament particles
    13 number of accreted filament particles
    14 number of good halos
  */


#ifdef PLC
  int irep, save, mysave, storex, storey, storez;
  double aa, bb, Fplc;
  /* PLC timing.  plc_t0 is the per-region start stamp: cputime.plc accumulates
     the time ACTUALLY spent inside the three PLC regions (periodic sync/write,
     per-particle light-cone check, final check).  plc_span_start stamps the
     first PLC-active step so that cputime.plc_span can report the wall-clock
     SPAN of the PLC-active part of the loop -- a different quantity, which is
     what the old (mislabelled, and aliased with the I/O timer) accumulation
     was really measuring.

     cputime.plc is further broken down into four disjoint sub-timers, because
     "the PLC costs X%" is not actionable on its own -- what matters is WHICH
     part costs it:
       plc_sync  : MPI_Reduce/MPI_Bcast rendez-vous of region 1 (load imbalance)
       plc_io    : the three write_PLC() calls (catalog gather + disc writes)
       plc_check : region 2, the per-particle light-cone crossing test (geometry,
                   the only part that is a candidate for parallelisation)
       plc_final : region 3 minus its writes, i.e. the final scan over ALL groups
     Their sum is cputime.plc up to the negligible residue of the printf's and
     of the PBC save/restore. */
  double plc_t0, plc_tsub, plc_io_in_region;
#endif

  /* Why this is the sub-box's own flag and not an argument any more: with a
     single segment (RECOMPUTE_DISPLACEMENTS off, ScaleDep.nseg == 1) the
     caller re-enters this function several times inside that one segment,
     once per output that falls due, so no quantity the caller can compute
     tells "first entry" apart from "re-entry". */
  if (!started)
  {
    /* this part contains initializations that should be done at
       first call */
    ngroups = FILAMENT; /* group list starts from FILAMENTS */
    /* filaments are not grouped */
    for (i1 = 0; i1 <= FILAMENT; i1++)
    {
      groups[i1].point = -1;
      groups[i1].bottom = -1;
      groups[i1].good = 0;
    }
    iout = 0;

    /* sets the counter to zero */
    for (i1 = 0; i1 < NCOUNTERS; i1++)
      counters[i1] = 0;

    /* STEP 6b: one line per rank, not one per sub-box.  fdate() is NOT
       thread-safe either -- it writes the global date_string through
       ctime()'s own static buffer -- so no worker thread may reach it. */
    if (!ThisTask && FRAG_ISUB == 0)
      printf("[%s] Starting the fragmentation process to redshift %7.4f\n", fdate(), zstop);

    /* nstep is the number of collapsed particles that will be
       checked by the code. In classic fragmentation this is the
       number of particles that collapse by the end of the run. In
       default fragmentation this selection is performed at
       distribution time, so this is the number of stored particles.
    */
#ifdef CLASSIC_FRAGMENTATION
    nstep = 0;
    while (frag[indices[nstep]].Fmax >= outputs.Flast)
      nstep++;
#else
    nstep = subbox.Nstored;
#endif
    nstep_p = nstep / 20;
    /* Guard, not a behaviour change: for nstep >= 20 this is exactly
       nstep / 20, and below that the percentage printf in the loop divided by
       zero.  Sub-boxes small enough to hit it are refused in fragment.c, but a
       division by zero is not an acceptable way to find out. */
    if (nstep_p == 0)
      nstep_p = 1;

#ifdef PLC
    /* initialization of the root finding routine used by the PLC code */
    cPLC.function = &condition_F;
    brent = gsl_root_fsolver_brent;
    solver = gsl_root_fsolver_alloc(brent);
    DeltaF_PLC = 0.9; // CAPIRE COME FISSARLO
    NextF_PLC = plc.Fstart * DeltaF_PLC;
    brent_err = 1.e-2 * params.InterPartDist;
    plc.Nstored = plc.Nstored_last = 0;
#endif

    started = 1;

#ifdef FRAG_INSTRUMENT
    /* allocate footprint buffer for at most all stored particles of this task;
       counters reset to zero.
       The free() is needed since step 2: fragi_recs and fragi_ctr are plain
       globals, not per-sub-box state, so with T sub-boxes this runs T times
       and without it each run would overwrite -- and leak -- the previous
       buffer.  It also means that at T>1 the instrumentation report describes
       the LAST sub-box walked, not the rank: making FRAG_INSTRUMENT per
       sub-box is out of the scope of step 2, and it is a diagnostic build
       flag. */
    fragi_free();
    fragi_init(subbox.Nstored);
    if (!ThisTask)
      printf("[%s] [FRAG_INSTRUMENT] instrumentation ON, capacity=%d records\n",
             fdate(), subbox.Nstored);
#endif
  }
  else
  {
    if (!ThisTask && FRAG_ISUB == 0)
      printf("[%s] Restarting the fragmentation process to redshift %7.4f\n", fdate(), zstop);
  }

#ifdef FRAG_INSTRUMENT
  /* total loop wall time accumulates across all (paused) entries */
  uint64_t fragi_t_loop_start = fragi_now_ns();
#endif

#ifdef FRAG_PRECOMPUTE_WEIGHTS
  /* STEP 2 read-only batch: (re)build the per-particle growth-weight cache for
     the current fragmentation segment.  Order-independent over all stored
     particles; rebuilt only when the segment changes (a PLC pause/resume stays
     in the same segment and reuses the cache).  Indexed by frag[] index, which
     is what set_point() receives, so it works for both default and classic
     fragmentation (where indices[] only reorders, not relabels, particles). */
  if (!frag_weights_valid || frag_weights_seg != ScaleDep.myseg)
    frag_precompute_weights((int)subbox.Nstored);
#endif

  /************************************************************************
                    START OF THE CYCLE ON COLLAPSED PARTICLES
   ************************************************************************/
  for (this_z = last_z; this_z < nstep; this_z++)
  {
    /* In classic fragmentation the particles must be addressed in
       order of collapse time, while in default fragmentation they
       are already in that order */
#ifdef CLASSIC_FRAGMENTATION
    iz = indices[this_z];
#else
    iz = this_z;
#endif

#ifdef PLC
    /* here it checks if it is time to write the stored PLC halos.
       If it is the case, it waits for all the tasks to get to the
       same point and writes the catalog up to this point
     */
    if (plc_started && frag[iz].Fmax < NextF_PLC && frag[iz].Fmax >= plc.Fstop)
    {
      /* PLC region 1: periodic sync + catalog write. */
      plc_t0 = MPI_Wtime();

      if (!ThisTask)
        printf("[%s] Syncing tasks for PLC...  Nmax=%d, Nstored=%d, Nstored_last=%d, Fmax=%f\n", fdate(), plc.Nmax, plc.Nstored, plc.Nstored_last, frag[iz].Fmax);

      /* each task checks if the plc buffer is full and it is
         necessary to write the plc catalog. The criterion is that
         you need at least space for SAFEPLC times the number of
         halos that have been updated after last check */
      mysave = (plc.Nmax - plc.Nstored < SAFEPLC * (plc.Nstored - plc.Nstored_last));

      /* This is a rendez-vous of all tasks: the time spent here is dominated by
         the slowest task, i.e. it measures the load imbalance of the loop, not
         the cost of the reduction itself. */
      plc_tsub = MPI_Wtime();
      MPI_Reduce(&mysave, &save, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
      MPI_Bcast(&save, 1, MPI_INT, 0, MPI_COMM_WORLD);
      cputime.plc_sync += MPI_Wtime() - plc_tsub;

      if (!ThisTask)
        printf("[%s] %d tasks require to store PLC halos at F=%6.3F...\n", fdate(), save, frag[iz].Fmax);

      if (save)
      {
        /* Save PLC halos if at least one task asks to */
        plc_tsub = MPI_Wtime();
        if (write_PLC(0))
          return 1;
        cputime.plc_io += MPI_Wtime() - plc_tsub;
        plc.Nstored = 0;
      }

      /* next update will be at this time */
      NextF_PLC *= DeltaF_PLC;
      plc.Nstored_last = plc.Nstored;

      cputime.plc += MPI_Wtime() - plc_t0;
    }
#endif

    /* More initializations */

    neigrp = 0;   /* number of neighbouring groups */
    nf = 0;       /* number of neighbouring filament points */
    accrflag = 0; /* if =1 all the neighbouring filaments are accreted */
    for (i1 = 0; i1 < NV; i1++)
      neigh[i1] = 0; /* number of neighbours */

#ifdef FRAG_INSTRUMENT
    /* per-iteration instrumentation state */
    int fragi_outcome = FRAGI_SKIP; /* default; refined in the branch below */
    uint64_t fragi_t0;              /* scratch for read-only/mutant timing  */
    fragi_ctr.n_particles++;
#endif

    /*******************************************/
    /* PARTICLE COORDINATES AND PEAK CONDITION */
    /*******************************************/
#ifdef CLASSIC_FRAGMENTATION
    INDEX_TO_COORD(iz, ibox, jbox, kbox, subbox.Lgwbl);
#else
    INDEX_TO_COORD(frag_pos[iz], ibox, jbox, kbox, subbox.Lgwbl);
#endif

    /* skips the peak condition if the point is at the border (and PBCs are not active) */
    skip = 0;
    if (!subbox.pbc[_x_] && (ibox == 0 || ibox == subbox.Lgwbl[_x_] - 1))
      ++skip;
    if (!subbox.pbc[_y_] && (jbox == 0 || jbox == subbox.Lgwbl[_y_] - 1))
      ++skip;
    if (!subbox.pbc[_z_] && (kbox == 0 || kbox == subbox.Lgwbl[_z_] - 1))
      ++skip;

    particle_name =
        COORD_TO_INDEX((long long)((ibox + subbox.stabl[_x_] + MyGrids[0].GSglobal[_x_]) % MyGrids[0].GSglobal[_x_]),
                       (long long)((jbox + subbox.stabl[_y_] + MyGrids[0].GSglobal[_y_]) % MyGrids[0].GSglobal[_y_]),
                       (long long)((kbox + subbox.stabl[_z_] + MyGrids[0].GSglobal[_z_]) % MyGrids[0].GSglobal[_z_]),
                       MyGrids[0].GSglobal);

    good_particle = (ibox >= subbox.safe[_x_] && ibox < subbox.Lgwbl[_x_] - subbox.safe[_x_] &&
                     jbox >= subbox.safe[_y_] && jbox < subbox.Lgwbl[_y_] - subbox.safe[_y_] &&
                     kbox >= subbox.safe[_z_] && kbox < subbox.Lgwbl[_z_] - subbox.safe[_z_]);

    if (!skip)
    {
      peak_cond = 1;
      /* checks whether the neighbouring particles collapse later */

#ifdef FRAG_INSTRUMENT
      fragi_t0 = fragi_now_ns();
#endif
      for (nn = 0; nn < NV; nn++)
      {
#ifdef FRAG_INSTRUMENT
        fragi_ctr.n_neigh_lookup++;
#endif
        /* coordinates of the neighbouring particle */
        switch (nn)
        {
        case 0:
          i1 = (subbox.pbc[_x_] && ibox == 0 ? subbox.Lgwbl[_x_] - 1 : ibox - 1);
          j1 = jbox;
          k1 = kbox;
          break;
        case 1:
          i1 = (subbox.pbc[_x_] && ibox == subbox.Lgwbl[_x_] - 1 ? 0 : ibox + 1);
          j1 = jbox;
          k1 = kbox;
          break;
        case 2:
          i1 = ibox;
          j1 = (subbox.pbc[_y_] && jbox == 0 ? subbox.Lgwbl[_y_] - 1 : jbox - 1);
          k1 = kbox;
          break;
        case 3:
          i1 = ibox;
          j1 = (subbox.pbc[_y_] && jbox == subbox.Lgwbl[_y_] - 1 ? 0 : jbox + 1);
          k1 = kbox;
          break;
        case 4:
          i1 = ibox;
          j1 = jbox;
          k1 = (subbox.pbc[_z_] && kbox == 0 ? subbox.Lgwbl[_z_] - 1 : kbox - 1);
          break;
        case 5:
          i1 = ibox;
          j1 = jbox;
          k1 = (subbox.pbc[_z_] && kbox == subbox.Lgwbl[_z_] - 1 ? 0 : kbox + 1);
          break;
        }

        /* accessing the neighbouring particle differs in
           classic and default fragmentation: in classic
           fragmentation the information on the neighbour is
           immediately obtained, in standard fragmentation the
           neighbour must be seeked in the particle list */
#ifdef CLASSIC_FRAGMENTATION
        pos = COORD_TO_INDEX(i1, j1, k1, subbox.Lgwbl);
        neigh[nn] = group_ID[pos];
        peak_cond &= (frag[iz].Fmax > frag[pos].Fmax);
#else
        pos = find_location(i1, j1, k1);
        if (pos >= 0)
        {
          neigh[nn] = group_ID[indices[pos]];
          peak_cond &= (frag[iz].Fmax > frag[indices[pos]].Fmax);
        }
        else
          neigh[nn] = 0;
#endif

        /* neighbouring filaments are stored separately */
        if (neigh[nn] == FILAMENT)
        {
          neigh[nn] = 0;
          fil_list[nf][0] = i1;
          fil_list[nf][1] = j1;
          fil_list[nf][2] = k1;
#ifdef CLASSIC_FRAGMENTATION
          fil_list[nf][3] = pos;
#else
          fil_list[nf][3] = indices[pos];
#endif
          nf++;
        }
      }

      /* Cleans the list of neighbouring groups removing duplicates */
      clean_list(neigh);

      /* Number of neighbouring groups */
      for (nn = neigrp = 0; nn < NV; nn++)
        if (neigh[nn] > FILAMENT)
          neigrp++;

#ifdef FRAG_INSTRUMENT
      /* neighbour gather + peak test is the read-only "scan" phase.
         It is also PURE (depends only on the static Fmax of the 6 Lagrangian
         neighbours), so it is part of the bit-identically offloadable work;
         track it in its own bucket in addition to the global read-only one. */
      {
        uint64_t dt = fragi_now_ns() - fragi_t0;
        fragi_ctr.t_readonly_ns += dt;
#ifdef FRAG_PRECOMPUTE_WEIGHTS
        fragi_t_peak_ro_ns += dt;
#endif
      }
#endif

      if (neigrp > 0 && good_particle)
        counters[neigrp]++;

#ifdef PLC
      /* Past light cone on-the-fly reconstruction: */

      /* is it time to reconstruct the PLC? */
      if (frag[iz].Fmax < plc.Fstart && frag[iz].Fmax >= plc.Fstop)
      {
        /* PLC region 2: per-particle light-cone crossing check. */
        plc_t0 = MPI_Wtime();

        /* check if this is the first call */
        if (!plc_started)
        {
          plc_started = 1;
          if (!ThisTask)
            printf("[%s] Starting PLC reconstruction, Task 0 will store at most %d halos\n", fdate(), plc.Nmax);
          plc_span_start = MPI_Wtime();
        }

        /* PBCs are switched off for this check */
        storex = subbox.pbc[_x_];
        storey = subbox.pbc[_y_];
        storez = subbox.pbc[_z_];
        subbox.pbc[_x_] = subbox.pbc[_y_] = subbox.pbc[_z_] = 0;

        /* the check is performed on all neighbouring groups */
        for (ig1 = 0; ig1 < neigrp; ig1++)
        {
          /* is the group good and massive enough? */
          if (neigh[ig1] > FILAMENT &&
              groups[neigh[ig1]].good &&
              groups[neigh[ig1]].Mass >= params.MinHaloMass)
          {
            thisgroup = neigh[ig1];

            /* loop on replications */
            /* this loop may be threaded or ported to GPUs,
               though it's relatively fast */
            for (irep = 0; irep < plc.Nreplications; irep++)
              /* checks that the redshift falls in the
                 range of the replication */
              if (!(frag[iz].Fmax > plc.repls[irep].F1 ||
                    groups[thisgroup].Flast < plc.repls[irep].F2))
              {
                replicate[0] = plc.repls[irep].i;
                replicate[1] = plc.repls[irep].j;
                replicate[2] = plc.repls[irep].k;
                /* this computes the difference between
                   the group distance from the observer
                   and its comoving distance at that z */
                bb = condition_PLC(frag[iz].Fmax);

                /* in this unlikely case we catch the
                   group just on the PLC */
                if (bb == 0.0)
                {
                  if (store_PLC(frag[iz].Fmax))
                    return 1;
                }
                else if (bb > 0.)
                {
                  /* if it is outside the PLC then check
                     whether it has just passed since
                     last check */
                  aa = condition_PLC(groups[thisgroup].Flast);
                  if (aa < 0.0)
                  {
                    /* in this case the group has
                       passed through the PLC since
                       last check, then compute its
                       time of PLC cross */
                    if ((Fplc = find_brent(groups[thisgroup].Flast, frag[iz].Fmax)) == -99.00)
                      return 1;
                    /* and store it */
                    if (store_PLC(Fplc))
                      return 1;
                  }
                }
              }
          }
          /* updates the Flast field */
          groups[neigh[ig1]].Flast = frag[iz].Fmax;
        }
        /* restoring PBCs */
        subbox.pbc[_x_] = storex;
        subbox.pbc[_y_] = storey;
        subbox.pbc[_z_] = storez;

        plc_tsub = MPI_Wtime() - plc_t0;
        cputime.plc += plc_tsub;
        cputime.plc_check += plc_tsub;
      }
      else if (plc.Fstart > 0. && frag[iz].Fmax < plc.Fstart)
      {
        plc_t0 = MPI_Wtime();

        /* if nothing must be done, only update the Flast field */
        for (ig1 = 0; ig1 < neigrp; ig1++)
          groups[neigh[ig1]].Flast = frag[iz].Fmax;

        plc_tsub = MPI_Wtime() - plc_t0;
        cputime.plc += plc_tsub;
        cputime.plc_check += plc_tsub;
      }

#endif
    }
    else
    {
      /* this closes the if (!skip) condition above: if the
         particle is at the border of the domain it will not be a
         peak and will have no neighbours */
      peak_cond = 0;
      neigrp = 0;
    }

    /* Is the point a peak? */
    if (peak_cond)
    {
      /**********************************************************************
                                 FIRST CASE: PEAK
      **********************************************************************/

#ifdef FRAG_INSTRUMENT
      fragi_outcome = FRAGI_PEAK;
#endif

      /* New group */
      if (good_particle)
        counters[0]++;

      ngroups++;

      /* this paranoid check will raise an error in case of major bugs */
      if (ngroups > Npeaks + 2)
      {
        printf("OH MY DEAR, TASK %d FOUND TOO MANY GROUPS AT z=%f, STEP %d OF %d, THIS SHOULD NOT HAPPEN!\n", ThisTask, frag[iz].Fmax - 1.0, this_z, nstep);
        return 1;
      }

      /* sets the properties of a one-particle group */
      groups[ngroups].t_peak = frag[iz].Fmax;
      groups[ngroups].t_appear = -1;
      groups[ngroups].t_merge = -1;
      /* merged_with and mass_at_merger are assigned only when the group
         actually merges (merge_groups); groups[] is carved out of the
         fragmentation arena and is not zeroed, so without these two lines a
         group that never merges carries stale memory into write_histories(). */
      groups[ngroups].merged_with = -1;
      groups[ngroups].mass_at_merger = 0;
      groups[ngroups].Pos[0] = ibox + SHIFT;
      groups[ngroups].Pos[1] = jbox + SHIFT;
      groups[ngroups].Pos[2] = kbox + SHIFT;
      groups[ngroups].Vel[0] = frag[iz].Vel[0];
      groups[ngroups].Vel[1] = frag[iz].Vel[1];
      groups[ngroups].Vel[2] = frag[iz].Vel[2];
#ifdef TWO_LPT
      groups[ngroups].Vel_2LPT[0] = frag[iz].Vel_2LPT[0];
      groups[ngroups].Vel_2LPT[1] = frag[iz].Vel_2LPT[1];
      groups[ngroups].Vel_2LPT[2] = frag[iz].Vel_2LPT[2];
#ifdef THREE_LPT
      groups[ngroups].Vel_3LPT_1[0] = frag[iz].Vel_3LPT_1[0];
      groups[ngroups].Vel_3LPT_1[1] = frag[iz].Vel_3LPT_1[1];
      groups[ngroups].Vel_3LPT_1[2] = frag[iz].Vel_3LPT_1[2];
      groups[ngroups].Vel_3LPT_2[0] = frag[iz].Vel_3LPT_2[0];
      groups[ngroups].Vel_3LPT_2[1] = frag[iz].Vel_3LPT_2[1];
      groups[ngroups].Vel_3LPT_2[2] = frag[iz].Vel_3LPT_2[2];
#endif
#endif
#ifdef RECOMPUTE_DISPLACEMENTS
      groups[ngroups].Vel_prev[0] = frag[iz].Vel_prev[0];
      groups[ngroups].Vel_prev[1] = frag[iz].Vel_prev[1];
      groups[ngroups].Vel_prev[2] = frag[iz].Vel_prev[2];
#ifdef TWO_LPT
      groups[ngroups].Vel_2LPT_prev[0] = frag[iz].Vel_2LPT_prev[0];
      groups[ngroups].Vel_2LPT_prev[1] = frag[iz].Vel_2LPT_prev[1];
      groups[ngroups].Vel_2LPT_prev[2] = frag[iz].Vel_2LPT_prev[2];
#ifdef THREE_LPT
      groups[ngroups].Vel_3LPT_1_prev[0] = frag[iz].Vel_3LPT_1_prev[0];
      groups[ngroups].Vel_3LPT_1_prev[1] = frag[iz].Vel_3LPT_1_prev[1];
      groups[ngroups].Vel_3LPT_1_prev[2] = frag[iz].Vel_3LPT_1_prev[2];
      groups[ngroups].Vel_3LPT_2_prev[0] = frag[iz].Vel_3LPT_2_prev[0];
      groups[ngroups].Vel_3LPT_2_prev[1] = frag[iz].Vel_3LPT_2_prev[1];
      groups[ngroups].Vel_3LPT_2_prev[2] = frag[iz].Vel_3LPT_2_prev[2];
#endif
#endif
#endif
      groups[ngroups].Mass = 1;
      groups[ngroups].name = particle_name;
      groups[ngroups].good = good_particle;
      groups[ngroups].point = iz;
      groups[ngroups].bottom = iz;
      groups[ngroups].ll = ngroups;
      groups[ngroups].halo_app = ngroups;
#ifdef PLC
      if (frag[iz].Fmax > plc.Fstart)
        groups[ngroups].Flast = plc.Fstart;
      else
        groups[ngroups].Flast = frag[iz].Fmax;
#endif

      group_ID[iz] = ngroups;
      linking_list[iz] = iz;
      if (params.MinHaloMass == 1)
      {
        groups[ngroups].t_appear = frag[iz].Fmax;
#ifdef SNAPSHOT
        frag[iz].zacc = frag[iz].Fmax - 1;
#endif
      }
    }
    else if (neigrp == 1)
    {

      /**********************************************************************
                                SECOND CASE: 1 GROUP
       **********************************************************************/

      /* if the points touches only one group, check whether to accrete the point on it */

      condition_for_accretion(1, ibox, jbox, kbox, iz, frag[iz].Fmax, neigh[0], &d2, &r2);

      if (d2 < r2)
      {

        /*********************
          accretion on a group!
        *********************/

        if (good_particle)
          counters[7]++;
        accrflag = 1;
        to_group = neigh[0];
#ifdef FRAG_INSTRUMENT
        /* record locality BEFORE accretion mutates the group mass/centroid */
        fragi_record_accretion(to_group, ibox, jbox, kbox, iz, frag[iz].Fmax);
#endif
        accretion(to_group, ibox, jbox, kbox, iz, frag[iz].Fmax);
#ifdef FRAG_INSTRUMENT
        fragi_outcome = FRAGI_ACCRETE;
#endif
      }
      else
      {
        /*********
         filament!
         *********/

        if (good_particle)
          counters[12]++;
        groups[FILAMENT].Mass++;
        group_ID[iz] = FILAMENT;
        linking_list[iz] = iz;
#ifdef FRAG_INSTRUMENT
        fragi_outcome = FRAGI_FILAMENT;
        fragi_ctr.n_linking_ops++;
#endif
      }
    }
    else if (neigrp > 1)
    {
      /**********************************************************************
                               THIRD CASE: >1 GROUP
       **********************************************************************/

      /* In this case the point touches more than one group */

      /*********************
       accretion on a group?
       *********************/

      best_ratio = pow(10. * subbox.Lgwbl[_x_], 2.0);
      accgrp = -1;
      for (ig1 = 0; ig1 < neigrp; ig1++)
      {
        condition_for_accretion(2, ibox, jbox, kbox, iz, frag[iz].Fmax, neigh[ig1], &d2, &r2);
        ratio = d2 / r2;
        if (ratio < 1.0 && ratio < best_ratio)
        {
          best_ratio = ratio;
          accgrp = ig1;
        }
      }

      if (accgrp >= 0)
      {
        if (good_particle)
        {
          counters[7]++;
          counters[8]++;
        }
        accrflag = 1;
        to_group = neigh[accgrp];
#ifdef FRAG_INSTRUMENT
        fragi_record_accretion(neigh[accgrp], ibox, jbox, kbox, iz, frag[iz].Fmax);
#endif
        accretion(neigh[accgrp], ibox, jbox, kbox, iz, frag[iz].Fmax);
#ifdef FRAG_INSTRUMENT
        fragi_outcome = FRAGI_ACCRETE;
#endif
      }

      /* Then checks by pairs whether the groups must be merged together */

      nmerge = 0;
      for (ig1 = 0; ig1 < neigrp; ig1++)
        for (ig2 = 0; ig2 < ig1; ig2++)
        {
          merge[ig1][ig2] = 0;
          condition_for_merging(frag[iz].Fmax, neigh[ig1], neigh[ig2], &merge_flag);
          if (merge_flag)
          {
            merge[ig1][ig2] = 1;
            nmerge++;
          }
        }

      /******************
       merging of groups!
       ******************/

      /* The group number of the largest group is preserved */

      if (nmerge > 0)
      {
#ifdef FRAG_INSTRUMENT
        fragi_outcome = FRAGI_MERGE;
#endif
        for (ig1 = 0; ig1 < neigrp; ig1++)
          for (ig2 = 0; ig2 < ig1; ig2++)
            if (merge[ig1][ig2] == 1 && neigh[ig1] != neigh[ig2])
            {
              if (good_particle)
                counters[10]++;
              if (groups[neigh[ig1]].Mass > groups[neigh[ig2]].Mass)
              {
#ifdef FRAG_INSTRUMENT
                /* record locality BEFORE merge_groups mutates the progenitors */
                fragi_record_merge(neigh[ig1], neigh[ig2], frag[iz].Fmax);
#endif
                merge_groups(neigh[ig1], neigh[ig2], frag[iz].Fmax);
                large = neigh[ig1];
                small = neigh[ig2];
              }
              else
              {
#ifdef FRAG_INSTRUMENT
                fragi_record_merge(neigh[ig2], neigh[ig1], frag[iz].Fmax);
#endif
                merge_groups(neigh[ig2], neigh[ig1], frag[iz].Fmax);
                small = neigh[ig1];
                large = neigh[ig2];
              }
              if (to_group == small)
                to_group = large;
              for (ig3 = 0; ig3 < neigrp; ig3++)
                if (neigh[ig3] == small)
                  neigh[ig3] = large;

              if (groups[large].Mass < 5 * groups[small].Mass && good_particle)
                counters[11]++;
            }
      }

      /* If relevant, it tries again to accrete the particle */

      if (accgrp == -1)
      {
        clean_list(neigh);

        /* Number of neighbouring groups */
        for (nn = neigrp = 0; nn < NV; nn++)
          if (neigh[nn] > FILAMENT)
            neigrp++;

        best_ratio = pow(10. * subbox.Lgwbl[_x_], 2.0);
        accgrp = -1;
        for (ig1 = 0; ig1 < neigrp; ig1++)
        {
          condition_for_accretion(3, ibox, jbox, kbox, iz, frag[iz].Fmax, neigh[ig1], &d2, &r2);
          ratio = d2 / r2;
          if (ratio < best_ratio)
          {
            best_ratio = ratio;
            accgrp = ig1;
          }
        }

        if (best_ratio < 1)
        {
          if (good_particle)
          {
            counters[7]++;
            counters[9]++;
          }
          accrflag = 1;
          to_group = neigh[accgrp];
          accretion(neigh[accgrp], ibox, jbox, kbox, iz, frag[iz].Fmax);
#ifdef FRAG_INSTRUMENT
          if (fragi_outcome != FRAGI_MERGE)
            fragi_outcome = FRAGI_ACCRETE;
#endif
        }
        else
        {
          /* If the point has not been accreted at all: */

          /*********
           filament!
           *********/

          if (good_particle)
            counters[12]++;
          groups[FILAMENT].Mass++;
          group_ID[iz] = FILAMENT;
          linking_list[iz] = iz;
#ifdef FRAG_INSTRUMENT
          fragi_ctr.n_linking_ops++;
          if (fragi_outcome != FRAGI_MERGE)
            fragi_outcome = FRAGI_FILAMENT;
#endif
        }
      }
    }
    else
    {
      /**********************************************************************
                                     FOURTH CASE: FILAMENTS
      **********************************************************************/
      if (good_particle)
        counters[12]++;
      groups[FILAMENT].Mass++;
      group_ID[iz] = FILAMENT;
      linking_list[iz] = iz;
#ifdef FRAG_INSTRUMENT
      fragi_outcome = FRAGI_FILAMENT;
      fragi_ctr.n_linking_ops++;
#endif

      /****************/
      /* end of cases */
      /****************/
    }

    /* If the particle was accreted somewhere, checks whether to
       accrete to the same halo all the neighbouring filaments;
       first it checks conditions for all filament particles, then
       it accretes those that should */

    if (accrflag && nf && !skip)
    {
      /* loop on filament particles */
      for (ifil = 0; ifil < nf; ifil++)
      {
        condition_for_accretion(4, fil_list[ifil][0], fil_list[ifil][1], fil_list[ifil][2],
                                fil_list[ifil][3], frag[iz].Fmax, to_group, &d2, &r2);
        /* tags filaments that should be accreted (the condition
     should be checked without changing the halo) */
        if (d2 < r2)
          fil_list[ifil][3] *= -1;
      }
      /* accrete all filament particles */
      for (ifil = 0; ifil < nf; ifil++)
        if (fil_list[ifil][3] < 0)
        {
          fil_list[ifil][3] *= -1;
          accretion(to_group, fil_list[ifil][0], fil_list[ifil][1],
                    fil_list[ifil][2], fil_list[ifil][3], frag[iz].Fmax);

          groups[FILAMENT].Mass--;

          if (fil_list[ifil][0] >= subbox.safe[_x_] &&
              fil_list[ifil][0] < subbox.Lgwbl[_x_] - subbox.safe[_x_] &&
              fil_list[ifil][1] >= subbox.safe[_y_] &&
              fil_list[ifil][1] < subbox.Lgwbl[_y_] - subbox.safe[_y_] &&
              fil_list[ifil][2] >= subbox.safe[_z_] &&
              fil_list[ifil][2] < subbox.Lgwbl[_z_] - subbox.safe[_z_])
          {
            counters[7]++;
            counters[13]++;
            counters[12]--;
          }
        }
    }

#ifdef FRAG_INSTRUMENT
    /* Record the footprint of this particle (Metric A & B). neigh[] holds the
       final neighbour-group ids (post-merge remap); group_ID[iz] is the group
       the particle ended up in (new peak / accretion target / FILAMENT). */
    fragi_record_particle((float)frag[iz].Fmax, (int)iz, ibox, jbox, kbox,
                          fragi_outcome, good_particle,
                          neigh, neigrp, group_ID[iz]);
#endif

#ifdef PLC
    /* if this is the end of the cycle for PLC, perform a last check
 on all halos to see if some has passed through the PLC in
 the meantime */
    /* Note: this part is largely a replication of the PLC code above */
    if (plc.Fstart > 0 && !last_check_done &&
        (this_z == nstep - 1 || frag[iz].Fmax < plc.Fstop))
    {
      /* PLC region 3: final check on all groups + final catalog write.
         plc_io_in_region collects the two write_PLC() calls of this region so
         that the final group scan can be reported net of its I/O. */
      plc_t0 = MPI_Wtime();
      plc_io_in_region = 0.0;

      /* first write to disc what you have */
      plc_tsub = MPI_Wtime();
      if (write_PLC(0))
        return 1;
      plc_io_in_region += MPI_Wtime() - plc_tsub;
      plc.Nstored = 0;

      /* PBCs are switched off for this check */
      storex = subbox.pbc[_x_];
      storey = subbox.pbc[_y_];
      storez = subbox.pbc[_z_];
      subbox.pbc[_x_] = subbox.pbc[_y_] = subbox.pbc[_z_] = 0;

      last_check_done = 1;
      /* the check is performed on ALL groups */
      for (ig1 = FILAMENT + 1; ig1 <= ngroups; ig1++)
      {
        /* is the group alive, good and massive enough? */
        if (groups[ig1].point >= 0 && groups[ig1].good &&
            groups[ig1].Mass >= params.MinHaloMass)
        {
          thisgroup = ig1;

          /* loop on replications */
          /* this loop may be threaded or ported to GPUs,
             though it's relatively fast */
          for (irep = 0; irep < plc.Nreplications; irep++)
            /* checks that the redshift falls in the
               range of the replication */
            if (groups[ig1].Flast > plc.repls[irep].F2)
            {
              replicate[0] = plc.repls[irep].i;
              replicate[1] = plc.repls[irep].j;
              replicate[2] = plc.repls[irep].k;
              /* this computes the difference between the
                 group distance from the observer and its
                 comoving distance at that z */
              bb = condition_PLC(plc.Fstop);

              /* in this unlikely case we catch the group
just on the PLC */
              if (bb == 0.0)
              {
                if (store_PLC(plc.Fstop))
                  return 1;
              }
              else if (bb > 0.)
              {
                /* if it is outside the PLC then check
                   whether it has just passed since
                   last check */
                aa = condition_PLC(groups[ig1].Flast);
                if (aa < 0.0)
                {
                  /* in this case the group has passed
through the PLC since last time */
                  if ((Fplc = find_brent(groups[ig1].Flast, plc.Fstop)) == -99.0)
                    return 1;
                  if (store_PLC(Fplc))
                    return 1;
                }
              }
            }
        }
      }

      /* restoring PBCs */
      subbox.pbc[_x_] = storex;
      subbox.pbc[_y_] = storey;
      subbox.pbc[_z_] = storez;

      if (!ThisTask)
        printf("[%s] PLC: Last check on groups done, Task 0 stored %d halos (max:%d)\n",
               fdate(), plc.Nstored, plc.Nmax);

      plc_tsub = MPI_Wtime();
      if (write_PLC(1))
        return 1;
      plc_io_in_region += MPI_Wtime() - plc_tsub;

      plc_tsub = MPI_Wtime() - plc_t0;
      cputime.plc += plc_tsub;
      cputime.plc_io += plc_io_in_region;
      cputime.plc_final += plc_tsub - plc_io_in_region;

      /* Wall-clock span of the PLC-active part of the loop.  This is NOT the
         PLC cost (that is cputime.plc): it also contains all the accretion and
         merging work done while the light cone was being reconstructed.  It is
         reported separately because it tells how much of the loop runs in the
         low-z regime where the PLC is switched on. */
      if (plc_span_start > 0.0)
        cputime.plc_span = MPI_Wtime() - plc_span_start;
    }
#endif

    /************************************************************************
                                CLOSING THE CYCLE
     ************************************************************************/

    /* prints the fraction of steps done.  Only meaningful for nstep >= 20: the
       minimum of 1 forced on nstep_p above keeps the modulo from dividing by
       zero, but it would then print this_z*5 as a percentage, which runs well
       past 100.  Nothing to print rather than nonsense. */
    if (!ThisTask && FRAG_ISUB == 0 && nstep >= 20 && !(this_z % nstep_p))
      printf("[%s] *** %3d%% done, F = %6.2f,  z = %6.2f\n", fdate(),
             this_z / (nstep_p) * 5, frag[iz].Fmax,
             frag[iz].Fmax - 1.0);

    /* Write output if relevant -- but NOT here any more.
       The write is collective across ranks (MPI_Barrier, write_catalog,
       compute_mf, write_histories), and the catalog of output i must contain
       the halos of ALL the sub-boxes of the rank.  The sub-boxes are walked
       one after the other, so at this point the others have not reached this
       redshift yet: writing here would write output i from sub-box 0 before
       sub-box 1 has started.  So this block only ADVANCES iout, records why
       it is handing control back, and returns; the caller walks every
       sub-box, then writes once what they all agree is due.  See
       frag_write_due_outputs() in fragment.c.

       The arithmetic below is a faithful copy of the while cycle that used to
       be here, whose original comment is worth keeping: it was a cycle
       because several outputs can be requested between two consecutive
       collapse times, and an empty or duplicated catalog is better than a
       missing one.  So:
         - at the LAST particle iout advanced exactly ONCE, because the cycle
           condition was unconditionally true there and the body ended with
           `if (this_z == nstep - 1) break;`
         - anywhere else, once per crossed output threshold.
       The `iout < outputs.n` guard is new: the old condition would have read
       outputs.F[outputs.n], one past the end, if it ever ran out of outputs
       while still walking.  On the production path it cannot, because the
       walk stops at the last particle. */
    if (this_z == nstep - 1)
    {
      iout++;
      pause_reason |= BG_PAUSE_OUTPUT | BG_PAUSE_DONE;
      /* The walk is over.  The original code left last_z untouched here
         (it is assigned only at the pause below), which is precisely why a
         sub-box that exhausts BEFORE the last segment has no reference
         behaviour to reproduce: the next call would re-walk from a stale
         cursor.  Setting it to nstep makes a stray re-entry a no-op, and
         fragment.c refuses the configuration instead of pretending it works. */
      last_z = nstep;
    }
    else
    {
      while (iout < outputs.n && frag[iz].Fmax < outputs.F[iout])
      {
        iout++;
        pause_reason |= BG_PAUSE_OUTPUT;
      }
      if (frag[iz].Fmax < zstop + 1.0)
        pause_reason |= BG_PAUSE_SEGMENT;
    }

    if (pause_reason & BG_PAUSE_DONE)
    {
#ifdef FRAG_INSTRUMENT
      /* accumulate the wall time spent in this loop entry */
      fragi_ctr.t_total_ns += fragi_now_ns() - fragi_t_loop_start;
#endif
      return 0;
    }

    if (pause_reason)
    {
#ifdef SNAPSHOT
      /* Keep frag[].group_ID in sync with current group_ID before pausing.
         We store the internal group index (group_ID[iz]) here so downstream
         users (e.g. mass maps) can reliably test membership via >FILAMENT. */
      groups[0].name = 0;
      groups[FILAMENT].name = FILAMENT;
      for (int iz2 = 0; iz2 < subbox.Nstored; iz2++)
        frag[iz2].group_ID = group_ID[iz2];
#endif

#ifdef MASS_MAPS_MATCH_DIAG
      /* Diagnostic: check consistency between zacc and group_ID at pause */
      {
        unsigned long long loc_tot = (unsigned long long)subbox.Nstored;
        unsigned long long loc_zacc = 0ULL;
        unsigned long long loc_in_halo = 0ULL;
        unsigned long long loc_zacc_and_halo = 0ULL;
        unsigned long long loc_zacc_no_group = 0ULL;
        unsigned long long loc_zacc_bad_group = 0ULL;
        unsigned long long loc_zacc_lowmass = 0ULL;

        for (int iz2 = 0; iz2 < subbox.Nstored; iz2++)
        {
          int g = group_ID[iz2];
          int in_halo = (g > FILAMENT && g <= ngroups && groups[g].point >= 0);
          int has_zacc = (frag[iz2].zacc > (PRODFLOAT)-0.5);
          int good = (in_halo && groups[g].good);
          int massive = (good && groups[g].Mass >= params.MinHaloMass);

          if (in_halo)
            loc_in_halo++;
          if (has_zacc)
            loc_zacc++;
          if (has_zacc && in_halo)
            loc_zacc_and_halo++;
          if (has_zacc && !in_halo)
            loc_zacc_no_group++;
          if (has_zacc && in_halo && !good)
            loc_zacc_bad_group++;
          if (has_zacc && in_halo && !massive)
            loc_zacc_lowmass++;
        }

        unsigned long long gl_tot = 0ULL, gl_zacc = 0ULL, gl_in_halo = 0ULL;
        unsigned long long gl_zacc_and_halo = 0ULL, gl_zacc_no_group = 0ULL;
        unsigned long long gl_zacc_bad_group = 0ULL, gl_zacc_lowmass = 0ULL;

        MPI_Reduce(&loc_tot, &gl_tot, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&loc_zacc, &gl_zacc, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&loc_in_halo, &gl_in_halo, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&loc_zacc_and_halo, &gl_zacc_and_halo, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&loc_zacc_no_group, &gl_zacc_no_group, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&loc_zacc_bad_group, &gl_zacc_bad_group, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&loc_zacc_lowmass, &gl_zacc_lowmass, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

        if (!ThisTask && gl_tot > 0ULL)
        {
          double f_in_halo = (double)gl_in_halo / (double)gl_tot;
          double f_zacc = (double)gl_zacc / (double)gl_tot;
          double f_zacc_and_halo = (double)gl_zacc_and_halo / (double)gl_tot;
          double f_zacc_no_group = (double)gl_zacc_no_group / (double)gl_tot;
          double f_zacc_bad_group = (double)gl_zacc_bad_group / (double)gl_tot;
          double f_zacc_lowmass = (double)gl_zacc_lowmass / (double)gl_tot;
          printf("[%s] FRAG_DIAG(pause): frac(in_halo)=%.3f frac(zacc_set)=%.3f frac(zacc&halo)=%.3f frac(zacc_no_groupID)=%.3f frac(zacc_bad_group)=%.3f frac(zacc_lowmass)=%.3f\n",
                 fdate(),
                 f_in_halo, f_zacc, f_zacc_and_halo,
                 f_zacc_no_group, f_zacc_bad_group, f_zacc_lowmass);
        }
      }
#endif

      /* "Pausing fragmentation process" is printed by the caller, AFTER the
         outputs that fell due here have been written.  That is where the
         original printed it -- the write was above, inside this same loop --
         and keeping the order is what makes the run log of a T=1 run
         comparable line by line with a pre-step-2 one. */
      last_z = this_z + 1;
#ifdef FRAG_INSTRUMENT
      /* accumulate the wall time spent in this (paused) loop entry */
      fragi_ctr.t_total_ns += fragi_now_ns() - fragi_t_loop_start;
#endif
      return 0;
    }

    /************************************************************************
                        END OF DO-CYCLE ON COLLAPSED POINTS
     ************************************************************************/
  }

  /* The walk ended without passing through the last particle.  That can only
     happen when there is nothing to walk -- an empty sub-box (nstep == 0), or
     a stray re-entry with the cursor already at the end.  Report DONE so the
     caller stops calling this sub-box.

     NOTE: the tail of this function -- the event counters, their reduce across
     the ranks, the final statistics and the teardown -- is now
     build_groups_finalize(), which fragment.c calls AFTER the last output has
     been written.  That is the order the original had, because the last write
     happened INSIDE the loop above, at this_z == nstep - 1, so the statistics
     came after it. */
  pause_reason |= BG_PAUSE_DONE;
  last_z = nstep;
#ifdef FRAG_INSTRUMENT
  fragi_ctr.t_total_ns += fragi_now_ns() - fragi_t_loop_start;
#endif

  /* Bye! */

  return 0;
}

/* end of build_groups(): the per-sub-box state aliases must not leak into the
   rest of the file (quick_build_groups has its own local nstep/nstep_p). */
#undef iout
#undef nstep
#undef nstep_p
#undef last_z
#undef counters
#undef started
#undef pause_reason
#ifdef PLC
#undef plc_started
#undef last_check_done
#undef NextF_PLC
#undef DeltaF_PLC
#undef plc_span_start
#endif

/* ---------------------------------------------------------------------------
   build_groups_finalize() -- the tail of build_groups(), as a function of its
   own since step 2.  Three reasons, in order of weight:

     1. it must run AFTER the last output has been written, and the write now
        lives in the caller.  Not cosmetic: under FRAG_INSTRUMENT the write
        scans the footprint buffer (fragi_scan_final_halos) that the teardown
        below frees, and FRAG_INSTRUMENT is on in the default build;
     2. the MPI_Reduce is collective.  While it sat inside build_groups it
        fired when a sub-box exhausted its walk -- T times per rank, at points
        the ranks have no reason to agree on.  Here it fires once per rank, on
        the sum over the arenas, which is the value R*T pure-MPI ranks report;
     3. the statistics describe the rank, not a sub-box.  Printed per sub-box
        they would say T different things, none of them the total.

   Called once per rank, after the final write; it walks the arenas itself.
   The order of the visible effects is the original one: counters, reduce,
   statistics, then the per-sub-box teardown, then the rank-level teardown.
   --------------------------------------------------------------------------- */
int build_groups_finalize(void)
{
  unsigned long long my_counters[NCOUNTERS], all_counters[NCOUNTERS];
  int iz;

  for (int i1 = 0; i1 < NCOUNTERS; i1++)
    my_counters[i1] = 0;

  for (int isub = 0; isub < FRAG_NSUB; isub++)
  {
    bg_state_data *S;
    int ig1;

    FRAG_BIND(isub);
    S = BG_STATE();

    /* Counters.  counters[14] is the number of good halos, counted here and
       not in the loop because a halo can turn good at any accretion. */
    for (ig1 = FILAMENT + 1; ig1 <= ngroups; ig1++)
      if (groups[ig1].point >= 0 && groups[ig1].good)
        S->counters[14]++;

    for (int i1 = 0; i1 < NCOUNTERS; i1++)
      my_counters[i1] += S->counters[i1];

    FRAG_SAVE(isub);
  }

  MPI_Reduce(my_counters, all_counters, NCOUNTERS, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

  /* statistics */
  if (!ThisTask)
  {
    printf("Total number of peaks:                 %Lu\n", all_counters[0]);
    printf("Total number of good halos:            %Lu\n", all_counters[14]);
    printf("Particles with N neighbouring groups:  %Lu %Lu %Lu %Lu %Lu %Lu\n",
           all_counters[1], all_counters[2], all_counters[3],
           all_counters[4], all_counters[5], all_counters[6]);
    printf("Total number of accretion events:      %Lu\n", all_counters[7]);
    printf("Accretion before evaluating merger:    %Lu\n", all_counters[8]);
    printf("Accretion after evaluating merger:     %Lu\n", all_counters[9]);
    printf("Accretion of filament particles:       %Lu\n", all_counters[13]);
    printf("\n");
    printf("Global stats at the final redshift:\n");
    printf("Total number of merger events:         %Lu\n", all_counters[10]);
    printf("Total number of major merger events:   %Lu\n", all_counters[11]);
    printf("Final number of filament particles:    %Lu\n", all_counters[12]);
    printf("Final number of particles in halos:    %Lu\n", all_counters[0] + all_counters[7]);
    printf("Total number of collapsed particles:   %Lu\n", all_counters[0] + all_counters[7] + all_counters[12]);
    printf("Total number of uncollapsed particles: %Lu\n", MyGrids[0].Ntotal - all_counters[0] - all_counters[7] - all_counters[12]);
    printf("\n");
  }

  /* The rest of the teardown is per sub-box. */
  for (int isub = 0; isub < FRAG_NSUB; isub++)
  {
    FRAG_BIND(isub);
    (void)iz;

#ifdef MASS_MAPS_MATCH_DIAG
    /* Final diagnostic: zacc vs group_ID consistency at end of fragmentation */
    {
      unsigned long long loc_tot = (unsigned long long)subbox.Nstored;
      unsigned long long loc_zacc = 0ULL;
      unsigned long long loc_in_halo = 0ULL;
      unsigned long long loc_zacc_and_halo = 0ULL;
      unsigned long long loc_zacc_no_group = 0ULL;
      unsigned long long loc_zacc_bad_group = 0ULL;
      unsigned long long loc_zacc_lowmass = 0ULL;

      for (iz = 0; iz < subbox.Nstored; iz++)
      {
        int g = group_ID[iz];
        int in_halo = (g > FILAMENT && g <= ngroups && groups[g].point >= 0);
        int has_zacc = (frag[iz].zacc > (PRODFLOAT)-0.5);
        int good = (in_halo && groups[g].good);
        int massive = (good && groups[g].Mass >= params.MinHaloMass);

        if (in_halo)
          loc_in_halo++;
        if (has_zacc)
          loc_zacc++;
        if (has_zacc && in_halo)
          loc_zacc_and_halo++;
        if (has_zacc && !in_halo)
          loc_zacc_no_group++;
        if (has_zacc && in_halo && !good)
          loc_zacc_bad_group++;
        if (has_zacc && in_halo && !massive)
          loc_zacc_lowmass++;
      }

      unsigned long long gl_tot = 0ULL, gl_zacc = 0ULL, gl_in_halo = 0ULL;
      unsigned long long gl_zacc_and_halo = 0ULL, gl_zacc_no_group = 0ULL;
      unsigned long long gl_zacc_bad_group = 0ULL, gl_zacc_lowmass = 0ULL;

      MPI_Reduce(&loc_tot, &gl_tot, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
      MPI_Reduce(&loc_zacc, &gl_zacc, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
      MPI_Reduce(&loc_in_halo, &gl_in_halo, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
      MPI_Reduce(&loc_zacc_and_halo, &gl_zacc_and_halo, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
      MPI_Reduce(&loc_zacc_no_group, &gl_zacc_no_group, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
      MPI_Reduce(&loc_zacc_bad_group, &gl_zacc_bad_group, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
      MPI_Reduce(&loc_zacc_lowmass, &gl_zacc_lowmass, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

      if (!ThisTask && gl_tot > 0ULL)
      {
        double f_in_halo = (double)gl_in_halo / (double)gl_tot;
        double f_zacc = (double)gl_zacc / (double)gl_tot;
        double f_zacc_and_halo = (double)gl_zacc_and_halo / (double)gl_tot;
        double f_zacc_no_group = (double)gl_zacc_no_group / (double)gl_tot;
        double f_zacc_bad_group = (double)gl_zacc_bad_group / (double)gl_tot;
        double f_zacc_lowmass = (double)gl_zacc_lowmass / (double)gl_tot;
        printf("[%s] FRAG_DIAG(final): frac(in_halo)=%.3f frac(zacc_set)=%.3f frac(zacc&halo)=%.3f frac(zacc_no_groupID)=%.3f frac(zacc_bad_group)=%.3f frac(zacc_lowmass)=%.3f\n",
               fdate(),
               f_in_halo, f_zacc, f_zacc_and_halo,
               f_zacc_no_group, f_zacc_bad_group, f_zacc_lowmass);
      }
    }
#endif

#ifdef SNAPSHOT
    /* Saving group_ID in the frag structure for the snapshot.
       As above, we store the internal group index so that products[].group_ID
       represents halo membership consistently (group_ID>FILAMENT). */
    groups[0].name = 0;
    groups[FILAMENT].name = FILAMENT;
    for (iz = 0; iz < subbox.Nstored; iz++)
      frag[iz].group_ID = group_ID[iz];
#endif



#ifdef FRAG_PRECOMPUTE_WEIGHTS
    /* This segment is fully processed (this point is NOT reached on a PLC
       pause/resume, where we return earlier and keep the cache live); release
       the weight cache.  The next segment rebuilds it. */
    frag_precompute_weights_free();
#endif

    FRAG_SAVE(isub);
  }

#ifdef PLC

  /* close the root solver */
  gsl_root_fsolver_free(solver);

#endif

#ifdef FRAG_INSTRUMENT
  /* the loop time was accumulated by build_groups on its way out; here the
     report is written and the footprint buffer released */
  fragi_report();
  fragi_free();
#endif

  return 0;
}

void clean_list(int *arr)
{
  /* this function removes replications in the neighbour list and
     moves all non-empty values at the beginning */
  int i, j, a, done;

  for (j = 1; j < NV; j++)
  {
    for (i = j - 1; i >= 0; i--)
      if (arr[i] == arr[j])
        arr[j] = 0;

    a = arr[j];
    done = 0;

    for (i = j - 1; i >= 0; i--)
    {
      if (arr[i] > 0)
      {
        done = 1;
        break;
      }
      arr[i + 1] = arr[i];
    }

    if (!done)
      i = -1;
    arr[i + 1] = a;
  }
}

#define RMS0 1.0

PRODFLOAT virial(int mass, PRODFLOAT F, int flag)
{
  /* This function is at the root of the decision of whether particles
     should be accreted and halos should be merged. For a group of a
     given mass (in number of particles) it returns the SQUARE of its
     "virial radius", that is the capture radius for accretion and
     merging events.
     flag=1 for accretion, flag=1 for merging.
  */

  PRODFLOAT r2, rlag, sigmaD;

#ifdef FRAG_INSTRUMENT
  fragi_ctr.n_virial++;
#endif

  /* the Lagrangian radius in grid units is just the cubic root of the
  halo mass */
  rlag = pow((double)mass, 0.333333333333333);
  int S = Smoothing.Nsmooth - 1;
  /* this is the linear density rms on the grid */
  sigmaD = sqrt(Smoothing.TrueVariance[S]) *
#ifdef SCALE_DEPENDENT
           GrowingMode((double)F - 1., Smoothing.k_GM_dens[S]); //  ATTENZIONE, QUESTO NON E` DEL TUTTO CORRETTO IN MG
#else
           GrowingMode((double)F - 1., params.k_for_GM);
#endif
  if (!flag)
    /*  merging */
    r2 = pow(f_m * pow(rlag, espo) * (sigmaD > sigmaD0 ? 1.0 + (sigmaD - sigmaD0) * f_rm : 1.0), 2.0) + pow(f_200 * rlag, 2.0);
  else
    /* accretion */
    r2 = pow(f_a * pow(rlag, espo) * (sigmaD > sigmaD0 ? 1.0 + (sigmaD - sigmaD0) * f_ra : 1.0), 2.0) + pow(f_200 * rlag, 2.0);

  /*-----------------MODIFIED GRAVITY WITH f(R)-----------------*/

  // DEVO CAPIRE COS'E` QUESTO CODICE QUI SOTTO!!!

#ifdef SALTALA
  // FILE *output_file_rlag = fopen("output_rlag_values.txt", "w");
  int interpolation_Done = 0;

  for (int iradius = 0; iradius <= S; iradius++)
  {
    if (rlag * params.InterPartDist >= Smoothing.Radius[iradius])
    {

      // Check if interpolation has already been done for this rlag
      if (interpolation_Done == 0)
      {

        // Perform reverse linear interpolation to find the k value
        // printf("your rlag is smaller than this smoothing radius: %.6f\n", Smoothing.Radius[iradius - 1]);
        double r_lower = Smoothing.Radius[iradius];
        double r_upper = Smoothing.Radius[iradius - 1];
        double k_lower = Smoothing.k_GM_dens[iradius];
        double k_upper = Smoothing.k_GM_dens[iradius - 1];

        // Reverse linear interpolation formula
        // Risultato identico all'interpolazione lineare di GSL. Si potrebbe usare per l'interpolazione nei tempi di collasso? Così si può portare su GPU senza GSL !
        // double k_interpolated = k_lower + (k_upper - k_lower) * ((rlag * params.InterPartDist - r_lower) / (r_upper - r_lower));

        // Define arrays for r and k values
        double r_values[2] = {r_lower, r_upper};
        double k_values[2] = {k_lower, k_upper};

        // Perform linear interpolation using GSL
        gsl_interp *interp = gsl_interp_alloc(gsl_interp_linear, 2);
        gsl_interp_init(interp, r_values, k_values, 2);

        double r_value = rlag * params.InterPartDist;
        double k_interpolated = gsl_interp_eval(interp, r_values, k_values, r_value, NULL);

        // Print data to the terminal for debugging in an organized layout
        // printf("rlag: %.6f\t r_lower: %.6f\t r_upper: %.6f\t k_lower: %.6f\t k_upper: %.6f\t k_interpolated: %.6f\n",
        // rlag * params.InterPartDist, r_lower, r_upper, k_lower, k_upper, k_interpolated);
        // printf("\n");
        //  Set the flag to indicate that interpolation has been done for this rlag
        interpolation_Done = 1;
        // gsl_interp_free(interp);
      }
    }
  }

  // fclose(output_file_rlag);

#endif

  return r2;
}

/* ACCRETION AND MERGING */

void merge_groups(int grp1, int grp2, PRODFLOAT time)
{
  /* Merges grp2 into grp1 */

  int i1;

#ifdef FRAG_INSTRUMENT
  fragi_ctr.n_merge++;
  fragi_ctr.n_linking_ops++; /* a merge splices two linking lists */
  uint64_t fragi_mt0 = fragi_now_ns();
#endif

#ifdef SNAPSHOT
  /* updates zacc of particles in case one of the halos (or both)
     was below the MinHaloMass threshold but the merged halo is above
     the threshold */
  if ((groups[grp1].t_appear == -1 || groups[grp2].t_appear == -1) &&
      (groups[grp1].Mass + groups[grp2].Mass >= params.MinHaloMass))
  {
    if (groups[grp1].t_appear == -1)
    {
      i1 = groups[grp1].point;
      while (linking_list[i1] != groups[grp1].point)
      {
        frag[i1].zacc = time - 1.0;
        i1 = linking_list[i1];
      }
      frag[i1].zacc = time - 1.0;
    }

    if (groups[grp2].t_appear == -1)
    {
      i1 = groups[grp2].point;
      while (linking_list[i1] != groups[grp2].point)
      {
        frag[i1].zacc = time - 1.0;
        i1 = linking_list[i1];
      }
      frag[i1].zacc = time - 1.0;
    }
  }

  /* If the surviving halo is bad but the secondary progenitor was good,
     clear any existing zacc for particles that belonged to that good
     progenitor so their mass is not removed from the mass maps. */
  /*
  if (!groups[grp1].good && groups[grp2].good && groups[grp2].point >= 0)
  {
    i1 = groups[grp2].point;
    while (linking_list[i1] != groups[grp2].point)
    {
      frag[i1].zacc = (PRODFLOAT)-1;
      i1 = linking_list[i1];
    }
    frag[i1].zacc = (PRODFLOAT)-1;
  }
  */
#endif

  /* updates the linking list */
  i1 = groups[grp2].point;
  while (linking_list[i1] != groups[grp2].point)
  {
    group_ID[i1] = grp1;
    i1 = linking_list[i1];
  }
  group_ID[i1] = grp1;

  /* joins the linking lists */
  linking_list[groups[grp1].bottom] = groups[grp2].point;
  linking_list[groups[grp2].bottom] = groups[grp1].point;
  groups[grp1].bottom = groups[grp2].bottom;
  groups[grp2].point = -1;
  groups[grp2].bottom = -1;

  /* updates merger history in the new group */
  if (groups[grp1].Mass >= params.MinHaloMass && groups[grp2].Mass >= params.MinHaloMass)
    update_history(grp1, grp2, time);

  /* updates the centre position and masses, and the existence flag */
  set_obj(grp1, time, &obj1);
  set_obj(grp2, time, &obj2);

  update(&obj1, &obj2);
  set_group(grp1, &obj1);

  if (groups[grp1].Mass >= params.MinHaloMass && groups[grp1].t_appear == -1)
    groups[grp1].t_appear = time;

#ifdef FRAG_INSTRUMENT
  fragi_ctr.t_mutant_ns += fragi_now_ns() - fragi_mt0;
#endif

  /* Bye! */
}

void update_history(int g1, int g2, PRODFLOAT time)
{
  /* Upgrade the history of a group: g1 flows into g2 */

  int old_i;

#ifdef FRAG_INSTRUMENT
  fragi_ctr.n_update_history++;
#endif

  /* if groups have no branches */
  if (groups[g1].ll == g1 && groups[g2].ll == g2)
  {
    groups[g1].ll = g2;
    groups[g2].ll = g1;
  }
  /* if g1 has branches but g2 is a single halo */
  else if (groups[g1].ll != g1 && groups[g2].ll == g2)
  {
    groups[g2].ll = g1;
    old_i = g1;
    while (groups[old_i].ll != g1)
      old_i = groups[old_i].ll;
    groups[old_i].ll = g2;
  }
  /* if g1 is a single halo and g2 has branches */
  else if (groups[g1].ll == g1 && groups[g2].ll != g2)
  {
    old_i = g2;
    while (groups[old_i].ll != g2)
    {
      old_i = groups[old_i].ll;
      groups[old_i].halo_app = g1;
    }
    groups[g2].halo_app = g1;
    groups[g1].ll = groups[g2].ll;
    groups[g2].ll = g1;
  }
  else
  /* both the groups have branches */
  {
    old_i = g2;
    while (groups[old_i].ll != g2)
    {
      old_i = groups[old_i].ll;
      groups[old_i].halo_app = g1;
    }
    old_i = g1;
    while (groups[old_i].ll != g1)
      old_i = groups[old_i].ll;
    groups[old_i].ll = groups[g2].ll;
    groups[g2].ll = g1;
  }

  groups[g2].halo_app = g1;
  groups[g2].t_merge = time;
  groups[g2].mass_at_merger = groups[g1].Mass;
  groups[g2].merged_with = g1;
}

void accretion(int group, int i, int j, int k, int indx, PRODFLOAT F)
{
  /* Accretes the point (i,j,k) on the group */

#ifdef FRAG_INSTRUMENT
  fragi_ctr.n_accretion++;
  fragi_ctr.n_linking_ops++; /* this accretion appends to the linking list */
  uint64_t fragi_at0 = fragi_now_ns();
#endif

  set_obj(group, F, &obj1);
  set_point(i, j, k, indx, F, &obj2);
  update(&obj1, &obj2);
  set_group(group, &obj1);

  /* if the group goes above the MinHaloMass threshold, set its appearing time */
  if (groups[group].Mass >= params.MinHaloMass &&
      groups[group].t_appear == -1)
  {
    groups[group].t_appear = F;

#ifdef SNAPSHOT
    /* updates zacc for all group particles */
    int i1 = groups[group].point;
    while (linking_list[i1] != groups[group].point)
    {
      frag[i1].zacc = F - 1.0;
      i1 = linking_list[i1];
    }
    frag[i1].zacc = F - 1.0;
#endif
  }

  group_ID[indx] = group;

  /* Updates the linking list */
  linking_list[groups[group].bottom] = indx;
  groups[group].bottom = indx;
  linking_list[indx] = groups[group].point;

#ifdef SNAPSHOT
  /* accretion redshift */
  if (groups[group].Mass >= params.MinHaloMass)
    frag[indx].zacc = F - 1.0;
#endif

#ifdef FRAG_INSTRUMENT
  fragi_ctr.t_mutant_ns += fragi_now_ns() - fragi_at0;
#endif
}

/* CONDITIONS */

void condition_for_accretion(int call, int i, int j, int k, int ind, PRODFLOAT Fmax, int grp, double *dd, double *rr)
{
  /* Checks whether a particle should be accreted on a group */

  double dx = 0, dy = 0, dz = 0, d2;

#ifdef FRAG_INSTRUMENT
  uint64_t fragi_ct0 = fragi_now_ns();
#endif

  /* compute the capture radius of the group */
  *rr = virial(groups[grp].Mass, Fmax, 1);
  *dd = 100. * *rr;

  set_point(i, j, k, ind, Fmax, &obj1);
  set_obj(grp, Fmax, &obj2);

  dy = dz = 0.0;

  /* to shorten the calculation, distances are checked dim by dim */
  dx = distance(0, &obj1, &obj2);
  d2 = dx * dx;
  if (d2 < *rr)
  {
    dy = distance(1, &obj1, &obj2);
    d2 += dy * dy;
    if (d2 < *rr)
    {
      dz = distance(2, &obj1, &obj2);
      d2 += dz * dz;
      if (d2 <= *rr)
        *dd = d2;
    }
  }
#ifdef FRAG_INSTRUMENT
  fragi_ctr.t_readonly_ns += fragi_now_ns() - fragi_ct0;
#endif
}

void condition_for_merging(PRODFLOAT Fmax, int grp1, int grp2, int *merge_flag)
{
  /* Checks whether two groups must be merged */

  double rvir1, rvir2, dd, rr, dx, dy, dz;

#ifdef FRAG_INSTRUMENT
  uint64_t fragi_ct0 = fragi_now_ns();
#endif

  *merge_flag = 0;
  rvir1 = virial(groups[grp1].Mass, Fmax, 0);
  rvir2 = virial(groups[grp2].Mass, Fmax, 0);
  rr = (rvir1 > rvir2 ? rvir1 : rvir2);

  set_obj(grp1, Fmax, &obj1);
  set_obj(grp2, Fmax, &obj2);

  dx = distance(0, &obj1, &obj2);
  dd = dx * dx;
  if (dd < rr)
  {
    dy = distance(1, &obj1, &obj2);
    dd += dy * dy;
    if (dd < rr)
    {
      dz = distance(2, &obj1, &obj2);
      dd += dz * dz;
      if (dd <= rr)
        *merge_flag = 1;
    }
  }
#ifdef FRAG_INSTRUMENT
  fragi_ctr.t_readonly_ns += fragi_now_ns() - fragi_ct0;
#endif
}

/* DISPLACEMENTS */

void set_obj(int grp, PRODFLOAT F, pos_data *myobj)
{
  /* sets all the quantities needed to handle a group */

  myobj->M = groups[grp].Mass;
  myobj->z = F - 1.0;

#ifdef SCALE_DEPENDENT
  /* Group velocities are averaged over group particles, so their growth
     should be computed on a different scale */

  /* Lagrangian radius of the object */
  // QUESTA INTERPOLAZIONE SAREBBE DA CONTROLLARE
  myobj->R = pow((double)(myobj->M) * 3. / 4. / PI, 1. / 3.) * params.InterPartDist; // COSTANTE GIUSTA?
  double interp = (1. - myobj->R / Smoothing.Rad_GM[0]) * (double)(Smoothing.Nsmooth - 1);
  interp = (interp < 0. ? 0. : interp);
  int indx = (int)interp;
  double w = interp - (double)indx;

  /* the scale to compute the growth rate is obtaine by linear
     interpolation of log k in time */
  myobj->myk = pow(10., log10(Smoothing.k_GM_displ[indx]) * (1. - w) + log10(Smoothing.k_GM_displ[indx + 1]) * w);
#else
  myobj->myk = params.k_for_GM;
#endif

  set_weight(myobj);

  myobj->M = groups[grp].Mass;
  for (int i = 0; i < 3; i++)
  {
    myobj->q[i] = groups[grp].Pos[i];
    myobj->v[i] = groups[grp].Vel[i];
#ifdef TWO_LPT
    myobj->v2[i] = groups[grp].Vel_2LPT[i];
#ifdef THREE_LPT
    myobj->v31[i] = groups[grp].Vel_3LPT_1[i];
    myobj->v32[i] = groups[grp].Vel_3LPT_2[i];
#endif
#endif

#ifdef RECOMPUTE_DISPLACEMENTS
    myobj->v_prev[i] = groups[grp].Vel_prev[i];
#ifdef TWO_LPT
    myobj->v2_prev[i] = groups[grp].Vel_2LPT_prev[i];
#ifdef THREE_LPT
    myobj->v31_prev[i] = groups[grp].Vel_3LPT_1_prev[i];
    myobj->v32_prev[i] = groups[grp].Vel_3LPT_2_prev[i];
#endif
#endif
#endif
  }
}

void set_weight(pos_data *myobj)
{
  /* sets the weight in a pos_data object for interpolating displacements */
  if (!ScaleDep.myseg)
  {
    /* at the first fragmentation segment, the interpolation weight
 is just the growing mode at redshift F-1 divided by the "final" one */
    myobj->w = GrowingMode(myobj->z, myobj->myk) / GrowingMode(ScaleDep.z[ScaleDep.myseg], myobj->myk);
#ifdef TWO_LPT
    myobj->w2 = GrowingMode_2LPT(myobj->z, myobj->myk) / GrowingMode_2LPT(ScaleDep.z[ScaleDep.myseg], myobj->myk);
#ifdef THREE_LPT
    myobj->w31 = GrowingMode_3LPT_1(myobj->z, myobj->myk) / GrowingMode_3LPT_1(ScaleDep.z[ScaleDep.myseg], myobj->myk);
    myobj->w32 = GrowingMode_3LPT_2(myobj->z, myobj->myk) / GrowingMode_3LPT_2(ScaleDep.z[ScaleDep.myseg], myobj->myk);
#endif
#endif
  }
  else
  {
    /* after, the weight linearly interpolates between the two redshifts */
    myobj->w = (GrowingMode(myobj->z, myobj->myk) - GrowingMode(ScaleDep.z[ScaleDep.myseg - 1], myobj->myk)) /
               (GrowingMode(ScaleDep.z[ScaleDep.myseg], myobj->myk) - GrowingMode(ScaleDep.z[ScaleDep.myseg - 1], myobj->myk));
#ifdef TWO_LPT
    myobj->w2 = (GrowingMode_2LPT(myobj->z, myobj->myk) - GrowingMode_2LPT(ScaleDep.z[ScaleDep.myseg - 1], myobj->myk)) /
                (GrowingMode_2LPT(ScaleDep.z[ScaleDep.myseg], myobj->myk) - GrowingMode_2LPT(ScaleDep.z[ScaleDep.myseg - 1], myobj->myk));
#ifdef THREE_LPT
    myobj->w31 = (GrowingMode_3LPT_1(myobj->z, myobj->myk) - GrowingMode_3LPT_1(ScaleDep.z[ScaleDep.myseg - 1], myobj->myk)) /
                 (GrowingMode_3LPT_1(ScaleDep.z[ScaleDep.myseg], myobj->myk) - GrowingMode_3LPT_1(ScaleDep.z[ScaleDep.myseg - 1], myobj->myk));
    myobj->w32 = (GrowingMode_3LPT_2(myobj->z, myobj->myk) - GrowingMode_3LPT_2(ScaleDep.z[ScaleDep.myseg - 1], myobj->myk)) /
                 (GrowingMode_3LPT_2(ScaleDep.z[ScaleDep.myseg], myobj->myk) - GrowingMode_3LPT_2(ScaleDep.z[ScaleDep.myseg - 1], myobj->myk));
#endif
#endif
  }
}

void set_obj_vel(int grp, PRODFLOAT F, pos_data *myobj)
{
  /* this sets the growth rates for peculiar velocities for a group */
  PRODFLOAT fac = Hubble(myobj->z) / (1. + myobj->z) * params.InterPartDist;

  myobj->Dv = fac * fomega(myobj->z, myobj->myk);
#ifdef TWO_LPT
  myobj->D2v = fac * fomega_2LPT(myobj->z, myobj->myk);
#ifdef THREE_LPT
  myobj->D31v = fac * fomega_3LPT_1(myobj->z, myobj->myk);
  myobj->D32v = fac * fomega_3LPT_2(myobj->z, myobj->myk);
#endif
#endif
}

void set_point(int i, int j, int k, int ind, PRODFLOAT F, pos_data *myobj)
{
  /* sets all the quantities needed to handle a particle */

  myobj->z = F - 1.0;

#ifdef SCALE_DEPENDENT
  int S = Smoothing.Nsmooth - 1;
  myobj->myk = Smoothing.k_GM_displ[S];
#else
  myobj->myk = params.k_for_GM;
#endif

#ifdef FRAG_PRECOMPUTE_WEIGHTS
  /* STEP 2: consume the precomputed growth weights when this call uses the
     particle's OWN collapse time (the common case).  The filament-accretion
     path evaluates a neighbour particle at a different F (frag[iz].Fmax),
     so there we fall back to the exact inline set_weight(). */
  if (frag_weights_valid && ind >= 0 && ind < frag_weights_n &&
      F == frag[ind].Fmax)
  {
    myobj->w = frag_weights[ind].w;
#ifdef TWO_LPT
    myobj->w2 = frag_weights[ind].w2;
#ifdef THREE_LPT
    myobj->w31 = frag_weights[ind].w31;
    myobj->w32 = frag_weights[ind].w32;
#endif
#endif
#ifdef FRAG_INSTRUMENT
    fragi_n_setpoint++;
#endif
  }
  else
  {
    set_weight(myobj);
#ifdef FRAG_INSTRUMENT
    fragi_n_setpoint_inline++;
#endif
  }
#else
  set_weight(myobj);
#endif

  myobj->M = 1;
  myobj->q[0] = i + SHIFT;
  myobj->q[1] = j + SHIFT;
  myobj->q[2] = k + SHIFT;
  myobj->v[0] = frag[ind].Vel[0];
  myobj->v[1] = frag[ind].Vel[1];
  myobj->v[2] = frag[ind].Vel[2];
#ifdef TWO_LPT
  myobj->v2[0] = frag[ind].Vel_2LPT[0];
  myobj->v2[1] = frag[ind].Vel_2LPT[1];
  myobj->v2[2] = frag[ind].Vel_2LPT[2];
#ifdef THREE_LPT
  myobj->v31[0] = frag[ind].Vel_3LPT_1[0];
  myobj->v31[1] = frag[ind].Vel_3LPT_1[1];
  myobj->v31[2] = frag[ind].Vel_3LPT_1[2];
  myobj->v32[0] = frag[ind].Vel_3LPT_2[0];
  myobj->v32[1] = frag[ind].Vel_3LPT_2[1];
  myobj->v32[2] = frag[ind].Vel_3LPT_2[2];
#endif
#endif

#ifdef RECOMPUTE_DISPLACEMENTS
  myobj->v_prev[0] = frag[ind].Vel_prev[0];
  myobj->v_prev[1] = frag[ind].Vel_prev[1];
  myobj->v_prev[2] = frag[ind].Vel_prev[2];
#ifdef TWO_LPT
  myobj->v2_prev[0] = frag[ind].Vel_2LPT_prev[0];
  myobj->v2_prev[1] = frag[ind].Vel_2LPT_prev[1];
  myobj->v2_prev[2] = frag[ind].Vel_2LPT_prev[2];
#ifdef THREE_LPT
  myobj->v31_prev[0] = frag[ind].Vel_3LPT_1_prev[0];
  myobj->v31_prev[1] = frag[ind].Vel_3LPT_1_prev[1];
  myobj->v31_prev[2] = frag[ind].Vel_3LPT_1_prev[2];
  myobj->v32_prev[0] = frag[ind].Vel_3LPT_2_prev[0];
  myobj->v32_prev[1] = frag[ind].Vel_3LPT_2_prev[1];
  myobj->v32_prev[2] = frag[ind].Vel_3LPT_2_prev[2];
#endif
#endif

#endif
}

void set_group(int grp, pos_data *myobj)
{
  /* copies relevant information from an object to a group data */

  groups[grp].Mass = myobj->M;
  for (int i = 0; i < 3; i++)
  {
    groups[grp].Pos[i] = myobj->q[i];
    groups[grp].Vel[i] = myobj->v[i];
#ifdef TWO_LPT
    groups[grp].Vel_2LPT[i] = myobj->v2[i];
#ifdef THREE_LPT
    groups[grp].Vel_3LPT_1[i] = myobj->v31[i];
    groups[grp].Vel_3LPT_2[i] = myobj->v32[i];
#endif
#endif

#ifdef RECOMPUTE_DISPLACEMENTS
    groups[grp].Vel_prev[i] = myobj->v_prev[i];
#ifdef TWO_LPT
    groups[grp].Vel_2LPT_prev[i] = myobj->v2_prev[i];
#ifdef THREE_LPT
    groups[grp].Vel_3LPT_1_prev[i] = myobj->v31_prev[i];
    groups[grp].Vel_3LPT_2_prev[i] = myobj->v32_prev[i];
#endif
#endif
#endif
  }
}

PRODFLOAT q2x(int i, pos_data *myobj, int pbc, double Box, int order)
{
  /* it moves an object from the Lagrangian to the Eulerian space,
   in sub-box coordinates */

  PRODFLOAT pos;

#ifdef FRAG_INSTRUMENT
  fragi_ctr.n_q2x++;
#endif

  if (!ScaleDep.myseg)
  {
    /* if the redshift falls before the end of the first segment
       (including the case when fragmentation is not segmented)
       then there is no need to interpolate */
    pos = myobj->q[i] + myobj->w * myobj->v[i];
#ifdef TWO_LPT
    if (order > 1)
      pos += myobj->w2 * myobj->v2[i];
#ifdef THREE_LPT
    if (order > 2)
      pos += myobj->w31 * myobj->v31[i] + myobj->w32 * myobj->v32[i];
#endif
#endif
  }
#ifdef RECOMPUTE_DISPLACEMENTS
  else
  {
    /* else interpolate the velocities among two segments */
    pos = myobj->q[i] + (1. - myobj->w) * myobj->v_prev[i] + myobj->w * myobj->v[i];
#ifdef TWO_LPT
    if (order > 1)
      pos += (1. - myobj->w2) * myobj->v2_prev[i] + myobj->w2 * myobj->v2[i];
#ifdef THREE_LPT
    if (order > 2)
      pos += (1. - myobj->w31) * myobj->v31_prev[i] + myobj->w31 * myobj->v31[i] + (1. - myobj->w32) * myobj->v32_prev[i] + myobj->w32 * myobj->v32[i];
#endif
#endif
  }
#endif

  if (pbc)
  {
    /* impose periodic boundary conditions if required */
    if (pos >= Box)
      pos -= Box;
    if (pos < 0.0)
      pos += Box;
  }

  return pos;
}

PRODFLOAT vel(int i, pos_data *myobj)
{
  /* this gives the velocity of a group in km/s */
  PRODFLOAT vv;

  if (!ScaleDep.myseg)
  {
    /* if the redshift falls before the end of the first segment
       (including the case when fragmentation is not segmented)
       then there is no need to interpolate */
    vv = myobj->v[i] * myobj->Dv * myobj->w;
#ifdef TWO_LPT
    vv += myobj->v2[i] * myobj->D2v * myobj->w2;
#ifdef THREE_LPT
    vv += myobj->v31[i] * myobj->D31v * myobj->w31 + myobj->v32[i] * myobj->D32v * myobj->w32;
#endif
#endif
  }
#ifdef RECOMPUTE_DISPLACEMENTS
  else
  {
    /* else interpolate the velocities among two segments */
    vv = (myobj->v_prev[i] * (1. - myobj->w) + myobj->v[i] * myobj->w) * myobj->Dv;
#ifdef TWO_LPT
    vv += (myobj->v2_prev[i] * (1. - myobj->w2) + myobj->v2[i] * myobj->w2) * myobj->D2v;
#ifdef THREE_LPT
    vv += (myobj->v31_prev[i] * (1. - myobj->w31) + myobj->v31[i] * myobj->w31) * myobj->D31v + (myobj->v32_prev[i] * (1. - myobj->w32) + myobj->v32[i] * myobj->w32) * myobj->D32v;
#endif
#endif
  }
#endif

  return vv;
}

PRODFLOAT distance(int i, pos_data *obj1, pos_data *obj2)
{
  /* return the 1D distance of two objects, respecting PBCs */

  PRODFLOAT d;

#ifdef FRAG_INSTRUMENT
  fragi_ctr.n_distance++;
#endif

  /* here displacements are computed at the ORDER_FOR_GROUPS order */
  d = q2x(i, obj2, subbox.pbc[i], (double)subbox.Lgwbl[i], ORDER_FOR_GROUPS) - q2x(i, obj1, subbox.pbc[i], (double)subbox.Lgwbl[i], ORDER_FOR_GROUPS);

  if (subbox.pbc[i])
  {
    PRODFLOAT halfL = (PRODFLOAT)subbox.Lgwbl[i] / 2.;
    if (d > halfL)
      d -= subbox.Lgwbl[i];
    if (d < -halfL)
      d += subbox.Lgwbl[i];
  }

  return d;
}

/* ACCRETION AND MERGING */

void update(pos_data *obj1, pos_data *obj2)
{
  /* Updates a group after a merging or accretion */

  double d;
  int i;

  for (i = 0; i < 3; i++)
  {
    d = fabs(obj1->q[i] - obj2->q[i]);
    if (!subbox.pbc[i])
      obj1->q[i] = (obj1->q[i] * obj1->M + obj2->q[i] * obj2->M) / (double)(obj1->M + obj2->M);
    else
    {
      PRODFLOAT halfL = subbox.Lgwbl[i] / 2.;
      /* PBC must be considered */
      if (d <= halfL)
        /* in this case the distance without PBC is correct */
        obj1->q[i] = (obj1->q[i] * obj1->M + obj2->q[i] * obj2->M) / (double)(obj1->M + obj2->M);
      else if (obj1->q[i] > halfL)
        /* in this case xc is in the second half, and obj2->q[i] -> obj2->q[i]+Lgrid */
        obj1->q[i] = (obj1->q[i] * obj1->M + (obj2->q[i] + subbox.Lgwbl[i]) * obj2->M) / (double)(obj1->M + obj2->M);
      else
        /* in this case xc is in the first half, and obj2->q[i] -> obj2->q[i]-Lgrid */
        obj1->q[i] = (obj1->q[i] * obj1->M + (obj2->q[i] - subbox.Lgwbl[i]) * obj2->M) / (double)(obj1->M + obj2->M);

      /* checks PBC again */
      if (subbox.pbc[i] && obj1->q[i] > subbox.Lgwbl[i])
        obj1->q[i] -= subbox.Lgwbl[i];
      if (subbox.pbc[i] && obj1->q[i] < 0)
        obj1->q[i] += subbox.Lgwbl[i];
    }

    /* velocity */
    obj1->v[i] = (obj1->v[i] * obj1->M + obj2->v[i] * obj2->M) / (double)(obj1->M + obj2->M);
#ifdef TWO_LPT
    obj1->v2[i] = (obj1->v2[i] * obj1->M + obj2->v2[i] * obj2->M) / (double)(obj1->M + obj2->M);
#ifdef THREE_LPT
    obj1->v31[i] = (obj1->v31[i] * obj1->M + obj2->v31[i] * obj2->M) / (double)(obj1->M + obj2->M);
    obj1->v32[i] = (obj1->v32[i] * obj1->M + obj2->v32[i] * obj2->M) / (double)(obj1->M + obj2->M);
#endif
#endif

#ifdef RECOMPUTE_DISPLACEMENTS

    obj1->v_prev[i] = (obj1->v_prev[i] * obj1->M + obj2->v_prev[i] * obj2->M) / (double)(obj1->M + obj2->M);
#ifdef TWO_LPT
    obj1->v2_prev[i] = (obj1->v2_prev[i] * obj1->M + obj2->v2_prev[i] * obj2->M) / (double)(obj1->M + obj2->M);
#ifdef THREE_LPT
    obj1->v31_prev[i] = (obj1->v31_prev[i] * obj1->M + obj2->v31_prev[i] * obj2->M) / (double)(obj1->M + obj2->M);
    obj1->v32_prev[i] = (obj1->v32_prev[i] * obj1->M + obj2->v32_prev[i] * obj2->M) / (double)(obj1->M + obj2->M);
#endif
#endif

#endif
  }

  obj1->M += obj2->M;

  /* bye! */
}

#ifdef PLC
#define MAX_ITER 100

double condition_F(double F, void *p)
{
  return condition_PLC((PRODFLOAT)F);
}

double condition_PLC(PRODFLOAT F)
{
  /* Condition for a group being inside or outside the PLC
     It computes the difference between the comoving distance of the
     group from the observer (given the replication) and the comoving
     distance at redshift z=F-1 */

  int i;
  double diff1, condition;

  set_obj(thisgroup, F, &obj1);

  for (i = 0, condition = 0.0; i < 3; i++)
  {
    /* displacement is done up to ORDER_FOR_CATALOG */
    diff1 = q2x(i, &obj1, subbox.pbc[i], (double)subbox.Lgwbl[i], ORDER_FOR_CATALOG) + subbox.stabl[i] - (plc.center[i] - MyGrids[0].GSglobal[i] * replicate[i]);
    condition += diff1 * diff1;
  }

  condition = sqrt(condition) - ComovingDistance((double)F - 1.0) / params.InterPartDist;

  return condition;
}

int store_PLC(PRODFLOAT F)
{
  /* store halos in the PLC structure, ready to be written on file */

  int i, ii;
  PRODFLOAT x[3];
  double rhor, theta, phi;
  static int give_message = 0;

  if (plc.Nstored == plc.Nmax)
  {
    if (!give_message)
    {
      printf("ERROR on task %d: PLC storage overshooted\n", ThisTask);
      printf("The PLC output will be incomplete\n");
      fflush(stdout);
      give_message = 1;
    }
    return 0;
  }

  set_obj(thisgroup, F, &obj1);
  set_obj_vel(thisgroup, F, &obj1);
  for (i = 0; i < 3; i++)
  {
    /* displacement is done up to ORDER_FOR_CATALOG */
    x[i] = params.InterPartDist *
           (q2x(i, &obj1, subbox.pbc[i], (double)subbox.Lgwbl[i], ORDER_FOR_CATALOG) + subbox.stabl[i] - (plc.center[i] - MyGrids[0].GSglobal[i] * replicate[i]));
  }

  coord_transformation_cartesian_polar(x, &rhor, &theta, &phi);
  if (90. - theta < params.PLCAperture)
  {

    plcgroups[plc.Nstored].z = F - 1.0;
    plcgroups[plc.Nstored].Mass = groups[thisgroup].Mass;
    plcgroups[plc.Nstored].name = groups[thisgroup].name;

    for (i = 0; i < 3; i++)
    {
      /* displacement is done up to ORDER_FOR_CATALOG */
      plcgroups[plc.Nstored].x[i] = x[i];
      plcgroups[plc.Nstored].v[i] = vel(i, &obj1);
    }
    /* plcgroups[plc.Nstored].rhor=rhor; */
    /* plcgroups[plc.Nstored].theta=theta; */
    /* plcgroups[plc.Nstored].phi=phi; */

    int iz = (int)((plcgroups[plc.Nstored].z - params.LastzForPLC) / plc.delta_z);
    if (iz == plc.nzbins)
      iz--;
    plc.nz[iz] += 1.0;

    plc.Nstored++;
  }

  return 0;
}

void coord_transformation_cartesian_polar(PRODFLOAT *x, double *rho, double *theta, double *phi)
{
  /* transformation from cartesian coordinates to polar */

  *rho = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
  if (*rho > 0)
  {
    *theta = -acos((x[0] * plc.zvers[0] + x[1] * plc.zvers[1] + x[2] * plc.zvers[2]) / *rho) * 180. / PI + 90.;
    *phi = atan2(x[0] * plc.yvers[0] + x[1] * plc.yvers[1] + x[2] * plc.yvers[2],
                 x[0] * plc.xvers[0] + x[1] * plc.xvers[1] + x[2] * plc.xvers[2]) *
           180. / PI;
    if (*phi < 0)
      *phi += 360.;
  }
  else
  {
    *theta = 90.0;
    *phi = 0.0;
  }
}

double find_brent(double x_hi, double x_lo)
{
  /* brent root finder for a numerical equation */

  int iter, status;
  double r;

  gsl_root_fsolver_set(solver, &cPLC, x_lo, x_hi);

  iter = 0;
  do
  {
    iter++;
    status = gsl_root_fsolver_iterate(solver);
    r = gsl_root_fsolver_root(solver);
    x_lo = gsl_root_fsolver_x_lower(solver);
    x_hi = gsl_root_fsolver_x_upper(solver);
    /* status = gsl_root_test_interval (x_lo, x_hi, brent_err, 0.001); */
    /* if (status == GSL_SUCCESS) */
    /*        return r; */

    if (fabs(condition_PLC(r)) < brent_err)
      return r;

    else
      status = GSL_CONTINUE;

  } while (status == GSL_CONTINUE && iter < MAX_ITER);

  printf("ERROR on task %d: find_brent could not converge - %f %f\n", ThisTask, x_hi, x_lo);
  return -99.0;
}

#endif

/* Quick construction of groups */
int quick_build_groups(int Npeaks)
{
  /* limited and quick version of build_groups:
     no PLC, no counters, no outputs */
  int merge[NV][NV], neigh[NV], fil_list[NV][4];
  int nn, ifil, neigrp, pos;
  int iz, i1, j1, k1, skip;
  int ig3, small, large, nf, to_group, accgrp, ig1, ig2;
  int accrflag, nstep, nmerge, nstep_p, peak_cond;
  double ratio, best_ratio, d2, r2;
  int merge_flag;
  int ibox, jbox, kbox;

  /* Initializations */

  ngroups = FILAMENT;                                                // number of groups + filaments
  groups[FILAMENT].point = groups[FILAMENT].bottom = subbox.Nstored; // filaments are not grouped!
  for (i1 = 0; i1 < FILAMENT; i1++)                                  // this is probably unnecessary, but better add it
  {
    groups[i1].point = -1;
    groups[i1].good = 0;
  }

  if (!ThisTask)
    printf("[%s] Starting the quick fragmentation process\n", fdate());

  /* Calculates the number of steps required */

  nstep = subbox.Nstored;
  nstep_p = nstep / 5;

  /************************************************************************
                        START OF THE CYCLE ON POINTS
   ************************************************************************/
  for (iz = 0; iz < nstep; iz++)
  {
    /* More initializations */

    neigrp = 0;   // number of neighbouring groups
    nf = 0;       // number of neighbouring filament points
    accrflag = 0; // if =1 all the neighbouring filaments are accreted
    for (i1 = 0; i1 < NV; i1++)
      neigh[i1] = 0; // number of neighbours

    /* grid coordinates from the indices (sub-box coordinates) */
    INDEX_TO_COORD(frag_pos[iz], ibox, jbox, kbox, subbox.Lgwbl);

    /* skips if the point is at the border (and PBCs are not active) */
    skip = 0;
    if (!subbox.pbc[_x_] && (ibox == 0 || ibox == subbox.Lgwbl[_x_] - 1))
      ++skip;
    if (!subbox.pbc[_y_] && (jbox == 0 || jbox == subbox.Lgwbl[_y_] - 1))
      ++skip;
    if (!subbox.pbc[_z_] && (kbox == 0 || kbox == subbox.Lgwbl[_z_] - 1))
      ++skip;

    particle_name =
        COORD_TO_INDEX((long long)((ibox + subbox.stabl[_x_] + MyGrids[0].GSglobal[_x_]) % MyGrids[0].GSglobal[_x_]),
                       (long long)((jbox + subbox.stabl[_y_] + MyGrids[0].GSglobal[_y_]) % MyGrids[0].GSglobal[_y_]),
                       (long long)((kbox + subbox.stabl[_z_] + MyGrids[0].GSglobal[_z_]) % MyGrids[0].GSglobal[_z_]),
                       MyGrids[0].GSglobal);

    good_particle = (ibox >= subbox.safe[_x_] && ibox < subbox.Lgwbl[_x_] - subbox.safe[_x_] &&
                     jbox >= subbox.safe[_y_] && jbox < subbox.Lgwbl[_y_] - subbox.safe[_y_] &&
                     kbox >= subbox.safe[_z_] && kbox < subbox.Lgwbl[_z_] - subbox.safe[_z_]);

    if (!skip)
    {
      peak_cond = 1;
      /* checks whether the neighbouring particles collapse later */
      for (nn = 0; nn < NV; nn++)
      {
        switch (nn)
        {
        case 0:
          i1 = (subbox.pbc[_x_] && ibox == 0 ? subbox.Lgwbl[_x_] - 1 : ibox - 1);
          j1 = jbox;
          k1 = kbox;
          break;
        case 1:
          i1 = (subbox.pbc[_x_] && ibox == subbox.Lgwbl[_x_] - 1 ? 0 : ibox + 1);
          j1 = jbox;
          k1 = kbox;
          break;
        case 2:
          i1 = ibox;
          j1 = (subbox.pbc[_y_] && jbox == 0 ? subbox.Lgwbl[_y_] - 1 : jbox - 1);
          k1 = kbox;
          break;
        case 3:
          i1 = ibox;
          j1 = (subbox.pbc[_y_] && jbox == subbox.Lgwbl[_y_] - 1 ? 0 : jbox + 1);
          k1 = kbox;
          break;
        case 4:
          i1 = ibox;
          j1 = jbox;
          k1 = (subbox.pbc[_z_] && kbox == 0 ? subbox.Lgwbl[_z_] - 1 : kbox - 1);
          break;
        case 5:
          i1 = ibox;
          j1 = jbox;
          k1 = (subbox.pbc[_z_] && kbox == subbox.Lgwbl[_z_] - 1 ? 0 : kbox + 1);
          break;
        }

        pos = find_location(i1, j1, k1);
        if (pos >= 0)
        {
          neigh[nn] = group_ID[indices[pos]];
          peak_cond &= (frag[iz].Fmax > frag[indices[pos]].Fmax);
        }
        else
          neigh[nn] = 0;

        if (neigh[nn] == FILAMENT)
        {
          neigh[nn] = 0;
          fil_list[nf][0] = i1;
          fil_list[nf][1] = j1;
          fil_list[nf][2] = k1;
          fil_list[nf][3] = indices[pos];
          nf++;
        }
      }

      /* Cleans the list of neighbouring groups */
      clean_list(neigh);

      /* Number of neighbouring groups */
      for (nn = neigrp = 0; nn < NV; nn++)
        if (neigh[nn] > FILAMENT)
          neigrp++;
    }
    else
    {
      peak_cond = 0;
      neigrp = 0;
    }

    /* Is the point a peak? */
    if (peak_cond)
    {
      /**********************************************************************
                                FIRST CASE: PEAK
      **********************************************************************/
      /* New group */
      ngroups++;
      groups[ngroups].t_peak = frag[iz].Fmax;
      groups[ngroups].t_appear = -1;
      groups[ngroups].t_merge = -1;
      /* see the companion group-creation site above */
      groups[ngroups].merged_with = -1;
      groups[ngroups].mass_at_merger = 0;
      groups[ngroups].Pos[0] = ibox + SHIFT;
      groups[ngroups].Pos[1] = jbox + SHIFT;
      groups[ngroups].Pos[2] = kbox + SHIFT;
      groups[ngroups].Vel[0] = frag[iz].Vel[0];
      groups[ngroups].Vel[1] = frag[iz].Vel[1];
      groups[ngroups].Vel[2] = frag[iz].Vel[2];
#ifdef TWO_LPT
      groups[ngroups].Vel_2LPT[0] = frag[iz].Vel_2LPT[0];
      groups[ngroups].Vel_2LPT[1] = frag[iz].Vel_2LPT[1];
      groups[ngroups].Vel_2LPT[2] = frag[iz].Vel_2LPT[2];
#ifdef THREE_LPT
      groups[ngroups].Vel_3LPT_1[0] = frag[iz].Vel_3LPT_1[0];
      groups[ngroups].Vel_3LPT_1[1] = frag[iz].Vel_3LPT_1[1];
      groups[ngroups].Vel_3LPT_1[2] = frag[iz].Vel_3LPT_1[2];
      groups[ngroups].Vel_3LPT_2[0] = frag[iz].Vel_3LPT_2[0];
      groups[ngroups].Vel_3LPT_2[1] = frag[iz].Vel_3LPT_2[1];
      groups[ngroups].Vel_3LPT_2[2] = frag[iz].Vel_3LPT_2[2];
#endif
#endif
      groups[ngroups].Mass = 1;
      groups[ngroups].name = particle_name;
      groups[ngroups].good = good_particle;
      groups[ngroups].point = iz;
      groups[ngroups].bottom = iz;
      groups[ngroups].ll = ngroups;
      groups[ngroups].halo_app = ngroups;
      group_ID[iz] = ngroups;
      linking_list[iz] = iz;
    }
    else if (neigrp == 1)
    {

      /**********************************************************************
                               SECOND CASE: 1 GROUP
       **********************************************************************/
      /* if the points touches only one group, check whether to accrete the point on it */

      condition_for_accretion(1, ibox, jbox, kbox, iz, frag[iz].Fmax, neigh[0], &d2, &r2);
      if (d2 < r2)
      {
        accrflag = 1;
        to_group = neigh[0];
        accretion(to_group, ibox, jbox, kbox, iz, frag[iz].Fmax);
      }
      else
      {
        groups[FILAMENT].Mass++;
        group_ID[iz] = FILAMENT;
        linking_list[iz] = iz;
      }
    }
    else if (neigrp > 1)
    {
      /**********************************************************************
                                THIRD CASE: >1 GROUP
       **********************************************************************/
      /* In this case the point touches more than one group */

      best_ratio = pow(10. * subbox.Lgwbl[_x_], 2.0);
      accgrp = -1;
      for (ig1 = 0; ig1 < neigrp; ig1++)
      {
        condition_for_accretion(2, ibox, jbox, kbox, iz, frag[iz].Fmax, neigh[ig1], &d2, &r2);
        ratio = d2 / r2;
        if (ratio < 1.0 && ratio < best_ratio)
        {
          best_ratio = ratio;
          accgrp = ig1;
        }
      }
      if (accgrp >= 0)
      {
        accrflag = 1;
        to_group = neigh[accgrp];
        accretion(neigh[accgrp], ibox, jbox, kbox, iz, frag[iz].Fmax);
      }
      /* Then checks whether the groups must be merged together */
      nmerge = 0;
      for (ig1 = 0; ig1 < neigrp; ig1++)
        for (ig2 = 0; ig2 < ig1; ig2++)
        {
          merge[ig1][ig2] = 0;
          condition_for_merging(frag[iz].Fmax, neigh[ig1], neigh[ig2], &merge_flag);
          if (merge_flag)
          {
            merge[ig1][ig2] = 1;
            nmerge++;
          }
        }

      /******************
       merging of groups!
       ******************/

      /* The group number of the largest group is preserved */

      if (nmerge > 0)
      {
        for (ig1 = 0; ig1 < neigrp; ig1++)
          for (ig2 = 0; ig2 < ig1; ig2++)
            if (merge[ig1][ig2] == 1 && neigh[ig1] != neigh[ig2])
            {
              if (groups[neigh[ig1]].Mass > groups[neigh[ig2]].Mass)
              {
                merge_groups(neigh[ig1], neigh[ig2], frag[iz].Fmax);
                large = neigh[ig1];
                small = neigh[ig2];
              }
              else
              {
                merge_groups(neigh[ig2], neigh[ig1], frag[iz].Fmax);
                small = neigh[ig1];
                large = neigh[ig2];
              }
              if (to_group == small)
                to_group = large;
              for (ig3 = 0; ig3 < neigrp; ig3++)
                if (neigh[ig3] == small)
                  neigh[ig3] = large;
            }
      }

      /* If relevant, it tries again to accrete the particle */

      if (accgrp == -1)
      {
        clean_list(neigh);

        /* Number of neighbouring groups */
        for (nn = neigrp = 0; nn < NV; nn++)
          if (neigh[nn] > FILAMENT)
            neigrp++;

        best_ratio = pow(10. * subbox.Lgwbl[_x_], 2.0);
        accgrp = -1;
        for (ig1 = 0; ig1 < neigrp; ig1++)
        {
          condition_for_accretion(3, ibox, jbox, kbox, iz, frag[iz].Fmax, neigh[ig1], &d2, &r2);
          ratio = d2 / r2;
          if (ratio < best_ratio)
          {
            best_ratio = ratio;
            accgrp = ig1;
          }
        }

        if (best_ratio < 1)
        {
          accrflag = 1;
          to_group = neigh[accgrp];
          accretion(neigh[accgrp], ibox, jbox, kbox, iz, frag[iz].Fmax);
        }
        else
        {
          /* If the point has not been accreted at all: */
          groups[FILAMENT].Mass++;
          group_ID[iz] = FILAMENT;
          linking_list[iz] = iz;
        }
      }
    }
    else
    {
      /**********************************************************************
                              FOURTH CASE: FILAMENTS
       **********************************************************************/
      groups[FILAMENT].Mass++;
      group_ID[iz] = FILAMENT;
      linking_list[iz] = iz;

      /* end of cases */
    }

    /* Checks whether to accrete all the neighbouring filaments;
       first it checks conditions for all filament particles,
       then it accretes those that should */
    if (accrflag && nf && !skip)
    {
      for (ifil = 0; ifil < nf; ifil++)
      {
        condition_for_accretion(4, fil_list[ifil][0], fil_list[ifil][1], fil_list[ifil][2],
                                fil_list[ifil][3], frag[iz].Fmax, to_group, &d2, &r2);
        if (d2 < r2)
          fil_list[ifil][3] *= -1;
      }

      for (ifil = 0; ifil < nf; ifil++)
        if (fil_list[ifil][3] < 0)
        {
          fil_list[ifil][3] *= -1;
          accretion(to_group, fil_list[ifil][0], fil_list[ifil][1],
                    fil_list[ifil][2], fil_list[ifil][3], frag[iz].Fmax);
          groups[FILAMENT].Mass--;
        }
    }

    /************************************************************************
                        END OF DO-CYCLE ON COLLAPSED POINTS
     ************************************************************************/

    /* Fraction of steps done */
    if (!ThisTask && !(iz % nstep_p))
      printf("[%s] *** %3d%% done, F = %6.2f,  z = %6.2f\n", fdate(),
             iz / (nstep_p) * 20, frag[iz].Fmax,
             frag[iz].Fmax - 1.0);
  }

  return 0;
}

int update_map(unsigned int *nadd)
{

  int group, ig, jg, kg, size, size2, rr, i, j, k, i1, j1, k1;
  memset(frag_map_update, 0, subbox.maplength * sizeof(unsigned int));
  nadd[0] = nadd[1] = 0;

  for (group = FILAMENT + 1; group < ngroups; group++)
  {
    ig = (int)(groups[group].Pos[0] + 0.5);
    jg = (int)(groups[group].Pos[1] + 0.5);
    kg = (int)(groups[group].Pos[2] + 0.5);
    size = (int)(params.BoundaryLayerFactor * pow((double)groups[group].Mass / 4.188790205, 0.333333333333333) + 0.5);
    size2 = size * size;

    for (i1 = ig - size; i1 < ig + size; i1++)
    {
      if (i1 < 0 || i1 >= subbox.Lgwbl[_x_])
      {
        if (subbox.pbc[_x_])
          i = (i1 < 0 ? i1 + subbox.Lgwbl[_x_] : i1 - subbox.Lgwbl[_x_]);
        else
          i = -1;
      }
      else
        i = i1;

      for (j1 = jg - size; j1 < jg + size; j1++)
      {
        if (j1 < 0 || j1 >= subbox.Lgwbl[_y_])
        {
          if (subbox.pbc[_y_])
            j = (j1 < 0 ? j1 + subbox.Lgwbl[_y_] : j1 - subbox.Lgwbl[_y_]);
          else
            j = -1;
        }
        else
          j = j1;

        for (k1 = kg - size; k1 < kg + size; k1++)
        {
          if (k1 < 0 || k1 >= subbox.Lgwbl[_z_])
          {
            if (subbox.pbc[_z_])
              k = (k1 < 0 ? k1 + subbox.Lgwbl[_z_] : k1 - subbox.Lgwbl[_z_]);
            else
              k = -1;
          }
          else
            k = k1;

          if (i < 0 || j < 0 || k < 0)
          {
            nadd[1]++;
            continue;
          }

          if (!get_map_bit_coord(i, j, k))
          {
            rr = (i1 - ig) * (i1 - ig) + (j1 - jg) * (j1 - jg) + (k1 - kg) * (k1 - kg);
            if (rr <= size2)
            {
              set_mapup_bit(i, j, k);
              nadd[0]++;
            }
          }
        }
      }
    }
  }

  return 0;
}
