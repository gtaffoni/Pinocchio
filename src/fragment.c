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

#include "pinocchio.h"
#include "parallel_sort.h"
#include <sys/types.h>
#include <sys/stat.h>

// #define DEBUG

int fragment(void);
int count_peaks(int *);
void set_fragment_parameters(int);
void write_map(int);
int create_map(void);
void reorder(int *, int);
void reorder_nofrag(int *, int);
void sort_and_organize(void);
#ifdef RECOMPUTE_DISPLACEMENTS
int shift_all_displacements(void);
int recompute_group_velocities(int *);
#endif

/* The FRAG_NSUB / FRAG_ISUB / FRAG_BIND / FRAG_SAVE macros moved to
   pinocchio.h in step 2: build_groups_finalize() needs them too. */

/* Rank-local sums over the sub-boxes, reduced once per phase.  The pure-MPI
   code reduces one value per rank; here each rank contributes the sum (or
   min/max) over its own sub-boxes, so the reduced result is the same as the
   one R*T ranks would produce. */
typedef struct
{
  unsigned long long Nstored;      /* sum over sub-boxes             */
  unsigned int Nstored_min;        /* min/max over sub-boxes, for the */
  unsigned int Nstored_max;        /*   overhead report               */
  unsigned int Nneeded_max;        /* max over sub-boxes             */
  unsigned long long Npeaks;       /* sum over sub-boxes             */
  unsigned long long NgoodPeaks;   /* sum over sub-boxes             */
  unsigned long long Npeaks_need;  /* max over sub-boxes of Npeaks+2 */
  double t_distr;                  /* sum over sub-boxes             */
  int fail_peaks;                  /* a sub-box exceeded PredNpeaks  */
} frag_pass_totals;

#ifdef FRAG_OMP
static int frag_said_threads = 0;
#endif

/* Set around the parallel sort loop in frag_distribute_subboxes(), read by
   sort_and_organize() at the bottom of this file.  When it is up,
   sort_and_organize() does not time itself, does not touch cputime.sort and
   does not print: the caller owns all three, because inside the region
   fdate() has one static buffer for every thread, cputime.sort would be a
   race, the eight pairs of messages would interleave, and MPI_Wtime() would
   be called from a worker thread under MPI_THREAD_FUNNELED.

   It is a plain int, not threadprivate: it is written OUTSIDE the region and
   only read inside, so every thread reads the same settled value.  The
   caller passes nothing instead because sort_and_organize() is declared in
   two headers and called from the main body too; changing its signature to
   carry one bool would be a wider change than this. */
static int frag_sort_quiet = 0;

/* Running totals of one redistribution pass, as the pure-MPI code reported
   them for its single sub-box. */
static void frag_account_distr(frag_pass_totals *tot)
{
  tot->Nstored += subbox.Nstored;
  if (subbox.Nstored < tot->Nstored_min)
    tot->Nstored_min = subbox.Nstored;
  if (subbox.Nstored > tot->Nstored_max)
    tot->Nstored_max = subbox.Nstored;
  if (subbox.Nneeded > tot->Nneeded_max)
    tot->Nneeded_max = subbox.Nneeded;
}

/* ONE redistribution of the products into the rank's sub-boxes -- step 6a.

   Phase 1 is distribute_local() (keep_data), which makes no MPI call at all
   and runs on all the sub-boxes at once: that is the whole point of the step,
   because it is the half that grows when sub-boxes are traded for ranks.
   Phase 2 is distribute_remote(), the half that communicates, kept serial and
   in global sub-box order so that the sequence of collectives is the one R*T
   ranks would produce and only this thread ever calls MPI (FUNNELED).

   Splitting the loop in two does NOT change what lands in frag/frag_pos: the
   appends of one sub-box keep their order (keep_data first, then the peers in
   hypercube order), and nothing a sub-box does depends on another sub-box.

   map_flag        what map_to_be_used must be during the pass;
   reset_nneeded   whether the cursor restarts from zero (it does not on the
                   second turn, which tops up what the first one stored);
   do_sort         whether sort_and_organize() follows, as in the segment loop;
   tot             running totals, or NULL where the caller keeps none. */
static int frag_distribute_subboxes(int map_flag, int reset_nneeded, int do_sort,
                                    frag_pass_totals *tot)
{
#if defined(USE_DISTRIBUTE_ALLTOALL) && !defined(CLASSIC_FRAGMENTATION)
  dist_carry carry[FRAG_NSUB];
  int err = 0;

  /* the barrier each call used to do before keep_data */
  fflush(stdout);
  MPI_Barrier(MPI_COMM_WORLD);

  double t_local = MPI_Wtime();

#ifdef FRAG_OMP
  /* Said once per run, on rank 0: it is the one line that tells whether the
     local half really ran on several threads.  num_threads() overrides
     OMP_NUM_THREADS, so the acceptance test, which pins OMP_NUM_THREADS=1 to
     keep everything else deterministic, still exercises the parallel path. */
  if (!ThisTask && !frag_said_threads)
  {
    frag_said_threads = 1;
#pragma omp parallel num_threads(NFragThreads) if (NFragThreads > 1)
    {
      if (!omp_get_thread_num())
        printf("[FRAG_OMP] redistribution: local half on %d thread(s), %d sub-box(es) per rank\n",
               omp_get_num_threads(), FRAG_NSUB);
    }
    fflush(stdout);
  }

#pragma omp parallel for num_threads(NFragThreads) schedule(static, 1) \
    reduction(+ : err) if (NFragThreads > 1)
#endif
  for (int isub = 0; isub < FRAG_NSUB; isub++)
  {
    FRAG_BIND(isub);
    /* map_to_be_used is threadprivate: a worker thread does NOT inherit the
       value the driving thread had, so it is set here, in the loop body. */
    map_to_be_used = map_flag;
    if (reset_nneeded)
      subbox.Nneeded = 0;
    err += (distribute_local(carry + isub) != 0);
    FRAG_SAVE(isub);
  }

  if (err)
    return 1;

  /* The per-sub-box t_keep in the phase report is now the time of ONE THREAD,
     which is not what the phase costs: with T threads running together each
     one slows down a little and the sum over the sub-boxes grows while the
     wall-clock falls.  This is the number that says what the local half cost. */
  t_local = MPI_Wtime() - t_local;
  if (!ThisTask)
  {
    double t_keep_sum = 0.0, t3[3] = {0.0, 0.0, 0.0};
    for (int isub = 0; isub < FRAG_NSUB; isub++)
    {
      t_keep_sum += carry[isub].t_keep;
      for (int k = 0; k < 3; k++)
        t3[k] += carry[isub].t_keep3[k];
    }
    printf("[FRAG_OMP] local half: %10.3f s wall-clock, %10.3f s summed over the %d sub-box(es)\n",
           t_local, t_keep_sum, FRAG_NSUB);
    /* The three passes keep_data() makes over the same cells, summed over the
       sub-boxes like the line above.  Until now their split could only be
       deduced from the remote half's timers; this measures it.  Value in the
       third field, like the other [FRAG_OMP] lines, so the same awk sums it;
       the other two are in the sixth and ninth. */
    printf("[FRAG_OMP] keep_data: %10.3f s build, %10.3f s filter, %10.3f s copy, summed over the %d sub-box(es)\n",
           t3[0], t3[1], t3[2], FRAG_NSUB);
    fflush(stdout);
  }

  for (int isub = 0; isub < FRAG_NSUB; isub++)
  {
    FRAG_BIND(isub);
    map_to_be_used = map_flag;
    if (distribute_remote(carry + isub))
      return 1;
    if (tot)
      frag_account_distr(tot);
    FRAG_SAVE(isub);
  }

  /* The sorts, OUT of the loop above and one thread per sub-box.

     They were inside it only because that is where the pure-MPI code has
     them, one per rank.  They do not belong there: sort_and_organize() is
     arena-local -- frag, frag_pos, indices, indicesY, sorted_pos, pos_index
     and subbox are all threadprivate and bound by FRAG_BIND -- and it
     contains no MPI, so there is nothing that forces it to wait for the
     sub-box before it.  Left in the serial loop it cost 11.7 of the 56.5 s of
     Redistribution at 320^3 on (R=4,T=8), with seven threads idle.

     frag_account_distr() stays in the loop above: it reads subbox.Nstored and
     subbox.Nneeded, which the sort does not change, so the running totals are
     the same as before -- and it accumulates into a single `tot`, which in a
     parallel region would need a reduction for no gain.

     Memory: with buf_idx == NULL the radix sort allocates its own scratch,
     N ints, and frees it.  T sub-boxes sorting together means T of those
     alive at once instead of one. */
  if (do_sort)
  {
    double t_wall = MPI_Wtime();
    double t_each[FRAG_NSUB];

    frag_sort_quiet = 1;
#ifdef FRAG_OMP
#pragma omp parallel for num_threads(NFragThreads) schedule(static, 1) \
    if (NFragThreads > 1)
#endif
    for (int isub = 0; isub < FRAG_NSUB; isub++)
    {
      FRAG_BIND(isub);
#if defined(_OPENMP)
      t_each[isub] = omp_get_wtime();
#else
      t_each[isub] = 0.0;
#endif
      sort_and_organize();
#if defined(_OPENMP)
      t_each[isub] = omp_get_wtime() - t_each[isub];
#endif
      FRAG_SAVE(isub);
    }
    frag_sort_quiet = 0;

    /* The master thread comes out of the region bound to whichever sub-box it
       ran, and before this change the function always returned with the LAST
       sub-box bound.  Restore that, so that nothing downstream can depend on
       a binding that silently changed. */
    FRAG_BIND(FRAG_NSUB - 1);

    /* cputime.sort gets the WALL CLOCK of the whole loop, which is what the
       phase costs.  The sum over the sub-boxes -- thread time, T times
       larger -- is printed beside it and not accumulated anywhere, so that
       the final table cannot be misread the way the per-sub-box keep_data
       numbers were. */
    t_wall = MPI_Wtime() - t_wall;
    cputime.sort += t_wall;
    if (!ThisTask)
    {
      double t_sum = 0.0;
      for (int isub = 0; isub < FRAG_NSUB; isub++)
        t_sum += t_each[isub];
      printf("[FRAG_OMP] sort: %10.3f s wall-clock, %10.3f s summed over the %d sub-box(es)\n",
             t_wall, t_sum, FRAG_NSUB);
      fflush(stdout);
    }
  }
#else
  /* CLASSIC_FRAGMENTATION or the old hypercube distribute(): one call per
     sub-box, exactly as before, nothing split and nothing parallel */
  for (int isub = 0; isub < FRAG_NSUB; isub++)
  {
    FRAG_BIND(isub);
    map_to_be_used = map_flag;
    if (reset_nneeded)
      subbox.Nneeded = 0;
#ifdef USE_DISTRIBUTE_ALLTOALL
    if (distribute_alltoall())
#else
    if (distribute())
#endif
      return 1;
    if (do_sort)
      sort_and_organize();
    if (tot)
      frag_account_distr(tot);
    FRAG_SAVE(isub);
  }
#endif

  return 0;
}

/* Per-sub-box state dump, keyed on the GLOBAL sub-box index so that a run
   with (R, T) can be compared line by line against one with (R*T, 1): at
   T==1 the global index is just ThisTask.  Enabled by FRAG_OMP_DUMP_SUBBOX,
   which is also honoured by the non-FRAG_OMP build so that the reference
   side of the comparison can be produced from it. */
static int frag_dump_subbox = -1;

/* FRAG_OMP_DISTRIBUTE_ONLY stops the run right after the redistribution and
   sorting phase, before the causal loop, and is what makes step 1 testable on
   its own: the sub-box loop below is in place but the segment loop still walks
   a single sub-box, so a T>1 run must NOT be allowed to reach it and write a
   partial catalog.  It returns a failure status for exactly that reason --
   never exit 0 on an incomplete result.  Honoured by both builds so that the
   (R, T) side and the (R*T, 1) reference side stop at the same point. */
static int frag_distribute_only = -1;
/* FRAG_OMP_WALK_ONLY: run the causal loop over the T sub-boxes and the output
   state machine, but do NOT write the catalogs.  At T>1 the output functions
   still serve a single bound arena -- aggregating them over the sub-boxes is
   step 3 -- so writing would produce files that look complete and are not.
   This hatch is what makes the state machine testable before step 3. */
static int frag_walk_only = -1;

/* FNV-1a over the bytes handed to it; only equality of the result matters */
static unsigned long long frag_hash(unsigned long long h, const void *p, size_t n)
{
  const unsigned char *b = (const unsigned char *)p;
  for (size_t i = 0; i < n; i++)
  {
    h ^= (unsigned long long)b[i];
    h *= 1099511628211ULL;
  }
  return h;
}

static void frag_dump_state(int turn, const char *where)
{
  if (frag_dump_subbox < 0)
    frag_dump_subbox = (getenv("FRAG_OMP_DUMP_SUBBOX") != NULL);
  if (!frag_dump_subbox)
    return;

  /* Checksums over the CANONICAL views, which is the whole point: the arrival
     order of the payloads into frag[] differs between (R, T) and (R*T, 1),
     because the sender-side decompositions differ, so a hash in arrival order
     would differ for a legitimate reason and prove nothing.  After
     sort_and_organize the arrays themselves are canonical -- reorder() permutes
     frag[] and frag_pos[] in place into Fmax-descending order (ties by
     frag_pos ascending), and sorted_pos[] is the position-ascending list -- so
     the canonical view IS the array order.  Note that indices[] must NOT be
     used here: by the end of sort_and_organize it holds the position-ascending
     permutation, not the Fmax one. */
  unsigned long long h_fmax = 1469598103934665603ULL;
  for (unsigned int i = 0; i < subbox.Nstored; i++)
  {
    h_fmax = frag_hash(h_fmax, &frag[i].Fmax, sizeof(frag[i].Fmax));
    h_fmax = frag_hash(h_fmax, &frag_pos[i], sizeof(frag_pos[i]));
  }
  unsigned long long h_pos = 1469598103934665603ULL;
#ifndef CLASSIC_FRAGMENTATION
  for (unsigned int i = 0; i < subbox.Nstored; i++)
    h_pos = frag_hash(h_pos, &sorted_pos[i], sizeof(sorted_pos[i]));
#endif

  printf("[FRAG_OMP dump] sub=%04d turn=%d %-12s "
         "stabl=(%d,%d,%d) Lgwbl=(%d,%d,%d) "
         "Npart=%u Nstored=%u Nneeded=%u Npeaks=%d NgoodPeaks=%d ngroups=%d "
         "h_fmax=%016llx h_pos=%016llx\n",
         ThisTask * FRAG_NSUB + FRAG_ISUB, turn, where,
         subbox.stabl[_x_], subbox.stabl[_y_], subbox.stabl[_z_],
         subbox.Lgwbl[_x_], subbox.Lgwbl[_y_], subbox.Lgwbl[_z_],
         subbox.Npart, subbox.Nstored, subbox.Nneeded,
         subbox.Npeaks, subbox.NgoodPeaks, ngroups,
         h_fmax, h_pos);
  fflush(stdout);
}

void set_fragment_parameters(int order)
{

#ifndef TWO_LPT
  order = 1;
#else
#ifndef THREE_LPT
  if (order > 2)
    order = 2;
#else
  if (order > 3)
    order = 3;
#endif
#endif

  /* Parameters for the simulation */

  f_200 = 0.171;
  switch (order)
  {
  case 1:
#ifdef USE_SIM_PARAMS
    f_m = f_a = 0.495;
    f_rm = -0.075;
    espo = 0.852;
    f_ra = 0.500;
#else
    f_m = f_a = 0.505;
    f_rm = 0.000;
    espo = 0.820;
    f_ra = 0.300;
#endif
    sigmaD0 = 1.7;
    break;

  case 2:
#ifdef USE_SIM_PARAMS
    f_m = f_a = 0.475;
    f_rm = -0.020;
    espo = 0.780;
    f_ra = 0.650;
#else
    f_m = f_a = 0.501;
    f_rm = 0.052;
    espo = 0.745;
    f_ra = 0.334;
#endif
    sigmaD0 = 1.5;
    break;

  case 3:
#ifdef USE_SIM_PARAMS
    f_m = f_a = 0.455;
    f_rm = 0.000;
    espo = 0.755;
    f_ra = 0.700;
#else
    f_m = f_a = 0.5024;
    f_rm = 0.1475;
    espo = 0.6852;
    f_ra = 0.4584;
#endif
    sigmaD0 = 1.2;
    break;

  default:
    break;
  }
}

static int index_compare_F(const void *a, const void *b)
{
  if (frag[*((int *)a)].Fmax == frag[*((int *)b)].Fmax)
    /* Deterministic tiebreaker: use unique Lagrangian position so that
       repeated calls to sort_and_organize (after redistribute) always
       produce the same particle ordering.  Without this, qsort is free
       to place tied-Fmax particles in any order, which changes across
       redistributions and silently corrupts group_ID / linking_list. */
    return frag_pos[*((int *)a)] - frag_pos[*((int *)b)];
  else if (frag[*((int *)a)].Fmax > frag[*((int *)b)].Fmax)
    return -1;
  else
    return 1;
}

static int index_compare_P(const void *a, const void *b)
{
  if (frag_pos[*((int *)a)] == frag_pos[*((int *)b)])
    return 0;
  else if (frag_pos[*((int *)a)] < frag_pos[*((int *)b)])
    return -1;
  else
    return 1;
}

int fragment_driver()
{
  /* This routine can be edited to call fragmentation for many combinations
     of fragment parameters */

  if (!ThisTask)
    printf("\n[%s] Second part: fragmentation of the collapsed medium\n", fdate());

  /* parameters are assigned in the standard way */
  set_fragment_parameters(ORDER_FOR_GROUPS);

  /* reallocates the memory */
  if (reallocate_memory_for_fragmentation())
    return 1;

  if (fragment())
    return 1;

  return 0;
}

/* ---------------------------------------------------------------------------
   The collective write of the outputs that have fallen due.

   build_groups() does not write any more: it advances its own sub-box's iout
   and hands control back (the long comment there explains why it cannot
   write).  This function writes the outputs that EVERY sub-box of this rank
   and EVERY rank agrees are due, which is the minimum of their iout.

   Why the minimum over the sub-boxes: the catalog of output i must contain
   the halos of all of them, so it cannot be written until the last one has
   walked past that redshift.  A sub-box that is DONE has iout == outputs.n
   and so never holds the others back, which is the right semantics: its halos
   are final and keep contributing to every later output.

   Why the minimum over the RANKS too, which the original did not do:
   write_catalog(), compute_mf() and write_histories() are collective, so
   every rank must call them the same number of times.  Each rank advances
   iout from its own particles' collapse times, and the while cycle that used
   to live in build_groups could advance it by two on one rank and by one on
   another whenever no particle of the first rank collapses between two
   requested redshifts -- exactly the case its own comment described.  Those
   ranks would then issue a different number of collective writes and the run
   would hang.  The minimum removes that: a rank that ran ahead writes the
   extra output at the next segment, when the others have caught up.  In every
   run that works today no such gap occurs, the minimum equals what each rank
   had on its own, and nothing changes.
   --------------------------------------------------------------------------- */
static int frag_write_due_outputs(int *iout_written)
{
  int due_local = outputs.n, due;
  double cputmp;

  for (int isub = 0; isub < FRAG_NSUB; isub++)
  {
    int sub_iout = bg_state_of(isub)->iout;
    if (sub_iout < due_local)
      due_local = sub_iout;
  }

  MPI_Allreduce(&due_local, &due, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (due > outputs.n)
    due = outputs.n;

  if (due < due_local && !ThisTask)
    printf("[%s] NOTE: output %d fell between two consecutive collapse times on "
           "another task; writing up to %d and letting the others catch up\n",
           fdate(), due, due - 1);

  if (frag_walk_only)
  {
    /* The hatch that exercises the state machine without writing anything.
       Since step 3 the output functions do aggregate the sub-boxes, so this is
       no longer a way of avoiding a wrong catalog: it is a way of timing and
       instrumenting the causal loop alone. */
    while (*iout_written < due)
    {
      if (!ThisTask)
        printf("[FRAG_OMP walk] output %d (z=%7.4f) is due here; not written\n",
               *iout_written, outputs.z[*iout_written]);
      (*iout_written)++;
    }
    return 0;
  }

  while (*iout_written < due)
  {
    int iout = *iout_written;

    cputmp = MPI_Wtime();

    if (!ThisTask)
      printf("[%s] Writing output at z=%f\n", fdate(),
             outputs.z[iout]);

    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);

    /* halo catalog */
    if (write_catalog(iout))
      return 1;

#ifdef FRAG_INSTRUMENT
    /* LOCALITY Metric G: scan final halos at this output redshift. The group
       state here corresponds exactly to outputs.F[iout] (same F used by
       write_catalog), so q2x() places members at the correct Eulerian
       positions. Read-only: never mutates groups/frag/linking_list.

       One pass per sub-box, like the catalog: the scan reads only per-arena
       pointers (groups, linking_list, frag_pos, subbox) and accumulates into
       the rank-wide histograms of fragi_z[], so the sum over the arenas is the
       same quantity that R*T ranks would have accumulated. */
    for (int isub = 0; isub < FRAG_NSUB; isub++)
    {
      FRAG_BIND(isub);
      fragi_scan_final_halos(iout, outputs.F[iout]);
    }
#endif

    /* halo mass function */
    if (compute_mf(iout))
      return 1;

    /* merger histories, only at the last redshift */
    if (iout == outputs.n - 1)
    {
      if (write_histories())
        return 1;
    }

    cputime.io += MPI_Wtime() - cputmp;

    (*iout_written)++;
  }

  /* The output functions bind each sub-box in turn and do not restore
     anything: leave a defined one bound for whoever comes next. */
  FRAG_BIND(0);

  return 0;
}

int fragment()
{
  /* This function is the driver for fragmentation of collapsed medium
     and construction of halo catalogs */

#ifndef CLASSIC_FRAGMENTATION
  unsigned int nadd[2];
#endif
  double BestPredPeakFactor;
  unsigned long long mynadd[2], nadd_all[2], maxneed = 0;
  double tmp;

  if (frag_dump_subbox < 0)
    frag_dump_subbox = (getenv("FRAG_OMP_DUMP_SUBBOX") != NULL);
  if (frag_distribute_only < 0)
    frag_distribute_only = (getenv("FRAG_OMP_DISTRIBUTE_ONLY") != NULL);
  if (frag_walk_only < 0)
    frag_walk_only = (getenv("FRAG_OMP_WALK_ONLY") != NULL);

  /* timing */
  cputime.frag = MPI_Wtime();
  cputime.group = cputime.sort = cputime.distr = 0.0;
#ifdef PLC
  cputime.plc = cputime.plc_span = 0.0;
  cputime.plc_sync = cputime.plc_io = cputime.plc_check = cputime.plc_final = 0.0;
#endif

#ifndef CLASSIC_FRAGMENTATION
  /* The Fmax bitmap, built here and only here: every pass of the
     redistribution consults it and nobody writes products[].Fmax or
     outputs.Flast once fmax is over.  It is inside the Fragmentation timer on
     purpose -- it is work this phase does -- and its cost is printed so that
     it can be weighed against what it saves. */
  {
    /* FRAG_OMP_NO_FMAXMAP: run without the bitmap.  Two uses, both needed.
       It exercises the fallback branch of update_distmap(), which otherwise
       never runs -- the bitmap is never absent -- and so would never be
       tested.  And it gives the A/B of the bitmap itself inside ONE binary,
       which is the only honest way to measure what it is worth: rebuilding
       without the patch changes other things too. */
    static int no_fmaxmap = -1;
    static int said_code = 0;

    if (no_fmaxmap < 0)
    {
      /* "0" and the empty string mean OFF: a hatch that cannot be turned off
         by setting it to zero is a trap for whoever reads the script. */
      const char *e = getenv("FRAG_OMP_NO_FMAXMAP");
      no_fmaxmap = (e != NULL && *e != '\0' && strcmp(e, "0") != 0);

      /* The hatch is a measuring instrument.  If it reaches some ranks and
         not others -- the usual cause is a launcher that does not forward the
         environment, see the -x list in accept/config.sh -- the run mixes the
         two code paths and the timings mean nothing, while the catalogs stay
         identical and hide it.  Better to stop than to hand over a number
         nobody can interpret.  Collective: every rank runs this block, once
         per run. */
      {
        int lo, hi;
        MPI_Allreduce(&no_fmaxmap, &lo, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&no_fmaxmap, &hi, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (lo != hi)
        {
          if (!ThisTask)
            printf("ERROR: FRAG_OMP_NO_FMAXMAP is set on some ranks and not on others.\n"
                   "       The run would mix the two code paths and the A/B would be\n"
                   "       meaningless.  Give it to every rank or to none (with mpirun,\n"
                   "       the variable must be in the -x list of launch()).\n");
          fflush(stdout);
          return 1;
        }
      }
    }

    /* One line per run that says WHICH generation of this code is running,
       independent of the number of segments and of FRAG_OMP: the sort line
       only appears when do_sort is used, which needs more than one segment,
       and a run with a single output would otherwise look like the previous
       tree.  run_anchor.sh and compare_trees.sh read the TAG after "code:",
       which is why it starts with a date and has to be bumped by whoever
       changes this part: two generations that print the same tag cannot be
       told apart, and compare_trees.sh compares the two trees' tags to tell
       whether a comparison means anything. */
    if (!ThisTask && !said_code)
    {
      said_code = 1;
      printf("[%s] [FRAG_OMP] code: 20261125c hypercube split three ways"
             " (same-sock/cross-sock/off-node) by machine and NUMA node,"
             " exact against pack+send+recv+unpack; chunk size reported\n",
             fdate());
      fflush(stdout);
    }

    if (no_fmaxmap)
    {
      fmaxmap_free(); /* so that a second call cannot find one in place */
      if (!ThisTask)
        printf("[%s] FRAG_OMP_NO_FMAXMAP is set: no Fmax bitmap, Fmax tested cell by cell\n",
               fdate());
    }
    else
    {
      tmp = MPI_Wtime();
      if (fmaxmap_build())
        return 1;
      tmp = MPI_Wtime() - tmp;
      if (!ThisTask)
        printf("[%s] Fmax bitmap built, cputime = %14.6f\n", fdate(), tmp);
    }
  }
#endif

  /* In the updated code, fragmentation is performed twice;
     in the first turn a quick fragmentation is performed to locate
     halos and determine the interesting particles; velocities are not updated;
     in the second turn the full fragmentation is performed, segmentation is applied
     and velocities are updated.
     For the classic fragmentation the first turn is skipped */

#ifdef CLASSIC_FRAGMENTATION
#define START_TURN 1
#else
#define START_TURN 0
  int all_pbc = (subbox.pbc[_x_] && subbox.pbc[_y_] && subbox.pbc[_z_]);
#endif

  for (int turn = START_TURN; turn < 2; turn++)
  {

#ifndef CLASSIC_FRAGMENTATION
    if (!turn)
    {

      if (!ThisTask)
        printf("[%s] Creating map of needed particles\n", fdate());

      /* it creates the map by setting to 1 the well-resolved region.
         One thread per sub-box: create_map() touches only frag_map_update and
         subbox, both per-arena, so the sub-boxes are independent and the order
         cannot matter.  A return from inside a parallel region is not allowed,
         so the error leaves the loop in a reduction, as it already does for
         distribute_local(). */
      int map_err = 0;
#ifdef FRAG_OMP
#pragma omp parallel for num_threads(NFragThreads) schedule(static, 1) \
    reduction(+ : map_err) if (NFragThreads > 1)
#endif
      for (int isub = 0; isub < FRAG_NSUB; isub++)
      {
        FRAG_BIND(isub);
        map_err += (create_map() != 0);
        FRAG_SAVE(isub);
      }

      if (map_err)
        return 1;

      /* the rest of the first turn is skipped if there are PBCs in all directions */
      if (all_pbc)
        continue;
    }
    else if (!all_pbc)
    {

      /* it updates the map by adding spheres around halos in the boundary layer */
      if (!ThisTask)
        printf("[%s] Updating map of needed particles\n", fdate());

      /* update_map() zeroes its own output, so the per-sub-box counts have to
         be accumulated here to give the rank total that gets reduced below.
         One thread per sub-box, as for create_map() above.  The counters are
         scalars and not nadd[0]/nadd[1] because an array-element reduction
         needs OpenMP 4.5; the cast back to unsigned int reproduces the old
         arithmetic bit for bit. */
      unsigned long long add_needed = 0, add_beyond = 0;
#ifdef FRAG_OMP
#pragma omp parallel for num_threads(NFragThreads) schedule(static, 1) \
    reduction(+ : add_needed, add_beyond) if (NFragThreads > 1)
#endif
      for (int isub = 0; isub < FRAG_NSUB; isub++)
      {
        unsigned int nadd_sub[2];
        FRAG_BIND(isub);
        update_map(nadd_sub);
        add_needed += nadd_sub[0];
        add_beyond += nadd_sub[1];
        FRAG_SAVE(isub);
      }

      nadd[0] = (unsigned int)add_needed;
      nadd[1] = (unsigned int)add_beyond;

      mynadd[0] = nadd[0];
      mynadd[1] = nadd[1];
      MPI_Reduce(mynadd, nadd_all, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

      if (!ThisTask)
      {
        printf("[%s] Requesting %llu particles from the boundary layer\n",
               fdate(), (unsigned long long)nadd_all[0]);
        if (nadd_all[1])
          printf("WARNING: %llu requested particles lie beyond the boundary layer, some halos may be inaccurate\n",
                 (unsigned long long)nadd_all[1]);
      }
    }

    /* redistribution of products for queried particles */
    if (!ThisTask)
      printf("[%s] Starting %s re-distribution of products\n", fdate(), (turn ? "second" : "first"));
#else

    if (!ThisTask)
      printf("[%s] Starting re-distribution of products\n", fdate());

#endif

    frag_pass_totals tot = {0};
    tot.Nstored_min = UINT_MAX;

    /* distribution of products from the fft space to the subbox space.
       The time reported is the WALL-CLOCK of the whole pass, not the sum of
       the per-sub-box times: with the local half running on all the sub-boxes
       at once the two stop being the same number, and it is the wall-clock
       that belongs in the Redistribution line of the summary. */
    tmp = MPI_Wtime();
    if (frag_distribute_subboxes(0, !turn, 0, &tot))
      return 1;
    tot.t_distr = MPI_Wtime() - tmp;

    tmp = tot.t_distr;
    cputime.distr += tmp;

    if (!ThisTask)
      printf("[%s] Re-distribution of products done, cputime = %14.6f\n", fdate(), tmp);

#ifndef CLASSIC_FRAGMENTATION
    if (tot.Nneeded_max > subbox.Nalloc)
    {
      /* Nneeded_max is the worst sub-box of this rank: Nalloc is sized per
         sub-box, so the budget advice must be driven by the worst one */
      if (turn)
      {
        printf("CRITICAL WARNING in Task %d: it allocated %d but received %d particles\n",
               ThisTask, subbox.Nalloc, tot.Nneeded_max);
        printf("The required overhead is %f\n", (float)tot.Nneeded_max / (float)MyGrids[0].ParticlesPerTask);
        printf("Please increase MaxMemPerParticle by at least %d and start again\n",
               (int)((float)(tot.Nneeded_max - subbox.Nalloc) / (float)MyGrids[0].ParticlesPerTask *
                     (sizeof(product_data) + FRAGFIELDS * sizeof(int))) +
                   1 + (int)params.MaxMemPerParticle);
        if (params.ExitIfExtraParticles)
          return 1;
      }
      else
      {
        printf("ERROR in Task %d: the number of allocated particles (%d) is WAY too small! I need at least %d\n",
               ThisTask, subbox.Nalloc, tot.Nneeded_max);
        printf("The required overhead is %f\n", (float)tot.Nneeded_max / (float)MyGrids[0].ParticlesPerTask);
        printf("Please increase MaxMemPerParticle to at least %d and start again\n",
               (int)((float)(tot.Nneeded_max - subbox.Nalloc) / (float)MyGrids[0].ParticlesPerTask *
                     (sizeof(product_data) + FRAGFIELDS * sizeof(int))) +
                   1 + (int)params.MaxMemPerParticle);
        return 1;
      }
    }

    /* memory checks on the redistributed particles.  Each rank contributes
       the sum over its own sub-boxes, so the reduced value is the one R*T
       ranks would report. */
    mynadd[0] = tot.Nstored;
    MPI_Reduce(mynadd, nadd_all, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (!ThisTask)
      printf("[%s] %s re-distribution of Fmax done, %llu particles stored by all tasks, average overhead: %f, cputime = %14.6f\n",
             fdate(), (turn ? "Second" : "First"), (unsigned long long)nadd_all[0],
             (float)nadd_all[0] / (float)MyGrids[0].Ntotal, tmp);

    /* smallest/largest overhead is per sub-box, not per rank */
    mynadd[0] = tot.Nstored_min;
    MPI_Reduce(mynadd, nadd_all, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
    mynadd[0] = tot.Nstored_max;
    MPI_Reduce(mynadd, nadd_all + 1, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (!ThisTask)
      printf("[%s] Smallest and largest overhead: %f, %f\n", fdate(),
             (float)nadd_all[0] / (float)MyGrids[0].ParticlesPerTask,
             (float)nadd_all[1] / (float)MyGrids[0].ParticlesPerTask);

    /* warn if MaxMemPerParticle is significantly larger than needed */
    if (turn)
    {
      unsigned int maxNneeded;
      MPI_Reduce(&tot.Nneeded_max, &maxNneeded, 1, MPI_UNSIGNED, MPI_MAX, 0, MPI_COMM_WORLD);
      MPI_Bcast(&maxNneeded, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);

      if (subbox.Nalloc > (unsigned int)(1.5 * maxNneeded))
      {
        size_t other_mem = memory.prods + memory.groups
#ifdef RECOMPUTE_DISPLACEMENTS
                           + memory.fields_to_keep + memory.fft
#endif
            ;
        /* recommended value: enough for 1.2 * maxNneeded */
        int recommended = (int)((other_mem +
                                 (size_t)(1.2 * maxNneeded + 10) *
                                     (sizeof(product_data) + FRAGFIELDS * sizeof(int))) /
                                MyGrids[0].ParticlesPerTask) +
                          1;

        if (!ThisTask)
        {
          printf("WARNING: MaxMemPerParticle (%d) is significantly larger than needed.\n",
                 (int)params.MaxMemPerParticle);
          printf("         Nalloc=%d but the maximum Nneeded across all tasks is only %d (ratio %.2f).\n",
                 subbox.Nalloc, maxNneeded, (float)subbox.Nalloc / (float)maxNneeded);
          printf("         Excess memory wastes cache and bandwidth during distribution.\n");
          printf("         Consider reducing MaxMemPerParticle to ~%d.\n", recommended);
        }
      }
    }

#endif

    /* Second per-sub-box phase: fold the update map into the loaded-particle
       map, sort by collapse time, count the peaks and clear the group arrays.
       One thread per sub-box, for the same reason as the sorts before it: it
       is all arena-local -- frag, frag_pos, indices, sorted_pos, pos_index,
       frag_map, group_ID, linking_list, groups, wheretoplace_mycat and subbox
       are threadprivate and bound by FRAG_BIND -- and there is no MPI inside.
       count_peaks() writes nothing outside the arena: it reads frag,
       frag_pos, indices and subbox, and find_location() reads pos_index.
       The reductions that follow the loop are rank-wide and stay outside it,
       exactly as they sit outside the ranks in MPI.

       Measured at 320^3 on gen10 (16 November): this loop plus what else is
       not timed inside fragment() cost 2.65 s at (R=32,T=1) against 9.73 s at
       (R=4,T=8) -- the largest single term of the 13.2 s that still separated
       the two.

       The four rank-wide accumulators cannot go in a reduction clause as they
       stand (they are members of a struct), and two of them are not sums: so
       the sums go through plain locals and the max and the OR are folded after
       the loop, which also makes the result independent of the schedule.

       Serial when DEBUG is defined: write_map() and the peaks.dat of
       count_peaks() write FIXED file names, which T threads would open at
       once.  They were already overwriting each other once per sub-box, but a
       race is worse than an overwrite. */
    {
      double t_loop = MPI_Wtime();
      unsigned long long acc_np = 0, acc_ng = 0;
      unsigned long long need[FRAG_NSUB];
      int fail[FRAG_NSUB];
      double t_sort[FRAG_NSUB];

      for (int isub = 0; isub < FRAG_NSUB; isub++)
        t_sort[isub] = 0.0;

      frag_sort_quiet = 1;
#if defined(FRAG_OMP) && !defined(CLASSIC_FRAGMENTATION) && !defined(DEBUG)
#pragma omp parallel for num_threads(NFragThreads) schedule(static, 1) \
    reduction(+ : acc_np, acc_ng) if (NFragThreads > 1)
#endif
    for (int isub = 0; isub < FRAG_NSUB; isub++)
    {
      int ngood_sub;

      FRAG_BIND(isub);

#ifndef CLASSIC_FRAGMENTATION
    /* sets or updates the map of potentially loaded particles */
    if (!turn)
      for (int i = 0; i < subbox.maplength; i++)
        frag_map[i] = frag_map_update[i];
    else
      for (int i = 0; i < subbox.maplength; i++)
        frag_map[i] |= frag_map_update[i];

#ifdef DEBUG
    write_map(turn);
#endif

    /* this part sorts particles and reorganizes index arrays */
#if defined(_OPENMP)
    t_sort[isub] = omp_get_wtime();
#endif
    sort_and_organize();
#if defined(_OPENMP)
    t_sort[isub] = omp_get_wtime() - t_sort[isub];
#endif
#else

    /* sorting of particles according to their collapse time */
    tmp = MPI_Wtime();
    if (!ThisTask)
      printf("[%s] Starting sorting (parallel radix sort)\n", fdate());

    /* Two-pass stable radix sort: exactly equivalent to qsort(index_compare_F).
       Pass 1 (inside the function): sort indices by frag_pos ascending.
       Pass 2 (inside the function): sort the pass-1 permutation by Fmax
         descending, stably, preserving pass-1 order for equal-Fmax elements.
       Result: Fmax descending, ties broken by frag_pos ascending = index_compare_F.
       Scratch buffers:
         buf_indices -> indicesY   (not live before first build_groups)
         buf_keys    -> (uint*)sorted_pos (not live before sort_and_organize)
         buf_idx     -> NULL: allocated internally by the sort routine, avoids
                        counting scratch in FRAGFIELDS/Nalloc budget */
    parallel_radix_sort_fmax_desc_stable_by_pos(frag, frag_pos, indices, indicesY,
                                                (unsigned int *)sorted_pos, NULL,
                                                subbox.Npart);

    tmp = MPI_Wtime() - tmp;
    cputime.sort += tmp;
    if (!ThisTask)
      printf("[%s] Sorting done, total cputime = %14.6f\n", fdate(), tmp);

#endif

      /* counts the number of peaks in the sub-volume to know the number of groups */
      subbox.Npeaks = count_peaks(&ngood_sub);
      subbox.NgoodPeaks = ngood_sub;
      acc_np += (unsigned long long)subbox.Npeaks;
      acc_ng += (unsigned long long)subbox.NgoodPeaks;
      /* what THIS sub-box would have needed: space for Npeaks+2 groups */
      need[isub] = (unsigned long long)subbox.Npeaks + 2;

      /* the number of peaks was supposed to be at most 1/10 of the number of
         particles (we need space for Npeaks+2 groups).  The verdict is recorded
         and acted upon AFTER the reduction below: returning from inside the loop
         would leave the other ranks waiting in MPI_Reduce.  One printf, not
         two, so that two sub-boxes failing together cannot interleave their
         lines. */
      fail[isub] = (subbox.Npeaks + 2 > (int)subbox.PredNpeaks);
      if (fail[isub])
        printf("ERROR on task %d, sub-box %d: the number of peaks %d exceeds the predicted one (%d)\n"
               "      Please increase PredPeakFactor and restart\n",
               ThisTask, ThisTask * FRAG_NSUB + isub, subbox.Npeaks, subbox.PredNpeaks);

      /* sets arrays to zero */
      memset(group_ID, 0, subbox.Nalloc * sizeof(int));
      memset(linking_list, 0, subbox.Nalloc * sizeof(int));
      memset(groups, 0, subbox.PredNpeaks * sizeof(group_data));
      memset(wheretoplace_mycat, 0, subbox.PredNpeaks * sizeof(histories_data));
#ifdef PLC
      memset(plcgroups, 0, plc.Nmax * sizeof(plcgroup_data));
#endif

      frag_dump_state(turn, "after-peaks");
      FRAG_SAVE(isub);
    }
      frag_sort_quiet = 0;

      /* the master comes out bound to whichever sub-box it ran; the loop used
         to leave the LAST one bound */
      FRAG_BIND(FRAG_NSUB - 1);

      tot.Npeaks += acc_np;
      tot.NgoodPeaks += acc_ng;
      for (int isub = 0; isub < FRAG_NSUB; isub++)
      {
        if (need[isub] > tot.Npeaks_need)
          tot.Npeaks_need = need[isub];
        if (fail[isub])
          tot.fail_peaks = 1;
      }

      /* cputime.sort gets the sort's share of the CRITICAL PATH, i.e. the
         longest of the T sorts, which is what this loop waits for.  With
         FRAG_NSUB==1 that is the one sort's own time, so the non-FRAG_OMP
         build keeps exactly the accounting it had.  The sum is printed beside
         it and accumulated nowhere. */
      t_loop = MPI_Wtime() - t_loop;
      {
        double t_max = 0.0, t_sum = 0.0;
        for (int isub = 0; isub < FRAG_NSUB; isub++)
        {
          t_sum += t_sort[isub];
          if (t_sort[isub] > t_max)
            t_max = t_sort[isub];
        }
        cputime.sort += t_max;
        if (!ThisTask)
        {
          printf("[FRAG_OMP] peaks loop: %10.3f s wall-clock, of which sort %7.3f s on the"
                 " longest of the %d sub-box(es), %7.3f s summed\n",
                 t_loop, t_max, FRAG_NSUB, t_sum);
          fflush(stdout);
        }
      }
    }

    mynadd[0] = tot.NgoodPeaks;
    mynadd[1] = tot.Npeaks;
    MPI_Reduce(mynadd, nadd_all, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    /* worst case over ALL sub-boxes of the run, for the PredPeakFactor advice */
    mynadd[0] = tot.Npeaks_need;
    MPI_Reduce(mynadd, &maxneed, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (!ThisTask)
    {
      printf("[%s] Task 0 found %d peaks, %d in the well resolved region. Total number of peaks: %llu\n",
             fdate(), (int)tot.Npeaks, (int)tot.NgoodPeaks, (unsigned long long)nadd_all[0]);
    }

    if (tot.fail_peaks)
    {
      fflush(stdout);
      return 1;
    }

    if (turn)
    {
      /* Gives the minimal PredPeakFactor.

         The budget being advised on is PER SUB-BOX:
             PredNpeaks = ParticlesPerTask / NFragThreads / 6 * PredPeakFactor
         and the check above needs PredNpeaks >= Npeaks+2 in EVERY sub-box,
         hence the MPI_MAX of Npeaks+2 and the factor NFragThreads*6.

         NOTE (upstream defect, present with NFragThreads==1 as well): this
         used to divide the MPI_SUM of the peaks over all ranks by ONE rank's
         share of the particles, which overestimates the minimum by a factor
         NTasks -- 3.00 instead of 0.38 on 8 tasks -- while at NTasks==1 it
         returned the mean over the sub-boxes, which can fall just short of
         the maximum the check actually enforces.

         Rounded up to the printed precision so that the printed value is
         itself usable as it stands. */
      BestPredPeakFactor = (double)maxneed * (double)NFragThreads * 6.0 /
                           (double)MyGrids[0].ParticlesPerTask;
      BestPredPeakFactor = ceil(BestPredPeakFactor * 100.0) / 100.0;
    }

    if (turn && frag_distribute_only)
    {
      if (!ThisTask)
      {
        printf("[FRAG_OMP] FRAG_OMP_DISTRIBUTE_ONLY is set: the redistribution and\n");
        printf("           sorting phase completed for all %d sub-box(es) per rank.\n", FRAG_NSUB);
        printf("           Stopping here, before the causal loop, which still walks a\n");
        printf("           single sub-box.  This is a diagnostic run: NO catalog is written.\n");
      }
      fflush(stdout);
      return 1;
    }

#ifndef CLASSIC_FRAGMENTATION
    if (!turn)
    {

      /* quick fragmentation is done in a shot, one sub-box at a time */
      tmp = MPI_Wtime();

      /* STEP 6b: one thread per sub-box.  See the twin loop below for why
         the error has to travel out as a counter instead of a return, and
         cosmo.c for the accelerator sets. */
      int qerr = 0;
#pragma omp parallel num_threads(NFragThreads) reduction(+ : qerr) \
    if (FRAG_WALK_PARALLEL)
      {
        qerr += cosmo_accel_thread_begin();

#pragma omp for schedule(static, 1)
        for (int isub = 0; isub < FRAG_NSUB; isub++)
        {
          FRAG_BIND(isub);

          /* quickly generates the group catalogue */
          if (quick_build_groups(subbox.Npeaks))
            qerr++;

#ifdef SNAPSHOT
          /* Reset the zacc values written during quick_build_groups for THIS
             sub-box.  The full fragmentation below recomputes halo memberships
             and accretion times consistently.  The bound is frag_Nalloc, not
             memory.frag_prods/sizeof(product_data): under FRAG_OMP the latter is
             the sum over the T arenas while frag points at one of them, so
             striding past the end would write through groups[], the maps and the
             arenas that follow -- inside main_memory, hence invisible to ASan.
             See the matching note in allocations.c. */
          for (unsigned int i = 0; i < frag_Nalloc; i++)
            frag[i].zacc = (PRODFLOAT)-1;
#endif

          frag_dump_state(turn, "after-quick");
          FRAG_SAVE(isub);
        }

        cosmo_accel_thread_end();
      } /* omp parallel */

      /* leave the master on a defined sub-box, whatever the schedule did */
      FRAG_BIND(0);
      if (qerr)
        return 1;

      tmp = MPI_Wtime() - tmp;
      cputime.group += tmp;
      if (!ThisTask)
        printf("[%s] Quick fragmentation done, cputime = %14.6f\n", fdate(), tmp);
    }
    else
#endif
    {
      /* full fragmentation is done segmenting the redshift interval.

         Since step 2 this is two nested walks instead of one call.  The T
         sub-boxes of the rank are walked one after the other -- each is a
         private causal history, which is the whole point of the design -- but
         the write of an output is collective and must contain all of them, so
         it is hoisted out of build_groups() into frag_write_due_outputs().
         `iout_written` is the rank's cursor into the output list: it is NOT
         per sub-box, because an output is written once for all of them. */
      int iout_written = 0;

      /* A sub-box with no stored particle has no behaviour to reproduce: its
         walk is empty, so it reports DONE at the first segment, while the
         others are still walking.  In the pure-MPI code that same situation
         (a rank with Nstored == 0) makes the rank fall out of the causal loop
         early and issue its collective reduce against the other ranks' next
         collective -- it cannot work there either, which is why no golden run
         shows it.  Refuse it here, where the cause is still legible, instead
         of deadlocking later. */
      for (int isub = 0; isub < FRAG_NSUB; isub++)
      {
        FRAG_BIND(isub);
        if (subbox.Nstored == 0)
        {
          printf("ERROR on Task %d: sub-box %d stored no particle.\n",
                 ThisTask, ThisTask * FRAG_NSUB + isub);
          printf("       The causal loop has no defined behaviour for an empty sub-box.\n");
          printf("       Use fewer sub-boxes (FragThreads) or a larger grid.\n");
          fflush(stdout);
          return 1;
        }
      }

      for (int mysegment = 0; mysegment < ScaleDep.nseg; mysegment++)
      {
        ScaleDep.myseg = mysegment;

#ifdef RECOMPUTE_DISPLACEMENTS
        /* The first segment uses only the first computed velocity
     The second segment has the two velocities already loaded */
        if (mysegment >= 1)
        {
          /* computation of displacements for the next redshift */
          if (!ThisTask)
            printf("\n[%s] Computing displacements for redshift %f\n", fdate(), ScaleDep.z[mysegment]);
          tmp = MPI_Wtime();
          if (shift_all_displacements())
            return 1;
          tmp = MPI_Wtime() - tmp;
          /* No timestamp and the value as the third field, like the other
             [FRAG_OMP] lines: it makes them all summable with the same awk. */
          if (!ThisTask)
            printf("[FRAG_OMP] shift: %10.3f s wall-clock\n", tmp);

#if defined(SCALE_DEPENDENT) || defined(READ_PK_TABLE) || defined(MOD_GRAV_FR)
          /* Scale-dependent growth: must recompute derivatives via FFTs */
          if (compute_displacements(0, 0, ScaleDep.z[mysegment]))
            return 1;
#else
          /* Scale-independent growth: reuse base derivatives, rescale fields */
          if (scale_products_displacements(ScaleDep.z[mysegment - 1], ScaleDep.z[mysegment]))
            return 1;
#endif

          tmp = MPI_Wtime();
          if (!ThisTask)
            printf("[%s] Starting re-distribution of products\n", fdate());

          /* One pass over the sub-boxes, in global sub-box order, with the
             collectives kept in that same order on every rank -- the ordering
             argument is the one in pinocchio.h.  This is the call that runs
             19 times out of 21 at 320^3, so it is the one step 6a is for. */
          if (frag_distribute_subboxes(1, 1, 1, NULL))
            return 1;

          tmp = MPI_Wtime() - tmp;
          cputime.distr += tmp;
          if (!ThisTask)
            printf("[%s] Re-distribution of Fmax products done, cputime = %14.6f\n", fdate(), tmp);

          /* A separate loop, so that the timer above keeps measuring the
             redistribution alone, as it did before.  This has to run for
             EVERY sub-box, the ones that have finished their walk included:
             the redistribution brought in this segment's displacements for
             the same particles, and the group velocities are averages over
             them, so a DONE sub-box whose velocities were not refreshed would
             have its final halos placed with the previous segment's
             velocities in all the outputs still to come. */
          /* One thread per sub-box, like every other loop over the
             sub-boxes.  What used to prevent it was not the arithmetic --
             each sub-box averages its own groups over its own linking_list,
             all arena-local -- but a collective: recompute_group_velocities()
             ended with an MPI_Reduce of a diagnostic counter, and T threads
             entering MPI_Reduce together is forbidden under
             MPI_THREAD_FUNNELED and a deadlock waiting to happen.  The
             collective now lives here, after the join, once per segment
             instead of T times. */
          {
            double t_rgv = MPI_Wtime();
            int rerr = 0;
            int bad[FRAG_NSUB];

#ifdef FRAG_OMP
#pragma omp parallel for num_threads(NFragThreads) schedule(static, 1) \
    reduction(+ : rerr) if (NFragThreads > 1)
#endif
            for (int isub = 0; isub < FRAG_NSUB; isub++)
            {
              FRAG_BIND(isub);
              bad[isub] = 0;
              rerr += (recompute_group_velocities(&bad[isub]) != 0);
              FRAG_SAVE(isub);
            }

            /* the loop used to return with the LAST sub-box bound, and the
               dprintf below still reads subbox.Nstored */
            FRAG_BIND(FRAG_NSUB - 1);

            {
              int bad_rank = 0, bad_total = 0;
              for (int isub = 0; isub < FRAG_NSUB; isub++)
                bad_rank += bad[isub];
              if (bad_rank)
                printf("ERROR on Task %d: %d groups had linking_list walk issues\n",
                       ThisTask, bad_rank);
              /* every rank reaches this, error or not: leaving a rank out of
                 a collective hangs the others */
              MPI_Reduce(&bad_rank, &bad_total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
              dprintf(VDIAG, 0, "[%s] DIAG recompute_group_velocities: %d bad walks in all\n",
                      fdate(), bad_total);
            }

            if (rerr)
              return 1;

            t_rgv = MPI_Wtime() - t_rgv;
            if (!ThisTask)
              printf("[FRAG_OMP] group-vel: %10.3f s wall-clock over the %d sub-box(es)\n",
                     t_rgv, FRAG_NSUB);
          }

          dprintf(VDIAG, 0, "[%s] DIAG segment %d: Nstored=%u after redistribute\n",
                  fdate(), mysegment, subbox.Nstored);
        }
#endif /* RECOMPUTE_DISPLACEMENTS */

        tmp = MPI_Wtime();

        /* ---- walk the sub-boxes of this segment, then write ------------
           A sub-box stops for one of three reasons (BG_PAUSE_*, pinocchio.h).
           OUTPUT alone means "an output is due but I can go on", which is
           what happens when there is a single segment (nseg == 1): the
           sub-box is walked again after the write.  SEGMENT means it reached
           the redshift that closes this segment; DONE that its walk is over
           for good.  On the production path (nseg == outputs.n) the pause and
           the output coincide, so the first pass returns OUTPUT|SEGMENT for
           every sub-box and the inner loop runs exactly once. */
        for (int isub = 0; isub < FRAG_NSUB; isub++)
        {
          bg_state_data *S = bg_state_of(isub);
          /* a sub-box that is DONE stays DONE; the others start this segment
             with a clean slate */
          if (!(S->pause_reason & BG_PAUSE_DONE))
            S->pause_reason = 0;
        }

        for (;;)
        {
          int nleft = 0;

          /* ---------------------------------------------------------------
             STEP 6b -- the causal loop, one thread per sub-box.

             This is THE loop: at (R=4, T=8) it is the single largest item in
             the gap against (R=32, T=1).  Every sub-box walks its own
             particles through its own arena, so the iterations are
             independent; what made them unsafe was shared state outside the
             arena: obj1/obj2, particle_name and good_particle, plain
             file-scope globals in build_groups.c that hold the per-particle
             scratch of the walk.  The GSL accelerators (cosmo.c) are a
             separate matter -- there a shared array costs contention, not
             correctness -- but they are handed out per thread here for the
             same reason this loop exists at all.

             Three mechanical points:

             - the error cannot be a `return` from inside the region, so it is
               counted and acted on after the join.  A sub-box that fails does
               not stop the others any more; the run still ends with 1.
             - each thread takes its own accelerator set for the duration of
               the region and gives it back at the end, rather than relying on
               threadprivate data surviving between regions whose teams need
               not have the same size.
             - no MPI in here.  build_groups() with PLC=NO issues none: the
               collective write and the final reduction were hoisted out in
               step 6a, and MPI_Init_thread only asks for MPI_THREAD_FUNNELED
               (pinocchio.c:37).  The collectives of this loop --
               frag_write_due_outputs() and the MPI_Allreduce on nleft -- are
               OUTSIDE the region, on the master, in the same order on every
               rank.  Keep it that way.
             --------------------------------------------------------------- */
          int werr = 0;
#pragma omp parallel num_threads(NFragThreads) reduction(+ : werr) \
    if (FRAG_WALK_PARALLEL)
          {
            werr += cosmo_accel_thread_begin();

#pragma omp for schedule(static, 1)
            for (int isub = 0; isub < FRAG_NSUB; isub++)
            {
              /* non-zero reason: finished with this segment, or for good */
              if (bg_state_of(isub)->pause_reason)
                continue;

              FRAG_BIND(isub);
              if (build_groups(subbox.Npeaks, ScaleDep.z[mysegment]))
                werr++;
              FRAG_SAVE(isub);
            }

            cosmo_accel_thread_end();
          } /* omp parallel */

          FRAG_BIND(0);
          if (werr)
            return 1;

          if (frag_write_due_outputs(&iout_written))
            return 1;

          if (frag_dump_subbox)
          {
            /* The state machine, not the catalogs: one line per sub-box per
               segment.  What a correct run shows is every sub-box reaching
               the same iout at every segment, and DONE on all of them at the
               last one.  Printed by every rank on purpose: the sub-box index
               is global, so the lines of the different ranks interleave into
               the picture of the whole decomposition. */
            for (int isub = 0; isub < FRAG_NSUB; isub++)
            {
              bg_state_data *S = bg_state_of(isub);
              printf("[FRAG_OMP walk] sub=%04d seg=%d/%d iout=%d written=%d "
                     "cursor=%d/%d reason=%s%s%s\n",
                     ThisTask * FRAG_NSUB + isub, mysegment, ScaleDep.nseg,
                     S->iout, iout_written, S->last_z, S->nstep,
                     (S->pause_reason & BG_PAUSE_OUTPUT) ? "OUTPUT " : "",
                     (S->pause_reason & BG_PAUSE_SEGMENT) ? "SEGMENT " : "",
                     (S->pause_reason & BG_PAUSE_DONE) ? "DONE" : "");
            }
            fflush(stdout);
          }

          for (int isub = 0; isub < FRAG_NSUB; isub++)
          {
            bg_state_data *S = bg_state_of(isub);
            /* the output it was waiting for has been written: if that was the
               only reason it stopped, it can carry on inside this segment */
            S->pause_reason &= ~BG_PAUSE_OUTPUT;
            if (!S->pause_reason)
              nleft++;
          }

          /* The exit has to be COLLECTIVE, because the body is: every pass
             through this loop calls frag_write_due_outputs(), which reduces
             across the ranks.  Deciding to leave on this rank's sub-boxes
             alone would let a rank that has finished stop issuing that
             collective while the others still expect it -- the same asymmetry
             the minimum over the ranks removes from the write COUNT, which
             would come back as a difference in the loop COUNT.  It can only
             happen when a walk crosses more than one output, i.e. when there
             is a single segment; with one segment per output every rank
             leaves on the first pass.  A rank with nothing left to walk keeps
             taking part until all of them are done. */
          MPI_Allreduce(MPI_IN_PLACE, &nleft, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

          if (!nleft)
            break;
        }

        {
          int ndone = 0;
          for (int isub = 0; isub < FRAG_NSUB; isub++)
            if (bg_state_of(isub)->pause_reason & BG_PAUSE_DONE)
              ndone++;

          if (ndone == FRAG_NSUB)
          {
            /* Every sub-box has exhausted its walk.  This is the normal end
               of every run, not an exception: update_distmap() keeps only
               particles with Fmax >= outputs.Flast, so in the last segment
               the pause condition cannot fire and the walk always reaches the
               last particle.  Run the tail of build_groups here -- after the
               final write and inside this timing interval, which is where the
               original ran it. */
            if (build_groups_finalize())
              return 1;
          }
          else
          {
            if (ndone && !ThisTask)
              printf("WARNING: %d of %d sub-boxes finished their walk at segment %d of %d, "
                     "before the last one.  This has no equivalent in the pure-MPI code "
                     "and is not covered by any test.\n",
                     ndone, FRAG_NSUB, mysegment, ScaleDep.nseg);
            if (!ThisTask)
              printf("[%s] Pausing fragmentation process\n", fdate());
          }
        }

        /* DIAGNOSTIC: count halos at each segment end */
        if (internal.verbose_level >= VDIAG)
        {
          int diag_ngroups = 0, diag_ngood = 0, diag_nabove = 0;
          unsigned long long diag_totmass = 0;
          for (int ig = FILAMENT + 1; ig <= ngroups; ig++)
            if (groups[ig].point >= 0)
            {
              diag_ngroups++;
              diag_totmass += groups[ig].Mass;
              if (groups[ig].good)
              {
                diag_ngood++;
                if (groups[ig].Mass >= params.MinHaloMass)
                  diag_nabove++;
              }
            }
          unsigned long long diag_buf[4] = {diag_ngroups, diag_ngood, diag_nabove, diag_totmass};
          unsigned long long diag_sum[4];
          MPI_Reduce(diag_buf, diag_sum, 4, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
          dprintf(VDIAG, 0, "[%s] DIAG segment %d (z=%.4f): ngroups=%llu good=%llu above_min=%llu totmass=%llu\n",
                  fdate(), mysegment, ScaleDep.z[mysegment],
                  diag_sum[0], diag_sum[1], diag_sum[2], diag_sum[3]);
        }

#if defined(SNAPSHOT) && defined(MASS_MAPS)
        /* Ensure frag[].group_ID reflects the current halo membership
           (group_ID[]) before mass-map processing and back-distribution.
           This keeps products[].group_ID consistent with groups built
           at this segment, so diagnostics comparing zacc and group_ID
           are meaningful. */
        for (int iz2 = 0; iz2 < subbox.Nstored; iz2++)
          frag[iz2].group_ID = group_ID[iz2];
#endif

#ifdef MASS_MAPS
        /* Orchestrate mass map processing AFTER groups are built so halo membership is known.
           First segment (mysegment==0) will early-return inside the function. */
        mass_maps_process_segment(mysegment, ScaleDep.z[mysegment], (mysegment == 0));
#endif

        tmp = MPI_Wtime() - tmp;
        if (!ThisTask)
          printf("[%s] Fragmentation done to redshift %6.4f, cputime = %14.6f\n",
                 fdate(), ScaleDep.z[mysegment], tmp);
        cputime.group += tmp;
      }
    }
  }

  /* cpu time for fragmentation */
  cputime.frag = MPI_Wtime() - cputime.frag;

  if (!ThisTask)
    printf("[%s] Finishing fragment, total cputime = %14.6f\n", fdate(), cputime.frag);

  if (frag_walk_only)
  {
    if (!ThisTask)
    {
      printf("[FRAG_OMP] FRAG_OMP_WALK_ONLY is set: the causal loop ran over all\n");
      printf("           %d sub-box(es) per rank and the output state machine was\n", FRAG_NSUB);
      printf("           exercised, but NO catalog was written: the output functions\n");
      printf("           still serve a single sub-box (step 3).  Exiting with a\n");
      printf("           failure status so that this run cannot be mistaken for a\n");
      printf("           complete one.\n");
    }
    fflush(stdout);
    return 1;
  }

#ifdef SNAPSHOT
  if (params.WriteTimelessSnapshot)
  {
    /* redistribution of products */
    if (!ThisTask)
      printf("[%s] Starting to distribute back accretion redshifts\n", fdate());
    tmp = MPI_Wtime();

    if (distribute_back())
      return 1;

    tmp = MPI_Wtime() - tmp;
    cputime.distr += tmp;

    if (!ThisTask)
      printf("[%s] back-distribution of zacc done, cputime = %14.6f\n", fdate(), tmp);

    if (write_timeless_snapshot())
      return 1;
  }
#endif

  if (!ThisTask)
  {
    printf("\n");
    printf("[%s] The PredPeakFactor parameter could have been %5.2f in place of %5.2f\n",
           fdate(), BestPredPeakFactor, params.PredPeakFactor);
  }

#ifndef CLASSIC_FRAGMENTATION
  fmaxmap_free();
#endif

  return 0;
}

void sort_and_organize(void)
{
  double tmp = 0.0;
  int i;

  if (!frag_sort_quiet)
  {
    tmp = MPI_Wtime();
    if (!ThisTask)
      printf("[%s] Starting sorting\n", fdate());
  }

  /* Two-pass stable radix sort: exactly equivalent to qsort(index_compare_F).
     Pass 1: sort by frag_pos ascending.
     Pass 2: sort pass-1 permutation by Fmax descending, stably.
     Result: Fmax descending, ties broken by frag_pos ascending = index_compare_F.
     This is the correctness requirement for RECOMPUTE_DISPLACEMENTS: repeated
     calls to sort_and_organize (after redistribute) must produce the EXACT SAME
     index->particle mapping so that recompute_group_velocities can walk
     linking_list consistently.
     Scratch buffers:
       buf_indices -> indicesY   (populated as inverse permutation immediately after)
       buf_keys    -> (uint*)sorted_pos (overwritten at the sorted_pos loop below)
       buf_idx     -> NULL: allocated internally by the sort routine; group_ID and
                      linking_list are LIVE here so no aliasing is possible or needed */
  parallel_radix_sort_fmax_desc_stable_by_pos(frag, frag_pos, indices, indicesY,
                                              (unsigned int *)sorted_pos, NULL,
                                              subbox.Nstored);

  /* this is needed to reorder */
  for (i = 0; i < subbox.Nstored; i++)
    indicesY[indices[i]] = i;

  /* reorder the frag data structure and frag_pos in order of descending Fmax */
  reorder(indicesY, subbox.Nstored);

  /* sort particles in order of ascending position.
     After reorder(), indicesY[] is the identity permutation (reorder zeroes it),
     sorted_pos[] contains radix scratch garbage — both safe to reuse.
     parallel_radix_sort_by_position_asc re-initialises indices to 0..N-1
     internally, then sorts by ascending frag_pos[i], exactly matching
     index_compare_P.  Positions are unique grid indices so there are no ties;
     the sort is exactly equivalent to the qsort it replaces.
     Scratch: indicesY, (uint*)sorted_pos, buf_idx=NULL (allocated internally). */
  parallel_radix_sort_by_position_asc(frag_pos, indices, indicesY,
                                      (unsigned int *)sorted_pos, NULL,
                                      subbox.Nstored);
  /* create a vector sorted_pos with sorted positions and pointers to it */
  for (i = 0; i < subbox.Nstored; i++)
    sorted_pos[i] = frag_pos[i];

  /* reorder the sorted vector */
  for (i = 0; i < subbox.Nstored; i++)
    indicesY[indices[i]] = i;
  reorder_nofrag(indicesY, subbox.Nstored);

  /* Rebuild the dense inverse map pos_index used by find_location().
     This MUST be redone every time sorted_pos is (re)built — including the
     repeated calls under RECOMPUTE_DISPLACEMENTS — so the map stays consistent
     with sorted_pos. sorted_pos[r] is the grid position of the particle with
     rank r; pos_index is its inverse: pos_index[grid_position] = r, or -1 if
     no stored particle sits at that grid position. This yields the SAME rank
     that bsearch returned in find_location(), so results are bit-identical.
     pos_index has subbox.Npart entries (the full subbox grid volume); reset the
     whole volume to -1 first, then populate the Nstored occupied positions. */
  for (i = 0; i < (int)subbox.Npart; i++)
    pos_index[i] = -1;
  for (i = 0; i < subbox.Nstored; i++)
  {
    assert(sorted_pos[i] >= 0 && sorted_pos[i] < (int)subbox.Npart);
    pos_index[sorted_pos[i]] = i;
  }

  if (!frag_sort_quiet)
  {
    tmp = MPI_Wtime() - tmp;
    cputime.sort += tmp;
    if (!ThisTask)
      printf("[%s] Sorting done, total cputime = %14.6f\n", fdate(), tmp);
  }
}

/* reorders frag_pos and frag after they have been index-sorted */
void reorder(int *ind, int n)
{
  int i, oldf, next, tmp;
  product_data oldF, tmpF;

  memset(&oldF, 0, sizeof(product_data));
  memset(&tmpF, 0, sizeof(product_data));
  for (i = 0; i < n; i++)
  {
    if (ind[i] != i)
    {
      oldf = frag_pos[i];
      memcpy(&oldF, &frag[i], sizeof(product_data));
      next = ind[i];
      while (next != i)
      {
        tmp = frag_pos[next];
        frag_pos[next] = oldf;
        oldf = tmp;
        memcpy(&tmpF, &frag[next], sizeof(product_data));
        memcpy(&frag[next], &oldF, sizeof(product_data));
        memcpy(&oldF, &tmpF, sizeof(product_data));
        tmp = ind[next];
        ind[next] = next;
        next = tmp;
      }
      frag_pos[i] = oldf;
      memcpy(&frag[i], &oldF, sizeof(product_data));
      ind[i] = next;
    }
  }
}

/* reorders only frag_pos after it has been index-sorted */
void reorder_nofrag(int *ind, int n)
{
  int i, oldf, next, tmp;

  for (i = 0; i < n; i++)
  {
    if (ind[i] != i)
    {
      oldf = sorted_pos[i];
      next = ind[i];
      while (next != i)
      {
        tmp = sorted_pos[next];
        sorted_pos[next] = oldf;
        oldf = tmp;
        tmp = ind[next];
        ind[next] = next;
        next = tmp;
      }
      sorted_pos[i] = oldf;
      ind[i] = next;
    }
  }
}

int find_location(int i, int j, int k)
{
  /* This function finds the location (rank in sorted_pos / frag / frag_pos) of a
     given particle identified by its grid coordinates.

     O(1) dense-map lookup replacing the former O(log Nstored) bsearch over
     sorted_pos. The dense inverse map pos_index[] is built in sort_and_organize()
     and contains, for every grid position in [0, subbox.Npart), the rank of the
     stored particle at that position, or -1 if none. The returned value is
     EXACTLY the rank the bsearch returned (or -1), so the contract for all
     callers (build_groups.c) is unchanged and results are bit-identical.

     The bounds check on [0, subbox.Npart) reproduces the old behaviour where a
     grid position outside the stored set returned -1, and keeps the indexing
     safe (a dense array, unlike bsearch, has no implicit bound). */

  int pos = COORD_TO_INDEX(i, j, k, subbox.Lgwbl);
  if (pos < 0 || pos >= (int)subbox.Npart)
    return -1;
  return pos_index[pos]; /* rank r, or -1 if the particle is not stored */
}

int count_peaks(int *ngood)
{

  /* counts the number of Fmax peaks down to the final redshift
     to know the total number of groups */

  int iz, i, j, k, nn, ngroups_tot, peak_cond, i1, j1, k1;

#ifdef DEBUG
  FILE *fd = fopen("peaks.dat", "w");
#endif

  ngroups_tot = 0; /* number of groups, group 1 is the filament group */
  *ngood = 0;      /* number of groups out of the safety boundary */

  for (iz = 0; iz < subbox.Nstored; iz++)
  {
    /* position on the local box */
#ifdef CLASSIC_FRAGMENTATION
    INDEX_TO_COORD(iz, i, j, k, subbox.Lgwbl);
#else
    INDEX_TO_COORD(frag_pos[iz], i, j, k, subbox.Lgwbl);
#endif

    /* avoid borders */
    if (!subbox.pbc[_x_] && (i == 0 || i == subbox.Lgwbl[_x_] - 1))
      continue;
    if (!subbox.pbc[_y_] && (j == 0 || j == subbox.Lgwbl[_y_] - 1))
      continue;
    if (!subbox.pbc[_z_] && (k == 0 || k == subbox.Lgwbl[_z_] - 1))
      continue;

    /* peak condition */
    peak_cond = 1;
    for (nn = 0; nn < 6; nn++)
    {
      switch (nn)
      {
      case 0:
        i1 = (subbox.pbc[_x_] && i == 0 ? subbox.Lgwbl[_x_] - 1 : i - 1);
        j1 = j;
        k1 = k;
        break;
      case 1:
        i1 = (subbox.pbc[_x_] && i == subbox.Lgwbl[_x_] - 1 ? 0 : i + 1);
        j1 = j;
        k1 = k;
        break;
      case 2:
        i1 = i;
        j1 = (subbox.pbc[_y_] && j == 0 ? subbox.Lgwbl[_y_] - 1 : j - 1);
        k1 = k;
        break;
      case 3:
        i1 = i;
        j1 = (subbox.pbc[_y_] && j == subbox.Lgwbl[_y_] - 1 ? 0 : j + 1);
        k1 = k;
        break;
      case 4:
        i1 = i;
        j1 = j;
        k1 = (subbox.pbc[_z_] && k == 0 ? subbox.Lgwbl[_z_] - 1 : k - 1);
        break;
      case 5:
        i1 = i;
        j1 = j;
        k1 = (subbox.pbc[_z_] && k == subbox.Lgwbl[_z_] - 1 ? 0 : k + 1);
        break;
      }

#ifdef CLASSIC_FRAGMENTATION
      peak_cond &= (frag[iz].Fmax > frag[COORD_TO_INDEX(i1, j1, k1, subbox.Lgwbl)].Fmax);
#else
      /* looks for the neighbouring particle in the list */
      int pos = find_location(i1, j1, k1);
      if (pos >= 0)
        peak_cond &= (frag[iz].Fmax > frag[indices[pos]].Fmax);
#endif

      if (!peak_cond)
        break;
    }

    if (peak_cond)
    {
      ngroups_tot++;
      if (i >= subbox.safe[_x_] && i < subbox.Lgwbl[_x_] - subbox.safe[_x_] &&
          j >= subbox.safe[_y_] && j < subbox.Lgwbl[_y_] - subbox.safe[_y_] &&
          k >= subbox.safe[_z_] && k < subbox.Lgwbl[_z_] - subbox.safe[_z_])
        (*ngood)++;
#ifdef DEBUG
      fprintf(fd, " %2d %2d %2d   %12.10f\n", i, j, k, frag[iz].Fmax);
#endif
    }
  }

#ifdef DEBUG
  fclose(fd);
#endif

  return ngroups_tot;
}

int create_map()
{
  int i, j, k, i1, i2, j1, j2, k1, k2;

  /* sets to 1 all particles in the well-resolved region plus one row for each side (without PBCs) */
  memset(frag_map_update, 0, subbox.maplength * sizeof(unsigned int));
  if (!subbox.pbc[_x_])
  {
    i1 = subbox.safe[_x_] - 1;
    i2 = subbox.Lgrid[_x_] + subbox.safe[_x_] + 1;
  }
  else
  {
    i1 = 0;
    i2 = subbox.Lgrid[_x_];
  }
  if (!subbox.pbc[_y_])
  {
    j1 = subbox.safe[_y_] - 1;
    j2 = subbox.Lgrid[_y_] + subbox.safe[_y_] + 1;
  }
  else
  {
    j1 = 0;
    j2 = subbox.Lgrid[_y_];
  }
  if (!subbox.pbc[_z_])
  {
    k1 = subbox.safe[_z_] - 1;
    k2 = subbox.Lgrid[_z_] + subbox.safe[_z_] + 1;
  }
  else
  {
    k1 = 0;
    k2 = subbox.Lgrid[_z_];
  }

  for (i = i1; i < i2; i++)
    for (j = j1; j < j2; j++)
      for (k = k1; k < k2; k++)
        set_mapup_bit(i, j, k);

  return 0;
}

void set_mapup_bit(int i, int j, int k)
{
  /* this operates on frag_map_update */
  unsigned int pos = COORD_TO_INDEX(i, j, k, subbox.Lgwbl);
  // i + (j + k*subbox.Lgwbl[_y_])*subbox.Lgwbl[_x_];
  frag_map_update[pos / UINTLEN] |= (1 << pos % UINTLEN);
}

int get_mapup_bit(unsigned int pos)
{
  /* this operates on frag_map_update */
  /* unsigned int pos = i + (j + k*subbox.Lgwbl[_y_])*subbox.Lgwbl[_x_]; */
  unsigned int rem = pos % UINTLEN;
  return (frag_map_update[pos / UINTLEN] & (1 << rem)) >> rem;
}

int get_map_bit(unsigned int pos)
{
  /* this operates on frag_map */
  /* unsigned int pos = i + (j + k*subbox.Lgwbl[_y_])*subbox.Lgwbl[_x_]; */
  unsigned int rem = pos % UINTLEN;
  return (frag_map[pos / UINTLEN] & (1 << rem)) >> rem;
}

int get_map_bit_coord(int i, int j, int k)
{
  /* this operates on frag_map */
  unsigned int pos = COORD_TO_INDEX(i, j, k, subbox.Lgwbl);
  // i + (j + k*subbox.Lgwbl[_y_])*subbox.Lgwbl[_x_];
  unsigned int rem = pos % UINTLEN;
  return (frag_map[pos / UINTLEN] & (1 << rem)) >> rem;
}

void write_map(int turn)
{
  int i, j, k;
  unsigned int pos, rem;
  char fname[LBLENGTH];
  sprintf(fname, "map_task%d_turn%d.txt", ThisTask, turn);
  FILE *fd = fopen(fname, "w");
  /* this loop is not following memory... */
  for (k = 0; k < subbox.Lgwbl[_z_]; k++)
  {
    fprintf(fd, "k=%d\n", k);
    for (j = 0; j < subbox.Lgwbl[_y_]; j++)
    {
      for (i = 0; i < subbox.Lgwbl[_x_]; i++)
      {
        pos = COORD_TO_INDEX(i, j, k, subbox.Lgwbl);
        // i + (j + k*subbox.Lgwbl[_y_])*subbox.Lgwbl[_x_];
        rem = pos % UINTLEN;
        fprintf(fd, "%1d", (frag_map[pos / UINTLEN] & (1 << rem)) >> rem);
      }
      fprintf(fd, "\n");
    }
  }
  fclose(fd);
  sprintf(fname, "mapup_task%d_turn%d.txt", ThisTask, turn);
  fd = fopen(fname, "w");
  for (k = 0; k < subbox.Lgwbl[_z_]; k++)
  {
    fprintf(fd, "k=%d\n", k);
    for (j = 0; j < subbox.Lgwbl[_y_]; j++)
    {
      for (i = 0; i < subbox.Lgwbl[_x_]; i++)
      {
        pos = COORD_TO_INDEX(i, j, k, subbox.Lgwbl);
        // i + (j + k*subbox.Lgwbl[_y_])*subbox.Lgwbl[_x_];
        rem = pos % UINTLEN;
        fprintf(fd, "%1d", (frag_map_update[pos / UINTLEN] & (1 << rem)) >> rem);
      }
      fprintf(fd, "\n");
    }
  }
  fclose(fd);
}

#ifdef RECOMPUTE_DISPLACEMENTS

int shift_all_displacements()
{
  /* Shifts all Vel to Vel_prev, at all orders */

  /* This shifts Vel_prev to Vel in the fft space.

     ONE PRAGMA, and it was the largest single serial item left in
     fragment().  The loop is a pure copy -- 12 floats per cell, no arithmetic
     at all -- over the whole FFT slab of the rank, once per segment, 19 times
     per run at 320^3.  It is bit-exact by construction: there is nothing to
     reassociate.

     The sibling of this function, scale_products_displacements() (fmax.c),
     sweeps the same array with exactly this pragma and has done for a long
     time; this one simply never got it.  On 8 threads that one moves ~56 GB/s
     against ~7.2 GB/s on one, which is the calibration for what to expect
     here.

     num_threads(NFragThreads) rather than the ambient count, for the reason
     that holds everywhere else in FRAG_OMP: the threads of a rank are the T
     of the parameter file, one per sub-box, all on one socket.  It also
     means the FRAG_OMP=NO build, where NFragThreads is 1, opens no region.

     The index is a ptrdiff_t, not an int: total_local_size is a ptrdiff_t and
     at 2160^3 on few ranks the product exceeds 2^31.  No behaviour changes
     at the sizes run so far -- 8.2 M cells per rank at 320^3 on 4 -- but an
     int loop over a ptrdiff_t bound is a trap waiting for the production
     run. */
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(NFragThreads) \
    if (NFragThreads > 1)
#endif
  for (ptrdiff_t i = 0; i < MyGrids[0].total_local_size; i++)
    for (int ia = 0; ia < 3; ia++)
    {
      products[i].Vel_prev[ia] = products[i].Vel[ia];
#ifdef TWO_LPT
      products[i].Vel_2LPT_prev[ia] = products[i].Vel_2LPT[ia];
#ifdef THREE_LPT
      products[i].Vel_3LPT_1_prev[ia] = products[i].Vel_3LPT_1[ia];
      products[i].Vel_3LPT_2_prev[ia] = products[i].Vel_3LPT_2[ia];
#endif
#endif
    }
  return 0;
}

int recompute_group_velocities(int *bad_walks)
{
  /* The MPI_Reduce and the diagnostic print that used to sit at the end of
     this function are now the CALLER's business, for two reasons.  The
     mechanical one: this function is called once per sub-box, so the loop
     around it could not be parallelised while a collective lived inside it --
     T threads entering MPI_Reduce together is both forbidden under
     MPI_THREAD_FUNNELED and a recipe for a deadlock.  The frugal one: the
     reduction ran T times per segment, 152 times per run at (R=4,T=8), to
     compute a number that is printed only at verbose level 2 or above. */
  /* Recompute average displacements of group velocities */
  int next, npart, i, ia;
  int diag_ngroups = 0, diag_bad_walks = 0;
  for (i = FILAMENT + 1; i <= ngroups; i++)
    if (groups[i].point >= 0)
    {
      diag_ngroups++;
      for (ia = 0; ia < 3; ia++)
      {
        groups[i].Vel_prev[ia] = groups[i].Vel[ia] = 0;
#ifdef TWO_LPT
        groups[i].Vel_2LPT_prev[ia] = groups[i].Vel_2LPT[ia] = 0.;
#ifdef THREE_LPT
        groups[i].Vel_3LPT_1_prev[ia] = groups[i].Vel_3LPT_1[ia] =
            groups[i].Vel_3LPT_2_prev[ia] = groups[i].Vel_3LPT_2[ia] = 0;
#endif
#endif
      }

      next = groups[i].point;
      for (npart = 0; npart < groups[i].Mass; npart++)
      {
        if (next < 0 || next >= (int)subbox.Nstored)
        {
          if (!diag_bad_walks)
            printf("ERROR on Task %d: recompute_group_velocities group %d: "
                   "linking_list walk out of bounds at step %d/%d, next=%d, Nstored=%u\n",
                   ThisTask, i, npart, groups[i].Mass, next, subbox.Nstored);
          diag_bad_walks++;
          break;
        }
        for (ia = 0; ia < 3; ia++)
        {
          groups[i].Vel[ia] += frag[next].Vel[ia];
          groups[i].Vel_prev[ia] += frag[next].Vel_prev[ia];
#ifdef TWO_LPT
          groups[i].Vel_2LPT[ia] += frag[next].Vel_2LPT[ia];
          groups[i].Vel_2LPT_prev[ia] += frag[next].Vel_2LPT_prev[ia];
#ifdef THREE_LPT
          groups[i].Vel_3LPT_1[ia] += frag[next].Vel_3LPT_1[ia];
          groups[i].Vel_3LPT_1_prev[ia] += frag[next].Vel_3LPT_1_prev[ia];
          groups[i].Vel_3LPT_2[ia] += frag[next].Vel_3LPT_2[ia];
          groups[i].Vel_3LPT_2_prev[ia] += frag[next].Vel_3LPT_2_prev[ia];
#endif
#endif
        }
        next = linking_list[next];
      }
      for (ia = 0; ia < 3; ia++)
      {
        groups[i].Vel[ia] /= (double)groups[i].Mass;
        groups[i].Vel_prev[ia] /= (double)groups[i].Mass;
#ifdef TWO_LPT
        groups[i].Vel_2LPT[ia] /= (double)groups[i].Mass;
        groups[i].Vel_2LPT_prev[ia] /= (double)groups[i].Mass;
#ifdef THREE_LPT
        groups[i].Vel_3LPT_1[ia] /= (double)groups[i].Mass;
        groups[i].Vel_3LPT_1_prev[ia] /= (double)groups[i].Mass;
        groups[i].Vel_3LPT_2[ia] /= (double)groups[i].Mass;
        groups[i].Vel_3LPT_2_prev[ia] /= (double)groups[i].Mass;
#endif
#endif
      }
    }

  /* no printf, no collective, no fdate() in here: see the note at the top of
     the function.  The caller sums these over the sub-boxes and reports once. */
  if (bad_walks != NULL)
    *bad_walks = diag_bad_walks;
  (void)diag_ngroups;

  return 0;
}

#endif

double myz;
gsl_function Function;

double Integrand_MF(double logm, void *param)
{
  double m = exp(logm);
  return m * AnalyticMassFunction(m, myz);
}

double compute_Nhalos_in_PLC(double z1, double z2)
{
  /* analytic prediction of the number of halos in the PLC */

  double MinMass = log(params.ParticleMass * params.MinHaloMass);
  double delta_z = 0.01;
  double number = 0;
  double solidangle = (1 - cos((params.PLCAperture > 90. ? 90. : params.PLCAperture) / 180. * PI)) * 2. * PI;

  double result, error, upper, lower;
  gsl_function Function;

  Function.function = &Integrand_MF;
  lower = z1;
  do
  {
    upper = lower + delta_z;
    if (upper > z2)
      upper = z2;
    myz = 0.5 * (upper + lower);

    gsl_integration_qags(&Function, MinMass, 37.0, 0.0, TOLERANCE, NWINT, workspace, &result, &error);

    number += result * solidangle * (pow(ComovingDistance(upper), 3.) - pow(ComovingDistance(lower), 3.)) / 3.;
    lower += delta_z;
  } while (upper < z2);

  return number;
}

int size2Mb(double *s)
{
  *s /= MBYTE;
  int gb = 0;
  if (*s > 1024.)
  {
    *s /= 1024.;
    gb = 1;
  }
  return gb;
}

int estimate_file_size(void)
{

  /* estimates the size of output files */

  /* only Task 0 needs to work here */
  if (ThisTask)
    return 0;

  /* this works for binary output */
  if (params.CatalogInAscii)
    return 0;

  double result, error, total = 0.0, size, number;
  int gb;
  gsl_function Function;

  printf("ESTIMATED STORAGE REQUIREMENTS:\n");

  double MinMass = log(params.ParticleMass * params.MinHaloMass);
  Function.function = &Integrand_MF;
  for (int iout = 0; iout < outputs.n; iout++)
  {

    myz = outputs.z[iout];
    gsl_integration_qags(&Function, MinMass, 37.0, 0.0, TOLERANCE, NWINT, workspace, &result, &error);
    number = result * pow(params.BoxSize_htrue, 3.);
    size = number * sizeof(catalog_data);
    total += size;
    gb = size2Mb(&size);
    printf("catalog, z=%6.4f, number of halos: %d, size: %f %s", outputs.z[iout], (int)number, size, (gb ? "Gbyte" : "Mbyte"));
    if (params.NumFiles > 1)
      printf(" - each file will have a size of %f %s", size / (double)params.NumFiles, (gb ? "Gbyte" : "Mbyte"));
    printf("\n");
  }

  size = number * sizeof(catalog_data) * 1.4;
  total += size;
  gb = size2Mb(&size);
  printf("order-of-magnitude size of histories file: %f %s", 1.4 * size, (gb ? "Gbyte" : "Mbyte"));
  if (params.NumFiles > 1)
    printf(" - each file will have a size of %f %s", size / (double)params.NumFiles, (gb ? "Gbyte" : "Mbyte"));
  printf("\n");

#ifdef PLC

  if (params.StartingzForPLC > 0.)
  {
    number = compute_Nhalos_in_PLC(params.LastzForPLC, params.StartingzForPLC);
    size = number * sizeof(plc_write_data);
    total += size;
    gb = size2Mb(&size);
    printf("past light cone, number of halos: %d, size: %f %s", (int)number, size, (gb ? "Gbyte" : "Mbyte"));
    if (params.NumFiles > 1)
      printf(" - each file will have a size of %f %s", size / (double)params.NumFiles, (gb ? "Gbyte" : "Mbyte"));
    printf("\n");
  }
#endif

#ifdef LONGIDS
  double IDsize = (double)MyGrids[0].Ntotal * 8.;
#else
  double IDsize = (double)MyGrids[0].Ntotal * 4.;
#endif

  int nblo = 3;
#ifndef TWO_LPT
  int nvel = 3;
  nblo += 1;
#else
#ifndef THREE_LPT
  int nvel = 6;
  nblo += 2;
#else
  int nvel = 12;
  nblo += 4;
#endif
#endif

#ifdef ADD_RMAX_TO_SNAPSHOT
  nblo += 1;
#endif

  if (params.WriteTimelessSnapshot)
  {
    size = 268. + IDsize + 6. + (nvel + 2) * ((double)MyGrids[0].Ntotal * sizeof(float) + 6.) + nblo * 40 + 6.;
#ifdef ADD_RMAX_TO_SNAPSHOT
    size += ((double)MyGrids[0].Ntotal * sizeof(float) + 6.);
#endif
    total += size;
    gb = size2Mb(&size);
    printf("timeless snapshot size: %f %s", size, (gb ? "Gbyte" : "Mbyte"));
    if (params.NumFiles > 1)
      printf(" - each file will have a size of %f %s", size / (double)params.NumFiles, (gb ? "Gbyte" : "Mbyte"));
    printf("\n");
  }

  gb = size2Mb(&total);

  printf("Total storage: %f %s\n", total, (gb ? "Gbyte" : "Mbyte"));

  return 0;
}
