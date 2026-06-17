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
*/

/**
 * @file frag_instrument.c
 * @brief Implementation of the fragmentation diagnostic instrumentation.
 *
 * The whole file expands to nothing unless -DFRAG_INSTRUMENT is set.
 * See frag_instrument.h for the description of the three metrics.
 */

#include "pinocchio.h"

#ifdef FRAG_INSTRUMENT

#include "frag_instrument.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

/* --- global state --------------------------------------------------------- */
fragi_record  *fragi_recs = NULL;
int            fragi_nrecs = 0;
int            fragi_cap = 0;
fragi_counters fragi_ctr;

/* Window widths probed by Metric B. */
static const int fragi_windows[] = {64, 256, 1024, 4096, 16384, 65536};
#define FRAGI_NWIN ((int)(sizeof(fragi_windows) / sizeof(fragi_windows[0])))

void fragi_init(int capacity)
{
  fragi_cap = capacity;
  fragi_nrecs = 0;
  if (capacity > 0)
  {
    fragi_recs = (fragi_record *)calloc((size_t)capacity, sizeof(fragi_record));
    if (fragi_recs == NULL)
    {
      fprintf(stderr,
              "[FRAG_INSTRUMENT] WARNING: could not allocate %zu bytes for "
              "%d footprint records; Metric A/B disabled on task %d\n",
              (size_t)capacity * sizeof(fragi_record), capacity, ThisTask);
      fragi_cap = 0;
    }
  }
  memset(&fragi_ctr, 0, sizeof(fragi_ctr));
}

void fragi_free(void)
{
  if (fragi_recs)
    free(fragi_recs);
  fragi_recs = NULL;
  fragi_cap = 0;
  fragi_nrecs = 0;
}

/**
 * @brief Record the footprint of one processed particle.
 *
 * Called once per loop iteration, AFTER the branch logic has settled, so the
 * group IDs reflect what the particle actually touched. The footprint is the
 * de-duplicated union of:
 *   - the occupied neighbour groups (neigh[0..neigrp-1], all > FILAMENT after
 *     clean_list), which are candidates for accretion / merge, and
 *   - the group the particle ended up in (own_group): the freshly created peak
 *     group, the accretion target, or FILAMENT.
 * Filament membership (own_group == FILAMENT) is recorded as the shared group
 * id FILAMENT, so two particles that both push mass into the global filament
 * "group" are treated as a (weak) conflict — consistent with the fact that
 * groups[FILAMENT].Mass is a shared mutated counter.
 */
void fragi_record_particle(float Fmax, int cell, int ib, int jb, int kb,
                           int outcome, int good,
                           const int *neigh, int neigrp, int own_group)
{
  if (fragi_recs == NULL || fragi_nrecs >= fragi_cap)
    return;

  fragi_record *r = &fragi_recs[fragi_nrecs];
  r->Fmax = Fmax;
  r->cell = cell;
  r->ibox = ib;
  r->jbox = jb;
  r->kbox = kb;
  r->outcome = (int8_t)outcome;
  r->good = (int8_t)good;
  r->nids = 0;

  /* neighbour groups (already cleaned of duplicates by caller) */
  for (int i = 0; i < neigrp && r->nids < FRAGI_FOOT; i++)
  {
    int g = neigh[i];
    if (g <= 0)
      continue;
    /* avoid duplicate insertion */
    int dup = 0;
    for (int j = 0; j < r->nids; j++)
      if (r->ids[j] == g)
      {
        dup = 1;
        break;
      }
    if (!dup)
      r->ids[r->nids++] = g;
  }

  /* the group the particle ended up in */
  if (own_group > 0 && r->nids < FRAGI_FOOT)
  {
    int dup = 0;
    for (int j = 0; j < r->nids; j++)
      if (r->ids[j] == own_group)
      {
        dup = 1;
        break;
      }
    if (!dup)
      r->ids[r->nids++] = own_group;
  }

  fragi_nrecs++;
}

/* do footprints of records a,b share a group id? */
static int fragi_ids_overlap(const fragi_record *a, const fragi_record *b)
{
  for (int i = 0; i < a->nids; i++)
    for (int j = 0; j < b->nids; j++)
      if (a->ids[i] == b->ids[j])
        return 1;
  return 0;
}

/* are two peak cells direct 6-neighbours on the Lagrangian grid?
   (cheap Manhattan-distance-1 test; PBC wrap is ignored as it only affects a
   negligible number of border cells and would never flip the parallelism
   conclusion). */
static int fragi_cells_adjacent(const fragi_record *a, const fragi_record *b)
{
  int dx = abs(a->ibox - b->ibox);
  int dy = abs(a->jbox - b->jbox);
  int dz = abs(a->kbox - b->kbox);
  return (dx + dy + dz) == 1;
}

/* Two processed particles conflict if their footprints intersect, or if both
   are peaks sitting on directly adjacent Lagrangian cells. */
static int fragi_conflict(const fragi_record *a, const fragi_record *b)
{
  if (fragi_ids_overlap(a, b))
    return 1;
  if (a->outcome == FRAGI_PEAK && b->outcome == FRAGI_PEAK &&
      fragi_cells_adjacent(a, b))
    return 1;
  return 0;
}

/**
 * @brief For a given window width W, compute the fraction of particles that are
 *        conflict-free within their window.
 *
 * Windows are consecutive, non-overlapping blocks of W particles in processing
 * order (= Fmax descending). A particle is conflict-free if it conflicts with
 * NO other particle in the same window. The O(W^2) inner comparison is fine for
 * a measurement build; for the largest W we early-out as soon as a conflict is
 * found for a given particle.
 */
static double fragi_conflict_free_fraction(int W)
{
  if (fragi_nrecs == 0)
    return 0.0;

  long long conflict_free = 0;
  long long total = 0;

  for (int base = 0; base < fragi_nrecs; base += W)
  {
    int end = base + W;
    if (end > fragi_nrecs)
      end = fragi_nrecs;

    for (int i = base; i < end; i++)
    {
      int has_conflict = 0;
      for (int j = base; j < end; j++)
      {
        if (j == i)
          continue;
        if (fragi_conflict(&fragi_recs[i], &fragi_recs[j]))
        {
          has_conflict = 1;
          break;
        }
      }
      if (!has_conflict)
        conflict_free++;
      total++;
    }
  }

  return (total > 0) ? (double)conflict_free / (double)total : 0.0;
}

void fragi_report(void)
{
  /* Each task writes its own diagnostic file (np=1 is the golden case, so a
     single file is produced). The file name carries the task id to remain
     safe under MPI. */
  char fname[1024];
  if (ThisTask == 0)
    snprintf(fname, sizeof(fname), "pinocchio.%s.fraginstr.out", params.RunFlag);
  else
    snprintf(fname, sizeof(fname), "pinocchio.%s.fraginstr.task%d.out",
             params.RunFlag, ThisTask);

  FILE *fp = fopen(fname, "w");
  if (fp == NULL)
  {
    fprintf(stderr, "[FRAG_INSTRUMENT] could not open %s for writing\n", fname);
    return;
  }

  fprintf(fp, "# PINOCCHIO fragmentation instrumentation (STEP 0)\n");
  fprintf(fp, "# RunFlag=%s  ThisTask=%d  NTasks=%d\n",
          params.RunFlag, ThisTask, NTasks);
  fprintf(fp, "# particles processed (this task) = %d\n", fragi_nrecs);
  fprintf(fp, "#\n");

  /* ----------------------------------------------------------------------
     METRIC A: histogram of Fmax over all processed particles
     -------------------------------------------------------------------- */
  fprintf(fp, "########################################################\n");
  fprintf(fp, "# METRIC A: distribution of z_c (via Fmax)\n");
  fprintf(fp, "# Fmax = 1+z_collapse. Histogram over all processed particles.\n");
  fprintf(fp, "########################################################\n");

  if (fragi_nrecs > 0)
  {
    double fmin = fragi_recs[0].Fmax, fmax = fragi_recs[0].Fmax;
    for (int i = 1; i < fragi_nrecs; i++)
    {
      if (fragi_recs[i].Fmax < fmin)
        fmin = fragi_recs[i].Fmax;
      if (fragi_recs[i].Fmax > fmax)
        fmax = fragi_recs[i].Fmax;
    }
    double span = fmax - fmin;
    if (span <= 0.0)
      span = 1.0;
    double width = span / (double)FRAGI_NBINS;

    long long hist[FRAGI_NBINS];
    for (int b = 0; b < FRAGI_NBINS; b++)
      hist[b] = 0;
    for (int i = 0; i < fragi_nrecs; i++)
    {
      int b = (int)((fragi_recs[i].Fmax - fmin) / width);
      if (b < 0)
        b = 0;
      if (b >= FRAGI_NBINS)
        b = FRAGI_NBINS - 1;
      hist[b]++;
    }

    /* summary statistics */
    double mean = 0.0;
    for (int i = 0; i < fragi_nrecs; i++)
      mean += fragi_recs[i].Fmax;
    mean /= (double)fragi_nrecs;
    long long peakbin = 0;
    int peakidx = 0;
    for (int b = 0; b < FRAGI_NBINS; b++)
      if (hist[b] > peakbin)
      {
        peakbin = hist[b];
        peakidx = b;
      }

    fprintf(fp, "# Fmax_min=%.6f  Fmax_max=%.6f  Fmax_mean=%.6f\n",
            fmin, fmax, mean);
    fprintf(fp, "# bin_width=%.6f  modal_bin=%d  modal_count=%lld\n",
            width, peakidx, peakbin);
    fprintf(fp, "# columns: bin  Fmax_center  count\n");
    for (int b = 0; b < FRAGI_NBINS; b++)
    {
      double center = fmin + ((double)b + 0.5) * width;
      fprintf(fp, "A %4d  %12.6f  %12lld\n", b, center, hist[b]);
    }
  }
  fprintf(fp, "#\n");

  /* ----------------------------------------------------------------------
     METRIC B: conflict-free fraction vs window width W
     -------------------------------------------------------------------- */
  fprintf(fp, "########################################################\n");
  fprintf(fp, "# METRIC B: parallelizable (conflict-free) fraction vs window W\n");
  fprintf(fp, "# Footprint of a particle = de-duplicated set of group IDs it\n");
  fprintf(fp, "#   touches: occupied neighbour groups (accretion/merge\n");
  fprintf(fp, "#   candidates) + the group it ends up in (new peak / accretion\n");
  fprintf(fp, "#   target / FILAMENT).\n");
  fprintf(fp, "# CONFLICT between two particles in the same window of W\n");
  fprintf(fp, "#   consecutive particles (Fmax-descending processing order):\n");
  fprintf(fp, "#   (a) their footprints share a group ID, OR\n");
  fprintf(fp, "#   (b) both are PEAKs on directly adjacent Lagrangian cells.\n");
  fprintf(fp, "# A particle is conflict-free if it conflicts with no other\n");
  fprintf(fp, "#   particle in its window. Reported value = mean over all\n");
  fprintf(fp, "#   particles of the conflict-free indicator.\n");
  fprintf(fp, "########################################################\n");
  fprintf(fp, "# columns: W  conflict_free_fraction\n");
  for (int w = 0; w < FRAGI_NWIN; w++)
  {
    int W = fragi_windows[w];
    double frac = fragi_conflict_free_fraction(W);
    fprintf(fp, "B %8d  %10.6f\n", W, frac);
  }
  fprintf(fp, "#\n");

  /* ----------------------------------------------------------------------
     METRIC C: Amdahl ceiling, read-only vs mutant
     -------------------------------------------------------------------- */
  fprintf(fp, "########################################################\n");
  fprintf(fp, "# METRIC C: Amdahl ceiling (read-only vs mutant)\n");
  fprintf(fp, "########################################################\n");
  fprintf(fp, "# --- exact counts ---\n");
  fprintf(fp, "C particles_processed     %llu\n",
          (unsigned long long)fragi_ctr.n_particles);
  fprintf(fp, "# READ-ONLY operations:\n");
  fprintf(fp, "C neigh_lookups           %llu\n",
          (unsigned long long)fragi_ctr.n_neigh_lookup);
  fprintf(fp, "C q2x_calls               %llu\n",
          (unsigned long long)fragi_ctr.n_q2x);
  fprintf(fp, "C virial_calls            %llu\n",
          (unsigned long long)fragi_ctr.n_virial);
  fprintf(fp, "C distance_calls          %llu\n",
          (unsigned long long)fragi_ctr.n_distance);
  fprintf(fp, "# MUTATING operations:\n");
  fprintf(fp, "C accretions              %llu\n",
          (unsigned long long)fragi_ctr.n_accretion);
  fprintf(fp, "C merges                  %llu\n",
          (unsigned long long)fragi_ctr.n_merge);
  fprintf(fp, "C update_history          %llu\n",
          (unsigned long long)fragi_ctr.n_update_history);
  fprintf(fp, "C linking_list_ops        %llu\n",
          (unsigned long long)fragi_ctr.n_linking_ops);

  double t_ro = (double)fragi_ctr.t_readonly_ns * 1e-9;
  double t_mu = (double)fragi_ctr.t_mutant_ns * 1e-9;
  double t_tot = (double)fragi_ctr.t_total_ns * 1e-9;
  double t_meas = t_ro + t_mu;

  fprintf(fp, "# --- timing (seconds) ---\n");
  fprintf(fp, "C time_total_loop         %.6f\n", t_tot);
  fprintf(fp, "C time_readonly_bucket    %.6f\n", t_ro);
  fprintf(fp, "C time_mutant_bucket      %.6f\n", t_mu);
  fprintf(fp, "C time_bucketed_sum       %.6f\n", t_meas);
  if (t_meas > 0.0)
  {
    fprintf(fp, "C frac_readonly_of_bucketed   %.6f\n", t_ro / t_meas);
    fprintf(fp, "C frac_mutant_of_bucketed     %.6f\n", t_mu / t_meas);
  }
  if (t_tot > 0.0)
  {
    fprintf(fp, "C frac_readonly_of_total      %.6f\n", t_ro / t_tot);
    fprintf(fp, "C frac_mutant_of_total        %.6f\n", t_mu / t_tot);
    fprintf(fp, "C frac_unbucketed_of_total    %.6f\n",
            (t_tot - t_meas) / t_tot);
  }
  /* Amdahl ceiling: best achievable speedup if the read-only bucket were
     perfectly parallelised and the mutant bucket stayed serial. Computed on
     the bucketed time (the part we actually attributed). */
  if (t_mu > 0.0)
    fprintf(fp, "C amdahl_ceiling_readonly_offload  %.3f\n", t_meas / t_mu);
  else
    fprintf(fp, "C amdahl_ceiling_readonly_offload  inf\n");

  /* ----------------------------------------------------------------------
     METRIC D (STEP 2): pure read-only that is precomputed bit-identically
     -------------------------------------------------------------------- */
#ifdef FRAG_PRECOMPUTE_WEIGHTS
  fprintf(fp, "#\n");
  fprintf(fp, "########################################################\n");
  fprintf(fp, "# METRIC D: STEP-2 read-only/mutant split\n");
  fprintf(fp, "# The PURE read-only work that is precomputed bit-identically\n");
  fprintf(fp, "#   is (a) the per-particle growth weights (particle-side\n");
  fprintf(fp, "#   set_point, batched with OpenMP) plus (b) the 6-neighbour\n");
  fprintf(fp, "#   peak scan. This is what STEP 3 can offload to the GPU.\n");
  fprintf(fp, "#   It does NOT include the group-side set_obj()/virial(Mass),\n");
  fprintf(fp, "#   which depend on the mutating group state.\n");
  fprintf(fp, "########################################################\n");

  double t_pre  = (double)fragi_t_precompute_ns * 1e-9; /* batch (already || ) */
  double t_peak = (double)fragi_t_peak_ro_ns   * 1e-9;  /* serial peak scan    */
  double t_pure = t_pre + t_peak;

  unsigned long long n_cache  = (unsigned long long)fragi_n_setpoint;
  unsigned long long n_inline = (unsigned long long)fragi_n_setpoint_inline;
  unsigned long long n_sp_tot = n_cache + n_inline;

  fprintf(fp, "D weight_cache_bytes        %zu\n", fragi_precompute_bytes);
  fprintf(fp, "D set_point_from_cache      %llu\n", n_cache);
  fprintf(fp, "D set_point_inline_fallback %llu\n", n_inline);
  if (n_sp_tot > 0)
    fprintf(fp, "D frac_set_point_cached     %.6f\n",
            (double)n_cache / (double)n_sp_tot);

  fprintf(fp, "D time_precompute_batch     %.6f\n", t_pre);
  fprintf(fp, "D time_peak_scan_pure       %.6f\n", t_peak);
  fprintf(fp, "D time_pure_readonly        %.6f\n", t_pure);
  if (t_tot > 0.0)
    fprintf(fp, "D frac_pure_of_total        %.6f\n", t_pure / t_tot);
  if (t_ro > 0.0)
    fprintf(fp, "D frac_pure_of_readonly     %.6f\n", t_pure / t_ro);
  /* The batch alone (the GPU-offloadable kernel) vs the total loop. */
  if (t_tot > 0.0)
    fprintf(fp, "D frac_batch_of_total       %.6f\n", t_pre / t_tot);
#endif

  fclose(fp);

  if (ThisTask == 0)
    printf("[FRAG_INSTRUMENT] wrote diagnostics to %s\n", fname);
}

#endif /* FRAG_INSTRUMENT */
