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
 * @file frag_instrument.h
 * @brief Diagnostic instrumentation for the fragmentation group-building loop.
 *
 * STEP 0 of the GPU re-engineering of PINOCCHIO fragmentation.
 *
 * ALL of this code is compiled in ONLY when -DFRAG_INSTRUMENT is passed at
 * build time. With the flag OFF the translation unit expands to nothing, so
 * the production code path, its performance and its output are bit-identical
 * to the un-instrumented version. With the flag ON the physics is NOT altered
 * (the instrumentation only reads/records state already computed by the loop);
 * the only side effect is that one extra textual diagnostic file
 * "pinocchio.<RunFlag>.fraginstr.out" is produced.
 *
 * It measures three things (see build_groups.c for the call sites):
 *
 *  - Metric A: histogram of frag[].Fmax over all processed particles, to see
 *    how densely particles collapse in time (potential z_c bin size).
 *
 *  - Metric B: conflict-free fraction vs processing-window width W. For each
 *    particle we record its "footprint" = the set of group IDs it touches
 *    (neighbour groups + new/target/merged group) plus its Lagrangian cell.
 *    Two particles in a window of W consecutive particles (in Fmax-descending
 *    processing order) CONFLICT if their footprints intersect (shared group
 *    ID) OR if both are peaks whose Lagrangian cells are direct 6-neighbours
 *    (two adjacent new groups cannot be created independently). A particle is
 *    conflict-free in its window if it conflicts with no other particle of the
 *    window. We report the mean conflict-free fraction as a function of W.
 *
 *  - Metric C: Amdahl ceiling. Exact low-cost counts of read-only operations
 *    (neighbour lookups, q2x, virial, distance calls) vs mutating operations
 *    (accretions, merges, history updates, linking-list writes); plus a
 *    best-effort split of wall time into a read-only bucket and a mutant
 *    bucket, and the total build_groups loop time.
 */

#ifndef FRAG_INSTRUMENT_H
#define FRAG_INSTRUMENT_H

#ifdef FRAG_INSTRUMENT

#include <stdint.h>
#include <time.h>

/* Max number of distinct group IDs recorded per particle footprint.
   NV neighbour groups + the particle's own resulting group = NV+1. */
#define FRAGI_NV 6
#define FRAGI_FOOT (FRAGI_NV + 1)

/* Number of bins in the Fmax histogram (Metric A). */
#define FRAGI_NBINS 200

/* Outcome codes for a processed particle. */
enum fragi_outcome
{
  FRAGI_PEAK = 0,     /* became a new one-particle halo                 */
  FRAGI_ACCRETE = 1,  /* accreted onto an existing halo                 */
  FRAGI_MERGE = 2,    /* triggered/participated in a merge of halos     */
  FRAGI_FILAMENT = 3, /* tagged as filament (no halo membership)        */
  FRAGI_SKIP = 4,     /* border particle, no peak test / no neighbours  */
  FRAGI_NOUTCOMES = 5
};

/* Per-particle footprint record. Allocated only under the flag.
   Compact layout (one cache-friendly struct per particle). */
typedef struct
{
  float Fmax;            /* collapse time proxy of the particle          */
  int32_t cell;          /* Lagrangian cell linear index (subbox.Lgwbl)  */
  int32_t ibox;          /* Lagrangian cell coordinates, for adjacency   */
  int32_t jbox;
  int32_t kbox;
  int16_t nids;          /* number of valid group IDs in ids[]           */
  int8_t outcome;        /* enum fragi_outcome                           */
  int8_t good;           /* good_particle flag                           */
  int32_t ids[FRAGI_FOOT]; /* group IDs touched (FILAMENT and >FILAMENT) */
} fragi_record;

/* Read-only vs mutant time buckets and exact counters. */
typedef struct
{
  /* timing buckets, nanoseconds accumulated */
  uint64_t t_readonly_ns;
  uint64_t t_mutant_ns;
  uint64_t t_total_ns; /* whole build_groups loop */

  /* exact read-only counters */
  uint64_t n_neigh_lookup;
  uint64_t n_q2x;
  uint64_t n_virial;
  uint64_t n_distance;

  /* exact mutant counters */
  uint64_t n_accretion;
  uint64_t n_merge;
  uint64_t n_update_history;
  uint64_t n_linking_ops;

  uint64_t n_particles; /* particles processed through the loop */
} fragi_counters;

/* Global instrumentation state (defined in build_groups.c). */
extern fragi_record  *fragi_recs;   /* sized subbox.Nstored               */
extern int            fragi_nrecs;  /* number actually filled             */
extern int            fragi_cap;    /* allocated capacity                 */
extern fragi_counters fragi_ctr;

/* STEP 2 (read-only / mutant split) instrumentation.  Defined in
   build_groups.c only when the precompute path is compiled in (i.e. the
   scale-independent growth build).  When the precompute is not compiled,
   these symbols are absent; the reporter guards their use with the same
   FRAG_PRECOMPUTE_WEIGHTS macro. */
#if !defined(SCALE_DEPENDENT)
#define FRAG_PRECOMPUTE_WEIGHTS
extern uint64_t fragi_t_precompute_ns;   /* OpenMP pure read-only batch time   */
extern uint64_t fragi_t_peak_ro_ns;      /* serial pure peak-scan time         */
extern uint64_t fragi_n_setpoint;        /* set_point calls served from cache  */
extern uint64_t fragi_n_setpoint_inline; /* set_point calls fallen back inline */
extern size_t   fragi_precompute_bytes;  /* weight-cache memory cost (bytes)   */
#endif

/* monotonic clock helper, returns nanoseconds */
static inline uint64_t fragi_now_ns(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* ======================================================================
 *  LOCALITY METRICS (E, F, G).  All distances are accumulated in PHYSICAL
 *  units of Mpc/h, obtained by multiplying grid-unit distances by
 *  params.InterPartDist (= BoxSize / GridSize, the inter-particle distance
 *  in Mpc/h).  Masses are in Msun/h (n_particles * params.ParticleMass).
 *
 *  We never dump raw events (they are millions): instead we accumulate
 *  2-D histograms in (log10 M_phys) x (distance) bins, separately for each
 *  output redshift, weighted both by event count and by accreted/halo mass.
 *
 *  Bit-identity: every recording function below only READS state already
 *  computed by the production loop (or recomputes pure read-only geometry
 *  with the same q2x/virial code, snapshotting and restoring the Metric C
 *  counters so they are not perturbed).  It never mutates groups[], frag[],
 *  group_ID[] or linking_list[].  With FRAG_INSTRUMENT OFF the whole TU is
 *  empty and the production catalogs are bit-identical.
 * ====================================================================== */

/* ---- histogram geometry ------------------------------------------------ */
/* mass axis: log10(M_phys / (Msun/h)).  Covers ~1e9 .. 1e16 Msun/h, which
   brackets every halo from one grid particle up to the most massive cluster
   in a Gpc box.  Events/halos outside the range are clamped into the edge
   bins (and counted in overflow scalars). */
#define FRAGI_LM_MIN   9.0
#define FRAGI_LM_MAX  16.0
#define FRAGI_NM      70                 /* 0.1 dex per mass bin            */
/* distance axis: linear in Mpc/h, fine near zero where the action is.     */
#define FRAGI_DMAX    20.0               /* Mpc/h, top of the distance axis */
#define FRAGI_ND      200                /* 0.1 Mpc/h per distance bin      */
/* number of output redshifts we track final-halo extension for.          */
#define FRAGI_MAXZ    16

/* One 2-D (mass x distance) histogram, count- and mass-weighted. */
typedef struct
{
  double cnt[FRAGI_NM][FRAGI_ND];   /* number of events / halos            */
  double mas[FRAGI_NM][FRAGI_ND];   /* mass-weighted (accreted or halo M)  */
  double overflow_cnt;              /* events that fell off the dist axis  */
  double overflow_mas;
  uint64_t n;                       /* total events folded in              */
} fragi_hist2d;

/* Per-output-redshift bundle of locality histograms. */
typedef struct
{
  double z;                         /* output redshift of this slice       */
  int    used;                      /* 1 once anything has been recorded   */

  /* --- accretion events (Metric E) at this z slice --- */
  fragi_hist2d acc_dlag;            /* M_before x Lagrangian distance       */
  fragi_hist2d acc_deul;            /* M_before x Eulerian distance         */
  fragi_hist2d acc_rcap;            /* M_before x capture radius r_cap      */

  /* --- merge events (Metric F) at this z slice --- */
  fragi_hist2d mrg_dlag;            /* (M1+M2) x peak-peak Lagrangian dist  */
  fragi_hist2d mrg_deul;            /* (M1+M2) x centroid-centroid Eul dist */
  fragi_hist2d mrg_rvir;            /* (M1+M2) x max(rvir1,rvir2)           */

  /* --- final halos (Metric G) at this z slice --- */
  fragi_hist2d halo_extlag;         /* M_halo x max Lagrangian extension    */
  fragi_hist2d halo_exteul;         /* M_halo x max Eulerian extension      */
  fragi_hist2d halo_rmslag;         /* M_halo x mass-weighted rms Lag ext   */
  fragi_hist2d halo_rmseul;         /* M_halo x mass-weighted rms Eul ext   */

  /* scalars: most massive halo reached and its reach */
  double Mmax_phys;                 /* Msun/h                               */
  double Mmax_extlag, Mmax_exteul;  /* Mpc/h, reach of the most massive     */
  double Mmax_rcap;                 /* Mpc/h                                */
} fragi_zslice;

extern fragi_zslice fragi_z[FRAGI_MAXZ];
extern int          fragi_nz;        /* number of slices actually filled    */

/* Lifecycle / reporting, implemented in build_groups.c. */
void fragi_init(int capacity);
void fragi_free(void);
void fragi_record_particle(float Fmax, int cell, int ib, int jb, int kb,
                           int outcome, int good,
                           const int *neigh, int neigrp, int own_group);

/* Locality recorders (Metric E/F).  Implemented in frag_instrument.c.
   They open/select the z-slice matching the current Fmax (z = Fmax-1).
   ib/jb/kb are the SUBBOX Lagrangian coords of the accreting particle;
   the group peak Lagrangian coords are decoded from groups[grp].name. */
void fragi_record_accretion(int grp, int ib, int jb, int kb, int ind,
                            double Fmax);
void fragi_record_merge(int grp_large, int grp_small, double Fmax);

/* Final-halo scan (Metric G): called once per output redshift, right after
   write_catalog(), when groups[] reflects the state at outputs.F[iout]. */
void fragi_scan_final_halos(int iout, double Fout);

void fragi_report(void);

#endif /* FRAG_INSTRUMENT */

#endif /* FRAG_INSTRUMENT_H */
