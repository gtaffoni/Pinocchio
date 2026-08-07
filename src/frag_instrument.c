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

/* per-output-redshift locality histograms (Metrics E/F/G) */
fragi_zslice fragi_z[FRAGI_MAXZ];
int          fragi_nz = 0;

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

  /* reset locality histograms (Metrics E/F/G).  NOTE: fragi_init() is called
     only on the FIRST entry into build_groups (first_call); a PLC/segment
     pause-resume keeps the accumulated histograms, which is what we want
     because accretion/merge events span the whole run. */
  memset(fragi_z, 0, sizeof(fragi_z));
  fragi_nz = 0;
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

/* ======================================================================
 *  LOCALITY METRICS (E, F, G) implementation
 * ====================================================================== */

/* Bin a value into [0,N) given [lo,hi); returns -1 if below lo, N if >= hi. */
static inline int fragi_bin(double v, double lo, double hi, int N)
{
  if (v < lo)
    return -1;
  int b = (int)((v - lo) / (hi - lo) * (double)N);
  if (b < 0)
    return -1;
  if (b >= N)
    return N;
  return b;
}

/* Fold one (M_phys, distance[Mpc/h], weight_mass) sample into a 2-D hist. */
static void fragi_hist2d_add(fragi_hist2d *h, double M_phys, double dist_mpc,
                             double wmass)
{
  double lm = log10(M_phys > 0.0 ? M_phys : 1.0);
  int mb = fragi_bin(lm, FRAGI_LM_MIN, FRAGI_LM_MAX, FRAGI_NM);
  if (mb < 0)
    mb = 0;
  if (mb >= FRAGI_NM)
    mb = FRAGI_NM - 1;

  int db = fragi_bin(dist_mpc, 0.0, FRAGI_DMAX, FRAGI_ND);
  h->n++;
  if (db < 0)
    db = 0; /* negative distance impossible, clamp defensively */
  if (db >= FRAGI_ND)
  {
    h->overflow_cnt += 1.0;
    h->overflow_mas += wmass;
    db = FRAGI_ND - 1;
  }
  h->cnt[mb][db] += 1.0;
  h->mas[mb][db] += wmass;
}

/* Map an event's collapse proxy Fmax to the output-redshift slice it belongs
   to: the interval (outputs.F[iout], outputs.F[iout-1]] in F = 1+z, i.e. the
   assembly that happened on the way DOWN to output iout.  Events collapsing
   before the first output (Fmax > outputs.F[0]) are folded into slice 0.
   Returns a pointer to the (lazily initialised) slice, or NULL if none. */
static fragi_zslice *fragi_slice_for_F(double Fmax)
{
  int iout = -1;
  /* outputs.F is sorted DESCENDING (high z first): F[0] > F[1] > ... .
     find the first output whose F is <= Fmax (the event is still "above"
     that output redshift). */
  for (int i = 0; i < outputs.n && i < FRAGI_MAXZ; i++)
  {
    if (Fmax >= outputs.F[i])
    {
      iout = i;
      break;
    }
  }
  if (iout < 0)
    iout = (outputs.n < FRAGI_MAXZ ? outputs.n : FRAGI_MAXZ) - 1; /* below last output */
  if (iout < 0)
    return NULL;

  fragi_zslice *s = &fragi_z[iout];
  if (!s->used)
  {
    s->z = outputs.z[iout];
    s->used = 1;
    if (iout + 1 > fragi_nz)
      fragi_nz = iout + 1;
  }
  return s;
}

/* Decode the global Lagrangian grid coordinates of a group peak from its
   name (= COORD_TO_INDEX on MyGrids[0].GSglobal). */
static void fragi_peak_global_coords(unsigned long long name, int *gi, int *gj,
                                     int *gk)
{
  long long L0 = (long long)MyGrids[0].GSglobal[_z_];
  long long L1 = (long long)MyGrids[0].GSglobal[_y_];
  long long idx = (long long)name;
  *gk = (int)(idx % L0);
  long long kk = idx / L0;
  *gj = (int)(kk % L1);
  *gi = (int)(kk / L1);
}

/* PBC-corrected 1-D separation on the GLOBAL Lagrangian grid (grid units). */
static inline double fragi_lag_sep(int a, int b, int Lglob)
{
  int d = a - b;
  if (d > Lglob / 2)
    d -= Lglob;
  if (d < -Lglob / 2)
    d += Lglob;
  return (double)d;
}

/* Subbox Lagrangian coords -> global Lagrangian coords (wrapped). */
static inline int fragi_sub_to_glob(int sub, int stabl, int Lglob)
{
  return ((sub + stabl) % Lglob + Lglob) % Lglob;
}

/* Squared Eulerian distance (grid units) between a particle (i,j,k,ind) and a
   group centroid, using the production q2x at collapse time F.  This is PURE
   read-only geometry; we snapshot and restore the Metric C read-only counters
   (n_q2x, n_distance) so the Amdahl accounting is not perturbed by the
   instrumentation's own recomputation. */
static double fragi_particle_group_eul_d2(int i, int j, int k, int ind,
                                          int grp, double F)
{
  uint64_t s_q2x = fragi_ctr.n_q2x;
  uint64_t s_dist = fragi_ctr.n_distance;
  uint64_t s_vir = fragi_ctr.n_virial;

  pos_data p, g;
  set_point(i, j, k, ind, (PRODFLOAT)F, &p);
  set_obj(grp, (PRODFLOAT)F, &g);

  double d2 = 0.0;
  for (int c = 0; c < 3; c++)
  {
    double d = (double)distance(c, &p, &g);
    d2 += d * d;
  }

  fragi_ctr.n_q2x = s_q2x;
  fragi_ctr.n_distance = s_dist;
  fragi_ctr.n_virial = s_vir;
  return d2;
}

/* Squared Eulerian distance (grid units) between two group centroids. */
static double fragi_group_group_eul_d2(int g1, int g2, double F)
{
  uint64_t s_q2x = fragi_ctr.n_q2x;
  uint64_t s_dist = fragi_ctr.n_distance;
  uint64_t s_vir = fragi_ctr.n_virial;

  pos_data a, b;
  set_obj(g1, (PRODFLOAT)F, &a);
  set_obj(g2, (PRODFLOAT)F, &b);

  double d2 = 0.0;
  for (int c = 0; c < 3; c++)
  {
    double d = (double)distance(c, &a, &b);
    d2 += d * d;
  }

  fragi_ctr.n_q2x = s_q2x;
  fragi_ctr.n_distance = s_dist;
  fragi_ctr.n_virial = s_vir;
  return d2;
}

/* Capture radius (Mpc/h) of a group of given mass at F.  virial() returns the
   SQUARED capture radius in grid units; we snapshot/restore n_virial. */
static double fragi_rcap_mpc(int mass, double F, int flag)
{
  uint64_t s_vir = fragi_ctr.n_virial;
  double r2 = (double)virial(mass, (PRODFLOAT)F, flag);
  fragi_ctr.n_virial = s_vir;
  return sqrt(r2 > 0.0 ? r2 : 0.0) * params.InterPartDist;
}

void fragi_record_accretion(int grp, int ib, int jb, int kb, int ind,
                            double Fmax)
{
  fragi_zslice *s = fragi_slice_for_F(Fmax);
  if (s == NULL)
    return;

  /* mass of the target group BEFORE this particle is accreted */
  int M_before = groups[grp].Mass;
  double M_phys = (double)M_before * params.ParticleMass;
  double IPD = params.InterPartDist;

  /* capture radius for accretion (flag=1) */
  double r_cap = fragi_rcap_mpc(M_before, Fmax, 1);

  /* Eulerian distance particle <-> centroid */
  double d2 = fragi_particle_group_eul_d2(ib, jb, kb, ind, grp, Fmax);
  double d_eul = sqrt(d2) * IPD;

  /* Lagrangian distance: accreting particle (global coords) <-> peak */
  int pgi, pgj, pgk;
  fragi_peak_global_coords(groups[grp].name, &pgi, &pgj, &pgk);
  int agi = fragi_sub_to_glob(ib, subbox.stabl[_x_], (int)MyGrids[0].GSglobal[_x_]);
  int agj = fragi_sub_to_glob(jb, subbox.stabl[_y_], (int)MyGrids[0].GSglobal[_y_]);
  int agk = fragi_sub_to_glob(kb, subbox.stabl[_z_], (int)MyGrids[0].GSglobal[_z_]);
  double dlx = fragi_lag_sep(agi, pgi, (int)MyGrids[0].GSglobal[_x_]);
  double dly = fragi_lag_sep(agj, pgj, (int)MyGrids[0].GSglobal[_y_]);
  double dlz = fragi_lag_sep(agk, pgk, (int)MyGrids[0].GSglobal[_z_]);
  double d_lag = sqrt(dlx * dlx + dly * dly + dlz * dlz) * IPD;

  /* one particle of mass ParticleMass is accreted: mass weight = ParticleMass.
     We histogram against the group mass M_phys (the "host" mass). */
  double wmass = params.ParticleMass;
  fragi_hist2d_add(&s->acc_dlag, M_phys, d_lag, wmass);
  fragi_hist2d_add(&s->acc_deul, M_phys, d_eul, wmass);
  fragi_hist2d_add(&s->acc_rcap, M_phys, r_cap, wmass);
}

void fragi_record_merge(int grp_large, int grp_small, double Fmax)
{
  fragi_zslice *s = fragi_slice_for_F(Fmax);
  if (s == NULL)
    return;

  int M1 = groups[grp_large].Mass;
  int M2 = groups[grp_small].Mass;
  double M_phys = (double)(M1 + M2) * params.ParticleMass;
  double IPD = params.InterPartDist;

  /* max virial (merging flag=0) of the two progenitors */
  double rv1 = fragi_rcap_mpc(M1, Fmax, 0);
  double rv2 = fragi_rcap_mpc(M2, Fmax, 0);
  double rvir_max = (rv1 > rv2 ? rv1 : rv2);

  /* Eulerian centroid-centroid distance */
  double d2 = fragi_group_group_eul_d2(grp_large, grp_small, Fmax);
  double d_eul = sqrt(d2) * IPD;

  /* Lagrangian peak-peak distance */
  int gi1, gj1, gk1, gi2, gj2, gk2;
  fragi_peak_global_coords(groups[grp_large].name, &gi1, &gj1, &gk1);
  fragi_peak_global_coords(groups[grp_small].name, &gi2, &gj2, &gk2);
  double dlx = fragi_lag_sep(gi1, gi2, (int)MyGrids[0].GSglobal[_x_]);
  double dly = fragi_lag_sep(gj1, gj2, (int)MyGrids[0].GSglobal[_y_]);
  double dlz = fragi_lag_sep(gk1, gk2, (int)MyGrids[0].GSglobal[_z_]);
  double d_lag = sqrt(dlx * dlx + dly * dly + dlz * dlz) * IPD;

  double wmass = (double)M2 * params.ParticleMass; /* mass brought in by merge */
  fragi_hist2d_add(&s->mrg_dlag, M_phys, d_lag, wmass);
  fragi_hist2d_add(&s->mrg_deul, M_phys, d_eul, wmass);
  fragi_hist2d_add(&s->mrg_rvir, M_phys, rvir_max, wmass);
}

void fragi_scan_final_halos(int iout, double Fout)
{
  if (iout < 0 || iout >= FRAGI_MAXZ)
    return;
  fragi_zslice *s = &fragi_z[iout];
  if (!s->used)
  {
    s->z = outputs.z[iout];
    s->used = 1;
    if (iout + 1 > fragi_nz)
      fragi_nz = iout + 1;
  }

  double IPD = params.InterPartDist;
  int Lgx = (int)MyGrids[0].GSglobal[_x_];
  int Lgy = (int)MyGrids[0].GSglobal[_y_];
  int Lgz = (int)MyGrids[0].GSglobal[_z_];

  /* iterate over all good, above-threshold halos at this output */
  for (int g = FILAMENT + 1; g <= ngroups; g++)
  {
    if (!(groups[g].point >= 0 && groups[g].good &&
          groups[g].Mass >= params.MinHaloMass))
      continue;

    int M_halo = groups[g].Mass;
    double M_phys = (double)M_halo * params.ParticleMass;

    /* peak (centre) reference points */
    int pgi, pgj, pgk;
    fragi_peak_global_coords(groups[g].name, &pgi, &pgj, &pgk);

    /* group centroid in Eulerian space (grid units, sub-box frame) */
    pos_data cen;
    {
      uint64_t s_q2x = fragi_ctr.n_q2x;
      set_obj(g, (PRODFLOAT)Fout, &cen);
      fragi_ctr.n_q2x = s_q2x;
    }
    double cen_eul[3];
    {
      uint64_t s_q2x = fragi_ctr.n_q2x;
      for (int c = 0; c < 3; c++)
        cen_eul[c] = (double)q2x(c, &cen, subbox.pbc[c],
                                 (double)subbox.Lgwbl[c], ORDER_FOR_CATALOG);
      fragi_ctr.n_q2x = s_q2x;
    }

    double max_lag = 0.0, max_eul = 0.0;
    double sum_lag2 = 0.0, sum_eul2 = 0.0; /* mass-weighted (each member = 1) */
    long nmemb = 0;

    /* walk the linking list of this halo */
    int start = groups[g].point;
    int i1 = start;
    do
    {
      /* member subbox Lagrangian coords.  The linking-list index i1 is a
         frag[] array index; the SUBBOX grid linear position of that particle
         is frag_pos[i1] in default fragmentation (the loop uses exactly this
         at the top of build_groups), and is i1 itself in classic
         fragmentation.  i1 stays the correct 'ind' for set_point/frag[]. */
      int mi, mj, mk;
#ifdef CLASSIC_FRAGMENTATION
      INDEX_TO_COORD(i1, mi, mj, mk, subbox.Lgwbl);
#else
      INDEX_TO_COORD(frag_pos[i1], mi, mj, mk, subbox.Lgwbl);
#endif

      /* --- Lagrangian extension: member global coords vs peak --- */
      int mgi = fragi_sub_to_glob(mi, subbox.stabl[_x_], Lgx);
      int mgj = fragi_sub_to_glob(mj, subbox.stabl[_y_], Lgy);
      int mgk = fragi_sub_to_glob(mk, subbox.stabl[_z_], Lgz);
      double dlx = fragi_lag_sep(mgi, pgi, Lgx);
      double dly = fragi_lag_sep(mgj, pgj, Lgy);
      double dlz = fragi_lag_sep(mgk, pgk, Lgz);
      double dl2 = dlx * dlx + dly * dly + dlz * dlz;
      double dl = sqrt(dl2) * IPD;
      if (dl > max_lag)
        max_lag = dl;
      sum_lag2 += dl2;

      /* --- Eulerian extension: member Eulerian pos vs centroid --- */
      pos_data mp;
      double meul[3];
      {
        uint64_t s_q2x = fragi_ctr.n_q2x;
        set_point(mi, mj, mk, i1, (PRODFLOAT)Fout, &mp);
        for (int c = 0; c < 3; c++)
          meul[c] = (double)q2x(c, &mp, subbox.pbc[c],
                                (double)subbox.Lgwbl[c], ORDER_FOR_CATALOG);
        fragi_ctr.n_q2x = s_q2x;
      }
      double de2 = 0.0;
      for (int c = 0; c < 3; c++)
      {
        double d = meul[c] - cen_eul[c];
        if (subbox.pbc[c])
        {
          double halfL = subbox.Lgwbl[c] / 2.0;
          if (d > halfL)
            d -= subbox.Lgwbl[c];
          if (d < -halfL)
            d += subbox.Lgwbl[c];
        }
        de2 += d * d;
      }
      double de = sqrt(de2) * IPD;
      if (de > max_eul)
        max_eul = de;
      sum_eul2 += de2;

      nmemb++;
      i1 = linking_list[i1];
    } while (i1 != start && nmemb <= M_halo + 1);

    double rms_lag = (nmemb > 0 ? sqrt(sum_lag2 / (double)nmemb) * IPD : 0.0);
    double rms_eul = (nmemb > 0 ? sqrt(sum_eul2 / (double)nmemb) * IPD : 0.0);
    double r_cap = fragi_rcap_mpc(M_halo, Fout, 1);

    fragi_hist2d_add(&s->halo_extlag, M_phys, max_lag, M_phys);
    fragi_hist2d_add(&s->halo_exteul, M_phys, max_eul, M_phys);
    fragi_hist2d_add(&s->halo_rmslag, M_phys, rms_lag, M_phys);
    fragi_hist2d_add(&s->halo_rmseul, M_phys, rms_eul, M_phys);

    if (M_phys > s->Mmax_phys)
    {
      s->Mmax_phys = M_phys;
      s->Mmax_extlag = max_lag;
      s->Mmax_exteul = max_eul;
      s->Mmax_rcap = r_cap;
    }
  }
}

/* dump one 2-D histogram in a self-describing block */
static void fragi_dump_hist2d(FILE *fp, const char *tag, int iout, double z,
                              const fragi_hist2d *h)
{
  fprintf(fp,
          "# %s  iout=%d  z=%.4f  n_events=%llu  overflow_cnt=%.0f "
          "overflow_mass=%.6e\n",
          tag, iout, z, (unsigned long long)h->n, h->overflow_cnt,
          h->overflow_mas);
  fprintf(fp, "# columns: tag iout mbin dbin logM_center dist_center cnt mass\n");
  for (int mb = 0; mb < FRAGI_NM; mb++)
  {
    double lm = FRAGI_LM_MIN +
                ((double)mb + 0.5) * (FRAGI_LM_MAX - FRAGI_LM_MIN) / FRAGI_NM;
    for (int db = 0; db < FRAGI_ND; db++)
    {
      if (h->cnt[mb][db] == 0.0 && h->mas[mb][db] == 0.0)
        continue; /* sparse: skip empty cells to keep the file small */
      double dc = ((double)db + 0.5) * FRAGI_DMAX / FRAGI_ND;
      fprintf(fp, "%s %d %d %d %8.4f %8.4f %.0f %.8e\n", tag, iout, mb, db, lm,
              dc, h->cnt[mb][db], h->mas[mb][db]);
    }
  }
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

#ifdef PLC
  /* The PLC reconstruction is neither read-only nor mutant work on the halo
     state: it is a separate consumer of the loop time, and it lands entirely
     in the unbucketed residual above.  Report it here so the residual can be
     read, and so the PLC weight in the loop is visible without having to
     cross-reference the run summary.  cputime.plc is the time actually spent
     in the three PLC regions; cputime.plc_span is the wall-clock span of the
     PLC-active part of the loop and is NOT a cost -- do not optimise on it. */
  fprintf(fp, "C time_plc_cost           %.6f\n", cputime.plc);
  fprintf(fp, "C time_plc_active_span    %.6f\n", cputime.plc_span);
  if (t_tot > 0.0)
    fprintf(fp, "C frac_plc_of_total           %.6f\n", cputime.plc / t_tot);
  /* Disjoint breakdown of the PLC cost: which of the four is dominant decides
     whether the PLC is worth attacking at all, and with what (MPI imbalance ->
     scheduling; I/O -> buffering/NumFiles; crossing test / final scan -> the
     only genuinely parallelisable geometry). */
  fprintf(fp, "C time_plc_sync           %.6f\n", cputime.plc_sync);
  fprintf(fp, "C time_plc_io             %.6f\n", cputime.plc_io);
  fprintf(fp, "C time_plc_check          %.6f\n", cputime.plc_check);
  fprintf(fp, "C time_plc_final          %.6f\n", cputime.plc_final);
#endif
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

  /* ----------------------------------------------------------------------
     LOCALITY FILE (Metrics E/F/G): pinocchio.<RunFlag>.locality.out
     All distances in Mpc/h, masses in Msun/h.
     -------------------------------------------------------------------- */
  char lname[1024];
  if (ThisTask == 0)
    snprintf(lname, sizeof(lname), "pinocchio.%s.locality.out", params.RunFlag);
  else
    snprintf(lname, sizeof(lname), "pinocchio.%s.locality.task%d.out",
             params.RunFlag, ThisTask);

  FILE *lp = fopen(lname, "w");
  if (lp == NULL)
  {
    fprintf(stderr, "[FRAG_INSTRUMENT] could not open %s for writing\n", lname);
    return;
  }

  fprintf(lp, "# PINOCCHIO fragmentation LOCALITY diagnostics\n");
  fprintf(lp, "# RunFlag=%s  ThisTask=%d  NTasks=%d\n", params.RunFlag, ThisTask,
          NTasks);
  fprintf(lp, "# InterPartDist=%.8f Mpc/h   ParticleMass=%.8e Msun/h\n",
          params.InterPartDist, params.ParticleMass);
  fprintf(lp, "# BoxSize=%.4f  GridSize=%lld  Delta_g=%.4f\n",
          params.BoxSize, (long long)MyGrids[0].GSglobal[_x_],
          params.InterPartDist);
  fprintf(lp, "# n_output_slices=%d\n", fragi_nz);
  fprintf(lp, "#\n");
  fprintf(lp, "# UNITS: all distances Mpc/h, all masses Msun/h.\n");
  fprintf(lp, "# Mass axis: log10(M/Msun_h) in [%.1f,%.1f], %d bins (%.4f dex).\n",
          FRAGI_LM_MIN, FRAGI_LM_MAX, FRAGI_NM,
          (FRAGI_LM_MAX - FRAGI_LM_MIN) / FRAGI_NM);
  fprintf(lp, "# Dist axis: linear [0,%.1f] Mpc/h, %d bins (%.4f Mpc/h).\n",
          FRAGI_DMAX, FRAGI_ND, FRAGI_DMAX / FRAGI_ND);
  fprintf(lp, "#\n");
  fprintf(lp, "# Histogram tags (each line: TAG iout mbin dbin logM dist cnt mass):\n");
  fprintf(lp, "#   ACC_DLAG/ACC_DEUL/ACC_RCAP : accretion events, host-mass x\n");
  fprintf(lp, "#       {Lagrangian dist, Eulerian dist, accretion capture radius}\n");
  fprintf(lp, "#   MRG_DLAG/MRG_DEUL/MRG_RVIR : merge events, (M1+M2) x\n");
  fprintf(lp, "#       {peak-peak Lag dist, centroid-centroid Eul dist, max rvir}\n");
  fprintf(lp, "#   HALO_EXTLAG/HALO_EXTEUL : final halo M x max member extension\n");
  fprintf(lp, "#       (Lagrangian / Eulerian)\n");
  fprintf(lp, "#   HALO_RMSLAG/HALO_RMSEUL : final halo M x mass-weighted rms ext\n");
  fprintf(lp, "# 'mass' column = mass weight (accreted/merged/halo mass, Msun/h).\n");
  fprintf(lp, "# Empty (cnt==0 && mass==0) cells are omitted (sparse format).\n");
  fprintf(lp, "#\n");

  /* per-slice scalars */
  fprintf(lp, "# SCALARS per output slice: SCAL iout z Mmax_phys Mmax_extlag "
              "Mmax_exteul Mmax_rcap\n");
  for (int i = 0; i < fragi_nz; i++)
  {
    if (!fragi_z[i].used)
      continue;
    fprintf(lp, "SCAL %d %.4f %.8e %.6f %.6f %.6f\n", i, fragi_z[i].z,
            fragi_z[i].Mmax_phys, fragi_z[i].Mmax_extlag, fragi_z[i].Mmax_exteul,
            fragi_z[i].Mmax_rcap);
  }
  fprintf(lp, "#\n");

  for (int i = 0; i < fragi_nz; i++)
  {
    fragi_zslice *s = &fragi_z[i];
    if (!s->used)
      continue;
    fprintf(lp, "############ output slice iout=%d  z=%.4f ############\n", i,
            s->z);
    fragi_dump_hist2d(lp, "ACC_DLAG", i, s->z, &s->acc_dlag);
    fragi_dump_hist2d(lp, "ACC_DEUL", i, s->z, &s->acc_deul);
    fragi_dump_hist2d(lp, "ACC_RCAP", i, s->z, &s->acc_rcap);
    fragi_dump_hist2d(lp, "MRG_DLAG", i, s->z, &s->mrg_dlag);
    fragi_dump_hist2d(lp, "MRG_DEUL", i, s->z, &s->mrg_deul);
    fragi_dump_hist2d(lp, "MRG_RVIR", i, s->z, &s->mrg_rvir);
    fragi_dump_hist2d(lp, "HALO_EXTLAG", i, s->z, &s->halo_extlag);
    fragi_dump_hist2d(lp, "HALO_EXTEUL", i, s->z, &s->halo_exteul);
    fragi_dump_hist2d(lp, "HALO_RMSLAG", i, s->z, &s->halo_rmslag);
    fragi_dump_hist2d(lp, "HALO_RMSEUL", i, s->z, &s->halo_rmseul);
  }

  fclose(lp);
  if (ThisTask == 0)
    printf("[FRAG_INSTRUMENT] wrote locality diagnostics to %s\n", lname);
}

#endif /* FRAG_INSTRUMENT */
