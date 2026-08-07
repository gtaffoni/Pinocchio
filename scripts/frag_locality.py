#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# PINOCCHIO  V5.1  -- fragmentation LOCALITY post-processing
#
# Reads one or more  pinocchio.<RunFlag>.locality.out  diagnostic files
# (produced by the FRAG_INSTRUMENT build) and derives the DECISION numbers for
# the GPU tiling/CLEAN feasibility study:
#
#   (a) cumulative fraction of MASS with extension > X Mpc/h (X=0.5,1,2,4,8,16),
#       per output redshift, for the Lagrangian and Eulerian extension of the
#       final halos -- THE decision curve;
#   (b) relations r_cap(M), ext_lag(M), ext_eul(M) per z (median + percentiles)
#       and a power-law fit (exponent + reach of a 1e15 Msun/h halo);
#   (c) median ratio ext_lag/ext_eul vs M (which space is more local);
#   (d) M_max(z) and its reach.
#
# ALL distances are Mpc/h, ALL masses Msun/h (the C side already converted).
#
# Usage:
#   python3 frag_locality.py FILE [FILE ...]
#   python3 frag_locality.py --x 0.5,1,2,4,8,16 A.locality.out B... C...
#
# Pure numpy; no external deps beyond the standard scientific stack.
# -----------------------------------------------------------------------------

import sys
import os
import re
import argparse
import numpy as np


# -----------------------------------------------------------------------------
# Parser for the sparse locality file format.
# Header carries InterPartDist, ParticleMass, mass/dist axis definitions.
# Histogram lines:  TAG iout mbin dbin logM dist cnt mass
# Scalar lines:     SCAL iout z Mmax_phys Mmax_extlag Mmax_exteul Mmax_rcap
# -----------------------------------------------------------------------------
class LocalityFile:
    HIST_TAGS = [
        "ACC_DLAG", "ACC_DEUL", "ACC_RCAP",
        "MRG_DLAG", "MRG_DEUL", "MRG_RVIR",
        "HALO_EXTLAG", "HALO_EXTEUL", "HALO_RMSLAG", "HALO_RMSEUL",
    ]

    def __init__(self, path):
        self.path = path
        self.run = os.path.basename(path).split(".")[1] \
            if path.count(".") >= 2 else os.path.basename(path)
        self.ipd = None
        self.pmass = None
        self.box = None
        self.grid = None
        self.lm_min = self.lm_max = None
        self.nm = None
        self.dmax = None
        self.nd = None
        # hist[tag][iout] -> dict(mb, db, cnt, mass) as arrays
        self.hist = {t: {} for t in self.HIST_TAGS}
        self.scal = {}     # iout -> dict
        self.zmap = {}     # iout -> z
        self._parse()

    def _parse(self):
        with open(self.path) as f:
            for line in f:
                if line.startswith("#"):
                    self._parse_header(line)
                    continue
                s = line.split()
                if not s:
                    continue
                tag = s[0]
                if tag == "SCAL":
                    iout = int(s[1])
                    self.scal[iout] = dict(
                        z=float(s[2]), Mmax_phys=float(s[3]),
                        Mmax_extlag=float(s[4]), Mmax_exteul=float(s[5]),
                        Mmax_rcap=float(s[6]))
                    self.zmap[iout] = float(s[2])
                elif tag in self.hist:
                    iout = int(s[1])
                    mb = int(s[2]); db = int(s[3])
                    logM = float(s[4]); dist = float(s[5])
                    cnt = float(s[6]); mass = float(s[7])
                    d = self.hist[tag].setdefault(
                        iout, dict(mb=[], db=[], logM=[], dist=[],
                                   cnt=[], mass=[]))
                    d["mb"].append(mb); d["db"].append(db)
                    d["logM"].append(logM); d["dist"].append(dist)
                    d["cnt"].append(cnt); d["mass"].append(mass)
        # finalize arrays
        for tag in self.hist:
            for iout, d in self.hist[tag].items():
                for k in d:
                    d[k] = np.asarray(d[k], dtype=float)

    def _parse_header(self, line):
        if "InterPartDist=" in line:
            for tok in line.split():
                if tok.startswith("InterPartDist="):
                    self.ipd = float(tok.split("=")[1])
            if "ParticleMass=" in line:
                self.pmass = float(line.split("ParticleMass=")[1].split()[0])
        if "BoxSize=" in line and "GridSize=" in line:
            self.box = float(line.split("BoxSize=")[1].split()[0])
            self.grid = int(line.split("GridSize=")[1].split()[0])
        if "Mass axis:" in line:
            # "# Mass axis: log10(...) in [9.0,16.0], 70 bins (0.1000 dex)."
            seg = line.split("[")[1].split("]")[0]
            self.lm_min, self.lm_max = (float(x) for x in seg.split(","))
            m = re.search(r"\]\D*?(\d+)\s*bins", line)
            if m:
                self.nm = int(m.group(1))
        if "Dist axis:" in line:
            # "# Dist axis: linear [0,20.0] Mpc/h, 200 bins (0.1000 Mpc/h)."
            seg = line.split("[")[1].split("]")[0]
            _, self.dmax = (float(x) for x in seg.split(","))
            m = re.search(r"\]\D*?(\d+)\s*bins", line)
            if m:
                self.nd = int(m.group(1))

    # --- accessors -----------------------------------------------------------
    def iouts(self):
        return sorted(self.zmap.keys())

    def z(self, iout):
        return self.zmap.get(iout, float("nan"))


# -----------------------------------------------------------------------------
# (a) cumulative fraction of MASS with extension > X, per z.
# -----------------------------------------------------------------------------
def cumulative_mass_fraction(lf, tag, iout, xvals):
    """Return frac of total halo MASS in cells with distance > X, for each X."""
    h = lf.hist[tag].get(iout)
    if h is None or h["mass"].sum() == 0:
        return {x: float("nan") for x in xvals}
    total = h["mass"].sum()
    out = {}
    for x in xvals:
        out[x] = h["mass"][h["dist"] > x].sum() / total
    return out


# -----------------------------------------------------------------------------
# (b) median + percentiles of distance vs mass, and a power-law fit.
#     We reconstruct a weighted distribution from the 2-D histogram: for each
#     mass bin, the distance distribution is (dist, weight=cnt).
# -----------------------------------------------------------------------------
def relation_vs_mass(lf, tag, iout, weight="cnt"):
    """Return (logM_centers, median, p16, p84) over mass bins for this tag."""
    h = lf.hist[tag].get(iout)
    if h is None or len(h["mb"]) == 0:
        return (np.array([]),) * 4
    logM = []; med = []; p16 = []; p84 = []
    for mb in np.unique(h["mb"].astype(int)):
        sel = h["mb"].astype(int) == mb
        d = h["dist"][sel]
        w = h[weight][sel]
        if w.sum() <= 0:
            continue
        order = np.argsort(d)
        d = d[order]; w = w[order]
        cw = np.cumsum(w) / w.sum()
        logM.append(h["logM"][sel][0])
        med.append(np.interp(0.5, cw, d))
        p16.append(np.interp(0.16, cw, d))
        p84.append(np.interp(0.84, cw, d))
    return (np.asarray(logM), np.asarray(med),
            np.asarray(p16), np.asarray(p84))


def powerlaw_fit(logM, dist, mlo=12.0, mhi=15.5):
    """Fit log10(dist) = a*logM + b over [mlo,mhi]; return (slope, reach@1e15)."""
    m = (logM >= mlo) & (logM <= mhi) & (dist > 0)
    if m.sum() < 3:
        return float("nan"), float("nan")
    a, b = np.polyfit(logM[m], np.log10(dist[m]), 1)
    reach15 = 10 ** (a * 15.0 + b)
    return a, reach15


# -----------------------------------------------------------------------------
# (c) median ratio ext_lag/ext_eul vs mass.
# -----------------------------------------------------------------------------
def ratio_lag_eul(lf, iout, weight="cnt"):
    lm_l, med_l, _, _ = relation_vs_mass(lf, "HALO_EXTLAG", iout, weight)
    lm_e, med_e, _, _ = relation_vs_mass(lf, "HALO_EXTEUL", iout, weight)
    # align on common mass bins
    common = np.intersect1d(np.round(lm_l, 4), np.round(lm_e, 4))
    out_lm, out_r = [], []
    for c in common:
        il = np.argmin(np.abs(lm_l - c)); ie = np.argmin(np.abs(lm_e - c))
        if med_e[ie] > 0:
            out_lm.append(c); out_r.append(med_l[il] / med_e[ie])
    return np.asarray(out_lm), np.asarray(out_r)


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------
def report_file(lf, xvals):
    print("=" * 78)
    print(f"RUN {lf.run}   file={os.path.basename(lf.path)}")
    print(f"  BoxSize={lf.box} Mpc/h  GridSize={lf.grid}  "
          f"InterPartDist(Delta_g)={lf.ipd} Mpc/h  "
          f"ParticleMass={lf.pmass:.4e} Msun/h")
    print("=" * 78)

    for iout in lf.iouts():
        z = lf.z(iout)
        print(f"\n----- z = {z:.4f}  (iout={iout}) -----")

        # (a) cumulative mass fraction with extension > X.
        # MAX extension (worst-case member, conservative for tiling) and
        # RMS extension (typical halo footprint).
        for tag, label in (("HALO_EXTLAG", "ext_LAG(max)"),
                           ("HALO_EXTEUL", "ext_EUL(max)"),
                           ("HALO_RMSLAG", "rms_LAG    "),
                           ("HALO_RMSEUL", "rms_EUL    ")):
            cmf = cumulative_mass_fraction(lf, tag, iout, xvals)
            cells = "  ".join(f">{x:g}:{cmf[x]:.4f}" for x in xvals)
            print(f"  (a) frac mass with {label} > X Mpc/h :  {cells}")

        # (d) Mmax scalars
        sc = lf.scal.get(iout)
        if sc:
            print(f"  (d) M_max={sc['Mmax_phys']:.4e} Msun/h  "
                  f"ext_lag={sc['Mmax_extlag']:.3f}  "
                  f"ext_eul={sc['Mmax_exteul']:.3f}  "
                  f"r_cap={sc['Mmax_rcap']:.3f} Mpc/h")

        # (b) power-law fits
        for tag, label in (("HALO_EXTLAG", "ext_lag(M)"),
                           ("HALO_EXTEUL", "ext_eul(M)"),
                           ("ACC_RCAP", "r_cap(M)  ")):
            lm, med, _, _ = relation_vs_mass(lf, tag, iout, weight="mass")
            slope, reach15 = powerlaw_fit(lm, med)
            print(f"  (b) {label}: slope d log10(d)/d log10(M) = {slope:.3f} "
                  f"(M^{slope:.3f}),  reach@1e15 = {reach15:.3f} Mpc/h")

        # (c) ratio ext_lag/ext_eul
        lm, r = ratio_lag_eul(lf, iout, weight="mass")
        if len(r):
            print(f"  (c) median ext_lag/ext_eul over mass bins: "
                  f"min={np.nanmin(r):.3f} median={np.nanmedian(r):.3f} "
                  f"max={np.nanmax(r):.3f}")
            for c, rr in zip(lm, r):
                if c in (12.0, 13.0, 14.0, 15.0) or abs(c - round(c)) < 0.06:
                    print(f"        logM={c:.2f}: ext_lag/ext_eul = {rr:.3f}")


def invariance_table(files, xvals):
    """Compare reach(M, z=0) across runs: A-vs-C (resolution), A-vs-B (box)."""
    print("\n" + "#" * 78)
    print("# INVARIANCE: ext(M_phys, z=0) across runs  [Mpc/h]")
    print("#   A-vs-C isolates RESOLUTION (same box, Delta_g/2)")
    print("#   A-vs-B isolates BOX        (2x box, same Delta_g)")
    print("#" * 78)
    by_run = {lf.run: lf for lf in files}
    # z=0 slice = the iout with smallest z
    for label, lf in by_run.items():
        z0 = min(lf.iouts(), key=lambda i: lf.z(i))
        for tag, name in (("HALO_EXTLAG", "ext_lag"),
                          ("HALO_EXTEUL", "ext_eul")):
            lm, med, _, _ = relation_vs_mass(lf, tag, z0, weight="mass")
            picks = []
            for target in (12.0, 13.0, 14.0, 15.0):
                if len(lm):
                    j = np.argmin(np.abs(lm - target))
                    if abs(lm[j] - target) < 0.2:
                        picks.append(f"M1e{int(target)}:{med[j]:.3f}")
            print(f"  {label} {name} z={lf.z(z0):.2f}: " + "  ".join(picks))


def main():
    ap = argparse.ArgumentParser(description="PINOCCHIO fragmentation locality")
    ap.add_argument("files", nargs="+", help="pinocchio.<run>.locality.out files")
    ap.add_argument("--x", default="0.5,1,2,4,8,16",
                    help="comma list of X thresholds in Mpc/h")
    args = ap.parse_args()
    xvals = [float(x) for x in args.x.split(",")]

    files = [LocalityFile(p) for p in args.files]
    for lf in files:
        report_file(lf, xvals)
    if len(files) > 1:
        invariance_table(files, xvals)


if __name__ == "__main__":
    main()
