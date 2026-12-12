#!/usr/bin/env python3
"""Compare a run on make_synthetic.py data with the exact profiles (truth.npz).

    python check_synthetic.py DATA_DIR RUN_DIR [--strict]

For each profile column: RMS(F - truth), coverage = share of nodes with
|F - truth| < 2 sigma, ratio = RMS(F - truth) / RMS(sigma).  F and the truth
are both taken relative to the node where F has its minimum (the reference of
the jackknife sigma).  When the s1 values of a file are not the truth's grid
(buckets with different spacings, version 2.1), the truth is interpolated
(linearly; periodic for torsions) to the file's s1 values.  --strict exits 1 unless every column has coverage
>= 80% and ratio <= 1.6.
"""
import sys
from pathlib import Path

import numpy as np


def stats(f, sg, tr):
    ok = np.isfinite(f) & np.isfinite(tr)
    i0 = np.nanargmin(np.where(ok, f, np.nan))
    e = (f - f[i0]) - (tr - tr[i0])
    sel = ok & (np.arange(f.size) != i0) & (sg > 0)
    rms = float(np.sqrt(np.mean(e[sel] ** 2)))
    cov = float(np.mean(np.abs(e[sel]) < 2.0 * sg[sel])) * 100.0
    ratio = rms / float(np.sqrt(np.mean(sg[sel] ** 2)))
    return rms, cov, ratio


def on_s(tr, s, f):
    """Truth f (on tr['s1']) at the s1 values s."""
    s1 = tr["s1"]
    if s.size == s1.size and np.allclose(s, s1, atol=1e-6):
        return f
    if "periodic" in tr:
        per = bool(tr["periodic"])
    else:                                   # older truth.npz: a full circle of nodes?
        per = s1.size > 1 and abs(s1[-1] + (s1[1] - s1[0]) - s1[0] - 2.0 * np.pi) < 1e-6
    if f.ndim == 1:
        return np.interp(s, s1, f, period=2.0 * np.pi if per else None)
    return np.stack([np.interp(s, s1, f[:, j], period=2.0 * np.pi if per else None)
                     for j in range(f.shape[1])], axis=1)


def rows(a, tr):
    """Drop the repeated first node written at the end of a periodic profile."""
    if a.shape[0] > 1 and abs(a[-1, 0] - a[0, 0] - 2.0 * np.pi) < 1e-6:
        return a[:-1]
    return a


def main():
    data, run = Path(sys.argv[1]), Path(sys.argv[2])
    strict = "--strict" in sys.argv
    tr = np.load(data / "truth.npz")
    bad = 0
    f1 = rows(np.genfromtxt(run / "fes_along_bucket.dat"), tr)
    gauss = f1.shape[1] > 6
    cols = [("F_noavg", 1), ("F_avg", 3)] + ([("F_exact", 6), ("F_hybrid", 8)] if gauss else [])
    print(f"{run}: 1D at T_ext vs truth (kJ/mol)")
    for lab, c in cols:
        rms, cov, ratio = stats(f1[:, c], f1[:, c + 1], on_s(tr, f1[:, 0], tr["F1_ext"]))
        flag = "" if (cov >= 80.0 and ratio <= 1.6) else "   <-- FAIL"
        bad += bool(flag)
        print(f"   {lab:9s} RMS {rms:7.3f}  coverage {cov:5.1f}%  ratio {ratio:5.2f}{flag}")
    ph = run / "fes_along_bucket_phys.dat"
    if ph.is_file():
        fp = rows(np.genfromtxt(ph), tr)
        cols = [("Fphys_noavg", 1), ("Fphys_avg", 3)] + ([("Fphys_exact", 6)] if fp.shape[1] > 8 else [])
        print(f"{run}: 1D projection at T_phys vs truth (kJ/mol)")
        for lab, c in cols:
            rms, cov, ratio = stats(fp[:, c], fp[:, c + 1], on_s(tr, fp[:, 0], tr["F1_phys"]))
            flag = "" if (cov >= 80.0 and ratio <= 1.6) else "   <-- FAIL"
            bad += bool(flag)
            print(f"   {lab:11s} RMS {rms:7.3f}  coverage {cov:5.1f}%  ratio {ratio:5.2f}{flag}")
    f2 = run / "free_energy_2D_cv2.dat"
    if f2.is_file() and "F2_ext_cv2" in tr:
        t2 = tr["F2_ext_cv2"]
        a = np.genfromtxt(f2)                    # s1 s2 F_noavg F_avg ... (F_avg: col 3)
        n2 = t2.shape[1]
        ns1 = np.unique(a[:, 0]).size
        sv = np.unique(a[:, 0])
        F = a[:, 3].reshape(ns1, -1)[:, :n2]
        if ns1 > 1 and abs(sv[-1] - sv[0] - 2.0 * np.pi) < 1e-6:
            F, sv = F[:-1], sv[:-1]
        t2 = on_s(tr, sv, t2)
        ok = np.isfinite(F) & (t2 < 6.0 * 8.314472e-3 * 300)
        e = (F - t2)[ok]
        e -= e.mean()
        print(f"{run}: 2D (s1, s2) at T_ext, F_avg vs truth over F_true < 6 kT(300 K): "
              f"RMS {np.sqrt(np.mean(e ** 2)):.3f} kJ/mol ({ok.sum()} points)")
    sys.exit(1 if (strict and bad) else 0)


if __name__ == "__main__":
    main()
