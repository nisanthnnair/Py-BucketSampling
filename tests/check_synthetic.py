#!/usr/bin/env python3
"""Compare a run on make_synthetic.py data with the exact profiles (truth.npz).

    python check_synthetic.py DATA_DIR RUN_DIR [--strict]

For each profile column: RMS(F - truth), coverage = share of nodes with
|F - truth| < 2 sigma, ratio = RMS(F - truth) / RMS(sigma).  F and the truth
are both taken relative to the node where F has its minimum (the reference of
the jackknife sigma).  --strict exits 1 unless every column has coverage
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


def main():
    data, run = Path(sys.argv[1]), Path(sys.argv[2])
    strict = "--strict" in sys.argv
    tr = np.load(data / "truth.npz")
    bad = 0
    f1 = np.genfromtxt(run / "fes_along_bucket.dat")
    n = tr["s1"].size
    f1 = f1[:n]
    gauss = f1.shape[1] > 6
    cols = [("F_noavg", 1), ("F_avg", 3)] + ([("F_exact", 6), ("F_hybrid", 8)] if gauss else [])
    print(f"{run}: 1D at T_ext vs truth (kJ/mol)")
    for lab, c in cols:
        rms, cov, ratio = stats(f1[:, c], f1[:, c + 1], tr["F1_ext"])
        flag = "" if (cov >= 80.0 and ratio <= 1.6) else "   <-- FAIL"
        bad += bool(flag)
        print(f"   {lab:9s} RMS {rms:7.3f}  coverage {cov:5.1f}%  ratio {ratio:5.2f}{flag}")
    ph = run / "fes_along_bucket_phys.dat"
    if ph.is_file():
        fp = np.genfromtxt(ph)[:n]
        cols = [("Fphys_noavg", 1), ("Fphys_avg", 3)] + ([("Fphys_exact", 6)] if fp.shape[1] > 8 else [])
        print(f"{run}: 1D projection at T_phys vs truth (kJ/mol)")
        for lab, c in cols:
            rms, cov, ratio = stats(fp[:, c], fp[:, c + 1], tr["F1_phys"])
            flag = "" if (cov >= 80.0 and ratio <= 1.6) else "   <-- FAIL"
            bad += bool(flag)
            print(f"   {lab:11s} RMS {rms:7.3f}  coverage {cov:5.1f}%  ratio {ratio:5.2f}{flag}")
    f2 = run / "free_energy_2D_cv2.dat"
    if f2.is_file() and "F2_ext_cv2" in tr:
        t2 = tr["F2_ext_cv2"]
        a = np.genfromtxt(f2)                    # s1 s2 F_noavg F_avg ... (F_avg: col 3)
        n2 = t2.shape[1]
        ns1 = np.unique(a[:, 0]).size
        F = a[:, 3].reshape(ns1, -1)[:n, :n2]
        ok = np.isfinite(F) & (t2 < 6.0 * 8.314472e-3 * 300)
        e = (F - t2)[ok]
        e -= e.mean()
        print(f"{run}: 2D (s1, s2) at T_ext, F_avg vs truth over F_true < 6 kT(300 K): "
              f"RMS {np.sqrt(np.mean(e ** 2)):.3f} kJ/mol ({ok.sum()} points)")
    sys.exit(1 if (strict and bad) else 0)


if __name__ == "__main__":
    main()
