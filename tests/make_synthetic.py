#!/usr/bin/env python3
"""Synthetic bucket-sampling runs with a known free-energy surface.

Overdamped Langevin dynamics at T_ext on a model surface U(s) (kJ/mol), one
run per bucket, with
  * quartic walls on the bucket CV just outside the bucket's window,
  * well-tempered metadynamics on the bucket CV (grid bias, HILLS written as
    PLUMED does: height / gamma, gamma = (biasfactor - 1)/biasfactor),
  * COLVAR every w_cv steps, a hill every w_hill steps.
It writes <out>/W<i>/{COLVAR,HILLS}, <out>/bucketsampling.inp and the exact
reference profiles in <out>/truth.npz (bin-averaged on the program's grids).

    python make_synthetic.py --case 3cv  --out syn3   [--frames 200000] [--seed 1]
    python make_synthetic.py --case tors --out syntor [--frames 200000] [--seed 1]

Needs numpy and numba.
"""
import argparse
from pathlib import Path

import numpy as np
from numba import njit

KB = 8.314472e-3
TWOPI = 2.0 * np.pi


# ---------------------------------------------------------------------------
#  Model surfaces (case id 0: 3 non-periodic CVs; 1: 2 torsions)
# ---------------------------------------------------------------------------
@njit(cache=True)
def pot_grad(case, s, g):
    """U(s) and its gradient (into g)."""
    if case == 0:
        s1, s2, s3 = s[0], s[1], s[2]
        k2 = 8.0 * (1.0 + 0.6 * s1 * s1)
        m2 = 0.8 * s1
        u = 20.0 * (s1 * s1 - 1.0) ** 2 + 4.0 * s1 + 0.5 * k2 * (s2 - m2) ** 2 \
            + 3.0 * np.sin(2.0 * s2) * s1
        m3 = 0.6 * np.sin(2.0 * s2)
        u += 0.5 * 6.0 * (s3 - m3) ** 2
        g[0] = 80.0 * s1 * (s1 * s1 - 1.0) + 4.0 + 0.5 * 8.0 * 1.2 * s1 * (s2 - m2) ** 2 \
            - k2 * (s2 - m2) * 0.8 + 3.0 * np.sin(2.0 * s2)
        g[1] = k2 * (s2 - m2) + 6.0 * np.cos(2.0 * s2) * s1 \
            - 6.0 * (s3 - m3) * 0.6 * 2.0 * np.cos(2.0 * s2)
        g[2] = 6.0 * (s3 - m3)
        return u
    s1, s2 = s[0], s[1]
    u = 6.0 * np.cos(s1) + 4.0 * np.cos(2.0 * s1 - 0.5) + 5.0 * np.cos(s2 - s1) \
        + 3.0 * np.cos(2.0 * s2)
    g[0] = -6.0 * np.sin(s1) - 8.0 * np.sin(2.0 * s1 - 0.5) + 5.0 * np.sin(s2 - s1)
    g[1] = -5.0 * np.sin(s2 - s1) - 6.0 * np.sin(2.0 * s2)
    return u


def pot_grid(case, axes):
    """U on a grid (vectorised numpy version of pot_grad)."""
    if case == 0:
        s1, s2, s3 = np.meshgrid(*axes, indexing="ij")
        k2 = 8.0 * (1.0 + 0.6 * s1 * s1)
        return (20.0 * (s1 * s1 - 1.0) ** 2 + 4.0 * s1 + 0.5 * k2 * (s2 - 0.8 * s1) ** 2
                + 3.0 * np.sin(2.0 * s2) * s1 + 3.0 * (s3 - 0.6 * np.sin(2.0 * s2)) ** 2)
    s1, s2 = np.meshgrid(*axes, indexing="ij")
    return (6.0 * np.cos(s1) + 4.0 * np.cos(2.0 * s1 - 0.5) + 5.0 * np.cos(s2 - s1)
            + 3.0 * np.cos(2.0 * s2))


@njit(cache=True)
def run(case, ncv, periodic, nsteps, dt, kt, lo, hi, kwall, gmin, gdx, ngr, sig, w0,
        bf, w_cv, w_hill, seed, s0):
    """One bucket run -> (COLVAR frames, hills (center, height_written))."""
    np.random.seed(seed)
    s = s0.copy()
    g = np.zeros(ncv)
    bias = np.zeros(ngr)
    gam = (bf - 1.0) / bf
    nfr = nsteps // w_cv
    nh = nsteps // w_hill
    frames = np.zeros((nfr, ncv))
    hills = np.zeros((nh, 2))
    ifr = 0
    ih = 0
    amp = np.sqrt(2.0 * dt)
    for n in range(1, nsteps + 1):
        pot_grad(case, s, g)
        x = s[0]
        # metadynamics bias force (linear interpolation of the grid derivative)
        if periodic:
            u = (x - gmin) / gdx
            u = u - ngr * np.floor(u / ngr)
            j = int(u)
            f = u - j
            j1 = (j + 1) % ngr
            j2 = (j + 2) % ngr
            jm = (j - 1) % ngr
        else:
            u = (x - gmin) / gdx
            j = min(max(int(u), 1), ngr - 3)
            f = u - j
            j1, j2, jm = j + 1, j + 2, j - 1
        d0 = (bias[j1] - bias[jm]) / (2.0 * gdx)
        d1 = (bias[j2] - bias[j]) / (2.0 * gdx)
        g[0] += d0 + f * (d1 - d0)
        # quartic walls outside the window
        if periodic:
            dl = x - lo
            dl -= TWOPI * np.floor(dl / TWOPI + 0.5)
            dh = x - hi
            dh -= TWOPI * np.floor(dh / TWOPI + 0.5)
            mid = 0.5 * (lo + hi)
            dm = x - mid
            dm -= TWOPI * np.floor(dm / TWOPI + 0.5)
            half = 0.5 * (hi - lo)
            if dm < -half:
                g[0] += 4.0 * kwall * (dm + half) ** 3
            elif dm > half:
                g[0] += 4.0 * kwall * (dm - half) ** 3
        else:
            if x < lo:
                g[0] += 4.0 * kwall * (x - lo) ** 3
            elif x > hi:
                g[0] += 4.0 * kwall * (x - hi) ** 3
        for d in range(ncv):
            s[d] += -g[d] / kt * dt + amp * np.random.normal()
            if periodic:
                s[d] -= TWOPI * np.floor((s[d] + np.pi) / TWOPI)
        if n % w_cv == 0 and ifr < nfr:
            for d in range(ncv):
                frames[ifr, d] = s[d]
            ifr += 1
        if n % w_hill == 0 and ih < nh:
            x = s[0]
            # bias at x (nearest grid node) for the well-tempered height
            if periodic:
                u = (x - gmin) / gdx
                u = u - ngr * np.floor(u / ngr)
                jn = int(u + 0.5) % ngr
            else:
                jn = min(max(int((x - gmin) / gdx + 0.5), 0), ngr - 1)
            h = w0 * np.exp(-bias[jn] / (kt * (bf - 1.0)))
            for k in range(ngr):
                xk = gmin + k * gdx
                dd = xk - x
                if periodic:
                    dd -= TWOPI * np.floor(dd / TWOPI + 0.5)
                if abs(dd) < 6.0 * sig:
                    bias[k] += h * np.exp(-0.5 * dd * dd / (sig * sig))
            hills[ih, 0] = x
            hills[ih, 1] = h / gam
            ih += 1
    return frames, hills


def bin_avg_density(case, kt, axes_nodes, d, periodic, sub=8):
    """exp(-U/kt) averaged over each n-D bin of the node grids (sub-sampled)."""
    fine = []
    for nodes, dd in zip(axes_nodes, d):
        off = (np.arange(sub) + 0.5) / sub - 0.5
        fine.append((nodes[:, None] + dd * off[None, :]).ravel())
    u = pot_grid(case, fine)
    umin = u.min()
    rho = np.exp(-(u - umin) / kt)
    shp = []
    for nodes in axes_nodes:
        shp += [nodes.size, sub]
    rho = rho.reshape(shp)
    for ax in range(len(axes_nodes) - 1, -1, -1):
        rho = rho.mean(axis=2 * ax + 1)
    return rho, umin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["3cv", "tors"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w_cv, w_hill = 10, 500
    if a.case == "3cv":
        case, ncv, periodic = 0, 3, False
        t_ext, t_phys, bf = 900.0, 300.0, 8.0
        edges = [-1.6, -0.8, 0.0, 0.8, 1.6]
        d1 = 0.04
        others = [(-4.0, 4.0, 0.12), (-5.0, 5.0, 0.25)]
        dt, kwall, sig, w0 = 2.0e-4, 5.0e4, 0.06, 0.6
        gmin, gdx = -3.0, 0.005
    else:
        case, ncv, periodic = 1, 2, True
        t_ext, t_phys, bf = 600.0, 300.0, 6.0
        edges = list(np.linspace(-np.pi, np.pi, 5))
        d1 = np.pi / 24
        others = [(-np.pi, np.pi, np.pi / 24)]
        dt, kwall, sig, w0 = 2.0e-4, 5.0e3, 0.1, 0.6
        gmin, gdx = -np.pi, TWOPI / 1256
    kt = KB * t_ext
    ngr = int(round(6.0 / gdx)) + 1 if not periodic else 1256
    nsteps = a.frames * w_cv
    nb = len(edges) - 1
    lines = [f"{nb}            # nbucket", f"{ncv}            # ncv",
             " ".join(["1" if periodic else "0"] * ncv) + "   # iwrap",
             "1" + " 0" * (ncv - 1) + "   # icv_metad (bucket CV only)",
             "1            # icv_bucket", f"{t_phys} {t_ext}   # T_phys T_ext",
             f"{bf}          # bias factor"]
    for ib in range(nb):
        lo, hi = edges[ib], edges[ib + 1]
        mid = 0.5 * (lo + hi)
        s0 = np.zeros(ncv)
        s0[0] = mid
        fr, hl = run(case, ncv, periodic, nsteps, dt, kt, lo - 0.5 * d1, hi + 0.5 * d1,
                     kwall, gmin, gdx, ngr, sig, w0, bf, w_cv, w_hill,
                     a.seed * 1000 + ib, s0)
        wdir = out / f"W{ib + 1}"
        wdir.mkdir(exist_ok=True)
        t = (np.arange(1, fr.shape[0] + 1) * w_cv * 0.002)
        hdr = "#! FIELDS time " + " ".join(f"s{d + 1}" for d in range(ncv))
        np.savetxt(wdir / "COLVAR", np.column_stack([t, fr]), fmt="%.6f", header=hdr[2:],
                   comments="#! ")
        th = np.arange(1, hl.shape[0] + 1) * w_hill * 0.002
        np.savetxt(wdir / "HILLS", np.column_stack([th, hl[:, 0], np.full(len(th), sig),
                                                    hl[:, 1], np.full(len(th), bf)]),
                   fmt="%.6f", header="FIELDS time s1 sigma_s1 height biasf",
                   comments="#! ")
        lines.append(f"W{ib + 1}")
        lines.append(f"  {lo:.10f} {hi:.10f} {d1:.10f}")
        for g in others:
            lines.append(f"  {g[0]:.10f} {g[1]:.10f} {g[2]:.10f}")
        lines.append("  1 -1")
        lines.append(f"  {w_cv} {w_hill}")
    (out / "bucketsampling.inp").write_text("\n".join(lines) + "\n")

    # ---- exact references on the program's grids (bin averages) -------------- #
    def nodes(g0, g1, dg, circ):
        n = int(round((g1 - g0) / dg)) + 1
        dd = (g1 - g0) / (n - 1)
        return g0 + dd * np.arange(n - 1 if circ else n), dd
    s1, dd1 = nodes(edges[0], edges[-1], d1, periodic)
    ax = [s1]
    dd = [dd1]
    for g in others:
        nn, dx = nodes(g[0], g[1], g[2], periodic)
        ax.append(nn)
        dd.append(dx)
    dv = float(np.prod(dd[1:]))
    tr = {"s1": s1, "periodic": periodic}
    for lab, T in (("ext", t_ext), ("phys", t_phys)):
        rho, _ = bin_avg_density(case, KB * T, ax, dd, periodic)
        f1 = -KB * T * np.log(rho.reshape(rho.shape[0], -1).sum(1) * dv)
        tr[f"F1_{lab}_cont"] = f1 - f1.min()
    # what the histogram estimators converge to: bin-averaged density at T_ext
    rho, _ = bin_avg_density(case, KB * t_ext, ax, dd, periodic)
    p1 = rho.reshape(rho.shape[0], -1).sum(1)
    f1 = -KB * t_ext * np.log(p1)
    tr["F1_ext"] = f1 - f1.min()
    cond = rho.reshape(rho.shape[0], -1) / p1[:, None] / dv          # p(s_r|s1) density
    alpha = t_ext / t_phys
    fp = f1 - KB * t_phys * np.log(np.sum(cond ** alpha, axis=1) * dv)
    tr["F1_phys"] = fp - fp.min()
    if ncv == 2:
        fe = f1[:, None] - KB * t_ext * np.log(cond * dv)
        tr["F2_ext_cv2"] = fe - fe.min()
    else:
        r3 = rho.reshape(rho.shape[0], ax[1].size, ax[2].size)
        pc = r3.sum(2) / p1[:, None]
        fe = f1[:, None] - KB * t_ext * np.log(pc)
        tr["F2_ext_cv2"] = fe - fe.min()
        c3 = r3 / p1[:, None, None] / dv
        fq = f1[:, None] - KB * t_phys * np.log(np.sum(c3 ** alpha, axis=2) * dd[2])
        tr["F2_phys_cv2"] = fq - fq.min()
    np.savez(out / "truth.npz", **tr)
    print(f"wrote {out}: {nb} buckets x {a.frames} frames, ncv = {ncv}")


if __name__ == "__main__":
    main()
