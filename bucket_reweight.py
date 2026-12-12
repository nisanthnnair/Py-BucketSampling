#!/usr/bin/env python3
"""
Py-BucketSampling, Version 2.1 -- bucket-sampling reweighting and free-energy
surfaces from WT-MetaD bucket (window) runs.

This program reads ONE control file (`bucketsampling.inp`) and runs the whole
pipeline:

1. c(t) factor                        ->  <bucket>/ct.dat     (serial, NumPy)
2. V^bias(s,t) bias potential         ->  <bucket>/vbias.dat  (MPI + threads)
3. n-D histogram of all CVs per bucket, with the reweighting weight
   w(t) = exp((V^bias(t) - c(t)) / kT_ext) of every frame, kept per time block
   (parallel over COLVAR byte ranges; memory or disk mode)
4. P_h(s1) = integral of P_h(s1,...,sn) over s2..sn, and
   F_h(s1) = -kT_ext ln P_h(s1), with block-jackknife errors
                                      ->  <bucket>/Pu.dat
5. Fit of F_h(s1): FIT SPLINE (default; interpolating quartic spline) or
   FIT GAUSS [K [r]] (weighted least squares with Gaussian basis functions);
   mean force dF/ds1 from the fit, refitted for every jackknife sample
                                      ->  <bucket>/gradients.dat
6. Stitching of the buckets into F1d(s1) at T_ext, with jackknife errors.
   Always two trapezoid profiles, side by side:
     F_noavg : at a node shared by two buckets the mean force of the bucket
               whose window starts there is used (the original program)
     F_avg   : the inverse-variance average of the two buckets' mean forces
   FIT GAUSS adds F_exact (exact integral of the fits) and F_hybrid.
   The fits are evaluated on the output lattice (see Conventions), so the
   buckets may use different grid spacings along the bucket CV.
                                      ->  fes_along_bucket.dat
7. ncv > 1: n-D free energy F(s1,...,sn) = F1d(s1) - kT_ext ln p(s_r|s1),
   its projection at T_phys, and 2D surfaces (PRINT2D), on the histogram
   nodes of the buckets along s1
                                      ->  free_energy_nD.bin,
                                          fes_along_bucket_phys.dat,
                                          free_energy_2D_cv<c>.dat,
                                          free_energy_2D_phys_cv<c>.dat

Conventions
-----------
* kJ/mol; kB = 8.314472e-3 kJ/mol/K.  T_ext is the temperature of the sampled
  CVs (the auxiliary variables for TAMD/TASS); T_phys only enters the T_phys
  projections.
* Grid nodes along a CV are gmin + j*d, d = (gmax - gmin)/(nbin - 1),
  nbin = round((gmax - gmin)/dgrid) + 1.  A frame goes to its nearest node.
  No padding nodes: the bucket-CV grid of a bucket is exactly its window.
* Periodic CVs (iwrap = 1) are wrapped into [gmin - d/2, gmin - d/2 + 2*pi)
  before binning.  A grid spanning 2*pi has nbin - 1 unique nodes.
* The buckets must tile the bucket CV (gmax of bucket i = gmin of bucket i+1);
  the grids of the other CVs must be the same in all buckets.
* Along the bucket CV each bucket may have its own spacing d_i (version 2.1).
  The histogram and the fit of a bucket use its own nodes eta_L + k*d_i.
  The stitched profile is built on one OUTPUT LATTICE gmin1 + j*d_out that
  contains every bucket edge: d_out = the common spacing if all buckets have
  it, else the largest spacing <= min(d_i) that puts every edge on a node,
  or the value of the OUTGRID keyword.  Each bucket's fit is evaluated there.
  The n-D, T_phys and 2D outputs use the union of the buckets' own nodes.
* t_max < 0  ->  all COLVAR frames.

Usage:
    python bucket_reweight.py [bucketsampling.inp] [--root DIR]
                              [--nranks N] [--threads T] [--backend numpy|numba]
                              [--force] [--no-reweight] [-v]

Each bucket folder must contain COLVAR and HILLS.  Existing ct.dat / vbias.dat
are REUSED unless --force is given.

(Nisanth N. Nair/nnair@iitk.ac.in; Version 1: Jun 12, 2026; Version 2.0: Dec 2026;
 Version 2.1: Dec 2026)
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import pickle
import shutil
import struct
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, UnivariateSpline

VERSION = "2.1"
KB = 8.314472e-3        # kJ/(mol*K)
SPLINE_K = 4            # fes spline order (FIT SPLINE)
MIN_PROB = 1.0e-32      # probability floor inside the log
GRID_ERR = 1.0e-4       # grid-consistency tolerance for checks within the program
TWOPI = 2.0 * np.pi
RIDGE = 1.0e-10         # relative ridge of the Gaussian fit (FIT GAUSS)
LNONE = -1.0e300        # "log of zero"
MAX_OUT_NODES = 2_000_000   # largest automatic output lattice along the bucket CV
CHUNK_BYTES = 16 * 1024 * 1024   # COLVAR text read per step by a histogram worker

SCRIPT_PATH = Path(__file__).resolve()   # used to re-exec self for the MPI workers


# =========================================================================== #
#  Generic helpers
# =========================================================================== #
def _to_float(token: str) -> float:
    """Parse a Fortran-style real ('-3.2d0', '1.0E-3'); also pi, -pi, +pi."""
    t = token.strip().lower()
    if t in ("pi", "+pi"):
        return float(np.pi)
    if t == "-pi":
        return -float(np.pi)
    return float(t.replace("d", "e"))


def _is_int(token: str) -> bool:
    try:
        int(token)
        return True
    except ValueError:
        return False


def die(msg: str) -> None:
    sys.exit(f"!!ERROR: {msg}")


def spans_two_pi(gmin: float, gmax: float, dgrid: float) -> bool:
    """True if [gmin, gmax] is one full 2*pi period (to within half a bin)."""
    return abs(gmax - gmin - TWOPI) <= max(0.5 * abs(dgrid), 1.0e-3)


def _simple_block(buf: bytes) -> bool:
    """A block of COLVAR text without comments, blank lines or CR characters."""
    return (b"#" not in buf and b"\n\n" not in buf and b"\r" not in buf
            and not buf.startswith(b"\n"))


def _count_data_lines(buf: bytes) -> int:
    """Data lines in a block: not blank and not starting with '#'."""
    if not buf:
        return 0
    if _simple_block(buf):
        return buf.count(b"\n") + (0 if buf.endswith(b"\n") else 1)
    return sum(1 for ln in buf.split(b"\n")
               if ln.strip() and not ln.lstrip().startswith(b"#"))


def _iter_blocks(path, start: int, end: int, chunk: int = CHUNK_BYTES):
    """Yield the bytes [start, end) of a file in blocks of whole lines.

    `start` and `end` must be line starts (or 0 / EOF).
    """
    with open(path, "rb") as f:
        f.seek(start)
        pos = start
        tail = b""
        while pos < end:
            buf = f.read(min(chunk, end - pos))
            if not buf:
                break
            pos += len(buf)
            buf = tail + buf
            if pos < end:
                k = buf.rfind(b"\n")
                if k < 0:
                    tail = buf
                    continue
                tail = buf[k + 1:]
                buf = buf[:k + 1]
            else:
                tail = b""
            yield buf
        if tail:
            yield tail


def count_lines(path: Path) -> int:
    """Count data lines, skipping blank lines and '#' comments/headers."""
    size = os.path.getsize(path)
    return sum(_count_data_lines(b) for b in _iter_blocks(path, 0, size))


def _parse_block(buf: bytes, ncol_need: int, label: str) -> np.ndarray:
    """Data lines of a text block -> array (nlines, ncol_need) of the first columns."""
    if not buf:
        return np.empty((0, ncol_need))
    if _simple_block(buf):
        nl = buf.count(b"\n") + (0 if buf.endswith(b"\n") else 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arr = np.fromstring(buf, dtype=np.float64, sep=" ")
        if nl > 0 and arr.size % nl == 0 and arr.size // nl >= ncol_need:
            return arr.reshape(nl, arr.size // nl)[:, :ncol_need]
        lines = buf.split(b"\n")
        if buf.endswith(b"\n"):
            lines = lines[:-1]
    else:
        lines = [ln for ln in buf.split(b"\n")
                 if ln.strip() and not ln.lstrip().startswith(b"#")]
    out = np.empty((len(lines), ncol_need))
    for i, ln in enumerate(lines):
        fields = ln.split()
        if len(fields) < ncol_need:
            die(f"{label}: a data line has {len(fields)} columns, expected at least "
                f"{ncol_need}: {ln[:80]!r}")
        try:
            out[i] = [_to_float(x.decode()) for x in fields[:ncol_need]]
        except ValueError:
            die(f"{label}: cannot parse as numbers: {ln[:80]!r}")
    return out


def load_column_fast(path: Path, col: int, label: str) -> np.ndarray:
    """One column (0-based) of a whitespace-separated numeric file."""
    path = Path(path)
    if not path.is_file():
        die(f"file not found while reading {label}: {path}")
    size = os.path.getsize(path)
    parts = [_parse_block(b, col + 1, label)[:, col]
             for b in _iter_blocks(path, 0, size)]
    arr = np.concatenate(parts) if parts else np.empty(0)
    if arr.size == 0:
        die(f"no data found in {label} ({path})")
    return np.ascontiguousarray(arr, dtype=np.float64)


class InputReader:
    """Line-oriented reader.

    Each logical READ consumes one record (line); trailing '#...' comments and
    extra tokens are ignored, and blank lines are skipped.
    """

    def __init__(self, text: str):
        self._lines = text.splitlines()
        self._i = 0

    def _advance(self) -> str | None:
        while self._i < len(self._lines):
            raw = self._lines[self._i]
            self._i += 1
            if raw.split("#", 1)[0].strip() == "":
                continue
            return raw
        return None

    def tokens(self, label: str) -> list[str]:
        raw = self._advance()
        if raw is None:
            die(f"unexpected end of input while reading {label}")
        return raw.split("#", 1)[0].split()

    def raw_line(self) -> str | None:
        return self._advance()

    def one_int(self, label: str) -> int:
        return int(self.tokens(label)[0])

    def ints(self, n: int, label: str) -> list[int]:
        tok = self.tokens(label)
        if len(tok) < n:
            die(f"expected {n} integers for {label}, got {tok}")
        return [int(t) for t in tok[:n]]

    def floats(self, n: int, label: str) -> list[float]:
        tok = self.tokens(label)
        if len(tok) < n:
            die(f"expected {n} reals for {label}, got {tok}")
        return [_to_float(t) for t in tok[:n]]


STITCH_NAMES = {"NOAVG": "NOAVG", "NO_AVERAGE": "NOAVG", "NOAVERAGE": "NOAVG",
                "AVG": "AVG", "AVERAGE": "AVG", "TRAPEZOID": "AVG",
                "EXACT": "EXACT", "HYBRID": "HYBRID"}


def parse_bucketsampling(text: str) -> dict:
    """Read bucketsampling.inp -> dict of parameters + per-bucket entries."""
    rdr = InputReader(text)
    nbucket = rdr.one_int("nbucket")
    ncv = rdr.one_int("ncv")
    iwrap = rdr.ints(ncv, "iwrap")
    icv_metad = rdr.ints(ncv, "icv_metad")
    icv_bucket = rdr.one_int("icv_bucket")
    t_phys, t_ext = rdr.floats(2, "T_phys T_ext")
    bias_fact = rdr.floats(1, "bias factor")[0]
    if nbucket < 1 or ncv < 1:
        die("nbucket and ncv must be >= 1")
    if not (1 <= icv_bucket <= ncv):
        die("icv_bucket out of range 1..ncv")

    buckets = []
    for ib in range(nbucket):
        folder = rdr.tokens(f"bucket folder #{ib + 1}")[0]
        grids = []
        for icv in range(ncv):
            gmin, gmax, dg = rdr.floats(3, f"grid (bucket {ib + 1}, cv {icv + 1})")
            grids.append((gmin, gmax, dg))
        t_min, t_max = rdr.ints(2, f"t_min t_max (bucket {ib + 1})")
        w_cv, w_hill = rdr.ints(2, f"w_cv w_hill (bucket {ib + 1})")
        buckets.append(dict(folder=folder, grids=grids, t_min=t_min, t_max=t_max,
                            w_cv=w_cv, w_hill=w_hill))

    # ---- optional keywords, any order, after the buckets ------------------- #
    opt = dict(fit="SPLINE", fit_k=0, fit_r=1.2, stitch=None, blocks=10,
               ndblocks=10, memlimit=0.0, scratch=None, print2d=[], print2d_note=None,
               outgrid=0.0)
    while True:
        raw = rdr.raw_line()
        if raw is None:
            break
        tok = raw.split("#", 1)[0].split()
        kw = tok[0].upper()
        if kw == "PRINT2D":
            t2 = rdr.tokens("PRINT2D line (list of CVs, or icv2 gmin gmax dgrid)")
            if len(t2) == 4 and not all(_is_int(x) for x in t2[1:]):
                opt["print2d"] = [int(t2[0])]
                opt["print2d_note"] = (f"PRINT2D {t2[0]} {t2[1]} {t2[2]} {t2[3]}: the grid "
                                       f"on this line is not used; the 2D surface uses the "
                                       f"bucket grid of CV {t2[0]}")
            else:
                if not all(_is_int(x) for x in t2):
                    die(f"PRINT2D: expected a list of CV numbers, got {t2}")
                opt["print2d"] = [int(x) for x in t2]
            for c in opt["print2d"]:
                if not (1 <= c <= ncv):
                    die(f"PRINT2D: CV {c} out of range 1..ncv")
                if c == icv_bucket:
                    die("PRINT2D: the 2nd CV cannot be the bucket CV")
            if len(set(opt["print2d"])) != len(opt["print2d"]):
                die("PRINT2D: a CV is listed twice")
        elif kw == "FIT":
            if len(tok) < 2 or tok[1].upper() not in ("GAUSS", "SPLINE"):
                die("FIT must be followed by GAUSS [K [r]] or SPLINE")
            opt["fit"] = tok[1].upper()
            if opt["fit"] == "GAUSS":
                if len(tok) > 2:
                    opt["fit_k"] = int(tok[2])
                if len(tok) > 3:
                    opt["fit_r"] = _to_float(tok[3])
                if opt["fit_k"] < 0 or opt["fit_r"] <= 0.0:
                    die("FIT GAUSS K r: K >= 1 (0 = default) and r > 0")
        elif kw == "STITCH":
            if len(tok) < 2 or tok[1].upper() not in STITCH_NAMES:
                die("STITCH must be followed by NOAVG, AVERAGE, EXACT or HYBRID")
            opt["stitch"] = STITCH_NAMES[tok[1].upper()]
        elif kw == "BLOCKS":
            opt["blocks"] = int(tok[1])
            if opt["blocks"] < 2:
                die("BLOCKS must be >= 2")
        elif kw == "NDBLOCKS":
            opt["ndblocks"] = int(tok[1])
            if opt["ndblocks"] < 1:
                die("NDBLOCKS must be >= 1")
        elif kw == "MEMLIMIT":
            opt["memlimit"] = _to_float(tok[1])
        elif kw == "SCRATCH":
            opt["scratch"] = tok[1]
        elif kw == "OUTGRID":
            if len(tok) < 2:
                die("OUTGRID must be followed by the spacing of the output lattice")
            opt["outgrid"] = _to_float(tok[1])
            if opt["outgrid"] <= 0.0:
                die("OUTGRID: the spacing must be > 0")
        else:
            die(f"unknown keyword after the buckets: {raw.strip()!r}")
    if opt["stitch"] is None:
        opt["stitch"] = "EXACT" if opt["fit"] == "GAUSS" else "AVG"
    if opt["fit"] == "SPLINE" and opt["stitch"] in ("EXACT", "HYBRID"):
        die("STITCH EXACT / HYBRID need FIT GAUSS")

    return dict(nbucket=nbucket, ncv=ncv, iwrap=iwrap, icv_metad=icv_metad,
                icv_bucket=icv_bucket, t_phys=t_phys, t_ext=t_ext,
                bias_fact=bias_fact, buckets=buckets, **opt)


def nbins_from_grid(gmin: float, gmax: float, dgrid: float) -> int:
    """Grid spacing -> number of grid nodes."""
    return int(round((gmax - gmin) / dgrid)) + 1


def metad_indices(cfg: dict) -> list[int]:
    """0-based indices of the CVs that carry a metadynamics bias (icv_metad==1)."""
    idx = [i for i, m in enumerate(cfg["icv_metad"]) if m == 1]
    if not idx:
        die("at least one CV must have icv_metad==1")
    return idx


# =========================================================================== #
#  Step 1: c(t) factor  ->  ct.dat   (inlined ct_factor kernels, serial NumPy)
# =========================================================================== #
def ct_read_hills(path: Path, mtd_steps: int, ndim: int):
    """HILLS -> (hill, width, ht) over `ndim` metad CVs (1+2*ndim+1 columns)."""
    nd = int(ndim)
    cols = 1 + 2 * nd + 1
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[0] != mtd_steps:
        raise ValueError(f"HILLS rows ({data.shape[0]}) != mtd_steps ({mtd_steps})")
    if data.shape[1] < cols:
        raise ValueError(f"HILLS columns ({data.shape[1]}) < expected {cols}")
    hill = data[:, 1:1 + nd].T.copy()
    width = data[:, 1 + nd:1 + 2 * nd].T.copy()
    ht = data[:, 1 + 2 * nd].copy()
    return hill, width, ht


def build_grid_coords(gridmin, gridmax, nbin):
    """Coordinates of all grid bins, shape (n_total, ndim)."""
    axes = [np.linspace(gridmin[d], gridmax[d], int(nbin[d]), dtype=np.float64)
            for d in range(gridmin.size)]
    grids = np.meshgrid(*axes, indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=1)


def wrap_diff(diff, mask, twopi=TWOPI):
    """diff - twopi*nint(diff/twopi) applied only to periodic dims."""
    wrapped = diff - twopi * np.rint(diff / twopi)
    return np.where(mask, wrapped, diff)


def compute_ct(hill, width, ht, coords, kt_energy, gamma_, iwrap, twopi=TWOPI):
    """c(t) factor for WT-MetaD (arbitrary metad-CV dimension)."""
    _, mtd_steps = hill.shape
    n_total = coords.shape[0]
    mask = np.asarray(iwrap).reshape(-1).astype(bool)
    any_periodic = bool(mask.any())

    fes = np.zeros(n_total, dtype=np.float64)
    ct = np.empty(mtd_steps, dtype=np.float64)
    for i in range(mtd_steps):
        diff = coords - hill[:, i]
        if any_periodic:
            diff = wrap_diff(diff, mask, twopi)
        w2 = width[:, i] * width[:, i]
        diff2_sum = 0.5 * np.sum((diff * diff) / w2, axis=1)
        fes -= float(ht[i]) * np.exp(-diff2_sum)
        num = float(np.sum(np.exp(-fes / kt_energy)))
        den = float(np.sum(np.exp(-fes / kt_energy + fes * gamma_ / kt_energy)))
        if den <= 0.0 or num <= 0.0:
            raise RuntimeError(f"non-positive accumulator at MTD step {i+1}")
        ct[i] = kt_energy * np.log(num / den)
    return ct


def run_ct_factor(folder: Path, cfg: dict, bucket: dict,
                  md_steps: int, mtd_steps: int) -> None:
    """Compute ct.dat in `folder` (grid restricted to the metad CVs)."""
    kt_energy = KB * cfg["t_ext"]
    gamma = (cfg["bias_fact"] - 1.0) / cfg["bias_fact"]

#get the array with CV indices on which the metadynamics bias is acting.  midx=[0,2] means, 1st and 3rd CVs are metadynamics active. 
    midx = metad_indices(cfg) 
    ncv_mtd = len(midx)
    gmin = np.array([bucket["grids"][i][0] for i in midx], dtype=np.float64)
    gmax = np.array([bucket["grids"][i][1] for i in midx], dtype=np.float64)
    nbin = np.array([nbins_from_grid(*bucket["grids"][i]) for i in midx], dtype=np.int64)
    iwrap = np.array([cfg["iwrap"][i] for i in midx], dtype=np.int64)

    hill, width, ht = ct_read_hills(folder / "HILLS", mtd_steps, ncv_mtd)
    coords = build_grid_coords(gmin, gmax, nbin)
    ct = compute_ct(hill, width, ht, coords, kt_energy, gamma, iwrap)

    np.savetxt(folder / "ct.dat",
               np.column_stack([np.arange(1, mtd_steps + 1, dtype=np.int64), ct]),
               fmt="%10d %16.8f")
    print(f"    ct.dat   : COMPUTED  (md_steps={md_steps}, mtd_steps={mtd_steps})")


# =========================================================================== #
#  Step 2: bias potential  ->  vbias.dat   (inlined vbias kernels; MPI worker)
# =========================================================================== #
def vbias_load_colvar(path: Path, metad_idx):
    """COLVAR -> cv (md_steps, ncv_mtd): only the metad-CV columns (col d+1)."""
    cols = tuple(int(d) + 1 for d in metad_idx)
    cv = np.loadtxt(path, comments="#", usecols=cols, ndmin=2)
    return np.ascontiguousarray(cv, dtype=np.float64)


def vbias_load_hills(path: Path, ncv_mtd: int):
    """HILLS -> (centers, widths, heights) over ncv_mtd metad CVs."""
    c_cols = tuple(range(1, ncv_mtd + 1))
    s_cols = tuple(range(ncv_mtd + 1, 2 * ncv_mtd + 1))
    h_col = (2 * ncv_mtd + 1,)
    centers = np.loadtxt(path, comments="#", usecols=c_cols, ndmin=2)
    widths = np.loadtxt(path, comments="#", usecols=s_cols, ndmin=2)
    heights = np.loadtxt(path, comments="#", usecols=h_col, ndmin=2).ravel()
    return (np.ascontiguousarray(centers, dtype=np.float64),
            np.ascontiguousarray(widths, dtype=np.float64),
            np.ascontiguousarray(heights, dtype=np.float64))


def vbias_steps_numpy(steps, cv, centers, inv_sig2, ht_gamma, iwrap, w_cv, w_hill):
    """Vectorised NumPy kernel: V_bias for each MD step in `steps` (1-based)."""
    out = np.empty(steps.size, dtype=np.float64)
    wrap_mask = iwrap.astype(bool)
    for k in range(steps.size):
        i_md = steps[k]
        mtd_max = (i_md * w_cv) // w_hill
        if mtd_max <= 0:
            out[k] = 0.0
            continue
        diff = cv[i_md - 1] - centers[:mtd_max]
        if wrap_mask.any():
            d = diff[:, wrap_mask]
            diff[:, wrap_mask] = d - TWOPI * np.round(d / TWOPI)
        arg = 0.5 * np.einsum("md,md->m", diff * diff, inv_sig2[:mtd_max])
        out[k] = np.dot(ht_gamma[:mtd_max], np.exp(-arg))
    return out


def _build_numba_kernel():
    """Compile the threaded (OpenMP) numba kernel lazily; None if unavailable."""
    try:
        from numba import njit, prange
    except Exception:
        return None

    @njit(parallel=True, fastmath=True, cache=True)
    def _kernel(steps, cv, centers, inv_sig2, ht_gamma, iwrap, w_cv, w_hill):
        n = steps.shape[0]
        ncv = cv.shape[1]
        out = np.zeros(n, dtype=np.float64)
        for k in prange(n):
            i_md = steps[k]
            mtd_max = (i_md * w_cv) // w_hill
            acc = 0.0
            for m in range(mtd_max):
                arg = 0.0
                for d in range(ncv):
                    diff = cv[i_md - 1, d] - centers[m, d]
                    if iwrap[d] == 1:
                        diff -= TWOPI * np.round(diff / TWOPI)
                    arg += 0.5 * diff * diff * inv_sig2[m, d]
                acc += ht_gamma[m] * np.exp(-arg)
            out[k] = acc
        return out

    return _kernel


def compute_vbias_bucket(folder: Path, cfg: dict, bucket: dict, md_steps: int,
                         threads: int, backend: str, comm=None) -> None:
    """Compute vbias.dat for one bucket; serial (comm=None) or MPI (comm given).

    vbias is evaluated for ALL md_steps; rank 0 writes vbias.dat.
    """
    rank, nranks = (comm.Get_rank(), comm.Get_size()) if comm is not None else (0, 1)
    parent = (rank == 0)

    midx = np.array(metad_indices(cfg), dtype=np.int64)
    ncv_mtd = midx.size
    gamma = (cfg["bias_fact"] - 1.0) / cfg["bias_fact"]
    iwrap = np.ascontiguousarray(np.array([cfg["iwrap"][i] for i in midx], dtype=np.int64))
    w_cv, w_hill = bucket["w_cv"], bucket["w_hill"]
    t_max = md_steps                              # vbias for every COLVAR frame

    # Load on rank 0, then broadcast (no-op when serial).
    if parent:
        cv = vbias_load_colvar(folder / "COLVAR", midx)
        centers, widths, heights = vbias_load_hills(folder / "HILLS", ncv_mtd)
    else:
        cv = centers = widths = heights = None
    if comm is not None:
        cv = comm.bcast(cv, root=0)
        centers = comm.bcast(centers, root=0)
        widths = comm.bcast(widths, root=0)
        heights = comm.bcast(heights, root=0)

    inv_sig2 = np.ascontiguousarray(1.0 / (widths * widths))
    ht_gamma = np.ascontiguousarray(heights * gamma)

    all_steps = np.arange(1, t_max + 1, dtype=np.int64)
    my_steps = all_steps[rank::nranks]            # round-robin load balance

    kernel = _build_numba_kernel() if backend == "numba" else None
    if kernel is not None:
        if threads > 0:
            try:
                import numba
                numba.set_num_threads(threads)
            except Exception:
                pass
        my_vbias = kernel(my_steps, cv, centers, inv_sig2, ht_gamma, iwrap, w_cv, w_hill)
    else:
        my_vbias = vbias_steps_numpy(my_steps, cv, centers, inv_sig2, ht_gamma,
                                     iwrap, w_cv, w_hill)

    if comm is not None and nranks > 1:
        gathered_steps = comm.gather(my_steps, root=0)
        gathered_vbias = comm.gather(my_vbias, root=0)
    else:
        gathered_steps, gathered_vbias = [my_steps], [my_vbias]

    if parent:
        vbias = np.empty(t_max, dtype=np.float64)
        for s, v in zip(gathered_steps, gathered_vbias):
            vbias[s - 1] = v
        ref = vbias[0]                            # subtract vbias(1), as in Fortran
        with (folder / "vbias.dat").open("w") as fh:
            for i_md in range(1, t_max + 1):
                fh.write(f"{i_md:10d}{vbias[i_md - 1] - ref:15.6f}\n")


def run_vbias(folder: Path, cfg: dict, bucket: dict, inp_path: Path, root: Path,
              ib_index: int, md_steps: int, nranks: int, threads: int,
              backend: str, use_mpi: bool, env: dict) -> None:
    """Compute vbias.dat: true MPI via a self re-exec, else in-process."""
    if use_mpi and nranks > 1:
        cmd = ["mpirun",
               "--mca", "orte_tmpdir_base", env.get("TMPDIR", "/tmp"),
               "--mca", "pmix_server_tmpdir", env.get("TMPDIR", "/tmp"),
               "-np", str(nranks),
               sys.executable, str(SCRIPT_PATH), str(inp_path),
               "--vbias-worker", "--bucket-index", str(ib_index),
               "--root", str(root), "--threads", str(threads),
               "--backend", backend]
        print(f"    vbias.dat: COMPUTING (mpirun -np {nranks} x {threads} threads, "
              f"self-worker) ...")
        subprocess.run(cmd, env=env, check=True)
    else:
        print(f"    vbias.dat: COMPUTING (single process x {threads} threads) ...")
        compute_vbias_bucket(folder, cfg, bucket, md_steps, threads, backend, comm=None)
    print("    vbias.dat: COMPUTED")


def vbias_worker(args) -> int:
    """Hidden mode: one MPI rank computing vbias.dat for a single bucket."""
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    except Exception:
        comm = None                               # launched without MPI -> single rank

    cfg = parse_bucketsampling(Path(args.input).read_text())
    bucket = cfg["buckets"][args.bucket_index]
    folder = Path(args.root) / bucket["folder"]
    md_steps = count_lines(folder / "COLVAR")
    compute_vbias_bucket(folder, cfg, bucket, md_steps, args.threads, args.backend,
                         comm=comm)
    return 0


# =========================================================================== #
#  Memory helpers
# =========================================================================== #
def _format_bytes(n: int) -> str:
    """Short RAM size for error messages."""
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.2f} GiB"
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.1f} MiB"
    return f"{n} B"


def _macos_available_memory() -> int | None:
    """Reclaimable RAM on macOS: free + inactive + speculative pages.

    Purgeable pages are already counted inside those sets, so they are not
    added again. SC_AVPHYS_PAGES is not provided on Darwin. `vm_stat` is used
    instead of the Mach API so a struct mismatch cannot abort the process.
    """
    if sys.platform != "darwin":
        return None
    try:
        import subprocess
        out = subprocess.check_output(
            ["vm_stat"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    page = None
    stats: dict[str, int] = {}
    for line in out.splitlines():
        if "page size of" in line:
            for tok in line.replace("(", " ").replace(")", " ").split():
                if tok.isdigit():
                    page = int(tok)
                    break
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        try:
            stats[key.strip()] = int(val.strip().rstrip("."))
        except ValueError:
            continue
    if page is None:
        try:
            page = int(os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError):
            return None
    pages = (stats.get("Pages free", 0) + stats.get("Pages inactive", 0)
             + stats.get("Pages speculative", 0))
    if page <= 0 or pages <= 0:
        return None
    return page * pages


def _available_memory_bytes() -> int | None:
    """Currently available RAM, or None when the OS will not say."""
    try:
        page = int(os.sysconf("SC_PAGE_SIZE"))
        pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        if page > 0 and pages > 0:
            return page * pages
    except (AttributeError, OSError, ValueError):
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    if kb > 0:
                        return kb * 1024
    except OSError:
        pass
    return _macos_available_memory()



def _require_budget(cfg: dict, nproc: int) -> int:
    """Memory budget in bytes for the histogram merge (MEMLIMIT or RAM/2)."""
    if cfg["memlimit"] > 0.0:
        return int(cfg["memlimit"] * 1024 ** 3)
    avail = _available_memory_bytes()
    if avail is None or avail <= 0:
        avail = 4 * 1024 ** 3
    return max(64 * 1024 ** 2, avail // 2 // max(1, nproc))


# =========================================================================== #
#  Grids: the bucket-CV lattice and the axes of the other CVs
# =========================================================================== #
class Axis:
    """Nearest-node binning on gmin + j*d, j = 0..n-1 (n unique nodes if circ)."""

    def __init__(self, cv: int, gmin: float, d: float, n: int, periodic: bool,
                 circ: bool, stride: int = 1):
        self.cv, self.gmin, self.d, self.n = int(cv), float(gmin), float(d), int(n)
        self.periodic, self.circ, self.stride = bool(periodic), bool(circ), int(stride)

    def as_tuple(self):
        return (self.cv, self.gmin, self.d, self.n, self.periodic, self.circ, self.stride)

    def bin(self, x: np.ndarray) -> np.ndarray:
        """0-based node index of each value; -1 outside the grid."""
        x = np.asarray(x, dtype=np.float64)
        if self.periodic:                       # wrap into [gmin - d/2, gmin - d/2 + 2 pi)
            x0 = self.gmin - 0.5 * self.d
            x = x - TWOPI * np.floor((x - x0) / TWOPI)
        j = np.floor((x - self.gmin) / self.d + 0.5).astype(np.int64)
        if self.circ:
            j %= self.n
        j[(j < 0) | (j >= self.n)] = -1
        return j


class Layout:
    """All grids of a run (built once from the input)."""

    def __init__(self, cfg: dict):
        ncv = cfg["ncv"]
        self.ncv = ncv
        self.icvb = icvb = cfg["icv_bucket"] - 1
        bks = cfg["buckets"]
        per_b = cfg["iwrap"][icvb] == 1

        # ---- bucket CV: one window per bucket, each with its own spacing ---- #
        raw = []
        for ib, b in enumerate(bks):
            gmin, gmax, dg = b["grids"][icvb]
            if not gmax > gmin or dg <= 0.0:
                die(f"bucket {ib + 1}: the bucket-CV grid needs gmax > gmin and dgrid > 0")
            nb = nbins_from_grid(gmin, gmax, dg)
            if nb < 2:
                die(f"bucket {ib + 1}: the bucket-CV grid must span at least 2 nodes")
            raw.append((gmin, gmax, (gmax - gmin) / (nb - 1), nb))
        for ib in range(len(raw) - 1):
            if abs(raw[ib][1] - raw[ib + 1][0]) > GRID_ERR:
                die(f"gridmax of bucket {ib + 1} must equal gridmin of bucket {ib + 2} "
                    "(the buckets must tile the bucket CV)")
            if raw[ib + 1][0] < raw[ib][0]:
                die("gridmin values must increase along the buckets")
        self.gmin1, self.gmax1 = raw[0][0], raw[-1][1]
        self.uniform = all(abs(r[2] - raw[0][2]) <= GRID_ERR for r in raw)
        if self.uniform:                         # version 2.0: one spacing for all
            raw = [(g0, g1, raw[0][2], nb) for g0, g1, _d, nb in raw]
        self.dbk = [r[2] for r in raw]
        self.glob_per = per_b and spans_two_pi(self.gmin1, self.gmax1, min(self.dbk))
        edges = [r[0] for r in raw] + [self.gmax1]
        self.d1, self.out_how = self._output_spacing(edges, cfg["outgrid"])
        nn = int(round((self.gmax1 - self.gmin1) / self.d1)) + 1
        self.ngrid1 = nn - 1 if self.glob_per else nn
        self.s1 = self.gmin1 + self.d1 * np.arange(self.ngrid1)
        # the output lattice is the histogram lattice: the version-2.0 layout
        self.same = self.uniform and self.d1 == self.dbk[0]

        self.win = []          # per bucket: Axis, own nodes s, output nodes onode/os
        for ib, (gmin, gmax, d, nb) in enumerate(raw):
            full = per_b and spans_two_pi(gmin, gmax, d)
            ns = nb - 1 if full else nb
            ax = Axis(icvb, gmin, d, ns, per_b, full)
            o0 = int(round((gmin - self.gmin1) / self.d1))
            o1 = int(round((gmax - self.gmin1) / self.d1))
            onode = np.arange(o0, o1 if full else o1 + 1)
            osv = gmin + self.d1 * (onode - o0)       # unwrapped, inside the window
            if self.glob_per:
                onode = onode % self.ngrid1
            if onode.min() < 0 or onode.max() >= self.ngrid1:
                die(f"bucket {ib + 1}: window outside the bucket-CV lattice")
            self.win.append(dict(ax=ax, ns=ns, full=full, d=d, gmin=gmin, gmax=gmax,
                                 s=gmin + d * np.arange(ns), onode=onode, os=osv))

        # ---- histogram nodes along s1: the union of the buckets' own nodes --- #
        if self.same:
            self.snd = self.s1
            for w in self.win:
                w["gnode"] = w["onode"]
        else:
            span = self.gmax1 - self.gmin1
            pos = np.concatenate([w["s"] - self.gmin1 for w in self.win])
            if self.glob_per:
                pos = np.mod(pos, span)
                pos[pos > span - 1.0e-3 * min(self.dbk)] = 0.0
            order = np.argsort(pos, kind="stable")
            ps = pos[order]
            newg = np.concatenate([[True], np.diff(ps) > 1.0e-3 * min(self.dbk)])
            grp = np.cumsum(newg) - 1
            idx = np.empty(pos.size, dtype=np.int64)
            idx[order] = grp
            self.snd = self.gmin1 + ps[newg]
            off = 0
            for w in self.win:
                w["gnode"] = idx[off:off + w["ns"]]
                off += w["ns"]
        self.nnd = self.snd.size
        dd = np.diff(self.snd)
        self.snd_uniform = self.same or (dd.size > 0 and np.ptp(dd) <= 1.0e-9 * max(1.0, dd[0]))

        # ---- other CVs: the same grid in every bucket ----------------------- #
        self.others = []
        stride = 1
        for icv in range(ncv):
            if icv == icvb:
                continue
            g0 = bks[0]["grids"][icv]
            for ib, b in enumerate(bks[1:], start=2):
                if any(abs(a - c) > GRID_ERR for a, c in zip(g0, b["grids"][icv])):
                    die(f"the grid of CV {icv + 1} in bucket {ib} differs from bucket 1; "
                        "the grids of the non-bucket CVs must be the same in all buckets")
            gmin, gmax, dg = g0
            nb = nbins_from_grid(gmin, gmax, dg)
            if nb < 2 or not gmax > gmin:
                die(f"CV {icv + 1}: the grid must span at least 2 nodes")
            d = (gmax - gmin) / (nb - 1)
            per = cfg["iwrap"][icv] == 1
            circ = per and spans_two_pi(gmin, gmax, d)
            n = nb - 1 if circ else nb
            self.others.append(Axis(icv, gmin, d, n, per, circ, stride))
            stride *= n
        self.nt = stride                         # bins of the other CVs
        self.dvol = float(np.prod([a.d for a in self.others])) if self.others else 1.0

    def _output_spacing(self, edges, outgrid: float):
        """Spacing d_out of the output lattice, with every bucket edge on a node."""
        span = edges[-1] - edges[0]
        off = [e - edges[0] for e in edges[1:]]
        dmin = min(self.dbk)

        def on_lattice(d):
            return all(abs(o / d - round(o / d)) * d <= GRID_ERR for o in off)

        if outgrid > 0.0:
            d = span / max(1, int(round(span / outgrid)))
            if not on_lattice(d):
                die(f"OUTGRID {outgrid:g}: the bucket edges {', '.join(f'{e:g}' for e in edges)}"
                    " are not all on a lattice of this spacing")
            if self.uniform and abs(d - self.dbk[0]) <= GRID_ERR:
                return self.dbk[0], "OUTGRID (= the common bucket spacing)"
            how = "OUTGRID"
            if d > dmin + GRID_ERR:
                how += " (coarser than the finest bucket spacing)"
            return d, how
        if self.uniform:
            return self.dbk[0], "the common bucket spacing"
        tol = 1.0e-9 * max(1.0, span)           # round-off of the edges' differences

        def fgcd(x, y):                         # greatest common divisor of two lengths
            x, y = max(x, y), min(x, y)
            while y > tol:
                r = math.fmod(x, y)
                if r < tol or y - r < tol:
                    return y
                x, y = y, r
            return 0.0
        G = off[0]
        for o in off[1:]:
            G = fgcd(G, o)
        if G <= 0.0:
            die("the bucket edges along the bucket CV are too close to each other")
        m = max(1, math.ceil(G / dmin - 1.0e-9))
        d = span / int(round(span * m / G))
        if not on_lattice(d) or span / d + 1 > MAX_OUT_NODES:
            die("the buckets have different spacings along the bucket CV and no output "
                f"lattice of at most {MAX_OUT_NODES} nodes holds all the bucket edges "
                f"({', '.join(f'{e:g}' for e in edges)}); give one with OUTGRID d")
        return d, ("the largest spacing <= the finest bucket spacing with every bucket "
                   "edge on a node")

    def other(self, icv: int) -> Axis:
        for a in self.others:
            if a.cv == icv:
                return a
        raise KeyError(icv)


# =========================================================================== #
#  Step 3: n-D histogram of a bucket (parallel over COLVAR byte ranges)
#
#  A frame inside the bucket's window goes to node k of the window and, if it
#  is inside the grids of the other CVs, to their flat bin t (first other CV
#  fastest).  It adds its weight to
#    marg[b1, k]      (BLOCKS time blocks; all frames of the window, i.e. the
#                      integral over the other CVs including the frames
#                      outside their grids -> P_h(s1))
#    w2[k]            (sum of w^2: Kish effective sample size)
#    wout[k]          (the part of marg outside the other CVs' grids)
#    H[k, bn, t]      (NDBLOCKS time blocks, sparse: flat index (k*nbn+bn)*nt+t)
#  Each worker writes its sparse partial sums per slab group of window nodes
#  to scratch files; the parent merges them group by group (memory mode: one
#  group kept in RAM; disk mode: merged groups kept on disk).
# =========================================================================== #
def _range_bounds(path, nwork: int) -> list[int]:
    """Byte offsets splitting a file into nwork ranges at line starts."""
    size = os.path.getsize(path)
    cuts = [size * r // nwork for r in range(nwork + 1)]
    with open(path, "rb") as f:
        for r in range(1, nwork):
            if cuts[r] <= 0:
                continue
            f.seek(cuts[r] - 1)
            f.readline()
            cuts[r] = max(f.tell(), cuts[r - 1])
    for r in range(1, nwork + 1):
        cuts[r] = max(cuts[r], cuts[r - 1])
    cuts[nwork] = size
    return cuts


def _count_range(path: str, start: int, end: int) -> int:
    return sum(_count_data_lines(b) for b in _iter_blocks(path, start, end))


def _reduce_sorted(idx: np.ndarray, w: np.ndarray):
    """Sum w over equal idx -> (unique sorted idx, sums)."""
    if idx.size == 0:
        return idx, w
    order = np.argsort(idx, kind="stable")
    idx = idx[order]
    w = w[order]
    first = np.empty(idx.size, dtype=bool)
    first[0] = True
    np.not_equal(idx[1:], idx[:-1], out=first[1:])
    starts = np.flatnonzero(first)
    return idx[starts], np.add.reduceat(w, starts)


def _process_range(spec: dict, rank: int, start: int, end: int, line0: int) -> dict:
    """Histogram the frames of one byte range (line0 data lines precede it)."""
    ns, nt = spec["ns"], spec["nt"]
    nb1, nbn = spec["nblk1"], spec["nblkn"]
    axb = Axis(*spec["axb"])
    others = [Axis(*a) for a in spec["others"]]
    vbias = np.load(spec["vbias_npy"], mmap_mode="r")
    ct = np.load(spec["ct_npy"], mmap_mode="r")
    t_min, t_max, nwin = spec["t_min"], spec["t_max"], spec["nwin"]
    kt, shift = spec["kt"], spec["shift"]
    gofk = np.asarray(spec["group_of_node"], dtype=np.int64)
    gbound = np.asarray(spec["group_flat_lo"], dtype=np.int64)   # ngroup + 1 bounds
    ngroup = gbound.size - 1

    marg = np.zeros(nb1 * ns)
    w2 = np.zeros(ns)
    wout = np.zeros(ns)
    nfr = np.zeros(ns, dtype=np.int64)
    nout = np.zeros(ns, dtype=np.int64)
    n_lines = 0
    handles = {}
    try:
        for buf in _iter_blocks(spec["colvar"], start, end):
            x = _parse_block(buf, spec["ncv"] + 1, f"COLVAR ({spec['colvar']})")
            m = x.shape[0]
            i_md = line0 + n_lines + 1 + np.arange(m, dtype=np.int64)
            n_lines += m
            sel = (i_md >= t_min) & (i_md <= t_max)
            if not sel.any():
                continue
            x = x[sel]
            i_md = i_md[sel]
            k = axb.bin(x[:, 1 + axb.cv])
            ok = k >= 0
            if not ok.any():
                continue
            x, i_md, k = x[ok], i_md[ok], k[ok]
            imd = np.clip(i_md * spec["w_cv"] // spec["w_hill"], 1, spec["mtd_steps"])
            w = np.exp((vbias[i_md - 1] - ct[imd - 1]) / kt - shift)
            r = i_md - t_min
            b1 = r * nb1 // nwin
            bn = r * nbn // nwin
            marg += np.bincount(b1 * ns + k, weights=w, minlength=nb1 * ns)
            w2 += np.bincount(k, weights=w * w, minlength=ns)
            nfr += np.bincount(k, minlength=ns)
            t = np.zeros(k.size, dtype=np.int64)
            inside = np.ones(k.size, dtype=bool)
            for ax in others:
                j = ax.bin(x[:, 1 + ax.cv])
                inside &= j >= 0
                t += np.where(j >= 0, j, 0) * ax.stride
            if not inside.all():
                out = ~inside
                wout += np.bincount(k[out], weights=w[out], minlength=ns)
                nout += np.bincount(k[out], minlength=ns)
            flat = (k[inside] * nbn + bn[inside]) * nt + t[inside]
            fu, wu = _reduce_sorted(flat, w[inside])
            cut = np.searchsorted(fu, gbound)
            for g in range(ngroup):
                if cut[g + 1] > cut[g]:
                    if g not in handles:
                        base = f"{spec['prefix']}_g{g}_r{rank}"
                        handles[g] = (open(base + ".idx", "ab"), open(base + ".w", "ab"))
                    fi, fw = handles[g]
                    fu[cut[g]:cut[g + 1]].tofile(fi)
                    wu[cut[g]:cut[g + 1]].tofile(fw)
    finally:
        for fi, fw in handles.values():
            fi.close()
            fw.close()
    del gofk
    return dict(marg=marg.reshape(nb1, ns), w2=w2, wout=wout, nfr=nfr, nout=nout,
                n_lines=n_lines)


def _sum_results(results: list[dict]) -> dict:
    out = {key: sum(r[key] for r in results) for key in
           ("marg", "w2", "wout", "nfr", "nout", "n_lines")}
    return out


def hist_worker_mpi(args) -> int:
    """Hidden mode: one MPI rank of the histogram of one bucket."""
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    with open(args.spec, "rb") as fh:
        spec = pickle.load(fh)
    cuts = _range_bounds(spec["colvar"], size)
    n = _count_range(spec["colvar"], cuts[rank], cuts[rank + 1])
    counts = comm.allgather(n)
    res = _process_range(spec, rank, cuts[rank], cuts[rank + 1], int(sum(counts[:rank])))
    allres = comm.gather(res, root=0)
    if rank == 0:
        tot = _sum_results(allres)
        np.savez(spec["result"], **tot)
    comm.Barrier()
    return 0


class BucketHist:
    """Merged n-D histogram of one bucket (sparse; RAM or disk) + marginals."""

    def __init__(self, prefix: str, ns: int, nbn: int, nt: int, groups, on_disk: bool):
        self.prefix, self.ns, self.nbn, self.nt = prefix, ns, nbn, nt
        self.groups = groups                     # list of (k_lo, k_hi) inclusive
        self.on_disk = on_disk
        self.data = {}                           # g -> (idx, w) in RAM
        self._cache = (None, None, None)

    def merge(self) -> int:
        """Merge the workers' partial files group by group; return entries."""
        nent = 0
        for g in range(len(self.groups)):
            fi = sorted(Path(self.prefix).parent.glob(Path(self.prefix).name + f"_g{g}_r*.idx"))
            idx = [np.fromfile(f, dtype=np.int64) for f in fi]
            ww = [np.fromfile(str(f)[:-4] + ".w", dtype=np.float64) for f in fi]
            idx = np.concatenate(idx) if idx else np.empty(0, dtype=np.int64)
            ww = np.concatenate(ww) if ww else np.empty(0)
            idx, ww = _reduce_sorted(idx, ww)
            nent += idx.size
            for f in fi:
                os.remove(f)
                os.remove(str(f)[:-4] + ".w")
            if self.on_disk:
                idx.tofile(f"{self.prefix}_g{g}.idx")
                ww.tofile(f"{self.prefix}_g{g}.w")
            else:
                self.data[g] = (idx, ww)
        return nent

    def _group(self, g: int):
        if not self.on_disk:
            return self.data[g]
        if self._cache[0] != g:
            p = f"{self.prefix}_g{g}"
            idx = np.fromfile(p + ".idx", dtype=np.int64) if os.path.getsize(p + ".idx") else \
                np.empty(0, dtype=np.int64)
            ww = np.fromfile(p + ".w", dtype=np.float64) if os.path.getsize(p + ".w") else \
                np.empty(0)
            self._cache = (g, idx, ww)
        return self._cache[1], self._cache[2]

    def node(self, k: int):
        """Entries of window node k: (block, other-CV bin t, weight)."""
        g = next(i for i, (lo, hi) in enumerate(self.groups) if lo <= k <= hi)
        idx, ww = self._group(g)
        lo = k * self.nbn * self.nt
        a, b = np.searchsorted(idx, [lo, lo + self.nbn * self.nt])
        rel = idx[a:b] - lo
        return rel // self.nt, rel % self.nt, ww[a:b]


def build_histogram(ib: int, cfg: dict, lay: Layout, folder: Path, md_steps: int,
                    mtd_steps: int, scratch: Path, nworkers: int, use_mpi: bool,
                    env: dict, budget_left: list) -> tuple:
    """n-D histogram of bucket ib -> (BucketHist, marginal dict)."""
    bk = cfg["buckets"][ib]
    w = lay.win[ib]
    ns, nt = w["ns"], lay.nt
    nb1, nbn = cfg["blocks"], cfg["ndblocks"]
    t_min = int(bk["t_min"])
    t_max = md_steps if int(bk["t_max"]) < 0 else int(bk["t_max"])
    if t_max > md_steps:
        die(f"t_max ({t_max}) > md_steps ({md_steps}) in {folder}")
    if t_min < 1 or t_min > t_max:
        die(f"t_min ({t_min}) must be in 1..t_max ({t_max}) in {folder}")
    nwin = t_max - t_min + 1
    if nwin < max(nb1, nbn):
        die(f"fewer frames ({nwin}) than time blocks in {folder}")
    kt = KB * cfg["t_ext"]

    # weights: exp((V - c)/kT_ext - shift); shift = max over the frames used
    vbias = load_column_fast(folder / "vbias.dat", 1, "vbias.dat")
    ct = load_column_fast(folder / "ct.dat", 1, "ct.dat")
    if vbias.size < t_max:
        die(f"vbias.dat has {vbias.size} rows, need {t_max} in {folder} (use --force)")
    if ct.size < mtd_steps:
        die(f"ct.dat has {ct.size} rows, need {mtd_steps} in {folder} (use --force)")
    i_md = np.arange(t_min, t_max + 1, dtype=np.int64)
    imd = np.clip(i_md * bk["w_cv"] // bk["w_hill"], 1, mtd_steps)
    shift = float(np.max((vbias[i_md - 1] - ct[imd - 1]) / kt))
    del i_md, imd
    tag = f"b{ib + 1}"
    vb_npy, ct_npy = scratch / f"{tag}_vbias.npy", scratch / f"{tag}_ct.npy"
    np.save(vb_npy, vbias)
    np.save(ct_npy, ct)
    del vbias, ct

    # memory or disk mode: the merge of a group needs ~48 bytes per entry
    est = min(nwin, ns * nbn * nt)
    need_merge = 48 * est
    keep = 16 * est
    if need_merge <= budget_left[1] and keep <= budget_left[0]:
        on_disk, ngroup = False, 1
        budget_left[0] -= keep
    else:
        on_disk = True
        ngroup = int(min(ns, max(2, math.ceil(need_merge / max(1, budget_left[1])))))
    edges = np.linspace(0, ns, ngroup + 1).round().astype(int)
    groups = [(int(edges[g]), int(edges[g + 1]) - 1) for g in range(ngroup)
              if edges[g + 1] > edges[g]]
    gofk = np.zeros(ns, dtype=np.int64)
    for g, (lo, hi) in enumerate(groups):
        gofk[lo:hi + 1] = g
    gflat = [lo * nbn * nt for lo, _ in groups] + [ns * nbn * nt]

    prefix = str(scratch / f"{tag}_hist")
    spec = dict(colvar=str(folder / "COLVAR"), ncv=lay.ncv, ns=ns, nt=nt, nblk1=nb1,
                nblkn=nbn, axb=w["ax"].as_tuple(), others=[a.as_tuple() for a in lay.others],
                vbias_npy=str(vb_npy), ct_npy=str(ct_npy), t_min=t_min, t_max=t_max,
                nwin=nwin, kt=kt, shift=shift, w_cv=bk["w_cv"], w_hill=bk["w_hill"],
                mtd_steps=mtd_steps, group_of_node=gofk, group_flat_lo=gflat,
                prefix=prefix, result=str(scratch / f"{tag}_result.npz"))

    t0 = time.time()
    colvar = spec["colvar"]
    if use_mpi and nworkers > 1:
        spec_path = scratch / f"{tag}_spec.pkl"
        with open(spec_path, "wb") as fh:
            pickle.dump(spec, fh)
        cmd = ["mpirun",
               "--mca", "orte_tmpdir_base", env.get("TMPDIR", "/tmp"),
               "--mca", "pmix_server_tmpdir", env.get("TMPDIR", "/tmp"),
               "-np", str(nworkers), sys.executable, str(SCRIPT_PATH), "x",
               "--hist-worker", "--spec", str(spec_path)]
        subprocess.run(cmd, env=env, check=True)
        with np.load(spec["result"]) as z:
            tot = {key: z[key] for key in z.files}
        how = f"mpirun -np {nworkers}"
    elif nworkers > 1:
        import multiprocessing as mp
        cuts = _range_bounds(colvar, nworkers)
        with mp.get_context().Pool(nworkers) as pool:
            counts = pool.starmap(_count_range,
                                  [(colvar, cuts[r], cuts[r + 1]) for r in range(nworkers)])
            line0 = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(int)
            res = pool.starmap(_process_range,
                               [(spec, r, cuts[r], cuts[r + 1], int(line0[r]))
                                for r in range(nworkers)])
        tot = _sum_results(res)
        how = f"{nworkers} processes"
    else:
        tot = _process_range(spec, 0, 0, os.path.getsize(colvar), 0)
        how = "1 process"
    if int(tot["n_lines"]) != md_steps:
        die(f"COLVAR line count changed while reading {folder}: {tot['n_lines']} vs {md_steps}")
    h = BucketHist(prefix, ns, nbn, nt, groups, on_disk)
    nent = h.merge()
    for p in (vb_npy, ct_npy):
        os.remove(p)
    tot["time"] = time.time() - t0
    tot["how"] = how
    tot["nent"] = nent
    tot["t_min"], tot["t_max"] = t_min, t_max
    return h, tot


# =========================================================================== #
#  Step 4-5: marginal F_h(s1), jackknife errors, SPLINE / GAUSS fit
# =========================================================================== #
class GBasis:
    """F(s) = c_0 + sum_k c_k phi_k(s); Gaussians, or von Mises on a full circle."""

    def __init__(self, lo: float, hi: float, K: int, r: float, circ: bool):
        self.circ = circ
        if circ:
            self.nb, self.h = K, TWOPI / K
        else:
            self.nb, self.h = K + 1, (hi - lo) / K
        self.w = r * self.h
        self.kappa = 1.0 / self.w ** 2
        self.mu = lo + self.h * np.arange(self.nb)

    def rows(self, s: np.ndarray):
        s = np.atleast_1d(np.asarray(s, dtype=np.float64))
        d = s[:, None] - self.mu[None, :]
        if self.circ:
            phi = np.exp(self.kappa * (np.cos(d) - 1.0))
            dphi = -self.kappa * np.sin(d) * phi
        else:
            phi = np.exp(-0.5 * (d / self.w) ** 2)
            dphi = -(d / self.w ** 2) * phi
        one = np.ones((s.size, 1))
        return np.hstack([one, phi]), np.hstack([0.0 * one, dphi])

    def fit(self, x, y, sig):
        """Weighted least squares with a tiny ridge -> (c, chi2) or (None, None)."""
        p = self.nb + 1
        if x.size <= p:
            return None, None
        phi, _ = self.rows(x)
        a = phi / sig[:, None]
        rhs = y / sig
        lam = RIDGE * float(np.sum(a * a)) / p
        ridge = np.zeros((self.nb, p))
        ridge[np.arange(self.nb), np.arange(1, p)] = math.sqrt(lam)
        A = np.vstack([a, ridge])
        R = np.concatenate([rhs, np.zeros(self.nb)])
        q, r = np.linalg.qr(A)
        c = np.linalg.solve(r, q.T @ R)
        chi2 = float(np.sum(((y - phi @ c) / sig) ** 2))
        return c, chi2

    def eval(self, c, s):
        phi, dphi = self.rows(s)
        return phi @ c, dphi @ c


def _spline(x, y, circ: bool):
    """Interpolating spline through (x, y) -> callables f(s), df(s)."""
    if circ:
        xs = np.append(x, x[0] + TWOPI)
        ys = np.append(y, y[0])
        cs = CubicSpline(xs, ys, bc_type="periodic")
        x0 = xs[0]

        def f(s):
            return cs(x0 + np.mod(np.asarray(s) - x0, TWOPI))

        def df(s):
            return cs(x0 + np.mod(np.asarray(s) - x0, TWOPI), 1)
        return f, df
    spl = UnivariateSpline(x, y, s=0, k=SPLINE_K)
    der = spl.derivative(1)
    return spl, der


def fit_bucket(ib: int, cfg: dict, lay: Layout, tot: dict) -> dict:
    """F_h(s1) from the marginal, its errors, and the fit with its mean force."""
    w = lay.win[ib]
    s, ns, circ = w["s"], w["ns"], w["full"]
    d = w["d"]
    kt = KB * cfg["t_ext"]
    W = np.asarray(tot["marg"], dtype=np.float64)          # (nblk1, ns)
    nb1 = W.shape[0]
    Wn = W.sum(axis=0)
    Wtot = float(Wn.sum())
    if Wtot <= 0.0:
        die(f"bucket {ib + 1}: no frame inside the window")
    P = Wn / (Wtot * d)
    F = np.full(ns, np.nan)
    F[Wn > 0] = -kt * np.log(P[Wn > 0])
    Wj = Wn[None, :] - W
    Wtj = Wtot - W.sum(axis=1)
    used = (Wn > 0) & np.all(Wj > 0, axis=0)
    sig = np.full(ns, np.nan)
    neff = np.zeros(ns)
    pos = tot["w2"] > 0
    neff[pos] = Wn[pos] ** 2 / tot["w2"][pos]
    if used.any():
        fju = -kt * np.log(Wj[:, used])
        sig[used] = np.sqrt((nb1 - 1) / nb1 * np.sum((fju - fju.mean(0)) ** 2, axis=0))
        sig[used] = np.maximum(sig[used], kt / np.sqrt(neff[used]))
    Fj = np.full((nb1, ns), np.nan)
    Fj[:, used] = -kt * np.log(Wj[:, used] / (Wtj[:, None] * d))
    nfit = int(used.sum())
    if nfit == 0:
        die(f"bucket {ib + 1}: no node of the window is sampled in every time block")
    if circ:
        klo, khi = 0, ns - 1
    else:
        klo = int(np.argmax(used))
        khi = int(ns - 1 - np.argmax(used[::-1]))
    xf, yf, sf = s[used], F[used], sig[used]
    rng = np.arange(klo, khi + 1)
    ffit = np.full(ns, np.nan)
    dfit = np.zeros(ns)
    ffit_j = np.full((nb1, ns), np.nan)
    dfit_j = np.zeros((nb1, ns))
    rep = dict(nfit=nfit, klo=klo, khi=khi)
    if cfg["fit"] == "GAUSS":
        K = cfg["fit_k"] if cfg["fit_k"] > 0 else max(2, (khi - klo + 1) // 2)
        reduced = False
        while not ((K + 1 < nfit) if circ else (K + 2 < nfit)):
            K -= 1
            reduced = True
            if K < 1:
                die(f"bucket {ib + 1}: too few sampled nodes for the Gaussian fit")
        bas = GBasis(s[0], s[0] + TWOPI, K, cfg["fit_r"], True) if circ else \
            GBasis(s[klo], s[khi], K, cfg["fit_r"], False)
        c, chi2 = bas.fit(xf, yf, sf)
        if c is None:
            die(f"bucket {ib + 1}: Gaussian fit failed")
        cjs = [bas.fit(xf, Fj[b, used], sf)[0] for b in range(nb1)]

        def ev(x):
            f, df = bas.eval(c, x)
            fj, dfj = np.zeros((nb1, x.size)), np.zeros((nb1, x.size))
            for b in range(nb1):
                fj[b], dfj[b] = bas.eval(cjs[b], x)
            return f, df, fj, dfj
        rep.update(K=K, nbasis=bas.nb, chi2=chi2, dof=max(1, nfit - bas.nb - 1),
                   reduced=reduced)
        ffit[rng], dfit[rng], ffit_j[:, rng], dfit_j[:, rng] = ev(s[rng])
    else:
        if nfit <= (3 if circ else SPLINE_K):
            die(f"bucket {ib + 1}: need more than {SPLINE_K} sampled nodes for the spline")
        spl = _spline(xf, yf, circ)
        splj = [_spline(xf, Fj[b, used], circ) for b in range(nb1)]

        def ev(x):
            fj = np.array([sj[0](x) for sj in splj])
            dfj = np.array([sj[1](x) for sj in splj])
            return spl[0](x), spl[1](x), fj, dfj
        ffit[rng], dfit[rng], ffit_j[:, rng], dfit_j[:, rng] = ev(s[rng])
    var_df = (nb1 - 1) / nb1 * np.sum((dfit_j - dfit_j.mean(0)) ** 2, axis=0)
    sig_df = np.sqrt(var_df)
    in_rng = np.zeros(ns, dtype=bool)
    in_rng[rng] = True
    # ---- the fit on the output lattice: the nodes inside the fit range ------ #
    lo, hi = s[klo], s[khi]
    os_, og = w["os"], w["onode"]
    if circ:
        sel = np.ones(og.size, dtype=bool)
    else:
        tol = 1.0e-6 * d
        sel = (os_ >= lo - tol) & (os_ <= hi + tol)
    xo = np.clip(os_[sel], lo, hi) if not circ else os_[sel]
    if lay.same:                       # output nodes = window nodes: no re-evaluation
        ko = np.flatnonzero(sel)
        of, odf, ofj, odfj = ffit[ko], dfit[ko], ffit_j[:, ko], dfit_j[:, ko]
        ovar = var_df[ko]
    else:
        of, odf, ofj, odfj = ev(xo)
        ovar = (nb1 - 1) / nb1 * np.sum((odfj - odfj.mean(0)) ** 2, axis=0)
    upper = np.zeros(xo.size, dtype=bool)
    if not circ:
        upper = np.abs(os_[sel] - w["gmax"]) <= GRID_ERR
    out = dict(og=og[sel], s=xo, f=of, df=odf, fj=ofj, dfj=odfj, var_df=ovar, upper=upper)
    return dict(s=s, P=P, F=F, sig=sig, used=used, ffit=ffit, dfit=dfit, ffit_j=ffit_j,
                dfit_j=dfit_j, sig_df=sig_df, var_df=var_df, in_rng=in_rng, neff=neff,
                rep=rep, ev=ev, lo=lo, hi=hi, circ=circ, out=out)


def write_bucket_files(folder: Path, cfg: dict, fb: dict) -> None:
    with (folder / "Pu.dat").open("w") as fh:
        fh.write("#  s1   P_h(s1)   F_h = -kT_ext ln P_h (kJ/mol)   sigma_F   used\n")
        fh.write("#  P_h = integral of the reweighted n-D distribution over the other CVs;"
                 " sigma_F: block jackknife (>= kT/sqrt(n_eff)); used: in the fit\n")
        for i in range(fb["s"].size):
            fh.write(f" {fb['s'][i]:.10g} {fb['P'][i]:.10g} {fb['F'][i]:.10g} "
                     f"{fb['sig'][i]:.10g} {int(fb['used'][i])}\n")
    with (folder / "gradients.dat").open("w") as fh:
        fh.write(f"#  s1   F_fit   dF/ds1   sigma(dF/ds1)   in_fit_range   (FIT {cfg['fit']})\n")
        for i in range(fb["s"].size):
            fh.write(f" {fb['s'][i]:.6f} {fb['ffit'][i]:.6f} {fb['dfit'][i]:.6f} "
                     f"{fb['sig_df'][i]:.6f} {int(fb['in_rng'][i])}\n")


# =========================================================================== #
#  Step 6: stitching -> F1d(s1) at T_ext
# =========================================================================== #
MODES_SPLINE = ("NOAVG", "AVG")
MODES_GAUSS = ("NOAVG", "AVG", "EXACT", "HYBRID")


class Stitcher:
    """Mean forces / exact increments on the global lattice and the profiles."""

    def __init__(self, cfg: dict, lay: Layout, fits: list):
        n = lay.ngrid1
        nb1 = cfg["blocks"]
        self.lay, self.n, self.nb1 = lay, n, nb1
        self.mask = np.zeros(n, dtype=bool)
        self.nbk = np.zeros(n, dtype=int)
        contrib = [[] for _ in range(n)]
        for ib, fb in enumerate(fits):
            for j, ig in enumerate(fb["out"]["og"]):
                contrib[ig].append((ib, j))
        self.dfa = np.zeros(n)
        self.dfa_j = np.zeros((nb1, n))
        self.dfn = np.zeros(n)
        self.dfn_j = np.zeros((nb1, n))
        for ig in range(n):
            cl = contrib[ig]
            if not cl:
                continue
            self.mask[ig] = True
            self.nbk[ig] = len(cl)
            wsum = 0.0
            for ib, j in cl:
                o = fits[ib]["out"]
                df = o["df"][j]
                wk = 1.0 / max(o["var_df"][j], 1.0e-12 * (1.0 + df * df))
                wsum += wk
                self.dfa[ig] += wk * df
                self.dfa_j[:, ig] += wk * o["dfj"][:, j]
            self.dfa[ig] /= wsum
            self.dfa_j[:, ig] /= wsum
            # no averaging: the bucket whose window starts at this node
            pick = cl[0]
            for ib, j in cl:
                if not fits[ib]["out"]["upper"][j]:
                    pick = (ib, j)
                    break
            ib, j = pick
            self.dfn[ig] = fits[ib]["out"]["df"][j]
            self.dfn_j[:, ig] = fits[ib]["out"]["dfj"][:, j]
        # exact increments of the fits over interval (ig-1, ig) of the output lattice
        self.inc_w = np.zeros(n)
        self.inc = np.zeros(n)
        self.inc_j = np.zeros((nb1, n))
        for ib, fb in enumerate(fits):
            o = fb["out"]
            m = o["og"].size
            for j in range(m):
                if j > 0:
                    jp = j - 1
                elif fb["circ"]:
                    jp = m - 1
                else:
                    continue
                ig = o["og"][j]
                dv = o["f"][j] - o["f"][jp]
                dvj = o["fj"][:, j] - o["fj"][:, jp]
                vj = (nb1 - 1) / nb1 * np.sum((dvj - dvj.mean()) ** 2)
                wk = 1.0 / max(vj, 1.0e-12 * (1.0 + dv * dv))
                self.inc_w[ig] += wk
                self.inc[ig] += wk * dv
                self.inc_j[:, ig] += wk * dvj
        ok = self.inc_w > 0
        self.inc[ok] /= self.inc_w[ok]
        self.inc_j[:, ok] /= self.inc_w[ok]
        if not self.mask.any():
            die("no sampled node on the bucket CV")

    def increments(self, mode: str, dfn, dfa, inc):
        n, d1 = self.n, self.lay.d1
        d = np.zeros(n)
        nfb = 0
        for i in range(n):
            if i == 0 and not self.lay.glob_per:
                continue
            im = i - 1 if i > 0 else n - 1
            if mode == "EXACT":
                use_fit = True
            elif mode == "HYBRID":
                use_fit = self.nbk[im] < 2 and self.nbk[i] < 2
            else:
                use_fit = False
            df = dfn if mode == "NOAVG" else dfa
            if use_fit and self.inc_w[i] > 0:
                d[i] = inc[i]
            else:
                d[i] = 0.5 * d1 * (df[im] + df[i])
                if use_fit and self.mask[im] and self.mask[i]:
                    nfb += 1
        return d, nfb

    def integrate(self, d):
        d = d.copy()
        resid = 0.0
        if self.lay.glob_per:
            resid = float(d.sum())
            d -= resid / self.n
        fe = np.zeros(self.n)
        fe[1:] = np.cumsum(d[1:])
        return fe, resid

    def profile(self, mode: str) -> dict:
        d, nfb = self.increments(mode, self.dfn, self.dfa, self.inc)
        fe, resid = self.integrate(d)
        fe -= fe[self.mask].min()
        imin = int(np.flatnonzero(self.mask)[np.argmin(fe[self.mask])])
        fj = np.zeros((self.nb1, self.n))
        for b in range(self.nb1):
            dj, _ = self.increments(mode, self.dfn_j[b], self.dfa_j[b], self.inc_j[b])
            fj[b], _ = self.integrate(dj)
            fj[b] -= fj[b, imin]
        sg = np.sqrt((self.nb1 - 1) / self.nb1 * np.sum((fj - fj.mean(0)) ** 2, axis=0))
        fe = np.where(self.mask, fe, np.nan)
        sg = np.where(self.mask, sg, np.nan)
        return dict(F=fe, sig=sg, Fj=fj, resid=resid, nfb=nfb, imin=imin)


def _fmt(v: float, w: int = 18, p: int = 8) -> str:
    return f"{'nan':>{w}}" if not np.isfinite(v) else f"{v:{w}.{p}f}"


def write_profiles(cfg: dict, lay: Layout, st: Stitcher, prof: dict) -> None:
    modes = MODES_GAUSS if cfg["fit"] == "GAUSS" else MODES_SPLINE
    print(f" (Info) 1D profile F1d(s1) at T_ext = {cfg['t_ext']} K (FIT {cfg['fit']}); "
          f"errors: {cfg['blocks']}-block jackknife, relative to the minimum")
    if lay.glob_per:
        print(" (Info) periodic loop residual (spread over the loop): " +
              ", ".join(f"{m} {prof[m]['resid']:.4e}" for m in modes) + " kJ/mol")
    for i in range(1, lay.ngrid1 - 1):
        if not st.mask[i] and st.mask[:i].any() and st.mask[i + 1:].any():
            print(f" WARNING: unsampled node s1 = {lay.s1[i]:.6f} between sampled ones: "
                  "F across it is not determined (zero mean force used)")
    if cfg["fit"] == "GAUSS" and prof["EXACT"]["nfb"] > 0:
        print(f" WARNING: {prof['EXACT']['nfb']} interval(s) between sampled nodes are "
              "covered by no fit: trapezoid of the mean forces used there (exact, hybrid)")
    shared = np.flatnonzero(st.nbk >= 2)
    print(f" (Info) nodes shared by two buckets: {shared.size}"
          + (" at s1 = " + ", ".join(f"{lay.s1[i]:.4f}" for i in shared) if shared.size else ""))
    dna = np.nanmax(np.abs(prof["NOAVG"]["F"] - prof["AVG"]["F"]))
    print(f"        max |F_noavg - F_avg| = {dna:.4f} kJ/mol")
    if cfg["fit"] == "GAUSS":
        dxa = np.nanmax(np.abs(prof["EXACT"]["F"] - prof["AVG"]["F"]))
        dxh = np.nanmax(np.abs(prof["EXACT"]["F"] - prof["HYBRID"]["F"]))
        print(f"        max |F_exact - F_avg| = {dxa:.4f}, |F_exact - F_hybrid| = "
              f"{dxh:.4f} kJ/mol")
    print(f" (Info) STITCH {cfg['stitch']}: profile used for the n-D, T_phys and 2D outputs")
    head = "".join(f"{('F_' + m.lower()):>16}{'+- sigma':>11}" for m in modes)
    print(f" (Info) Free-energy profile (kJ/mol):{head}")
    for i in range(lay.ngrid1):
        if st.mask[i]:
            vals = "".join(f"{prof[m]['F'][i]:16.6f}{prof[m]['sig'][i]:11.4f}" for m in modes)
            tagx = "   (shared)" if st.nbk[i] >= 2 else ""
            print(f"   bin {i + 1:6d}   s = {lay.s1[i]:12.6f}{vals}{tagx}")
        else:
            print(f"   bin {i + 1:6d}   s = {lay.s1[i]:12.6f}   (no data)")

    def row(i, s):
        out = f" {s:14.6f}"
        for m in modes[:2]:
            out += f"   {_fmt(prof[m]['F'][i])}   {_fmt(prof[m]['sig'][i], 14)}"
        out += f"   {int(st.mask[i])}"
        for m in modes[2:]:
            out += f"   {_fmt(prof[m]['F'][i])}   {_fmt(prof[m]['sig'][i], 14)}"
        return out + "\n"

    with (Path.cwd() / "fes_along_bucket.dat").open("w") as fh:
        cols = "s1   F_noavg   sigma   F_avg   sigma   mask"
        if cfg["fit"] == "GAUSS":
            cols += "   F_exact   sigma   F_hybrid   sigma"
        fh.write(f"# {cols}\n")
        fh.write(f"# F1d(s1) at T_ext = {cfg['t_ext']} K (kJ/mol, min = 0), FIT {cfg['fit']}. "
                 "F_noavg: trapezoid, at a node shared by two buckets the mean force of the "
                 "bucket starting there; F_avg: trapezoid, inverse-variance averaged mean "
                 "force at shared nodes")
        if cfg["fit"] == "GAUSS":
            fh.write("; F_exact: exact integral of the Gaussian fits; F_hybrid: exact, "
                     "F_avg rule on the intervals next to shared nodes")
        fh.write("\n# sigma: block jackknife relative to the minimum; mask 0: no data "
                 f"(F = nan); STITCH {cfg['stitch']} used for the n-D/T_phys/2D outputs\n")
        for i in range(lay.ngrid1):
            fh.write(row(i, lay.s1[i]))
        if lay.glob_per:
            fh.write(row(0, lay.gmax1))
    print(" (Info) Free-energy profiles along the bucket CV -> fes_along_bucket.dat")


# =========================================================================== #
#  Step 7: n-D free energy, T_phys projection, 2D surfaces
# =========================================================================== #
def _lse(v: np.ndarray) -> float:
    if v.size == 0:
        return LNONE
    mx = float(v.max())
    return mx + math.log(float(np.sum(np.exp(v - mx))))


def _group_lse(v: np.ndarray, g: np.ndarray, ng: int) -> np.ndarray:
    out = np.full(ng, LNONE)
    if v.size == 0:
        return out
    mx = np.full(ng, -np.inf)
    np.maximum.at(mx, g, v)
    sm = np.bincount(g, weights=np.exp(v - mx[g]), minlength=ng)
    ok = sm > 0
    out[ok] = mx[ok] + np.log(sm[ok])
    return out


def _merged(lay: Layout, tu: np.ndarray, fac: dict, keep: int | None):
    """Merged-bin index and size of the other-CV bins tu (fac per CV; keep = group CV)."""
    m = np.zeros(tu.size, dtype=np.int64)
    wcnt = np.ones(tu.size)
    strm = 1
    grp = np.zeros(tu.size, dtype=np.int64)
    for a in lay.others:
        j = (tu // a.stride) % a.n
        f = fac.get(a.cv, 1)
        jm = j // f
        nm = (a.n + f - 1) // f
        m += jm * strm
        wcnt *= np.minimum(f, a.n - jm * f)
        if keep is not None and a.cv == keep:
            grp = jm
        strm *= nm
    return m, wcnt, grp


def _merged_lse(lay, alpha, tu, p, fac, keep, ng):
    """ln sum over merged bins of (pm/(w dV))^alpha (w dV), per group of CV keep."""
    m, wcnt, grp = _merged(lay, tu, fac, keep)
    mu, inv = np.unique(m, return_inverse=True)
    pm = np.bincount(inv, weights=p)
    wm = np.zeros(mu.size)
    wm[inv] = wcnt
    gm = np.zeros(mu.size, dtype=np.int64)
    gm[inv] = grp
    v = alpha * np.log(pm / (wm * lay.dvol)) + np.log(wm * lay.dvol)
    return _group_lse(v, gm, ng)


def profiles_on_nodes(lay: Layout, fits: list, st: Stitcher, prof: dict):
    """F1d and its jackknife samples at the histogram nodes snd, and their mask.

    A node on the output lattice takes the profile there.  Any other node s
    (inside the fit range of its bucket h) takes it from the nearest output
    node a inside that range: F1d(s) = F1d(a) + F_fit,h(s) - F_fit,h(a).
    """
    if lay.same:
        return prof, st.mask
    n = lay.nnd
    nodes_of = [[] for _ in range(n)]
    for ib, w in enumerate(lay.win):
        for k, ig in enumerate(w["gnode"]):
            nodes_of[ig].append((ib, k))
    res = {m: dict(F=np.full(n, np.nan), Fj=np.full((prof[m]["Fj"].shape[0], n), np.nan))
           for m in prof}
    mask = np.zeros(n, dtype=bool)
    d1 = lay.d1
    for ig in range(n):
        for ib, k in nodes_of[ig]:
            fb, w = fits[ib], lay.win[ib]
            tol = 1.0e-6 * w["d"]
            x = float(w["s"][k])
            if not fb["circ"] and not (fb["lo"] - tol <= x <= fb["hi"] + tol):
                continue
            u = (x - w["gmin"]) / d1
            on = abs(u - round(u)) < 1.0e-6
            cands = [int(round(u))] if on else sorted(
                (int(math.floor(u)), int(math.floor(u)) + 1), key=lambda a: abs(a - u))
            for a in cands:
                xa = w["gmin"] + a * d1
                if not fb["circ"] and not (fb["lo"] - tol <= xa <= fb["hi"] + tol):
                    continue
                if a < 0 or (a >= w["onode"].size and not fb["circ"]):
                    continue
                ga = int(w["onode"][a % w["onode"].size])
                if not st.mask[ga]:
                    continue
                if on:
                    dv, dvj = 0.0, 0.0
                else:
                    xx = np.array([x, xa])
                    if not fb["circ"]:
                        xx = np.clip(xx, fb["lo"], fb["hi"])
                    f, _, fj, _ = fb["ev"](xx)
                    dv, dvj = f[0] - f[1], fj[:, 0] - fj[:, 1]
                for m in prof:
                    res[m]["F"][ig] = prof[m]["F"][ga] + dv
                    res[m]["Fj"][:, ig] = prof[m]["Fj"][:, ga] + dvj
                mask[ig] = True
                break
            if mask[ig]:
                break
    return res, mask


def nd_outputs(cfg: dict, lay: Layout, hists: list, tots: list, st: Stitcher,
               prof: dict, fits: list) -> None:
    t0 = time.time()
    prof, ndmask = profiles_on_nodes(lay, fits, st, prof)
    n = lay.nnd
    nt, nbn = lay.nt, cfg["ndblocks"]
    alpha = cfg["t_ext"] / cfg["t_phys"]
    kte, ktp = KB * cfg["t_ext"], KB * cfg["t_phys"]
    prim = prof[cfg["stitch"]]["F"]
    c2list = cfg["print2d"]
    fac2 = {a.cv: 2 for a in lay.others}
    fac4 = {a.cv: 4 for a in lay.others}

    nodes_of = [[] for _ in range(n)]
    for ib in range(len(hists)):
        for k, ig in enumerate(lay.win[ib]["gnode"]):
            nodes_of[ig].append((ib, k))

    L = np.full(n, np.nan)
    Lj = np.full((nbn, n), np.nan)
    Lf = np.full((2, n), np.nan)
    have = np.zeros(n, dtype=bool)
    pe2 = {c: np.zeros((n, lay.other(c - 1).n)) for c in c2list}
    lg2 = {c: np.full((n, lay.other(c - 1).n), LNONE) for c in c2list}
    lg2c = {c: np.full((n, lay.other(c - 1).n), LNONE) for c in c2list}
    fmin = np.inf

    fname = Path.cwd() / "free_energy_nD.bin"
    explicit = not lay.snd_uniform   # s1 nodes not uniform: format version 2
    hdr = 56 + 32 * lay.ncv + (8 * n if explicit else 0)

    def header(fh, fminv):
        fh.seek(0)
        fh.write(b"BRNDF001")
        fh.write(struct.pack("<4i3d", 2 if explicit else 1, lay.ncv, lay.icvb + 1, 0,
                             cfg["t_ext"], cfg["t_phys"], fminv))
        for a in lay.others:
            fh.write(struct.pack("<4i2d", a.cv + 1, a.n, int(a.circ), 0, a.gmin, a.d))
        if explicit:
            fh.write(struct.pack("<4i2d", lay.icvb + 1, n, int(lay.glob_per), 1,
                                 float(lay.snd[0]), 0.0))
        else:
            fh.write(struct.pack("<4i2d", lay.icvb + 1, n, int(lay.glob_per), 0,
                                 lay.gmin1, lay.d1 if lay.same else lay.dbk[0]))
        fh.write(struct.pack("<q", nt * n))
        if explicit:
            fh.write(np.asarray(lay.snd, dtype="<f8").tobytes())

    with open(fname, "wb") as fh:
        header(fh, 0.0)
        assert fh.tell() == hdr
        for ig in range(n):
            row = np.full(nt, np.nan)
            pieces = []
            if ndmask[ig]:
                for ib, k in nodes_of[ig]:
                    bidx, t, w = hists[ib].node(k)
                    wall = float(tots[ib]["marg"][:, k].sum())
                    nin = float(w.sum())
                    if wall <= 0.0 or nin <= 0.0:
                        continue
                    neff = wall ** 2 / float(tots[ib]["w2"][k])
                    pieces.append((bidx, t, w, wall, nin, neff))
            if pieces:
                have[ig] = True
                a = np.array([pc[5] for pc in pieces])
                a /= a.sum()
                tu, inv = np.unique(np.concatenate([pc[1] for pc in pieces]),
                                    return_inverse=True)
                nu = tu.size
                p = np.zeros(nu)
                pj = np.zeros((nbn, nu))
                off = 0
                for ah, (bidx, t, w, wall, nin, _) in zip(a, pieces):
                    iv = inv[off:off + t.size]
                    off += t.size
                    tot_u = np.bincount(iv, weights=w, minlength=nu)
                    p += ah * tot_u / wall
                    cnt = np.bincount(bidx * nu + iv, weights=w,
                                      minlength=nbn * nu).reshape(nbn, nu)
                    scl = wall / nin
                    den = (nin - cnt.sum(axis=1)) * scl
                    with np.errstate(divide="ignore", invalid="ignore"):
                        pj += ah * (tot_u[None, :] - cnt) / den[:, None]
                dF = -kte * np.log(p / lay.dvol)
                row[tu] = prim[ig] + dF
                fmin = min(fmin, float(np.min(row[tu])))
                L[ig] = _lse(alpha * np.log(p / lay.dvol)) + math.log(lay.dvol)
                if nbn >= 2:
                    for b in range(nbn):
                        okb = pj[b] > 0
                        L_b = _lse(alpha * np.log(pj[b, okb] / lay.dvol)) + math.log(lay.dvol)
                        Lj[b, ig] = L_b if np.all(np.isfinite(pj[b])) else np.nan
                Lf[0, ig] = _merged_lse(lay, alpha, tu, p, fac2, None, 1)[0]
                Lf[1, ig] = _merged_lse(lay, alpha, tu, p, fac4, None, 1)[0]
                for c in c2list:
                    ax = lay.other(c - 1)
                    jc = (tu // ax.stride) % ax.n
                    pe2[c][ig] = np.bincount(jc, weights=p, minlength=ax.n)
                    v = alpha * np.log(p / lay.dvol) + math.log(lay.dvol)
                    lg2[c][ig] = _group_lse(v, jc, ax.n)
                    fc = dict(fac2)
                    fc[c - 1] = 1
                    lg2c[c][ig] = _merged_lse(lay, alpha, tu, p, fc, c - 1, ax.n)
            row.tofile(fh)
        header(fh, fmin if np.isfinite(fmin) else 0.0)
    print(f" (Info) n-D free energy F(s1,...) -> {fname.name} ({n} x {nt} values, float64; "
          f"format: FORMAT_nD.md)  ({time.time() - t0:.2f} s)")
    print(f"        min F over the bins with data = {fmin:.6f} kJ/mol (in the header; "
          f"F = F1d[STITCH {cfg['stitch']}] + Delta F)")

    # ---- T_phys projection of each F1d profile --------------------------------- #
    cols = ["NOAVG", "AVG"] + ([cfg["stitch"]] if cfg["stitch"] in ("EXACT", "HYBRID") else [])
    ok = ndmask & have
    if not ok.any():
        print(" WARNING: no node with n-D data: T_phys projection not written")
        return
    res = {}
    for m in cols:
        fp = np.where(ok, prof[m]["F"] - ktp * L, np.nan)
        fp -= np.nanmin(fp)
        iref = int(np.nanargmin(fp))
        d1 = prof[m]["Fj"] - prof[m]["Fj"][:, [iref]]
        nb1 = d1.shape[0]
        var = (nb1 - 1) / nb1 * np.sum((d1 - d1.mean(0)) ** 2, axis=0)
        if nbn >= 2:
            d2 = -ktp * (Lj - Lj[:, [iref]])
            var = var + (nbn - 1) / nbn * np.sum((d2 - d2.mean(0)) ** 2, axis=0)
        res[m] = (fp, np.where(ok, np.sqrt(var), np.nan), iref)
    fpp, sgp, iref = res[cfg["stitch"]] if cfg["stitch"] in res else res["AVG"]
    fc = np.full((2, n), np.nan)
    for lev in range(2):
        fc[lev] = np.where(ok, prof[cfg["stitch"]]["F"] - ktp * Lf[lev], np.nan)
        fc[lev] -= fc[lev, iref]
    with (Path.cwd() / "fes_along_bucket_phys.dat").open("w") as fh:
        head = "s1   Fphys_noavg   sigma   Fphys_avg   sigma   mask"
        if len(cols) > 2:
            head += f"   Fphys_{cols[2].lower()}   sigma"
        fh.write(f"# {head}   Fphys(2x)   Fphys(4x)\n")
        fh.write(f"# F_phys(s1) = -kT_phys ln int exp(-F(s1,s_r)/kT_phys) ds_r at T_phys = "
                 f"{cfg['t_phys']} K (kJ/mol, min = 0), F(s1,s_r) built on each F1d of "
                 "fes_along_bucket.dat\n")
        fh.write("# sigma: jackknife of F1d (BLOCKS) and of the conditional term (NDBLOCKS) in "
                 f"quadrature; Fphys(2x), (4x): STITCH {cfg['stitch']} profile with the other "
                 "CVs' bins merged 2 and 4 at a time (grid check)\n")

        def prow(i, s):
            out = f" {s:14.6f}"
            for m in cols[:2]:
                out += f"   {_fmt(res[m][0][i])}   {_fmt(res[m][1][i], 14)}"
            out += f"   {int(ok[i])}"
            for m in cols[2:]:
                out += f"   {_fmt(res[m][0][i])}   {_fmt(res[m][1][i], 14)}"
            return out + f"   {_fmt(fc[0][i])}   {_fmt(fc[1][i])}\n"
        for i in range(n):
            fh.write(prow(i, lay.snd[i]))
        if lay.glob_per:
            fh.write(prow(0, lay.gmax1))
    print(f" (Info) projection at T_phys = {cfg['t_phys']} K -> fes_along_bucket_phys.dat")
    print(" (Info) grid-sensitivity check of F_phys (other CVs' bins merged):")
    for lev, lab in ((0, "2x"), (1, "4x")):
        sel = ok & (np.arange(n) != iref) & (sgp > 0)
        z = (fc[lev][sel] - fpp[sel]) / sgp[sel]
        rz = float(np.sqrt(np.mean(z ** 2))) if z.size else 0.0
        fr = 100.0 * float(np.mean(np.abs(z) > 1.0)) if z.size else 0.0
        print(f"        {lab} coarser: RMS(dF/sigma) = {rz:8.2f},  {fr:5.1f}% of the nodes "
              "differ by more than sigma")
        if lev == 0 and rz > 1.0:
            print(" WARNING: F_phys changes by more than its error when the other CVs' bins "
                  "are merged 2x: the projection depends on the grid (sparse n-D histogram "
                  "or too coarse bins). Compare the Fphys(2x)/(4x) columns.")
    for i in np.flatnonzero(ok):
        vals = "".join(f"   F_{m.lower()} = {res[m][0][i]:12.6f} +- {res[m][1][i]:9.4f}"
                       for m in cols)
        print(f"   bin {i + 1:6d}   s = {lay.snd[i]:12.6f}{vals}")

    # ---- 2D surfaces ------------------------------------------------------------- #
    for c in c2list:
        ax = lay.other(c - 1)
        n2 = ax.n
        nout2 = n2 + 1 if ax.circ else n2
        fe, fp = {}, {}
        for m in cols:
            F1 = prof[m]["F"]
            e = np.full((n, n2), np.nan)
            q = np.full((n, n2), np.nan)
            for i in np.flatnonzero(ok):
                pp = pe2[c][i]
                e[i, pp > 0] = F1[i] - kte * np.log(pp[pp > 0])
                lg = lg2[c][i]
                q[i, lg > 0.1 * LNONE] = F1[i] - ktp * lg[lg > 0.1 * LNONE]
            fe[m] = e - np.nanmin(e)
            fp[m] = q - np.nanmin(q)
        q2 = np.full((n, n2), np.nan)
        F1 = prof[cfg["stitch"]]["F"]
        for i in np.flatnonzero(ok):
            lg = lg2c[c][i]
            q2[i, lg > 0.1 * LNONE] = F1[i] - ktp * lg[lg > 0.1 * LNONE]
        fps = fp[cfg["stitch"]] if cfg["stitch"] in fp else fp["AVG"]
        qraw = np.full((n, n2), np.nan)
        for i in np.flatnonzero(ok):
            lg = lg2[c][i]
            qraw[i, lg > 0.1 * LNONE] = F1[i] - ktp * lg[lg > 0.1 * LNONE]
        imn = np.unravel_index(np.nanargmin(qraw), qraw.shape)
        q2 = q2 - q2[imn]
        sel = np.isfinite(fps) & np.isfinite(q2) & (fps < 10.0 * ktp)
        rms = float(np.sqrt(np.mean((q2[sel] - fps[sel]) ** 2))) if sel.any() else 0.0
        f1n, f2n = f"free_energy_2D_cv{c}.dat", f"free_energy_2D_phys_cv{c}.dat"
        names = "   ".join(f"F_{m.lower()}" for m in cols)
        with open(f1n, "w") as h1, open(f2n, "w") as h2:
            h1.write(f"# s{lay.icvb + 1}   s{c}   {names}   P(s{c}|s1)\n")
            h1.write(f"# F(s1,s{c}) = F1d(s1) - kT_ext ln P(s{c}|s1) at T_ext = {cfg['t_ext']} K "
                     "(kJ/mol, min 0, nan: no data), one column per F1d of "
                     "fes_along_bucket.dat; P: bin probability\n")
            h2.write(f"# s{lay.icvb + 1}   s{c}   {names}   F_phys(2x)\n")
            h2.write(f"# F_phys(s1,s{c}) at T_phys = {cfg['t_phys']} K: the other CVs integrated "
                     "out at T_phys (kJ/mol, min 0, nan: no data); F_phys(2x): STITCH "
                     f"{cfg['stitch']} with the other CVs' bins merged 2 at a time\n")
            for i1 in range(n + (1 if lay.glob_per else 0)):
                i = i1 % n
                s = lay.gmin1 + i1 * lay.d1 if lay.same else \
                    (lay.snd[i1] if i1 < n else lay.gmax1)
                for j in range(nout2):
                    jj = j % n2
                    s2 = ax.gmin + j * ax.d
                    h1.write(f"{s:16.8E}{s2:16.8E}"
                             + "".join(f"{fe[m][i, jj]:16.8E}" for m in cols)
                             + f"{pe2[c][i, jj]:16.8E}\n")
                    h2.write(f"{s:16.8E}{s2:16.8E}"
                             + "".join(f"{fp[m][i, jj]:16.8E}" for m in cols)
                             + f"{q2[i, jj]:16.8E}\n")
                h1.write("\n")
                h2.write("\n")
        print(f" (Info) 2D surfaces with CV {c} -> {f1n} (T_ext), {f2n} (T_phys)")
        print(f"        T_phys grid check: RMS(F(2x) - F) = {rms:.3f} kJ/mol over the points "
              "with F_phys < 10 kT_phys")


# =========================================================================== #
#  Main driver
# =========================================================================== #
def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", default="bucketsampling.inp",
                        help="control input file (default: bucketsampling.inp)")
    parser.add_argument("--root", default=".",
                        help="base directory the bucket folders are under (default: cwd)")
    parser.add_argument("--nranks", type=int, default=1,
                        help="MPI ranks (or processes) for vbias and the histogram (default: 1)")
    parser.add_argument("--threads", type=int, default=1,
                        help="threads per rank for vbias (default: 1)")
    parser.add_argument("--backend", choices=["numpy", "numba"], default="numpy",
                        help="vbias shared-memory kernel (default: numpy)")
    parser.add_argument("--force", action="store_true",
                        help="recompute ct.dat / vbias.dat even if they already exist")
    parser.add_argument("--no-reweight", action="store_true",
                        help="stop after the per-bucket files (skip the stitching)")
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose output")
    # Hidden self re-exec modes for the parallel steps (launched via mpirun).
    parser.add_argument("--vbias-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--bucket-index", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--hist-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--spec", default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _print_bucket_report(ib: int, cfg: dict, lay: Layout, tot: dict, fb: dict,
                         h: BucketHist) -> None:
    ns = lay.win[ib]["ns"]
    nfr = int(tot["nfr"].sum())
    nout = int(tot["nout"].sum())
    print(f"    histogram: frames {tot['t_min']}..{tot['t_max']}, {nfr} inside the window "
          f"({ns} nodes, d = {lay.win[ib]['d']:.6g}), {tot['how']}, {tot['time']:.2f} s")
    if lay.ncv > 1:
        print(f"    n-D histogram: {lay.ncv} CVs, {ns} x {lay.nt} bins x {cfg['ndblocks']} blocks, "
              f"{tot['nent']} non-empty, {'disk' if h.on_disk else 'memory'} mode"
              f" ({len(h.groups)} slab group(s))")
        if nout > 0:
            wfr = float(tot["wout"].sum()) / float(tot["marg"].sum())
            print(f"    {nout} frames ({100.0 * nout / max(1, nfr):.3f}%, weight "
                  f"{100.0 * wfr:.3f}%) are outside the grids of the other CVs: in P_h(s1), "
                  "not in the n-D histogram")
            if nout > 1.0e-3 * nfr:
                print(f" WARNING: bucket {ib + 1}: more than 0.1% of the frames are outside the "
                      "grids of the other CVs; the n-D, 2D and T_phys outputs miss them: widen "
                      "those grids")
    rep = fb["rep"]
    s = fb["s"]
    print(f"    fit range [{s[rep['klo']]:.4f}, {s[rep['khi']]:.4f}], {rep['nfit']} nodes used "
          f"({ns - rep['nfit']} left out: empty in some time block)")
    if rep["klo"] > 0 or rep["khi"] < ns - 1:
        print(f"    {ns - (rep['khi'] - rep['klo'] + 1)} window node(s) outside the sampled "
              "range: mask = 0, no mean force")
    if cfg["fit"] == "GAUSS":
        cd = rep["chi2"] / rep["dof"]
        print(f"    Gaussian fit: K = {rep['K']} ({rep['nbasis']} functions), r = "
              f"{cfg['fit_r']}; chi2/dof = {cd:.3f}")
        if rep["reduced"]:
            print(" WARNING: K reduced: not enough sampled nodes in this window")
        if cd > 3.0:
            print(f" WARNING: bucket {ib + 1}: chi2/dof > 3, the Gaussian fit does not follow "
                  "F_h within its errors (FIT GAUSS K r)")
    else:
        print(f"    spline fit: interpolating, order {SPLINE_K if not lay.win[ib]['full'] else 3}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.vbias_worker:
        return vbias_worker(args)
    if args.hist_worker:
        return hist_worker_mpi(args)

    inp_path = Path(args.input)
    if not inp_path.is_file():
        die(f"control file not found: {inp_path}")
    root = Path(args.root)

    cfg = parse_bucketsampling(inp_path.read_text())
    lay = Layout(cfg)
    print("=" * 70)
    print(f"bucket_reweight (Py-BucketSampling version {VERSION}): {cfg['nbucket']} buckets, "
          f"ncv={cfg['ncv']}, bucket CV={cfg['icv_bucket']}")
    print(f"  T_phys={cfg['t_phys']}  T_ext={cfg['t_ext']}  bias_fact={cfg['bias_fact']}")
    print(f"  iwrap={cfg['iwrap']}  icv_metad={cfg['icv_metad']}")
    fit_txt = cfg["fit"]
    if cfg["fit"] == "GAUSS":
        fit_txt += f" K={cfg['fit_k'] or 'default (sampled nodes/2)'} r={cfg['fit_r']}"
    print(f"  FIT {fit_txt}   STITCH {cfg['stitch']}   BLOCKS {cfg['blocks']}   "
          f"NDBLOCKS {cfg['ndblocks']}")
    if lay.uniform:
        print(f"  bucket CV: all buckets have the spacing d = {lay.dbk[0]:.6g}")
    else:
        print("  bucket CV: spacing per bucket: "
              + ", ".join(f"{d:.6g}" for d in lay.dbk))
    print(f"  output lattice (fes_along_bucket.dat): {lay.ngrid1} nodes, s1 = "
          f"{lay.gmin1:.6g} .. {lay.s1[-1]:.6g}, d_out = {lay.d1:.6g}"
          + ("  (full 2*pi circle)" if lay.glob_per else ""))
    print(f"    d_out: {lay.out_how}")
    if not lay.same:
        print(f"  histogram nodes along s1 (n-D, T_phys, 2D outputs): {lay.nnd} "
              "(the union of the buckets' own nodes"
              + ("" if lay.snd_uniform else "; not uniform") + ")")
    for a in lay.others:
        print(f"  CV {a.cv + 1} grid: {a.n} nodes from {a.gmin:.6g}, d = {a.d:.6g}"
              + ("  (full 2*pi circle)" if a.circ else ""))
    if cfg["print2d"]:
        print(f"  PRINT2D: CV(s) {cfg['print2d']}")
    if cfg["print2d_note"]:
        print(f"  (Note) {cfg['print2d_note']}")

    have_mpi4py = importlib.util.find_spec("mpi4py") is not None
    have_mpirun = shutil.which("mpirun") is not None
    use_mpi = args.nranks > 1 and have_mpi4py and have_mpirun
    if args.nranks > 1 and not use_mpi:
        print(f"  [warn] --nranks {args.nranks} requested but "
              f"{'mpi4py' if not have_mpi4py else 'mpirun'} unavailable -> vbias as a single "
              f"process; the histogram uses {args.nranks} local processes.")

    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS",
                "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[var] = str(args.threads)
    env.setdefault("TMPDIR", env.get("MPI_TMPDIR", "/tmp"))

    scratch_base = Path(cfg["scratch"]) if cfg["scratch"] else root
    scratch = scratch_base / f"bucket_scratch_{os.getpid()}"
    scratch.mkdir(parents=True, exist_ok=True)
    budget = _require_budget(cfg, max(1, args.nranks))
    budget_left = [budget, budget]          # [kept in RAM, per-merge]
    print(f"  memory budget for the histograms: {_format_bytes(budget)}"
          f"{' (MEMLIMIT)' if cfg['memlimit'] > 0 else ''}; scratch: {scratch}")

    t0 = time.time()
    hists, tots, fits = [], [], []
    try:
        for ib, bucket in enumerate(cfg["buckets"], start=1):
            folder = root / bucket["folder"]
            print("-" * 70)
            print(f"[bucket {ib}/{cfg['nbucket']}] {folder}")
            if not folder.is_dir():
                die(f"bucket folder not found: {folder}")
            for req in ("COLVAR", "HILLS"):
                if not (folder / req).is_file():
                    die(f"missing {req} in {folder}")

            md_steps = count_lines(folder / "COLVAR")
            mtd_steps = count_lines(folder / "HILLS")

            # Step 1: c(t)  (reuse existing ct.dat unless --force).
            if (folder / "ct.dat").is_file() and not args.force:
                print("    ct.dat   : FOUND existing file -> REUSED (not recomputed)")
            else:
                run_ct_factor(folder, cfg, bucket, md_steps, mtd_steps)

            # Step 2: vbias  (reuse existing vbias.dat unless --force).
            if (folder / "vbias.dat").is_file() and not args.force:
                print("    vbias.dat: FOUND existing file -> REUSED (not recomputed)")
            else:
                run_vbias(folder, cfg, bucket, inp_path, root, ib - 1, md_steps,
                          args.nranks, args.threads, args.backend, use_mpi, env)

            # Steps 3-5: n-D histogram, marginal, fit.
            h, tot = build_histogram(ib - 1, cfg, lay, folder, md_steps, mtd_steps, scratch,
                                     max(1, args.nranks), use_mpi, env, budget_left)
            fb = fit_bucket(ib - 1, cfg, lay, tot)
            write_bucket_files(folder, cfg, fb)
            _print_bucket_report(ib - 1, cfg, lay, tot, fb, h)
            print("    Pu.dat + gradients.dat written")
            hists.append(h)
            tots.append(tot)
            fits.append(fb)

        print("-" * 70)
        print(f"All per-bucket calculations done in {time.time() - t0:.1f}s")
        if args.no_reweight:
            print("Skipping the stitching (per --no-reweight).")
            return 0

        print("=" * 70)
        print("Stitching the buckets ...")
        st = Stitcher(cfg, lay, fits)
        modes = MODES_GAUSS if cfg["fit"] == "GAUSS" else MODES_SPLINE
        prof = {m: st.profile(m) for m in modes}
        write_profiles(cfg, lay, st, prof)
        if lay.ncv > 1:
            print("=" * 70)
            nd_outputs(cfg, lay, hists, tots, st, prof, fits)
        elif cfg["print2d"]:
            print(" Warning! PRINT2D needs ncv > 1")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    print("=" * 70)
    print("Pipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
