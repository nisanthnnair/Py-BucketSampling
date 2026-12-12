# bucket_reweight.py - User Manual (Py-BucketSampling, Version 2.1)

A single, self-contained Python program that reconstructs free-energy surfaces
from **bucket (window) sampling with well-tempered metadynamics (WT-MetaD)**.

It reads **one** control file (`bucketsampling.inp`), runs the complete
per-bucket reweighting pipeline inside each bucket folder, and stitches the
buckets together into a 1D free-energy profile. When there are several CVs, it
also writes the n-D free-energy surface, its projection at the physical
temperature, and 2D surfaces. It works for any number of CVs and for any set of
CVs carrying the WT-MetaD bias. Following the original bucket-sampling protocol,
WT-MetaD is expected along the bucket CV.

See Ref https://doi.org/10.1021/acs.jctc.4c00776 for details.

Note that this code is an experimental one, differs from the ones used in the above publication for making the entire postprocessing pipeline simple to execute. The code has only been tested for a few examples. Thus you may use the code with caution. If you find any bugs, report it to nnair@iitk.ac.in (Nisanth N. Nair, IIT Kanpur).

**New in version 2.1** (details in `CHANGES.md`):
- **Each bucket can have its own grid spacing along the bucket CV,** while η_L and η_U stay as they are. You can therefore study how the results depend on the spacing. Each bucket's histogram and fit use its own nodes. The fits are evaluated and stitched on one output lattice that contains every bucket edge (section 7.1). The new keyword `OUTGRID d` sets that lattice's spacing.
- Inputs in which all buckets share one spacing give byte-identical results to version 2.0.

**New in version 2.0**:
- **`FIT GAUSS`:** a Gaussian least-squares fit of each bucket's free energy, as in the Fortran code `bucket_reweight_nobias` version 2.3. It runs next to the spline fit (`FIT SPLINE`), which stays the default.
- **Two stitched profiles, side by side, in every output.** At a node shared by two buckets, the mean force is either not averaged (the original program) or averaged with inverse-variance weights.
- **P(s1) from the n-D distribution.** P(s1) is always the integral of the reweighted n-D distribution over the other CVs. The n-D histogram is built in parallel, and moves to disk when it does not fit in memory.
- **Error bars** (block jackknife) on every profile.
- **Fixes:**
  - The 1D profile was shifted by one grid node.
  - The last node was missing.
  - Torsion values were not wrapped before binning.
  - A commented-out `#PRINT2D` line was read as `PRINT2D`.

---

## 1. What it does

For each bucket, in its folder:

| File            | Meaning                                                        |
|-----------------|---------------------------------------------------------------|
| `ct.dat`        | WT-MetaD time-dependent constant *c(t)* (one row per hill)     |
| `vbias.dat`     | Metadynamics bias *V(t)* (one row per MD/COLVAR frame)         |
| `Pu.dat`        | P_h(s1), F_h(s1) = −kT_ext ln P_h(s1), its error, and the nodes used in the fit |
| `gradients.dat` | The fitted F_h(s1), the mean force dF/ds1 and its error, on the window nodes |

In the directory where you run it:

| File                          | Meaning                                                   |
|-------------------------------|-----------------------------------------------------------|
| `fes_along_bucket.dat`        | 1D profile F1d(s1) at T_ext: F_noavg and F_avg (and, with `FIT GAUSS`, F_exact and F_hybrid), each with its error |
| `fes_along_bucket_phys.dat`   | (ncv > 1) projection of F(s1, …, sn) at T_phys, for each F1d |
| `free_energy_nD.bin`          | (ncv > 1) n-D free energy F(s1, …, sn); see `FORMAT_nD.md` and `read_nd.py` |
| `free_energy_2D_cv<c>.dat`    | (`PRINT2D`) F(s1, s_c) at T_ext                           |
| `free_energy_2D_phys_cv<c>.dat` | (`PRINT2D`) F(s1, s_c) at T_phys                        |

The pipeline steps for each bucket are:
1. c(t) and V_bias(t), as in version 1.
2. The **n-D histogram** of all CVs, with the reweighting weight w(t) = exp((V_bias(t) − c(t))/kT_ext) of every frame, kept per time block.
3. The **marginal** P_h(s1) = ∫ P_h(s1, s2, …, sn) ds2 … dsn and F_h(s1) = −kT_ext ln P_h(s1), with block-jackknife errors.
4. The **fit** of F_h(s1), spline or Gaussian, which gives the mean force. Every jackknife sample is refitted.

Then the buckets are **stitched** (section 7).

---

## 2. Requirements

- **Python 3.8+**
- **NumPy** and **SciPy** (required)
- **mpi4py** + an MPI runtime (OpenMPI / MPICH providing `mpirun`). This is *optional*. It runs the `vbias` step and the n-D histogram across several cores or nodes with true MPI. Without it, the histogram uses local processes.
- **numba** - *optional*, enables a real-OpenMP (`prange`) kernel for `vbias`
  (`--backend numba`). Without it the default NumPy backend is used. The
  tests (`tests/`) need it.

Quick environment check:

```bash
python -c "import numpy, scipy; print('numpy/scipy OK')"
command -v mpirun && python -c "import mpi4py; print('mpi4py OK')"   # for MPI
python -c "import numba; print(numba.__version__)"                   # optional
```

If a package is missing, install it into your environment, e.g.:

```bash
pip install numpy scipy mpi4py numba
```

---

## 3. Directory layout

Run the program from the directory that contains `bucketsampling.inp`. Each
bucket folder named in that file must already contain a `COLVAR` and a `HILLS`
file from the simulation:

```
my_run/
├── bucketsampling.inp
├── W1/
│   ├── COLVAR
│   └── HILLS
├── W2/
│   ├── COLVAR
│   └── HILLS
└── ...
```

Use `--root DIR` if the bucket folders live somewhere other than the current
directory.

---

## 4. Input file: `bucketsampling.inp`

Free-format, one record per line. Trailing `# ...` comments, comment-only lines
and blank lines are ignored. Fortran-style reals (`1.0d0`, `-3.2D0`) and `pi`,
`-pi` are accepted.

### 4.1 Header (in this exact order)

```
nbucket            # number of buckets (windows)
ncv                # number of CVs printed in COLVAR (columns after time)
iwrap(1:ncv)       # 0/1 per CV: 1 = periodic/torsion (period 2*pi) separated by space
icv_metad(1:ncv)   # 0/1 per CV: 1 = a metadynamics bias acts on this CV separated by space
icv_bucket         # which CV (1-based) the buckets run along
T_phys  T_ext      # physical temp (K), extended/CV temp (K)
deltaT             # WT-MetaD bias factor
```

### 4.2 One block per bucket (repeated `nbucket` times)

```
folder                         # bucket directory name (relative to --root)
gmin gmax dgrid                # grid for CV 1   ┐
gmin gmax dgrid                # grid for CV 2   │  ncv lines, one per CV
   ...                         #   ...           ┘
t_min  t_max                   # MD-step window for the histogram
w_cv   w_hill                  # COLVAR print stride / HILLS deposition stride
```

### 4.3 Optional keywords (after the buckets, any order)

| Keyword | Default | Meaning |
|---|---|---|
| `FIT SPLINE` | yes | Interpolating spline of order 4 through F_h(s1) of each bucket (the method of version 1) |
| `FIT GAUSS [K [r]]` | K = sampled window nodes/2, r = 1.2 | Weighted least-squares fit of F_h(s1) with K+1 Gaussians, spaced h = range/K, of width r·h (von Mises functions for a window that is a full 2π circle) |
| `STITCH NOAVG`, `AVERAGE`, `EXACT` or `HYBRID` | `AVERAGE` (SPLINE), `EXACT` (GAUSS) | Which stitched F1d the n-D file and the grid checks use. All profiles are always written. `EXACT` and `HYBRID` need `FIT GAUSS` |
| `PRINT2D` + next line `c1 c2 …` | none | 2D surfaces of s1 with each listed CV (on that CV's grid from the bucket blocks) |
| `BLOCKS n` | 10 | time blocks for the jackknife errors of the 1D profiles (≥ 2) |
| `NDBLOCKS n` | 10 | time blocks kept in the n-D histogram, for the error of the T_phys projection (≥ 1) |
| `MEMLIMIT x` | half the free memory / processes | memory budget in GB for the n-D histograms; above it the program uses disk mode |
| `SCRATCH dir` | `--root` | directory of the scratch files (must be visible to all MPI processes) |
| `OUTGRID d` | automatic (section 7.1) | spacing of the output lattice of the stitched profile along the bucket CV. Every bucket edge must lie on it |

The version-1 form `PRINT2D` + `icv2 gridmin2 gridmax2 dgrid2` is still read.
The 2D surface then uses CV icv2 on its grid from the bucket blocks, and the
program prints a note that the grid on the `PRINT2D` line is not used.

### 4.4 Key conventions

- **Grid nodes** along a CV: `nbin = round((gmax - gmin)/dgrid) + 1`, at gmin + j·(gmax − gmin)/(nbin − 1). A frame goes to its nearest node.
- **No padding nodes:** the bucket-CV grid of a bucket is exactly its window gmin…gmax.
- **Periodic CVs** (`iwrap = 1`) are wrapped into [gmin − d/2, gmin − d/2 + 2π) before binning, so no frame is lost at ±π. A grid that spans 2π (e.g. `-pi pi`) has nbin − 1 unique nodes, and +π is the same node as −π.
- **The buckets must tile the bucket CV:** increasing `gmin`/`gmax`, and `gmax` of bucket *i* equal to `gmin` of bucket *i+1*. The shared edge node is sampled by both buckets.
- **`dgrid` of the bucket CV may differ between buckets** (version 2.1). A bucket's actual spacing is d_i = (gmax − gmin)/(nbin − 1), so that its nodes start at η_L and end at η_U. This can differ from `dgrid` when the width is not a multiple of it: for example, a width of 0.25 with `dgrid 0.02` gives 13 nodes and d = 0.02083. The program prints each d_i.
- **The grids of the other CVs must be the same in every bucket.** They define the n-D histogram, the 2D surfaces and the T_phys projection, so they should cover the sampled range. Frames outside them still count in P_h(s1) (section 5), and the program reports them.
- **COLVAR** has 1 + ncv (or more) columns: time, then the CVs. For TAMD/TASS these are the extended (auxiliary) variables.
- **T_ext** is the temperature of the sampled CVs (the auxiliary variables for TAMD). It is the kT of the reweighting and of F1d. **T_phys** enters only the T_phys projection and the 2D T_phys surfaces.
- **`t_max < 0`** means "use all MD steps of that bucket". `vbias.dat` is always computed for every COLVAR frame.
- **Metad subset:** the bias is summed only over CVs with `icv_metad == 1` (call it `ncv_mtd`). `HILLS` has `1 + 2*ncv_mtd + 1` columns: `time, center_1…center_ncv_mtd, sigma_1…sigma_ncv_mtd, height`. The metad grids for c(t) are the bucket grids of those CVs.

### 4.5 Example (2 buckets, 2 CVs, both biased)

```
2                  # nbucket
2                  # ncv
1 1                # iwrap   (both periodic)
1 1                # icv_metad (bias on both CVs)
1                  # icv_bucket (buckets run along CV 1)
300.0 300.0        # T_phys  T_ext
20                 # bias factor
W1
 -1.0 0.0 0.1      # CV1 grid for bucket W1
 -1.0 1.0 0.1      # CV2 grid
 1 -1              # t_min t_max  (t_max<0 -> all MD steps)
 1 6               # w_cv w_hill
W2
 0.0 1.0 0.1       # CV1 grid for bucket W2
 -1.0 1.0 0.1      # CV2 grid (the same in every bucket)
 1 -1
 1 6
FIT GAUSS          # optional: Gaussian fit instead of the spline
OUTGRID 0.05       # optional: spacing of the output lattice of fes_along_bucket.dat
PRINT2D
 2                 # 2D surface over CV2
```

---

## 5. What the program computes

### 5.1 The marginal of each bucket

- **Weights.** Every frame gets the weight w(t) = exp((V_bias(t) − c(t))/kT_ext). Within a bucket, all weights are scaled by one constant, which cancels.
- **Histogram.** The frames inside the window are binned on the window nodes of s1 times the grids of the other CVs. The bins are kept separately for `NDBLOCKS` time blocks.
- **Marginal:**

      P_h(s1) = Σ_{s2..sn} W_h(s1, s2, …, sn) / (W_h,total · ds1),   F_h(s1) = −kT_ext ln P_h(s1)

  This is the n-D distribution integrated over the other CVs. Frames outside the other CVs' grids belong to that integral too, so they are counted.
- **Node error σ_F:** a block jackknife over `BLOCKS` time blocks, but never below kT/√n_eff. Here n_eff = (Σw)²/Σw² is the Kish effective number of frames. A node that is empty in some time block is left out of the fit.

### 5.2 The fit and the mean force

The fit covers the window's sampled nodes, from the first to the last node with data. Nodes outside that range get `mask = 0`.

- **`FIT SPLINE`:** an interpolating spline of order 4 (`scipy` `UnivariateSpline`, s = 0) through F_h at the nodes used. A window that is a full 2π circle uses a periodic cubic spline. The mean force is the spline's derivative.
- **`FIT GAUSS`:** F(s) = c_0 + Σ_k c_k exp(−(s − μ_k)²/2w²), with K+1 centres over the fit range and w = r·h. Weights 1/σ_F² are used, with a ridge of 10⁻¹⁰ (relative). The fit is solved by QR. The program prints χ²/dof and warns above 3. The mean force is the derivative of the fit.

Each jackknife sample is refitted the same way. This gives the error of the mean force at every node.

---

## 6. Running it

### 6.1 With the launcher script (recommended)

```bash
cd my_run                       # directory containing bucketsampling.inp
./run_bucket_reweight.sh [NRANKS] [THREADS] [BACKEND] [INPUT] [ROOT] [FORCE]
```

| Arg       | Meaning                                            | Default              |
|-----------|----------------------------------------------------|----------------------|
| `NRANKS`  | MPI ranks for the `vbias` step and the n-D histogram | `2`                |
| `THREADS` | threads per rank for `vbias`                        | `1`                  |
| `BACKEND` | `numpy` or `numba`                                 | `numpy`              |
| `INPUT`   | control file                                       | `bucketsampling.inp` |
| `ROOT`    | base dir holding the bucket folders                | `.`                  |
| `FORCE`   | `force`/`1`/`yes` → recompute `ct.dat`/`vbias.dat` | *(reuse existing)*   |

Total cores used = **`NRANKS × THREADS`**; keep it ≤ your physical cores.

```bash
./run_bucket_reweight.sh 4 1 numpy                 # 4 MPI ranks
./run_bucket_reweight.sh 4 2 numba                 # 4 ranks x 2 threads (numba)
./run_bucket_reweight.sh 4 1 numpy bucketsampling.inp . force   # force recompute
```

Override the Python interpreter with `PYTHON=...`, and the MPI temp dir with
`MPI_TMPDIR=...` (defaults to `/tmp`, which avoids macOS PMIx tmpdir issues).

### 6.2 Calling the driver directly

```bash
python bucket_reweight.py [INPUT] [options]
```

| Option              | Meaning                                                       |
|---------------------|---------------------------------------------------------------|
| `INPUT`             | control file (default `bucketsampling.inp`)                   |
| `--root DIR`        | base directory of the bucket folders (default `.`)            |
| `--nranks N`        | MPI ranks (or local processes) for `vbias` and the histogram (default `1`) |
| `--threads T`       | threads per rank for `vbias` (default `1`)                    |
| `--backend B`       | `numpy` (default) or `numba`                                  |
| `--force`           | recompute `ct.dat`/`vbias.dat` even if they already exist     |
| `--no-reweight`     | stop after the per-bucket files; skip the stitching           |
| `-v`, `--verbose`   | extra output                                                  |

---

## 7. Stitching: the 1D profile F1d(s1)

The buckets share only their edge nodes. All profiles are at T_ext, have minimum 0, and carry a block-jackknife error. Each jackknife sample's fits are stitched the same way, and the error is relative to the minimum.

| Column | Rule |
|---|---|
| `F_noavg` | Trapezoid rule over the mean forces. At a node shared by two buckets, the mean force of the bucket whose window **starts** there is used. This is what version 1 did (without its one-node shift). |
| `F_avg` | Trapezoid rule. At a shared node, the two buckets' mean forces are averaged with **inverse-variance** weights (jackknife variances). The window end of a fit, its least certain point, therefore counts less. |
| `F_exact` (GAUSS) | The integral of the mean force over a grid interval is F_fit(s_i) − F_fit(s_i−1), exactly. Within a bucket the profile is the fit itself, and the buckets join at their edge nodes. No mean force is used. |
| `F_hybrid` (GAUSS) | `F_exact`, except on the two intervals next to a shared node, where the `F_avg` rule is used. |

- **Unsampled nodes.** If a node between sampled ones is unsampled, the program warns: F across it is not determined.
- **Periodic bucket CV over a full circle.** The loop sum of the increments is spread evenly so that F closes.
- **Choosing a profile.** On synthetic data (section 10), `F_avg` was more accurate than `F_noavg`, and `F_exact` was the most accurate with `FIT GAUSS`.

### 7.1 Buckets with different spacings: the output lattice

The stitched profile lives on one **output lattice** s1 = gmin1 + j·d_out, from gmin of the first bucket to gmax of the last. It is written to `fes_along_bucket.dat`.

- **The output lattice holds every bucket edge.** The shared edge nodes, and the averaging there, work as before.
- **Each bucket's fit is evaluated on the output nodes inside its fit range.** Both fits give F_fit(s) and dF/ds at any s:
  - the Gaussian or von Mises sum (`FIT GAUSS`),
  - the spline (`FIT SPLINE`).
  
  So does every jackknife refit, which keeps the error bars. The output nodes outside the fit range get no contribution from that bucket. The fit is never extrapolated.
- **Choice of d_out.**
  1. With `OUTGRID d`, d_out is d, adjusted so that the lattice ends exactly at the last edge. The program stops if an edge is not on that lattice.
  2. Otherwise, if all buckets have the same spacing, d_out is that spacing. This is exactly version 2.0.
  3. Otherwise, d_out is the largest spacing ≤ the finest bucket spacing that puts every bucket edge on a node. Its value is G/m, where G is the greatest common divisor of the edge distances.

     Example: edges −0.85, −0.60, −0.20, 0.027, 0.35, 0.45, 0.65, 0.82 with `dgrid 0.02` give G = 0.001, so d_out = 0.001 (1671 nodes). The edge 0.027 forces this.
- **What stays per bucket:** `Pu.dat`, `gradients.dat`, the fit (and its default K = window nodes/2), and the `chi2/dof` report.
- **A study of the grid spacing.** Change only `dgrid` of the bucket CV. Keep `OUTGRID` fixed, so that the profiles of the runs are on the same nodes and can be subtracted directly.
  - `FIT GAUSS` with a fixed `K` separates the effect of the spacing from that of the fit's smoothing. With the default K = nodes/2, the fit gets smoother as the grid gets coarser.
  - `FIT SPLINE` passes through every point and can overshoot between coarse nodes. Prefer `FIT GAUSS` for such a study.

---

## 8. Outputs (ncv > 1): n-D, T_phys and 2D

- **s1 nodes of these outputs.** The n-D histogram exists only at the buckets' own nodes. These outputs therefore use the union of those nodes, which is not uniform when the spacings differ (version 2.1).
  - F1d at such a node s, in bucket h, is F1d(a) + F_fit,h(s) − F_fit,h(a), where a is the nearest output node inside the fit range. This is exact within the bucket's fit.
  - With one common spacing, these nodes are the output lattice, as in version 2.0.
- **n-D free energy:** F(s1, s_r) = F1d(s1) − kT_ext ln p(s_r | s1) → `free_energy_nD.bin` (binary, `FORMAT_nD.md`; format version 2 stores the s1 nodes explicitly when they are not uniform).
  - p is the conditional density of the n-D histogram.
  - At a shared node, the two buckets' conditionals are averaged with their n_eff as weights.
  - F1d is the profile chosen by `STITCH`.
  - For TAMD/TASS this is the physical F on the grid.
- **Projection at T_phys:** F_phys(s1) = −kT_phys ln Σ_r exp(−F(s1, s_r)/kT_phys) dV_r → `fes_along_bucket_phys.dat`.
  - Columns: `s1  Fphys_noavg σ  Fphys_avg σ  mask  [Fphys_exact|hybrid σ]  Fphys(2x)  Fphys(4x)`.
  - **Error:** the jackknife of F1d (`BLOCKS`) and of the conditional term (`NDBLOCKS`), in quadrature.
  - **Grid check:** `Fphys(2x)` and `(4x)` are the same projection with the other CVs' bins merged 2 and 4 at a time. The program prints RMS(ΔF/σ) and warns when the 2× value exceeds 1, which means the projection depends on the grid.
  - With T_ext = T_phys, F_phys = F1d.
- **2D surfaces** (`PRINT2D`), for each listed CV c:
  - **`free_energy_2D_cv<c>.dat`:** `s1  s_c  F_noavg  F_avg  [F_exact|hybrid]  P(s_c|s1)` at T_ext, with F = F1d(s1) − kT_ext ln P(s_c|s1).
  - **`free_energy_2D_phys_cv<c>.dat`:** `s1  s_c  F_noavg  F_avg  [F_…]  F_phys(2x)` at T_phys, with the remaining CVs integrated out at T_phys.
  - Both files have min 0 per column, NaN where there is no data, and a blank line after each s1 block (gnuplot `pm3d`).

Reading the n-D file:

```python
from read_nd import read_nd
d = read_nd('free_energy_nD.bin')     # d['F'][i_other..., i_s1], d['axes'], d['fmin']
```

Per-bucket files:
- **`Pu.dat`:** `s  P_h(s)  F_h(s)  sigma_F  used`. The first three columns have the same meaning as in version 1.
- **`gradients.dat`:** `s  F_fit  dF/ds  sigma(dF/ds)  in_fit_range`. It now covers all window nodes, the edge node included.

Quick plots (gnuplot):

```gnuplot
plot 'fes_along_bucket.dat' u 1:2:3 w yerr t 'noavg', '' u 1:4:5 w yerr t 'avg'
set pm3d map; splot 'free_energy_2D_cv2.dat' u 1:2:4
```

---

## 9. Parallelism, memory and disk mode

- **`vbias`.** As in version 1, the driver re-launches itself under `mpirun`, once per bucket, with `--nranks` ranks.
- **n-D histogram.**
  - The COLVAR file is split into `--nranks` byte ranges. Each MPI rank, or each local process when MPI is not available, histograms one range. No process holds the whole trajectory.
  - The histogram is stored sparse, as one entry per non-empty bin, so its size is at most the number of frames.
  - Each worker writes its partial sums to scratch files. The program then merges them, one slab of s1 nodes at a time.
- **Memory mode** (when the merge fits in the budget). The merged histogram stays in RAM.
- **Disk mode** (otherwise). The merged slabs stay on disk and are read back one slab at a time. The budget is `MEMLIMIT`, or half the available RAM.
- **Same results.** Disk mode and any number of processes give the same results. Only floating-point summation order can differ, at the 1e-14 level.
- **Scratch files** go to a temporary folder `bucket_scratch_<pid>` in `SCRATCH`, which is deleted at the end.

---

## 10. Tests and validation

```bash
tests/run_tests.sh [WORKDIR]        # ~1 min; needs numpy, scipy, numba
```

**Test data.** `tests/make_synthetic.py` makes bucket runs with an exactly known surface:
- overdamped Langevin dynamics at T_ext,
- real WT-MetaD on the bucket CV (HILLS written as PLUMED writes them),
- quartic walls outside each window.

There are two cases:
- `3cv`: 3 CVs, T_ext = 900 K, T_phys = 300 K.
- `tors`: 2 torsions on a full circle, T_ext = 600 K, T_phys = 300 K.

**What the script checks.**
- `tests/check_synthetic.py --strict` compares every profile with the truth.
- The same data with a different spacing in each bucket (version 2.1) is also checked against the truth:
  - `3cv`: 0.04, 0.05, 0.1 and 0.08,
  - `tors`: π/24, π/18, π/12 and π/30.
  
  The truth is interpolated to the s1 values of the output files.
- The MPI run and the disk-mode run must equal the serial run.

**Results** (4 buckets × 200k frames each). RMS error in kJ/mol; coverage = share of nodes within 2σ of the truth.

| Case, fit | F_noavg | F_avg | F_exact | Fphys_avg | coverage |
|---|---|---|---|---|---|
| 3cv, SPLINE | 0.74 | 0.52 | | 0.54 | 96–100% |
| 3cv, GAUSS  | 0.67 | 0.50 | 0.41 | 0.52 | 99–100% |
| tors, SPLINE | 0.36 | 0.30 | | 0.33 | 92–98% |
| tors, GAUSS  | 0.47 | 0.39 | 0.37 | 0.32 | 87–96% |

The 2D surfaces at T_ext agree with the truth to about 1 kJ/mol RMS, over F < 6 kT.

**Comparison with version 1** on a 6-bucket alanine-dipeptide run:
- `F_noavg` equals the version-1 profile, with its one-node shift undone, to within 0.14 kJ/mol.
- The difference comes from frames near ±π, which version 1 did not wrap.

---

## 11. Typical workflow

```bash
cd my_run
./run_bucket_reweight.sh 4 1 numpy                    # first run: everything
# change FIT / STITCH / PRINT2D / grids of the other CVs, then rerun
# (ct.dat & vbias.dat are reused automatically)
./run_bucket_reweight.sh 4 1 numpy
./run_bucket_reweight.sh 4 1 numpy bucketsampling.inp . force   # new HILLS / temperature
```

**A study of the grid spacing along the bucket CV** (version 2.1). Keep η_L, η_U and `OUTGRID` fixed and change only `dgrid` of the bucket CV, one copy of the input per spacing:

```bash
for d in 0.01 0.02 0.04; do
    sed -E "s/ 0\.02\$/ $d/" bs.inp > bs_$d.inp   # the bucket-CV lines end in dgrid 0.02
    rm -f W*/ct.dat                     # c(t) is computed on the bucket grid: recompute it
    ./run_bucket_reweight.sh 4 1 numpy bs_$d.inp
    mkdir -p d_$d && mv fes_along_bucket*.dat free_energy_*D* d_$d/ 2>/dev/null
done
```

- **`ct.dat` depends on the grid.** It is computed on the bucket grids of the biased CVs, and it is reused when it exists. Delete it, or use `force`, when `dgrid` of a biased CV changes.
- **`vbias.dat` does not depend on the grid** and can be kept.
- With the same `OUTGRID`, `fes_along_bucket.dat` of every run has the same s1 column, so the profiles can be compared node by node.

---

## 12. Troubleshooting

| Message / symptom                                            | Likely cause & fix                                                                 |
|-------------------------------------------------------------|------------------------------------------------------------------------------------|
| `running vbias as a single process` (with `--nranks>1`)     | `mpi4py` or `mpirun` not found. The histogram still uses local processes.          |
| `missing COLVAR/HILLS in <folder>`                          | The bucket folder lacks input files, or `--root` points to the wrong place.        |
| `HILLS columns (...) < expected ...`                        | `icv_metad` count vs. HILLS columns mismatch (`HILLS = 1 + 2*ncv_mtd + 1`).        |
| `the buckets must tile the bucket CV`                       | Bucket grids along the bucket CV must tile contiguously (gmax of i = gmin of i+1). |
| `no output lattice of at most ... nodes holds all the bucket edges` | The edges have no common divisor of a usable size (e.g. irrational edges rounded differently): give `OUTGRID d`. |
| `OUTGRID d: the bucket edges ... are not all on a lattice`  | Choose d so that every edge is a multiple of d from the first edge.                 |
| `the grid of CV k in bucket b differs from bucket 1`        | Give every bucket the same grid for the non-bucket CVs.                            |
| `frames ... outside the grids of the other CVs` (warning)   | Widen those grids; the n-D, 2D and T_phys outputs miss these frames.               |
| `chi2/dof > 3` (FIT GAUSS)                                  | The fit does not follow F_h within its errors: increase K (`FIT GAUSS K`).         |
| `no node of the window is sampled in every time block`      | Too few frames, or reduce `BLOCKS`.                                                |
| `unsampled node ... between sampled ones`                   | A gap in the sampling: F across it is not determined.                              |
| `vbias.dat has N rows, need M`                              | Stale `vbias.dat`; rerun with `--force`.                                           |
| `t_max (...) > md_steps (...)`                              | `t_max` exceeds the number of COLVAR frames; lower it or use `-1` for "all".        |
| PMIx / tmpdir error from `mpirun` (macOS)                   | Set `MPI_TMPDIR=/tmp` (the launcher already does this).                             |

---

## 13. Files

| File                       | Role                                                       |
|----------------------------|------------------------------------------------------------|
| `bucket_reweight.py`       | **Main self-contained driver** (run this)                  |
| `run_bucket_reweight.sh`   | Launcher: sets thread/MPI env and runs the driver          |
| `bucketsampling.inp`       | Control input file (you provide/edit this)                 |
| `compute_lambda.py`        | Wall positions from the hill spacing                       |
| `read_nd.py`, `FORMAT_nD.md` | Reader and format of `free_energy_nD.bin`                |
| `CHANGES.md`               | Changes in versions 2.0 and 2.1                            |
| `tests/`                   | Synthetic test data generator, checks, test script         |
