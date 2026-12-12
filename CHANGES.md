# Changes in Py-BucketSampling version 2.1

## New

1. **Different grid spacings along the bucket CV.** Each bucket can have its own `dgrid` along the bucket CV, with its η_L and η_U unchanged. Version 2.0 stopped with `grid spacing along the bucket CV must be the same in all buckets`.
   - A bucket's histogram, P_h, F_h, the fit and its jackknife refits use the bucket's own nodes η_L + k·d_i.
   - Stitching uses one **output lattice** that contains every bucket edge. Each fit, a Gaussian/von Mises sum or a spline, gives F_fit(s) and dF/ds at any s, and is evaluated at the output nodes inside its fit range. All stitched profiles (`F_noavg`, `F_avg`, `F_exact`, `F_hybrid`) are built there in the same way as before.
   - The spacing of the output lattice is set in this order:
     1. `OUTGRID d`, if given;
     2. the common bucket spacing, if all buckets share one;
     3. otherwise, the largest spacing ≤ the finest bucket spacing that puts every edge on a node.
   - The n-D, T_phys and 2D outputs use the union of the buckets' own nodes along s1. There, F1d(s) = F1d(a) + F_fit(s) − F_fit(a), from the nearest output node a.
2. **Keyword `OUTGRID d`.** It sets the spacing of the output lattice. Use it to keep the output nodes fixed while the bucket spacings change (a grid-spacing study).
3. **`free_energy_nD.bin` format version 2,** written only when the s1 nodes are not uniform. The bucket-CV axis record has flag 1 at offset 12 and dx = 0. Its n node values follow the int64 `nvalues`. `read_nd.py` reads versions 1 and 2.
4. **Tests.** `check_synthetic.py` interpolates the truth to the s1 values of the outputs, and `run_tests.sh` adds runs with a different spacing in each bucket.

## Unchanged

- With one spacing in all buckets, every output is byte-identical to version 2.0. This was checked on both synthetic cases with `FIT SPLINE` and `FIT GAUSS`.

---

# Changes in Py-BucketSampling version 2.0

Version 2.0 is a rewrite of steps 3–5 of `bucket_reweight.py`: the probability, the fit and the stitching. The c(t) and V_bias kernels (steps 1–2) are unchanged. The methods follow the Fortran code `bucket_reweight_nobias` version 2.3.

## New

1. **`FIT GAUSS [K [r]]`.**
   - Each bucket's F_h(s1) can be fitted by weighted least squares with Gaussian basis functions, or with von Mises functions on a full circle.
   - `FIT SPLINE` stays the default: the interpolating spline of order 4 of version 1.
2. **Two stitched profiles in adjacent columns.**
   - **F_noavg:** at a node shared by two buckets, the mean force of the bucket whose window starts there, as in version 1.
   - **F_avg:** at a shared node, the inverse-variance average of the two buckets' mean forces.
   - Both appear in every 1D and 2D output.
   - `FIT GAUSS` also writes F_exact (the exact integral of the fits) and F_hybrid.
   - `STITCH` selects the profile used for `free_energy_nD.bin` and the grid checks.
3. **P(s1) from the n-D distribution, for any number of CVs.** P_h(s1) is the integral of the reweighted n-D distribution of all CVs over the other CVs.
   - The n-D histogram is built in parallel over byte ranges of COLVAR: MPI ranks, or local processes.
   - It is stored sparse.
   - A memory check switches to disk mode, in which the histogram is merged and kept in slabs of s1 nodes on disk. Keywords: `MEMLIMIT`, `SCRATCH`.
4. **Errors.** A block jackknife (`BLOCKS`) gives σ for F_h, for the mean force (every jackknife sample is refitted) and for every stitched profile. `NDBLOCKS` adds the error of the conditional term to the T_phys projection.
5. **n-D outputs (ncv > 1):**
   - `free_energy_nD.bin`, in the same format as the Fortran code (`FORMAT_nD.md`, `read_nd.py`).
   - The projection at T_phys, with a grid-sensitivity check: `fes_along_bucket_phys.dat`.
   - 2D surfaces at T_ext and T_phys for a list of CVs: `PRINT2D` followed by `c1 c2 …`.
6. **Tests:** `tests/make_synthetic.py` (Langevin + WT-MetaD with a known surface), `tests/check_synthetic.py` and `tests/run_tests.sh`.

## Fixed

1. **`fes_along_bucket.dat` was shifted by one node.** `fes1[:-1] = cumsum(increments)` wrote F(s_{i+1}) at s_i, and F(s_0) = 0 was never written.
2. **The last nodes were missing.** The global end node gmax was dropped, and so was the last point of the profile.
3. **Torsions were not wrapped before binning.** A frame at, e.g., 3.14 in a window starting at −3.1 was lost. Periodic CVs are now wrapped into [gmin − d/2, gmin − d/2 + 2π). A grid spanning 2π has unique nodes.
4. **A commented-out `#PRINT2D` line was taken as `PRINT2D`.** The test `"PRINT2D" in line` also matched comments. Comment-only lines are now skipped everywhere in the input.

## Changed

- **Temperature of P(s1) for ncv > 1.** Version 1 used F(s1) = −kT_phys ln ∫ P^(T_ext/T_phys). Version 2.0 fits and stitches F_h(s1) = −kT_ext ln P_h(s1), the plain marginal. The T_phys projection is a separate output.
  - The two are the same when T_ext = T_phys.
  - With T_ext ≠ T_phys, the projection is built from the n-D surface F(s1, s_r) after stitching.
- **The spline fit** uses the nodes sampled in every time block, and covers the window's sampled range. Version 1 also fitted empty nodes, at the floor −kT ln 10⁻³².
- **2D surfaces** come from the n-D histogram, on the grids given in the bucket blocks. The grid on a version-1 `PRINT2D icv2 gmin gmax dgrid` line is not used (a note is printed).
- **The grids of the non-bucket CVs** must be the same in every bucket.
- **Per-bucket files:**
  - `Pu.dat` gains `sigma_F` and `used` columns.
  - `gradients.dat` covers all window nodes and gains `sigma(dF/ds)` and `in_fit_range`.
  - The stitching no longer reads `gradients.dat`.
- **`--nranks`** now also sets the processes of the n-D histogram.
- **`count_lines` and the reading of COLVAR / vbias.dat** use a fast block parser.
