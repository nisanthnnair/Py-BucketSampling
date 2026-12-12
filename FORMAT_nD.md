# `free_energy_nD.bin`: the n-D free energy F(s1, ..., sn)

`bucket_reweight.py` writes this file when ncv > 1. It holds

    F(s1, s_r) = F1d(s1) + ΔF(s_r | s1)      (kJ/mol)

- **s1** is the bucket CV, and **s_r** are the other CVs.
- **F1d** is the stitched 1D profile at T_ext from `fes_along_bucket.dat`, the one selected by `STITCH`. The defaults are `F_avg` for `FIT SPLINE` and `F_exact` for `FIT GAUSS`. Its minimum is 0.
- **ΔF = −kT_ext ln p(s_r | s1)**, where p is the conditional density of the reweighted n-D histogram.
  - p is normalised by all the weight at that s1 node, including frames outside the other CVs' grids. Σ_r p dV_r is therefore 1 only when every frame is inside those grids.
  - Where two buckets share an s1 node (a bucket edge), their conditional densities are averaged. The weights are the Kish effective sample sizes of the two buckets at that node.

For TAMD/TASS data, where the COLVAR holds the auxiliary variables sampled at T_ext, this is the physical free-energy surface on the grid. It is defined up to one additive constant.

The format is the same as that of the Fortran program `bucket_reweight_nobias` (version 2.1 and later), so `read_nd.py` reads both.

## Layout

The file is raw bytes with no record markers, little-endian.

### Header

The header is `56 + 32*ncv` bytes.

| Offset | Type | Content |
|---|---|---|
| 0 | char[8] | magic `BRNDF001` |
| 8 | int32 | format version: 1, or 2 when an axis has explicit node values (below) |
| 12 | int32 | ncv |
| 16 | int32 | icv_bucket (1-based CV number of s1) |
| 20 | int32 | reserved (0) |
| 24 | float64 | T_ext (K) |
| 32 | float64 | T_phys (K) |
| 40 | float64 | fmin: the smallest F over all bins with data (subtract it for min = 0) |
| 48 | axis records | `ncv` records of 32 bytes each, in storage order (below) |
| 48 + 32*ncv | int64 | nvalues = product of all axis lengths |
| 56 + 32*ncv | float64[n] | version 2 only: the n node values of each axis with flag 1, in storage order |

### Axis record (32 bytes)

| Offset in record | Type | Content |
|---|---|---|
| 0 | int32 | cv: CV number, i.e. COLVAR column cv+1 |
| 4 | int32 | n: number of grid nodes |
| 8 | int32 | periodic: 1 if the axis is a full circle of n unique nodes (node n+1 = node 1), else 0 |
| 12 | int32 | 0; in version 2, 1 = the node values are stored after `nvalues` (x0 = first node, dx = 0) |
| 16 | float64 | x0: value of node 1 |
| 24 | float64 | dx: node spacing; node j is at x0 + (j−1)·dx |

**Storage order of the axes:** first the other CVs in increasing CV number, then the bucket CV last.

### Data

`nvalues` float64 values follow the header. They are stored in column-major (Fortran) order: the first axis varies fastest and the bucket CV slowest. Each s1 node is therefore one contiguous block of `nvalues / n_bucket` values.

**NaN** marks a bin without data. It also fills every bin of an s1 node that has `mask = 0` in `fes_along_bucket.dat`.

## Grids

- **s1 axis:** the histogram nodes of the buckets along the bucket CV, from gmin of the first bucket to gmax of the last. A full 2π circle has one node fewer: +π is −π.
  - When all buckets have the same spacing, this is a uniform lattice: format version 1, which is the same as version 2.0 of the program and the Fortran code.
  - When the spacings differ (version 2.1 of the program), the s1 axis is the union of the buckets' own nodes. It is not uniform and is written as format version 2.
- **Other axes:** the grid of that CV given in the input. It must be the same in every bucket.
  - Frames go to the nearest node.
  - A torsion grid that spans 2π has nbin − 1 unique nodes and `periodic = 1`.

## Reading it

```python
from read_nd import read_nd
d = read_nd('free_energy_nD.bin')
F = d['F']             # numpy array, shape (n_1, ..., n_n), axes in storage order
d['axes']              # list of dicts: cv, n, periodic, x0, dx, uniform, grid (node values)
F0 = F - d['fmin']     # min = 0
```

`python3 read_nd.py free_energy_nD.bin` prints a summary.
