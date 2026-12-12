#!/usr/bin/env python3
"""Reader for free_energy_nD.bin (bucket_reweight.py, Py-BucketSampling 2.0/2.1; FORMAT_nD.md).

    from read_nd import read_nd
    d = read_nd('free_energy_nD.bin')
    d['F']      numpy array, shape (n_1, ..., n_n) in storage order
                (other CVs in increasing CV number, then the bucket CV); nan = no data
    d['axes']   list of dicts: cv, n, periodic, x0, dx, grid, uniform
                (format version 2: an axis with uniform = False, the bucket CV,
                has its node values stored explicitly; dx = 0 there)
    d['fmin'], d['t_ext'], d['t_phys'], d['icv_bucket'], d['ncv']

Command line:  python3 read_nd.py free_energy_nD.bin   (prints a summary)
"""
import struct
import sys

import numpy as np


def read_nd(path):
    with open(path, 'rb') as f:
        head = f.read(48)
        magic = head[:8].decode('ascii', 'replace')
        if magic != 'BRNDF001':
            raise ValueError(f'{path}: not a free_energy_nD.bin file (magic {magic!r})')
        version, ncv, icvb, _ = struct.unpack('<4i', head[8:24])
        t_ext, t_phys, fmin = struct.unpack('<3d', head[24:48])
        if version not in (1, 2):
            raise ValueError(f'{path}: unknown format version {version}')
        axes = []
        for _ in range(ncv):
            cv, n, per, expl, x0, dx = struct.unpack('<4i2d', f.read(32))
            axes.append(dict(cv=cv, n=n, periodic=bool(per), x0=x0, dx=dx,
                             uniform=not (version >= 2 and expl == 1),
                             grid=x0 + dx * np.arange(n)))
        (nval,) = struct.unpack('<q', f.read(8))
        for a in axes:
            if not a['uniform']:
                a['grid'] = np.fromfile(f, dtype='<f8', count=a['n'])
        data = np.fromfile(f, dtype='<f8', count=nval)
    if data.size != nval:
        raise ValueError(f'{path}: expected {nval} values, found {data.size}')
    shape = tuple(a['n'] for a in axes)
    return dict(F=data.reshape(shape, order='F'), axes=axes, fmin=fmin, t_ext=t_ext,
                t_phys=t_phys, icv_bucket=icvb, ncv=ncv, version=version)


if __name__ == '__main__':
    d = read_nd(sys.argv[1] if len(sys.argv) > 1 else 'free_energy_nD.bin')
    F = d['F']
    print(f"ncv = {d['ncv']}, bucket CV = {d['icv_bucket']}, T_ext = {d['t_ext']}, "
          f"T_phys = {d['t_phys']}, fmin = {d['fmin']:.6f} kJ/mol")
    for k, a in enumerate(d['axes']):
        sp = f"dx = {a['dx']:.6g}" if a['uniform'] else \
            f"non-uniform, x = {a['grid'][0]:.6g} .. {a['grid'][-1]:.6g}"
        print(f"  axis {k + 1}: CV {a['cv']}, {a['n']} nodes, x0 = {a['x0']:.6g}, "
              f"{sp}{', periodic' if a['periodic'] else ''}")
    ok = np.isfinite(F)
    print(f"  values: {F.size}, with data: {ok.sum()} ({100.0 * ok.mean():.2f}%), "
          f"F - fmin in [0, {np.nanmax(F) - d['fmin']:.3f}] kJ/mol")
