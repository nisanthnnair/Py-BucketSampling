#!/usr/bin/env bash
# Tests of bucket_reweight.py (Py-BucketSampling version 2.1).
#
#   tests/run_tests.sh [WORKDIR]        (default WORKDIR: tests/work)
#
# 1. make_synthetic.py: two synthetic runs with exactly known profiles
#    (3 CVs at T_ext = 900 K / T_phys = 300 K; 2 torsions on a full circle),
#    real WT-MetaD on the bucket CV and walls outside each window.
# 2. FIT SPLINE and FIT GAUSS on both; check_synthetic.py --strict compares
#    every 1D profile (T_ext and T_phys) with the truth.
# 2b. A different spacing in each bucket along the bucket CV (version 2.1),
#    both fits, checked against the truth in the same way.
# 3. The same run with MPI (if mpirun + mpi4py exist), with local processes,
#    and in disk mode (MEMLIMIT tiny): the text outputs must be identical.
# Needs numpy, scipy, numba (generator and vbias kernel); mpi4py optional.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PROG=$HERE/../bucket_reweight.py
PY=${PYTHON:-python3}
W=${1:-$HERE/work}
export TMPDIR=${MPI_TMPDIR:-/tmp}
mkdir -p "$W"
fail=0

run() {   # run DATA INPUT OUTDIR [extra args]
    local d=$1 inp=$2 out=$3; shift 3
    ( cd "$d" && "$PY" "$PROG" "$inp" --backend numba --threads 4 "$@" > "log_$(basename "$out").txt" 2>&1 ) \
        || { echo "FAILED: $d $inp $*"; tail -5 "$d/log_$(basename "$out").txt"; exit 1; }
    mkdir -p "$out"
    mv "$d"/fes_along_bucket*.dat "$d"/free_energy_2D*.dat "$d"/free_energy_nD.bin "$out"/ 2>/dev/null || true
}

for c in 3cv tors; do
    d=$W/syn_$c
    if [ ! -f "$d/truth.npz" ]; then
        "$PY" "$HERE/make_synthetic.py" --case $c --out "$d"
        printf 'PRINT2D\n2\n' >> "$d/bucketsampling.inp"
    fi
    sed 's/^PRINT2D/FIT GAUSS\nPRINT2D/' "$d/bucketsampling.inp" > "$d/in_gauss.inp"
    run "$d" bucketsampling.inp "$d/spline"
    run "$d" in_gauss.inp "$d/gauss"
    for m in spline gauss; do
        "$PY" "$HERE/check_synthetic.py" "$d" "$d/$m" --strict || fail=1
    done
done

# ---- a different spacing in each bucket along the bucket CV (version 2.1) ---------
nonuni() {   # nonuni INPUT OUTPUT SPACING...
    local inp=$1 outp=$2; shift 2
    "$PY" - "$inp" "$outp" "$@" <<'PYEOF'
import sys
inp, outp, sp = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3:]]
L = open(inp).read().splitlines()
k = 0
for i in range(1, len(L)):
    if L[i - 1].startswith("W") and k < len(sp):
        g = L[i].split()
        L[i] = f"  {g[0]} {g[1]} {sp[k]:.10f}"
        k += 1
open(outp, "w").write("\n".join(L) + "\n")
PYEOF
}
for c in 3cv tors; do
    d=$W/syn_$c
    if [ $c = 3cv ]; then spc="0.04 0.05 0.1 0.08"
    else spc=$("$PY" -c "import math; print(*(math.pi/k for k in (24, 18, 12, 30)))"); fi
    for m in spline gauss; do
        src=$d/bucketsampling.inp; [ $m = gauss ] && src=$d/in_gauss.inp
        nonuni "$src" "$d/in_nu_$m.inp" $spc
        run "$d" "in_nu_$m.inp" "$d/nu_$m"
        grep -q "spacing per bucket" "$d/log_nu_$m.txt" || { echo "FAILED: spacings not per bucket"; fail=1; }
        "$PY" "$HERE/check_synthetic.py" "$d" "$d/nu_$m" --strict || fail=1
    done
done

# ---- parallel and disk mode give the same results ------------------------------
d=$W/syn_3cv
cp "$d/in_gauss.inp" "$d/in_disk.inp"; echo "MEMLIMIT 0.0005" >> "$d/in_disk.inp"
run "$d" in_disk.inp "$d/disk"
grep -q "disk mode" "$d/log_disk.txt" || { echo "FAILED: disk mode not used"; fail=1; }
run "$d" in_gauss.inp "$d/proc4" --nranks 4
cmp_runs() {
    "$PY" - "$1" "$2" <<'PYEOF' || fail=1
import sys, numpy as np
a, b = sys.argv[1:3]
bad = 0
for f in ("fes_along_bucket.dat", "fes_along_bucket_phys.dat", "free_energy_2D_cv2.dat",
          "free_energy_2D_phys_cv2.dat"):
    x, y = np.genfromtxt(f"{a}/{f}"), np.genfromtxt(f"{b}/{f}")
    same = x.shape == y.shape and np.allclose(x, y, rtol=1e-9, atol=1e-7, equal_nan=True)
    bad += not same
    print(f"   {b.split('/')[-1]:7s} {f:30s} {'same' if same else 'DIFFERENT'}")
sys.exit(1 if bad else 0)
PYEOF
}
echo "parallel / disk mode vs serial (FIT GAUSS, 3 CVs):"
cmp_runs "$d/gauss" "$d/disk"
cmp_runs "$d/gauss" "$d/proc4"

if [ $fail -eq 0 ]; then echo "ALL TESTS PASSED"; else echo "SOME TESTS FAILED"; exit 1; fi
