#!/usr/bin/env bash
# Run from any directory. Each invocation gets a fresh, ignored output tree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
src="$here/src"
teacher="$repo/assets/teacher_poly_params.pkl"
if ! echo "25a40a1bcc78a17f626d70d971e7f2d49ae19665ab0154b4fa0728f41039d98c  $teacher" | sha256sum -c -; then
    echo "Missing or unexpected teacher weights. See README.md and fetch_teacher.py." >&2
    exit 1
fi
mkdir -p "$here/runs"
work=$(mktemp -d "$here/runs/run.XXXXXXXX")
echo "Outputs in $work"
cd "$work"
mkdir -p independent/out compare5/case01 ab_sse prior
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$work/.mpl" MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$src/compare5:$work${PYTHONPATH:+:$PYTHONPATH}"
cp "$repo/experiments/demo/full_sghmc_demo_poly.py" .
ln -s "$repo/assets/teacher_poly_params.pkl" independent/teacher_poly_params.pkl
unset PRIOR_OUT
python "$src/generate.py"
cd independent
python "$src/run.py" --maploss train --sigk2 0.05 --sigr2 0.05 --nkd 250 --nres 100000 \
    --warm 5000 --bkd 20000 --bres 20000 --sse 184500 --T 0.01 --eta 2e-6 --vfix 0.1 --gcap 300
python "$src/evaluate.py"
python "$src/compare5/common.py"
python "$src/compare5/chains.py"
python "$src/diagnostics.py"
python "$src/prior/ablate.py"
(cd ../prior && cp curves.csv prior_curves.csv && python "$src/prior/plot.py")
python "$src/compare5/dropout.py"
python "$src/compare5/eki.py"
python "$src/compare5/evaluate.py"
python "$src/compare5/audit.py"
(cd ../compare5 && python "$src/compare5/reduce.py")
python "$src/compare5/case01/extract.py"
python "$src/ab_sse/paired.py"
python "$src/ab_sse/eval.py"
python "$src/ab_sse/precision.py"
(cd ../ab_sse && python "$src/ab_sse/summary.py")
if [[ -n "${CJK_FONT:-}" ]]; then
    (cd ../compare5/case01 && python "$src/compare5/case01/draw.py")
else
    echo 'Set CJK_FONT to the absolute path of NotoSansCJKsc-Regular.otf for the optional Chinese panel plot.'
fi
echo "Finished. Results in $work"
