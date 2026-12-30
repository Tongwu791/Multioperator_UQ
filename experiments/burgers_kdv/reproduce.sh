#!/usr/bin/env bash
# All training and evaluation run in a new directory.
set -euo pipefail
cd "$(dirname "$0")"
test -f "${CJK_FONT:-}" || { echo "Set CJK_FONT to an absolute Noto Sans CJK SC OTF path." >&2; exit 1; }
export CJK_FONT="$(realpath "$CJK_FONT")"
mkdir -p runs
work=$(mktemp -d "$PWD/runs/replay.XXXXXXXX")
echo "Results in $work"
cp *.py env.sh "$work/"
cp -R snapshot "$work/"
for d in noise abs_noise sigma_fit; do
    mkdir -p "$work/$d"/{report,pred}
    cp "$d"/*.py "$d"/*.sh "$work/$d/"
    if [[ -f "$d/floor.json" ]]; then cp "$d/floor.json" "$work/$d/"; fi
done
cd "$work"
source env.sh
mkdir -p runs report
CUDA_VISIBLE_DEVICES=0 python generate.py train
CUDA_VISIBLE_DEVICES=1 python generate.py test
CUDA_VISIBLE_DEVICES=0 python teacher.py
for job in student.py uq.py; do
    GPU=0 CUDA_VISIBLE_DEVICES=0 python -u "$job" 1 3 5 7 9 &
    a=$!
    GPU=1 CUDA_VISIBLE_DEVICES=1 python -u "$job" 2 4 6 8 &
    b=$!
    wait "$a"
    wait "$b"
done
JAX_PLATFORMS=cpu python baseline.py
python summarize.py
python plots.py

pair() {
    local stage=$1 script=$2 a b
    local -a left=() right=()
    if [[ "$script" == launch.sh ]]; then left=("0 3"); right=("1 5"); fi
    bash "$script" 0 "${left[@]}" >"${stage}0.log" 2>&1 &
    a=$!
    bash "$script" 1 "${right[@]}" >"${stage}1.log" 2>&1 &
    b=$!
    wait "$a"
    wait "$b"
}
(
    cd noise
    python prepare.py
    pair train train.sh
    bash baseline.sh
    pair uq sample.sh
    python collect.py
    python verify.py
    python draw.py noise sg all
    python viscosity.py
)
JAX_PLATFORMS=cpu python abs_noise/ref.py
(
    cd abs_noise
    ln -s ../snapshot snapshot
    python prepare.py
    pair train train.sh
    bash baseline.sh
    JAX_PLATFORMS=cpu python teacher_check.py
    (cd n1 && JAX_PLATFORMS=cpu python ../gradcheck.py)
    pair uq sample.sh
    python analyse.py
    python verify.py
    python figures.py noise point all
    python gradient_fig.py
)
(
    cd sigma_fit
    ln -s ../snapshot snapshot
    cp ../abs_noise/floor.json .
    python setup.py
    touch go
    JAX_PLATFORMS=cpu python check.py
    pair train launch.sh
    bash baseline.sh '0 3'
    bash baseline.sh '1 5'
    JAX_PLATFORMS=cpu python teacher_check.py
    (cd n1 && JAX_PLATFORMS=cpu python ../objective_check.py)
    pair uq next.sh
    python analyse.py
    python verify.py end
    python figures.py point main end
    python compare_previous.py
)
echo "Finished. Results in $work"
