set -eu
source ../env.sh
export JAX_PLATFORMS=cpu
until [ -s abs_noise/n5/teacher_extrap_params.pkl ];do sleep 2;done
for n in 5 1 3;do (cd abs_noise/n$n; python -u ../../baseline.py >base.log 2>&1);done
