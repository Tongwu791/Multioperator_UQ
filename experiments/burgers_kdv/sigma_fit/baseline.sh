set -eu
source ../env.sh
export JAX_PLATFORMS=cpu
for p in $1; do
 until [ -s sigma_fit/n$p/teacher_extrap_params.pkl ]; do sleep 5;done
 (cd sigma_fit/n$p; python -u ../../baseline.py > base.log 2>&1)
done
