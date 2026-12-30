set -eu
source ../env.sh
export JAX_PLATFORMS=cpu
for n in 10 1 5;do (cd noise/n$n; python -u ../../baseline.py >base.log 2>&1);done
