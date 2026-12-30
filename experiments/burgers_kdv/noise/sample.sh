set -eu
source ../env.sh
export GPU=$1 CUDA_VISIBLE_DEVICES=$1
cd noise
until grep -q TRAIN_DONE train$GPU.log;do sleep 3;done
cd n1
python -u ../uq_noise.py
