set -eu
source ../env.sh
export GPU=$1 CUDA_VISIBLE_DEVICES=$1
cd sigma_fit
until grep -q STUDENTS_READY train$GPU.log;do sleep 5;done
if [ "$GPU" = 0 ];then args="0 3";p=3;else args="1 5";p=5;fi
for model in teacher student;do
 (cd n1; python -u ../sampling.py $model $args)
done
echo MATCHED_DONE
(
 cd f$p
 python -u ../fit_teacher.py 1 >teacher.log 2>&1
 JAX_PLATFORMS=cpu python -u ../../baseline.py >base.log 2>&1 &
 job=$!
 python -u ../fit_student.py 1 >student.log 2>&1
 wait "$job"
)
for model in teacher student;do
 (cd n1; python -u ../sampling.py $model -$p)
done
echo ALL_DONE
