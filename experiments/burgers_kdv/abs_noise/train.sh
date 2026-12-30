set -eu
source ../env.sh
export GPU=$1 CUDA_VISIBLE_DEVICES=$1
cd abs_noise
function fit_teacher {
  ( cd n$1; python -u ../../teacher.py >teacher.log 2>&1 )
}
function fit_students {
  ( cd n$1; shift; python -u ../../student.py "$@" >stud$GPU.log 2>&1 )
}
if [ "$1" = 0 ];then
 fit_teacher 1
 fit_teacher 3
 fit_students 1 1 2 3 4 5 6 7 8 9
 fit_students 3 1 2 3 4
else
 fit_teacher 5
 fit_students 5 1 2 3 4 5 6 7 8 9
 until [ -s n3/teacher_extrap_params.pkl ];do sleep 2;done
 fit_students 3 5 6 7 8 9
fi
echo TRAIN_DONE
