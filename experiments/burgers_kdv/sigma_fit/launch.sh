set -eu
source ../env.sh
export GPU=$1 CUDA_VISIBLE_DEVICES=$1
cd sigma_fit
for p in $2; do
 (cd n$p; python -u ../fit_teacher.py $p >teacher.log 2>&1)
done
echo TEACHERS_READY
until [ -s fit_student.py ] && [ -f go ]; do sleep 2;done
for p in $2; do
 (cd n$p; python -u ../fit_student.py $p >student.log 2>&1)
done
echo STUDENTS_READY
