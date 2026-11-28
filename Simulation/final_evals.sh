#!/bin/bash
# Final-report evals of checkpoints/best.pt (no training). Full per-episode logs in logs/final_*.log
export MUJOCO_GL=egl
PY=.venv/bin/python; P=checkpoints/best.pt; W=10
run() { name=$1; shift; echo "=== $name: $*"; $PY -u evaluate.py --policy $P --workers $W "$@" > logs/final_$name.log 2>&1; tail -n 4 logs/final_$name.log; }
# step 1: time limit, on the 100 TEST layouts (seeds 100000+)
run test_500_e4  --episodes 100 --exec-steps 4 --max-steps 500
run test_750_e4  --episodes 100 --exec-steps 4 --max-steps 750
# step 2: temporal ensembling vs exec-steps 4, chosen on 100 PRACTICE layouts (seeds 200000+)
run prac_750_e4  --episodes 100 --exec-steps 4 --max-steps 750 --seed-offset 200000
run prac_750_te  --episodes 100 --temporal-ensemble --max-steps 750 --seed-offset 200000
run prac_500_e4  --episodes 100 --exec-steps 4 --max-steps 500 --seed-offset 200000
run prac_500_te  --episodes 100 --temporal-ensemble --max-steps 500 --seed-offset 200000
echo DONE
