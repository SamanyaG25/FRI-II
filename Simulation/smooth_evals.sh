#!/bin/bash
# Action-smoothing test of checkpoints/best.pt on 100 PRACTICE layouts, 750 steps. Logs: logs/final_prac_750_s*.log
export MUJOCO_GL=egl
for s in 0.7 0.5 0.3; do
  echo "=== smooth $s"
  .venv/bin/python -u evaluate.py --policy checkpoints/best.pt --workers 10 --episodes 100 --exec-steps 4 \
    --max-steps 750 --seed-offset 200000 --smooth $s > logs/final_prac_750_s$s.log 2>&1
  grep -E "success rate|objects sorted|failures" logs/final_prac_750_s$s.log
done
echo DONE
