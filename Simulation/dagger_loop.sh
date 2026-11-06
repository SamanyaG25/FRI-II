#!/bin/bash
# DAgger loop with subsampled data (RAM-safe, ~100k samples). usage: ./dagger_loop.sh FIRST LAST
export MUJOCO_GL=egl
PY=.venv/bin/python
FIRST=${1:-3}; LAST=${2:-6}
mkdir -p logs
for r in $(seq $FIRST $LAST); do
  avail=$(free -g | awk '/Mem:/{print $7}'); disk=$(df -BG / | awk 'NR==2{gsub("G","",$4);print $4}')
  if [ "$avail" -lt 9 ] || [ "$disk" -lt 3 ]; then echo "STOP: low resources avail=$avail disk=$disk"; exit 1; fi
  DATA="data/demos.hdf5:0.25"
  for k in $(seq 1 $r); do
    if [ $k -eq $r ]; then f=0.6; elif [ $k -eq $((r-1)) ]; then f=0.5; else f=0.25; fi
    DATA="$DATA data/dagger_$k.hdf5:$f"
  done
  echo "=== round $r: train on $DATA"
  $PY -u train_bc.py --data $DATA --init checkpoints/bc_policy.pt --out checkpoints/bc_new.pt --iters 10000 > logs/train_r$r.log 2>&1
  if [ $? -ne 0 ] || [ ! -f checkpoints/bc_new.pt ]; then echo "TRAIN FAILED"; tail -3 logs/train_r$r.log; exit 1; fi
  mv checkpoints/bc_new.pt checkpoints/bc_r$r.pt; cp checkpoints/bc_r$r.pt checkpoints/bc_policy.pt
  $PY -u evaluate.py --policy checkpoints/bc_r$r.pt --episodes 40 --workers 10 2>&1 | grep -E "success rate|objects sorted" | tee logs/eval_r$r.log || true
  BETA=$(python3 -c "print(max(0.0, 0.4 - 0.15 * $r))")
  $PY -u dagger.py --policy checkpoints/bc_r$r.pt --out data/dagger_$((r+1)).hdf5 --episodes 150 --beta $BETA --round $((r+1)) --workers 10 2>&1 | grep "round" | tail -n 2 || true
done
