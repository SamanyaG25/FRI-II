# FINAL SUMMARY (written 03:20, stopped early: 3 improvement attempts in a row gave no gain)
**Best: checkpoints/best.pt (= bc_r3.pt). 100 unseen layouts, `--exec-steps 4`: 62% all-3-sorted (62/100), 80.7% objects correct.**
(40-ep: exec1 52.5%, exec2 65%, exec4 67.5%.) Target 70% NOT reached. Policy uses images + proprio only.
- Worked: DAgger rounds with subsampled data (RAM fix). r1 0%, r2 7.5%, r3 65% (round-3 train from r2 on demos.25 d1.25 d2.5 d3.6). exec-steps 4 slightly better than 2.
- Failed: rounds 4,5 (beta 0 on-policy, ~100k mix) degraded to 22.5%, 2.5%. A: scratch 25k iters on r3 mix = 0%. B: finetune r3 lr1e-4 + d4 = 47.5%. C: finetune r3 + fresh d7 (beta .3) = 47.5%. Results are high-variance; r3 may be partly a lucky checkpoint.
- Ideas not tried: multiple seeds of the r3 recipe and pick best; loss weighting on approach/carry; EMA/lower-LR schedules; larger top-camera resolution (needs re-collect).
- Rerun: `export MUJOCO_GL=egl; .venv/bin/python evaluate.py --policy checkpoints/best.pt --episodes 100 --exec-steps 4`
- Videos: videos/best/. dagger_loop.sh fixed (subsampled data). Data kept: data/dagger_1..7.hdf5. No processes of mine running.

# NOTES (overnight log)
- 01:37 confirmed nothing running; disk 7G free, RAM avail 12G. Fixed dagger_loop.sh (subsampled ~100k samples, no set -e, saves via bc_new.pt). Resuming at round 3 from bc_r2 weights.
- 02:05 loop evals (40 eps): r3 65.0% all-3 (obj 77.5%) BEST -> checkpoints/best.pt; r4 22.5%; r5 2.5% (degrading with pure on-policy rounds). Killed loop in r6 training. Next: exec-steps sweep on r3.
- 02:15 best.pt(r3) exec-steps sweep (40 eps): e1 52.5%, e2 65.0%, e4 67.5%. 100-ep e4: success rate (all 3 sorted): 62.0% (62/100)
- 02:17 attempt A: scratch 25k iters on r3 data mix (demos.25 d1.25 d2.5 d3.6) -> bc_A.pt; eval 40 e4. (100-ep e4 of r3 = 62%/obj 80.7%)
- 02:30 attempt A (scratch 25k): 0/40, obj 18% -> FAIL (1 of 3)
- 02:31 attempt B: finetune from r3, lr1e-4, 6k iters, data demos.25 d2.4 d3.5 d4.6 -> bc_B.pt, eval 40 e4
- 02:51 attempt B: 47.5% (obj 72.5%) < r3 -> FAIL (2 of 3). Attempt C: collect dagger_7 with r3 beta .3 (150 eps, --exec-steps 4), finetune from r3 lr1e-4 6k on demos.25 d3.4 d4.3 d7.6, eval 40 e4
- 03:17 attempt C: 47.5% (obj 69.2%) FAIL (3 of 3). Stopped. Videos in videos/best.
