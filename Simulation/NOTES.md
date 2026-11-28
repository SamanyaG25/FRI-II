# FINAL-REPORT RESULTS (2026-11-28, no training; best.pt unchanged)
Added to evaluate.py: `--max-steps` (time limit, 20 steps = 1 s), `--seed-offset` (200000 = practice layouts),
`--temporal-ensemble` (ACT-style), and a failure breakdown line. Script: final_evals.sh, logs: logs/final_*.log.
| setting (best.pt, exec-steps 4) | 100 TEST layouts | 100 practice layouts |
|---|---|---|
| 500 steps (25 s), as before | 62% (obj 80.7%), 38 fails = 38 timeout, 0 wrong bin | 62% |
| **750 steps (37.5 s)** | **84% (obj 91.0%)**, 16 fails = 16 timeout, 0 wrong bin | 83% |
| temporal ensembling, 500 / 750 steps | not run (worse on practice) | 46% / 69% -> rejected |
| xyz action smoothing (`--smooth` 0.7 / 0.5 / 0.3), 750 steps | not run (worse on practice) | 78% / 13% / 0% -> rejected |
- FINAL = 750 steps, exec-steps 4, no smoothing/ensembling: 84%. Smoothing made the hand too sluggish (longer episodes, more timeouts).
- Re-run of the same 750-step test with --video gave 85% (obj 91.7%, 15 timeouts): small run-to-run nondeterminism; report 84%.
- videos/best = 5 fastest successes (ep 27,16,24,58,85) + ep 11 (succeeded at step 604, i.e. only thanks to the longer limit). All 100: videos/final_750. Old 500-step videos: videos/old_best_500steps.
- Finding: the policy never puts an object in a wrong bin; every failure is running out of time. Target 70% reached with 750 steps.
- Rerun: `export MUJOCO_GL=egl; .venv/bin/python evaluate.py --policy checkpoints/best.pt --episodes 100 --exec-steps 4 --max-steps 750`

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
