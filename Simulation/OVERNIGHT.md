# OVERNIGHT INSTRUCTIONS (read fully, then work; do not re-read other files unless needed)

Project dir: /home/fri/FRI-II_Sim/FRI-II/Simulation. Python: `.venv/bin/python`, always `export MUJOCO_GL=egl`.
Franka + LEAP hand sorts 3 objects (box/cylinder/sphere) into red/green/blue bins in MuJoCo.

## GOAL
Image-only policy (camera images + proprioception; NEVER object state, the mentor calls that cheating) that
sorts all 3 objects into matching bins and re-grasps after a drop.
Target: >=70% all-3-sorted on 100 unseen layouts (`python evaluate.py --episodes 100`).

## HARD STOP
08:00 AM local (check with `date`; do not trust your own sense of time). At 08:00: stop all work, make sure no
process of yours is running, write the final summary at the TOP of NOTES.md, end.
Also stop earlier if the target is hit, or 3 improvement attempts in a row give no gain.
(It was 01:31 AM Fri Nov 6 when this file was written.)

## WHAT EXISTS (built and verified this session)
- color_sort_env.py: env + 3 cameras (top 96x96, front 64x96, wrist 64x64), render_images(), proprio() (8 dims:
  ee pos, ee cmd, grip level, closure). `_obs()` is a PRIVILEGED state vector: expert/debug only, never policy/dataset.
- scripted_expert.py: privileged expert used only for LABELS (stand-in for a teleoperator). Picks leftmost
  (smallest y) unsorted object; has re-grasp recovery (object >6 cm from hand while holding -> reopen, re-approach).
  Verified 100% success on 30 eps each with action noise and with forced drops.
- rollout.py: one episode; expert label every step; optional policy executing (DAgger, beta = prob a chunk is
  expert-executed); noise; forced drops (only near pick-up, x < -0.02).
- policy.py: 3 conv encoders (spatial softmax + avg pool) + proprio -> MLP -> 4-step action chunk.
- collect_demos.py (data/demos.hdf5: 500 eps, 82k stored samples), dagger.py, train_bc.py (GPU, bf16, EMA,
  `--data a.hdf5:0.5` = use first 50% of episodes, `--init` warm start), evaluate.py (parallel, `--video DIR`,
  `--exec-steps N`), dagger_loop.sh.
- data/dagger_1..3.hdf5 exist (50k, 52k, 61k samples). Checkpoints: bc_r1.pt, bc_r2.pt. checkpoints/bc_policy.pt == bc_r2.

## RESULTS SO FAR (40 unseen layouts, exec-steps 2)
| ckpt | all-3 sorted | objects correct |
|---|---|---|
| bc_policy (demos only) | 0% (0/60) | 7.2% |
| bc_r1 | 0% | 10.8% |
| bc_r2 | 7.5% | 41.7% |
Rollout success during collection (mixed with expert): r1 beta .5 100%, r2 beta .25 88%, r3 beta .1 69%.
Trend is up each round. BEST so far = bc_r2.pt.

## DIAGNOSIS
- Teacher-forced action error on expert states is small (<=0.13) => covariate shift, not an unlearnable task.
- Failures seen: hand drifts to workspace edge ignoring target x offset; hovers over object without grasping;
  carries object to wrong bin or to no bin (30/48 objects ended in no bin in the r0 policy).
- Known physical limit: open hand cannot grasp objects at x > ~0.04 (fingers hit bin walls). Do not try to fix.

## WHERE THINGS STOOD (IMPORTANT)
The dagger_loop.sh DIED in round 3: `train_bc.py` was **Killed (out of RAM)** because it loaded
demos:0.6 + dagger_1..3 = ~212k samples x 58 KB = ~12 GB, on a shared machine with only ~12 GB free. Loop is NOT running.
checkpoints/bc_policy.pt is still the r2 weights (round-3 training never saved).
FIRST ACTION: `pgrep -af "dagger_loop|train_bc|dagger.py|evaluate.py"` to confirm nothing is running.

## HARDWARE / MEMORY / DISK LIMITS (shared machine, other users' jobs running)
- 32 CPU cores, 31 GB RAM but ~18 GB used by others => keep MY processes under ~8 GB RAM total.
- RTX 4090 (24 GB) with ~15 GB used by others => keep my GPU memory under 6 GB.
- Disk `/` is 99-100% full: ~7 GB free. Check `df -h /` before EVERY collect/train run; stop if < 3 GB free.
  Each dagger round is ~0.45 GB on disk. Delete only videos/ and checkpoints you created (never data/demos.hdf5,
  never the best checkpoint). If space is short, delete old videos/ first, then older dagger_*.hdf5 beyond the
  last 3 only if really needed.
- Max 10 worker processes. No second training job at the same time as another.
- Training RAM budget: keep the aggregated training set <= ~100k samples (~6 GB). Use the `:frac` syntax, e.g.
  `--data data/demos.hdf5:0.3 data/dagger_1.hdf5:0.4 data/dagger_2.hdf5:0.6 data/dagger_3.hdf5` and
  newer rounds weighted more. Check `free -g` before launching; if "available" < 10 GB, use fewer samples.
- Training speed ~22 it/s (10k iters ~ 8 min); rollouts of 150 eps ~ 1.5-3 min; eval of 40 eps ~ 1-2 min.

## TOKEN / CLAUDE-LIMIT RULES (user is on Claude Pro with weekly limits: be frugal)
- NEVER poll or sleep in a loop. Start long jobs with run_in_background and wait for the notification,
  or `ScheduleWakeup` with delay 1200-1800 s. Wake up no more often than that.
- Keep output tiny: `tail -n 5`, `grep` for summary lines, never cat logs, never print per-episode lists,
  never read HDF5/video/images into context. No long explanations.
- Do not re-read files you already read; do not re-derive things listed here.
- Write progress to NOTES.md after EVERY attempt (change, command, one-line result) so work can resume after a cut.
- At most ~25 tool calls per hour. Prefer fewer, bigger steps (e.g. one shell script that does train+eval+collect).
- If you hit a usage limit or an unexpected error you cannot fix in 2 tries: write NOTES.md and stop. No retry loops.
- Do not spawn subagents. Do not use Explore/Agent tools.

## SAFETY RULES
- Policy inputs stay images + proprioception ONLY. Do not add object state to policy, dataset or training code.
- Never delete data/demos.hdf5 or checkpoints/best.pt or the best bc_r*.pt. Do not run `rm -rf` on data/ or checkpoints/.
- Do not modify anything outside this Simulation directory. No git push/commit. No installs except into .venv.
- Stay within the permission allowlist in .claude/settings.json; if something is blocked, adapt rather than bypass.

## PLAN
1. Confirm nothing running; `df -h /`, `free -g`. Record in NOTES.md.
2. FIX the loop: edit dagger_loop.sh so the DATA list uses the subsampling above (the memory fix), remove `set -e`
   dependence (use `|| true` around eval/collect and check train succeeded), and make it resume at round 3.
   Retrain round 3 from checkpoints/bc_r2.pt on the subsampled set (10k iters), eval 40 eps, collect round 4, ...
   Run it in background with nohup and wait for notifications (one check per 20-30 min).
3. After each eval, keep the best by success rate (tie-break: objects-correct). Copy to checkpoints/best.pt.
4. If success < 70% after 2 more rounds, try ONE change per attempt (eval 40 eps, final number on 100):
   a. beta 0 pure on-policy rounds, 150 eps, fine-tune 8-10k iters.
   b. evaluate.py `--exec-steps 1`, `2`, `4` (free, no retraining).
   c. Weight the loss on approach/carry steps, or train longer (30k iters) from scratch on the subsampled set.
   d. If the policy still misses the target object: raise top camera resolution or add coordinate channels
      in policy.py (needs re-collecting demos: only if clearly needed; mind disk).
5. Save best as checkpoints/best.pt; 5 episode videos in videos/best/ (`evaluate.py --video videos/best --episodes 5`).
6. At 08:00 or on success: top of NOTES.md = final summary (best success rate with 100-episode number,
   what worked, what failed, exact rerun commands). Confirm `pgrep` shows none of your jobs, then end.
