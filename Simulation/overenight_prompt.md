You are continuing a project in /home/fri/FRI-II_Sim/FRI-II/Simulation: a Franka + LEAP
hand color-sorting task in MuJoCo. Read README.md, policy.py, rollout.py, scripted_expert.py,
train_bc.py, dagger.py, evaluate.py and dagger_loop.sh first, then logs/ (loop.log,
eval_r*.log, train_r*.log). Use venv .venv/bin/python and MUJOCO_GL=egl.

GOAL: an image-only policy (camera images + proprioception; NEVER object state, my mentor
calls that cheating) that sorts 3 objects into the matching colored bins and re-grasps after
a drop. Target: >=70% all-3-sorted on 100 unseen layouts (python evaluate.py --episodes 100).

STATE: expert with re-grasp recovery, demos in data/demos.hdf5, DAgger rounds in data/dagger_*.hdf5,
checkpoints/bc_r*.pt. dagger_loop.sh (rounds 1-5) may still be running in the background;
check with pgrep -f dagger_loop.sh and do NOT start a second training job at the same time.
Round 1 evaluated at 0/40: the policy drifts into unseen states (gets stuck, wrong bins).
Teacher-forced action error on expert states is small, so this is covariate shift.
Known limit: the open hand cannot grasp objects at x > ~0.04 (hits bin walls), so drops are
only injected near the pick-up area.

HARD STOP: at 8:00 AM local time (check with `date`; do not trust your own sense of time)
stop all work, make sure nothing of yours is still running, write the final summary into
NOTES.md and end. Also stop earlier if the target is hit or if 3 improvement attempts in a
row give no gain.

TOKEN AND CONTEXT RULES (my Claude Pro usage is limited):
- Never poll or sleep in a loop. Start long jobs with run_in_background and wait for the
  notification, or use ScheduleWakeup with delays of 20-30 min. Do not wake up more often.
- Keep output short: always tail -n 5/10, grep for the summary lines, never cat whole logs
  or print per-episode lists. Never read HDF5 or video files into context.
- Do not re-read files you have already read. Do not write long explanations.
- Write progress to NOTES.md after every attempt (what you changed, the command, the result
  in one line) so the work can resume if the session is cut off or the context is summarized.
- Use at most about 25 tool calls per hour. If you hit a usage limit, just stop; do not
  retry in a loop.

SAFETY RULES:
- Check df -h / before every data collection or training run; stop if under 3 GB free.
- Do not delete data/ or checkpoints/. Delete only videos/ or old checkpoints you created.
- Do not use more than 10 worker processes (the machine is shared). Use GPU memory under 6 GB.
- The policy's inputs must stay images + proprioception only. Do not add object state to the
  policy, the dataset or the training code.

PLAN:
1. Check where dagger_loop.sh got to. If it is running, wait for it with a background wait.
   Read logs/eval_r*.log (tail only).
2. Pick the best checkpoint by success rate. Record the numbers in NOTES.md.
3. If success < 70%, try these in order, one change per attempt, evaluating on 40 episodes
   (100 for the final number):
   a. More DAgger rounds with beta 0 (pure on-policy), 150 episodes each, fine-tune 8-10k iters.
   b. Try --exec-steps 1, 2, 4 in evaluate.py (free, no retraining).
   c. Weight the loss on the carry/approach phases, or train longer (30k iters) from scratch
      on all aggregated data.
   d. If the policy still misses the target object, raise the top camera resolution or add
      coordinate channels to the encoder in policy.py. Re-collect demos only if needed.
4. Save the best checkpoint as checkpoints/best.pt and keep videos of 5 episodes in videos/best/.
5. At 8:00 AM or on success: write the final summary (best success rate, what worked, what
   failed, how to rerun) at the top of NOTES.md and end.
