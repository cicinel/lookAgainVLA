# Gradient conflict as a feedback-horizon signal for ACT: findings so far

Status as of 2026-11-10. Covers exp1 (12 MimicGen tasks, 10 LIBERO-10 tasks, ACT trained per task).

## 1. The question

ACT predicts a chunk of 50 future actions from one observation and executes it largely open-loop.
The research question: **can the policy itself tell, from its own gradients, how far ahead the current
observation stays useful** (the "feedback horizon"), so that it could re-observe there instead of using
a fixed chunk length?

The probe (`feedback_horizon.py`): for each horizon position h, take the gradient of that position's L1
loss w.r.t. the (token-averaged) observation tokens. A boundary K is where the mean gradient of the 2
positions before K points against the mean gradient of the 2 positions after it
(conflict = max(-cos, 0)). The current marking rule takes the first local peak >= 0.2 in each probe,
probes every 5 steps, and merges cuts within 3 steps.

Because there is no ground truth for "where the robot should look again", alignment with **task-phase
boundaries** (TAS: MimicGen subtask-termination signals, LIBERO BDDL predicates) is used as a proxy.

## 2. Headline

- Conflict is a **real, learned and reproducible** signal (not an artifact of the pipeline).
- It carries **some** information about phase boundaries, visible once the marking rule is fixed.
- That information is **mostly motion**: conflict rises where the robot slows down, the gripper
  changes, or the commanded motion changes sharply. Beyond those, it adds almost nothing.
- Trivial detectors read straight from the demo (gripper change, low speed) beat it by 2-3x in F1.
- So, on these benchmarks, it is **not useful for segmentation, does not replace TAS, and there is no
  evidence it helps training**. The original goal (adaptive re-observation) remains untested and now
  has a much higher bar.

## 3. Results

All tests use the saved probes of `policy_best.ckpt` unless stated otherwise.

### 3.1 The original "within 10 steps" metric was misleading

`exp1/summary.csv` reports 97-100% of TAS boundaries with a conflict mark within 10 steps on MimicGen,
vs. 87-93% for uniformly random marks. But the marks are dense (one every ~8 steps, 10-80 per
episode) and nearly regular, and **evenly spaced marks at the same count reach 100%** (88-100% on
LIBERO). The real marks never beat that baseline.
Within each probe, conflict at the true boundary ranks at the 47th-55th percentile (50 = chance).
Cause: each 50-step probe has 4-7 peaks above 0.2 on MimicGen, and the rule takes the first one
(median K = 4-7), so marks just follow the probe stride.

### 3.2 Untrained-policy null: passed

Same pipeline, randomly initialised ACT (ImageNet backbone as ACT initialises it), 20 episodes x 22
tasks, two init seeds.

| | trained | untrained |
|---|---|---|
| positions with conflict >= 0.2 | 2-23% | ~0.1% |
| marks per episode | 10-80 | 0-2.5 |
| correlation of conflict curve with trained curve | - | r = 0.03-0.13 |

Conflict is produced by what the network learns, not by stride, merging or data handling.
(Oddity: the untrained policy's rare non-zero conflict lines up with boundaries on a few tasks, e.g.
coffee AUROC 0.69, consistent with boundaries coinciding with sharp action changes; see 3.5.)

### 3.3 Repeatability: passed on MimicGen, weaker on LIBERO

Best vs. last checkpoint of the same run (typically 6,000 steps apart), 20 episodes x 22 tasks.
Nulls are circular time shifts or mismatched probes; all nulls are ~0.

| | MimicGen | LIBERO |
|---|---|---|
| per-timestep conflict curve, r | 0.63-0.85 | 0.14-0.46 |
| same probe (same start), r | 0.31-0.53 | 0.05-0.20 |
| overlapping probes 5 steps apart (same checkpoint), r | 0.35-0.58 | 0.20-0.32 |

**Independent retrain** (seed 1, same train/val split and normalisation, only init and batch order
differ) on 3 tasks:

| task | curve r, best vs last (same run) | curve r, best vs seed-1 | AUROC best / last / seed-1 |
|---|---|---|---|
| mimicgen/nut_assembly | 0.75 | 0.73 | 0.65 / 0.66 / 0.67 |
| mimicgen/stack | 0.63 | 0.63 | 0.64 / 0.62 / 0.65 |
| libero_10/task7 | 0.37 | 0.36 | 0.66 / 0.61 / 0.65 |

An independently trained model agrees with the original as well as two checkpoints of one run do.
The curve is stable; the **old marks are not**: their best-vs-last agreement (F1 at +-2 steps 0.59-0.75)
is barely above what their density alone gives (0.48-0.58).

### 3.4 Density-free alignment with phase boundaries: weak but real on some tasks

AUROC of the per-timestep conflict curve (max within +-5 steps) for "within 5 steps of a TAS
boundary", vs. boundaries circularly shifted within each episode (200 shifts). Validated on a planted
signal (AUROC 1.0) and on noise (~0.5).

- Significant positive alignment on **9 of 22 tasks** (about 1 expected by chance): MimicGen
  nut_assembly 0.65, square 0.64, stack 0.64, pick_place 0.62, stack_three 0.62, kitchen 0.55;
  LIBERO task4 0.70, task7 0.66, task3 0.65. Mostly replicated on the last checkpoint.
- Significantly **anti**-aligned on 2: LIBERO task2 0.39, task9 0.35.
- No alignment on the other 11 (including hammer_cleanup 0.53).

### 3.5 Confound regression: alignment is mostly explained by motion

Per timestep, logistic regression with 5-fold cross-validation grouped by episode, 50 episodes per
task. Motion features from the demo, windowed over +-5 steps like conflict: pause (low end-effector
speed), acceleration, gripper-command change, gripper-opening change, arm-command change, relative
time. Three confound sets: all; without gripper features; kinematic only (no gripper, no time).
95% CIs by resampling episodes; a circularly shifted conflict gives the chance level of the gain.

Single features (AUROC for "near a boundary"):

| | MimicGen | LIBERO |
|---|---|---|
| gripper-opening change | 0.57-0.99 (>= 0.82 on 9/12) | 0.50-0.90 |
| pause (low speed) | 0.51-0.89 | 0.48-0.84 |
| conflict | 0.48-0.66 | 0.39-0.67 |

Conflict correlates with low speed (rho -0.1 to -0.26 on the tasks where it aligned), gripper change
(+0.08 to +0.19) and arm-command change (+0.1 to +0.23).

Gain from adding conflict to the confounds:
- With all confounds the models sit at AUROC 0.82-0.996; adding conflict changes AUROC by <= 0.005.
- On the tasks where conflict aligned best (nut_assembly, stack, stack_three, pick_place, LIBERO
  task3), the gain over motion-only features is ~0.000.
- Small significant gains only on mug_cleanup (+0.02 AUROC, +3.5 milli-nats/step log-loss),
  three_piece_assembly (+0.01, +4.6), coffee_preparation (+0.008), and LIBERO task4 (log-loss +6.5
  with all confounds).

### 3.6 Better marking rule: peaks of the probe-averaged curve

Average conflict over all probes per timestep, Gaussian-smooth (sigma), take the N most prominent
peaks >= 10 steps apart, N = rate x length / 100. sigma and rate tuned per task on episodes 20-49 to
maximise F1 gain over evenly spaced marks; **all numbers on held-out episodes 0-19**. The same detector
is run on two trivial scores from the demo (negative speed, gripper-command change), tuned the same way.

F1 at +-10 steps, averaged over tasks; "evenly spaced" = same number of marks at regular intervals.

| detector | marks / 100 steps | MimicGen F1 | evenly spaced | beats it | LIBERO F1 | evenly spaced | beats it |
|---|---|---|---|---|---|---|---|
| old first-peak rule | 11.1 / 6.7 | 0.27 | 0.28 | 5/12 | 0.26 | 0.25 | 6/10 |
| **new: peaks of averaged conflict** | 1.0 / 2.3 | **0.32** | 0.17 | **12/12** | 0.26 | 0.20 | 6/10 |
| trivial: pauses | 0.8 / 1.4 | 0.61 | 0.17 | 12/12 | 0.30 | 0.16 | 9/10 |
| trivial: gripper change | 0.8 / 0.6 | 0.75 | 0.17 | 12/12 | 0.43 | 0.13 | 8/10 |

Reproducibility of the marks themselves (best vs. last, held-out episodes, mean over tasks; null =
one side circularly shifted):

| | MimicGen F1 (null) | LIBERO F1 (null) |
|---|---|---|
| new rule, +-2 steps | 0.52 (0.04) | 0.27 (0.13) |
| old rule, +-2 steps | 0.71 (0.55) | 0.50 (0.36) |

The new rule is the first version that beats evenly spaced marks, and its agreement is far above its
null; the old rule's higher raw agreement is mostly density. Best vs. seed-1 (new rule, +-5 steps):
nut_assembly 0.58 (null 0.03), stack 0.60 (0.00), LIBERO task7 0.40 (0.17).

## 4. Interpretation

Conflict behaves mostly like a **learned detector of changes in the action trajectory**. That fits the
original intuition (where behaviour changes, future actions want different things from the
observation), but it means that, as a way to find phases, it is dominated by reading speed and gripper
state off the demo.

Hypothesis, not tested: with L1 loss each position's gradient depends only on the sign of its error,
and those signs tend to flip where the action trajectory bends. If so, the probe partly measures
action curvature rather than how informative the observation is.

## 5. What this is (not) useful for

- **Faster convergence: no evidence.** Only trained policies were probed. Untested ideas: treat horizon
  positions as tasks and apply multi-task gradient surgery (e.g. PCGrad), since we did confirm that
  positions push the shared observation features in opposing directions; or horizon-dependent loss
  weighting.
- **Replacing TAS annotation: no.** Trivial detectors beat it 2-3x and conflict adds almost nothing
  on top of them. MimicGen TAS is already automatic.
- **Practical limit:** the probe needs the ground-truth future actions (gradients of the loss against
  the demo), so **it cannot run at test time as is**. Any inference-time use needs a substitute, e.g.
  a head trained to predict the conflict horizon, or a variant using the policy's own predictions.
- **Still open:**
  1. Adaptive re-observation (the original goal). Needs the test-time substitute, and must beat
     "re-observe where the *predicted* chunk pauses or the gripper flips", not just fixed chunks.
  2. Per-task chunk-size selection from typical conflict horizons (training-time only). Untested.
  3. Diagnostics and data auditing (flagging odd or inconsistent demos). Speculative, cheap to check.
  4. Tasks without clear pauses or gripper events. Weak prospects here: conflict was also weak on the
     LIBERO tasks where the trivial detectors struggled.
  5. The characterization itself: "gradient conflict across the action horizon is a reproducible,
     learned detector of action-trajectory changes" is a clean, defensible finding.

## 6. Recommended next steps

1. **Fix the probe** (cheap): MSE or Huber instead of L1, per-token or per-camera gradients instead of
   the token average, windows of 5-10; rerun the confound test (3.5) to see whether anything beyond
   motion appears.
2. **Test the function directly** (decisive): offline re-observation benefit (does conflict predict
   where predicting action t+k from observation t+k instead of t helps most?), then closed-loop rollouts
   comparing conflict cuts, predicted-pause/gripper cuts, fixed chunks and random cuts at the same
   average re-observation rate.
3. If both fail, write up the characterization result (section 5, item 5).

## 7. Caveats

- TAS keeps only the first 0->1 flip of each subtask flag, so some real phase changes are unlabelled
  (e.g. the hammer release in hammer_cleanup). Gripper events are a second, partly independent
  reference, but the confound analysis shows they are also strongly tied to TAS.
- 50 of ~1,000 demos per task were probed, mostly training demos (policy fit on them).
- Repeatability across seeds was tested on 3 tasks only.
- Peak-picking parameters are tuned per task on 30 episodes; F1 on 20 held-out episodes is noisy at
  the level of individual tasks (aggregates are stable).

## 8. Reproducing

Scripts live in the worktree `.claude/worktrees/exp0-conflict-marks/benchmarks/`. Run from that
directory; inference uses `.venv-act`, analysis scripts run with `.venv` (no GPU).

| step | script | output (under `exp1/`) |
|---|---|---|
| re-probe with other policies (`best`, `last`, `untrainedS`, `seedS`) | `probe_nulls.py` | `<task>/nulls/<condition>/episode_<i>.jsonl` |
| untrained null + repeatability + density-free alignment | `analyze_nulls.py` | `nulls_alignment.csv`, `nulls_repeatability.csv` |
| confound regression | `confound_exp1.py` | `confound.csv`, `confound_features.csv` |
| peak picking, trivial detectors, mark stability | `peaks_exp1.py` | `peaks.csv`, `peaks_stability.csv`, `<task>/peaks.json` |
| seed-1 retrain | `train_act.py --task T --seed 1 --split_seed 0 --run_suffix _seed1` | `exp1_data/runs/<task>_seed1/` |

Logs: `exp1_nulls.log`, `exp1_seed1.log`, `exp1_confound.log`, `exp1_peaks.log` in the project root.
`train_act.py` gained `--split_seed` and `--run_suffix` (defaults leave the original behaviour
unchanged).
