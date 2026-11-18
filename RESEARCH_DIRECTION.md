# Research direction: what actually tells a chunked policy when to look again?

Decided 2026-11-10, after the gradient-conflict findings in `FINDINGS.md`.

## Why change direction

- Gradient conflict across the action horizon is real, learned and reproducible, but on MimicGen and
  LIBERO it mostly re-encodes motion (pauses, gripper changes, sharp action changes). Trivial detectors
  read from the demo beat it by 2-3x, and it needs ground-truth actions, so it cannot run at test time.
- Adaptive action chunking became a crowded area in 2025-26, each paper proposing a new cue:
  action entropy (AAC, arXiv 2604.04161), cross-attention dispersion (arXiv 2609.00908), denoising
  geometry (GeoAAC, arXiv 2609.20776), an RL-trained continue-or-replan head (BCP, arXiv 2608.03483),
  a supervised chunk-size head (Biomimetics 11(5):316), overlap disagreement, plus related test-time
  methods (Bidirectional Decoding, ICLR 2025; real-time chunking).
- None of these, as far as a quick search shows, compares its cue against motion or gripper baselines
  at a matched replanning rate, or controls for those confounds. Several cues plausibly fire near
  contacts and pauses for the same reason conflict does.

"One more cue" (conflict) would be weak. A rigorous answer to "which cues track when re-observing
actually helps, beyond trivial motion" is missing and timely.

## The paper

1. **Oracle target.** Re-observation benefit B(t, k): how much better action t+k is predicted from
   observation t+k than from observation t (the stale one). Computed offline from demos and the
   trained policy, no human labels. Replaces TAS as the reference for "where looking again helps".
   *Revised after gates 1-2: the offline version misses drift and is too weak; the reference is now
   a closed-loop oracle (see "Status after gates 1-2").*
2. **Controlled comparison of cues against the oracle.** Gradient conflict, CVAE-sample variance
   (entropy proxy for ACT), overlap disagreement between consecutive chunks, attention dispersion, and
   trivial cues from the *predicted* chunk (predicted pause, predicted gripper flip). Scored with the
   exp1 methodology: matched density, evenly spaced and circular-shift nulls, held-out tuning,
   confound regression, seed repeatability.
3. **Closed-loop rollouts at matched replanning rates.** Each cue vs. fixed chunks and random cuts at
   the same average rate, in nominal and perturbed settings (action noise, object pushes), since
   adaptive replanning should matter mainly when the world deviates from the plan.
4. **Optional method.** A small horizon head trained to predict the oracle benefit: cheap, no RL
   (unlike BCP), no hand-made chunk labels.

Outcomes that are all publishable:
- simple cues match the oracle -> a debunking result for a crowded area, gradient conflict as the
  motivating case study;
- some cue or the learned head beats trivial baselines in closed loop -> a method result with
  unusually rigorous evidence;
- even the oracle is mostly motion -> fixed heuristics are near-optimal on standard benchmarks, and
  the field needs harder ones.

## Side pilot (2-3 days)

Gradient surgery (PCGrad-style) across horizon blocks during ACT training. We confirmed that horizon
positions push the shared observation features in opposing directions; no prior work found applying
gradient surgery across the action horizon (shallow search). Keep only if validation loss or success
improves.

## Dropped

Conflict as segmentation or TAS replacement; pure characterization as the main paper; per-task
chunk-size selection.

## Gates before committing

1. **Closed-loop rollouts work in this repo** (ACT checkpoints from exp1 in MimicGen / LIBERO sims),
   with a success rate for fixed chunks.
2. **Oracle re-observation benefit computed** on exp1 tasks, and tested for being "just motion" with
   the confound regression.
3. **Fixed vs. adaptive chunking differ at all** in closed loop on 3-4 tasks, with and without
   perturbations. If nothing differs, harder benchmarks are needed first.

Gate results are appended below as they come in.

## Current status (plain summary, 2026-11-17)
Details and file paths are in the dated sections below, mainly "Round 3-4 final results".

**Question:** can ACT learn when to look again (re-observe and re-plan) instead of using a fixed
chunk interval, keeping success while using fewer looks?

**Established**
1. **Looking again matters a lot.** Stack 32% → 100% success between looking every 50 and every 10
   steps; the same on every task.
2. **The benefit is concentrated in time and task stage.** Branching from real rollouts: looking
   again helps mostly early and around reaching/grasping. One perfectly placed extra look would add
   +0.76 to +1.00 success per episode (part of that is luck from picking the best of many points),
   random placement only ~+0.03.
3. **Time and stage are all we can predict it from.** Time alone gives AUROC 0.74-0.83. Within the
   same stretch of an episode, nothing adds: gradient conflict and its test-time sensitivity
   version, uncertainty, plan disagreement, tracking error, gripper mismatch, true object distances,
   a learned value head on the policy's visual features (even with 7× more data on stack and coffee),
   and a surprise trigger (0/20 comparisons better than the simpler image-change trigger).
4. **The best stage signal depends on the task.**
   - Gripper command ("reaching or just grasped"): best on stack (matches looking every 10 steps
     with ~20% fewer looks; +9.5 points over even spacing at a similar budget) and stack_three.
   - "Near or touching an object", learned from the policy's own image features: on square, coffee
     and coffee_preparation it matches the privileged true-distance rule and beats the gripper rule
     (square after a slip +17 [+8.5, +25.5]; coffee_preparation +12 [0, +24]; coffee +6.5, n.s.).
   - The pre-registered method test failed: the offline selector picked the wrong signal on
     stack_three, and the chosen rule beat the nearest even spacing on only 2 of 6 tasks.
5. **The image-change trigger on coffee** (+8.5 points, replicated on new scenes) is the only
   per-moment trigger gain that survived a replication.
6. **Inference delay hurts every schedule** (−2 to −20 points at a 2-step delay, up to −70 at 10
   steps) and does not favour sparse or smart schedules.
7. **Training ACT on stale images (P=0.5, lag ≤ 20) collapses performance** (looking every 10 steps
   93% → 47%) and does not make timing matter less.

**Not useful (closed):** gradient conflict as a runtime trigger, looking just before the plan's
predicted grasp/release, the surprise trigger, naive stale-image training.

**Open decisions**
- (a) Method route: choose the stage signal per task by closed-loop runs on the tuning scenes,
  then replicate on seeds 1200-1399 (adding the missing LIBERO gripper baseline). About 15-20 pod runs.
- (b) Write-up: an analysis paper with the learned stage detector as the constructive result on
  non-stacking tasks.
- Ideas from other fields still untested (section "Related work from other fields"): pipelined
  queries under delay, an action-space surprise trigger, learned gates inside the policy.
- General models of where looking matters, post-hoc (G1-G3) and learned during training (T1-T5):
  section "Round 6 directions". First step: the G1 demo-precision offline check.

**Infrastructure:** stream scripts and logs in `exp1/logs/stream_logs/`; RunPod package in
`exp1/runpod/`. Pod results differ slightly from local ones, so pod comparisons are self-contained:
method and baselines run on the same pod. Round 3-4 used ≈28 pod-hours (≈$27); all pods deleted.

## Status after gates 1-2 (plain summary, 2026-11-10)

The idea needs two things to be true:
- **(A) When the robot looks again matters for success.**
- **(B) The moments when it matters are predictable**: concentrated at specific times, and some
  signal can spot them.

**What we found**
- **(A) is true.** In closed-loop simulation, re-checking more often helps a lot: stack goes from 32%
  success (look every 50 steps) to 100% (every 10); square 26% -> 74%, coffee 32% -> 80%, LIBERO
  task7 14% -> 60%. Beyond every ~10 steps, more checks barely help. So there is a budget gap
  (e.g. stack: 58% with ~7 checks vs. 100% with ~11) that a smart "when to look" rule could exploit.
- **Measuring "when looking again helps" on recorded demos does not work.** On demos, a prediction
  made from the image 10 steps ago is only ~5% worse than one from the current image, the small
  benefit does not line up with task phases, and gradient conflict is high where it helps least.
- **Why the two disagree:** a recorded demo never goes wrong, so the scene 10 steps later is exactly
  what was predictable 10 steps earlier. When the robot runs on its own it makes small errors that
  grow if it does not look; looking again matters because it lets the robot notice and correct its
  own drift. Demos contain no drift, so demo-based measurements (and phase boundaries) cannot see it.

**How this affects the idea**
1. The idea is not dead: (A) holds and there is room for an adaptive rule.
2. **(B) is still open and decides the paper.** If the need to look again is concentrated (e.g.
   approach to a grasp), a smart rule can beat fixed intervals -> method paper. If drift builds up
   evenly, re-checking every ~10 steps is already near-optimal and no rule can beat it -> analysis
   paper ("fixed intervals are near-optimal; offline-scored cues mislead").
3. Cues cannot be evaluated on demos or against phase boundaries; many published adaptive-chunking
   papers do exactly that, which is a weakness we can point out.
4. Gradient conflict is out as the method; it remains the motivating case study.

**Risks**
- ACT is cheap to query (~11 calls per episode at every 10 steps), so "save queries" is a weak
  practical motivation for ACT itself; it matters for large VLAs. Expect reviewers to ask whether
  conclusions transfer to VLAs.
- Only 4 usable tasks (stack, square, coffee, LIBERO task7; nut_assembly's policy is too weak), and
  50 rollouts per condition give ~+-13 points of uncertainty: too coarse to separate schemes at a
  matched budget. More initial states are needed (MimicGen can sample new scenes; LIBERO is fixed
  at 50).
- Perturbations are untested, though that is where differences should be largest.

**Next step: closed-loop oracle (answers B)**
On stack and coffee: run the policy, pause at many visited states, and from each branch in the
simulator into (a) keep executing the current chunk vs. (b) re-query now; compare success and drift.
This maps where looking again actually matters, including drift, and shows whether the need is
concentrated. In the same setup, test simple cues (predicted pause or gripper flip, disagreement
between overlapping chunks, CVAE sample variance) against fixed intervals and random timing at the
same number of checks (roughly the every-15-20-steps budget), with and without perturbations.

## Gate results

### Gate 1: closed-loop rollouts — done 2026-11-10

Harness: `benchmarks/rollout.py` (GPU policy, `.venv-act`) drives env workers
`benchmarks/rollout_worker.py` (`exp1_data/venv-sim14`, robosuite 1.4.1 / MimicGen / LIBERO) over
pipes, batching policy queries across parallel rollouts. Replanning goes through a pluggable
`should_replan(chunk, step_in_chunk, step_count)` hook; fixed-k (execute k actions, then re-query) is
the first instance. Results in `exp1/rollouts/<benchmark>/<task>/exec_<k>.json`.

Validation: MimicGen observations at a demo's initial state match the training frames pixel-for-pixel
(max diff 0); LIBERO frames match after the vertical flip used in training (mean error 0.5-2 px).
Open-loop replay of recorded demo actions succeeds 5/5 on stack and 2/2 on LIBERO task7, but only 2/5
on nut_assembly (states are restored exactly; small contact residuals amplify over 400+ steps).
Rollouts are deterministic (same init gives bit-identical trajectories).
Initial states: MimicGen uses the 50 held-out val demos; LIBERO uses its 50 official evaluation
init states with 5 settling no-op steps, as in LIBERO's own evaluation code.

Success rate / mean policy queries per rollout (50 rollouts each):

| task | k = 50 | k = 25 | k = 10 | k = 5 |
|---|---|---|---|---|
| mimicgen/stack | 0.32 / 4.3 | 0.58 / 6.8 | 1.00 / 11.1 | 0.98 / 22.1 |
| mimicgen/square | 0.26 / 5.5 | 0.40 / 9.2 | 0.74 / 18.6 | 0.76 / 36.5 |
| mimicgen/coffee | 0.32 / 7.2 | 0.52 / 12.4 | 0.80 / 25.4 | 0.90 / 46.2 |
| mimicgen/nut_assembly | 0.00 | 0.00 | 0.02 | - |
| libero_10/task7 | 0.14 / 9.3 | 0.46 / 16.0 | 0.60 / 37.9 | - |

nut_assembly fails on precision: it grasps the square nut but misses the peg. Its policy is too weak to
use for this question.

Takeaways:
1. **Re-observation frequency matters a lot in closed loop**: stack goes from 32% to 100% success
   between k = 50 and k = 10, and every working task improves monotonically. Success saturates
   around k = 10 (k = 5 is within noise of k = 10, at twice the queries).
2. **This contrasts sharply with gate 2**: offline, a 10-step-old chunk is only ~5% worse at
   predicting the demo. The value of looking again comes from deviation during execution, which
   demos do not contain. This supports making a closed-loop oracle the paper's reference.
3. **There is room for adaptive replanning**: e.g. stack 0.58 at 6.8 queries (k = 25) vs 1.00 at 11.1
   (k = 10). Gate 3's question becomes concrete: at a matched query budget between k = 25 and k = 10,
   does any cue (conflict, CVAE variance, overlap disagreement, predicted gripper/pause) beat fixed-k
   and random cuts at the same rate?

### Gate 2: offline (teacher-forced) re-observation-benefit oracle — done 2026-11-10

Definition. For every timestep t of a demo, the trained policy (z = 0) predicts a chunk from
observation t; err[t, j] = L1 error of position j vs. the demo action t + j (normalized units).
Benefit of re-observing at u while executing a k-step-old chunk, over the next W = 10 actions:
B_k(u) = mean_i (err[u-k, k+i] - err[u, i]). Primary k = 10. Targets are the demo actions denoised
with a 5-step moving average (MimicGen demos carry i.i.d. action noise; about 40-50% of the raw error
floor is that noise); raw-target results agree. k = 1 serves as a placebo (same noise, ~no
staleness). Sets: MimicGen 50 held-out val demos per task; "probe" = the 50 demos exp1 probed (mostly
training demos). LIBERO-10 has only 50 demos per task, so its val split is 2 demos and the LIBERO
oracle is only available on training demos.

Results (exp1/oracle_summary.csv, oracle_sensitivity.csv, oracle_reliability.csv):

1. **Staleness costs little offline.** MimicGen held-out demos: a 10-step-old chunk has +4.9% error
   vs. a fresh one (range 0-15%; largest on stack, stack_three, mug_cleanup, pick_place), +10% at
   25 steps, +2% at 5 steps. On LIBERO training demos stale chunks are *not* worse (-4% to +1%),
   consistent with memorized training trajectories; uninterpretable without held-out demos.
2. **The oracle is not "just motion", but it is mostly noise.** Motion features explain almost none
   of B's variance (cross-validated R^2 0.01-0.15, typically ~0.02). They predict oracle events
   (top 10% of B per episode) at AUROC 0.70 on held-out MimicGen, but the k = 1 placebo is predicted
   at 0.67, so the staleness-specific part motion explains is small.
3. **Re-observation benefit is not concentrated at phase boundaries.** AUROC of B for "near a TAS
   boundary": MimicGen mean 0.49 at k = 10 (placebo 0.46), LIBERO 0.51; on some tasks it is lower
   near boundaries (stack 0.32, mug_cleanup 0.35). Phase boundaries are a poor proxy for "where
   looking again helps" in this offline sense.
4. **Reproducible across independently trained policies, partly.** Correlation of B between the
   original and the seed-1 policy on held-out demos: nut_assembly r = 0.52 at k = 10 (placebo
   0.38), stack 0.72 (placebo 0.45); null ~0. Part of the agreement is shared demo-specific
   difficulty (the placebo also agrees); the staleness-specific excess is +0.1 to +0.3.
5. **Gradient conflict is anti-aligned with the oracle.** On the probe demos, conflict scores oracle
   events at AUROC 0.28-0.44 on all 12 MimicGen tasks (0.47-0.58 on LIBERO): conflict is high where
   re-observing helps *less*. Because of that negative relation it adds to motion features
   (AUROC +0.01 to +0.055, CI excluding 0 on 10/12 MimicGen tasks); mechanism unknown.

Interpretation. In these simulated demos the future is largely determined by the initial scene, so
along the demo trajectory a fresh observation adds little information beyond one taken 10 steps
earlier. The value of re-observing should come mainly from **deviation** (execution error,
perturbations, compounding drift), which teacher-forced demos do not contain. The offline oracle is
therefore a weak reference; the paper's reference should be a **closed-loop oracle**: in simulation,
branch from states visited during rollouts and compare continuing the stale chunk vs. re-querying
(state deviation and success), with and without perturbations. This needs the gate 1 harness and
shifts weight to gate 3.

### Gate 3a: closed-loop branch oracle (v2) — done 2026-11-13

Setup. MimicGen stack, coffee, square; 50 held-out inits each; base policy re-queries every k = 25.
Every 5 steps (where the chunk is not fresh) the simulator state is saved, and from it four branches
run to the end of the episode:

| branch | what it does |
|---|---|
| restore | restore, continue the old plan on the base schedule |
| placebo | as restore, plus N(0, 0.01^2) on the arm dims of one action (chaos floor) |
| shift | restore, continue the old chunk, re-query at u+25, u+50, ... |
| query | restore, **fresh query at u**, then re-query at u+25, u+50, ... |

`query` vs `shift` has identical schedules afterwards and differs only in the fresh look at u. All
comparisons are between restored branches. Code: `benchmarks/closed_loop_oracle.py`,
`benchmarks/analyze_closed_loop_v2.py`; data `exp1/closed_loop/<task>/oracle.jsonl` (v1 kept as
`oracle_v1.jsonl`); tables `exp1/closed_loop/{paired,timing,cues}_v2.csv`.

Results (per branch point, 95% CI by resampling episodes):

| task | points | restore = base outcome | placebo flips (gain / loss) | query vs shift gain / loss | **net** |
|---|---|---|---|---|---|
| stack | 1193 | 0.84 | 0.024 / 0.024 | 0.127 / 0.070 | **+0.058 [0.025, 0.090]** |
| coffee | 2452 | 0.75 | 0.065 / 0.052 | 0.139 / 0.088 | **+0.051 [0.030, 0.070]** |
| square | 1666 | 0.78 | 0.020 / 0.026 | 0.117 / 0.072 | **+0.045 [0.020, 0.069]** |

1. **A fresh look has real value, beyond chaos.** On all three tasks, re-querying at u beats
   continuing to the same schedule by +4.5 to +5.8 points of success per branch point, CIs excluding
   0. The placebo is net ~0 (gain = loss). Re-querying is not free, though: it loses 7-9% of
   points while gaining 12-14%.
2. **The value is concentrated in time.** Net benefit by normalized step u / max_steps:

   | task | 0-0.2 | 0.2-0.4 | 0.4-0.6 | 0.6-0.8 | 0.8-1.0 |
   |---|---|---|---|---|---|
   | stack | +0.137 | +0.020 | +0.053 | 0.000 | 0.000 |
   | coffee | +0.107 | +0.050 | +0.048 | +0.006 | 0.000 |
   | square | +0.085 | +0.065 | +0.045 | +0.007 | -0.019 |

   Almost all benefit is in the first 60% of the episode, most in the first 20%. Late branches are
   mostly in episodes that are already lost (shift fails 85-99% of them), and nothing rescues them.
3. **No cheap cue finds the moments within a time window.** AUROC for "query rescues where shift
   fails": raw early-time AUROC is 0.74-0.83. The raw cue AUROCs (disagreement 0.30-0.35, CVAE
   spread 0.26-0.34, pause 0.39-0.40) are *below* 0.5 because the cues are high late, when rescue is
   impossible. Stratified within time bins, every cue is near chance: disagreement 0.44-0.49, CVAE
   0.39-0.45, gripper flip 0.49-0.51, pause 0.45-0.49, chunk age 0.49-0.55. The cues look the same
   against the placebo gain, i.e. they do not separate "information helps" from "fragile moment".
   (Gradient conflict was not tested; it has no inference-time form.)

Caveats. Restore is not exact: restore and base outcomes disagree on 16-25% of points (vs.
5-12% placebo flips within restored branches), so the base outcome is never used as a
counterfactual. Nominal conditions only, 50 inits, ACT only, k = 25 base schedule.

Interpretation. Condition (B) holds **in time, not in state**: the need to look again is front-loaded
(approach and first contact), but within a phase of the episode none of the candidate cues locates it.
This favours **schedule design** over trigger design. The direct test is gate 3b: matched-budget
closed-loop rollouts comparing uniform k against a front-loaded schedule (e.g. k = 10 for the first
~40% of steps, then 25-50), random timing, and the cues, under nominal conditions and with action
noise / object pushes. If the front-loaded schedule matches k = 10 success with fewer queries and the
cues add nothing on top, the paper's message is: "when to look again is mostly *when in the task*,
and per-step uncertainty cues miss it."

### Gate 3b pilot: front-loaded vs. uniform schedules, stack — done 2026-11-13

Setup. mimicgen/stack, nominal, 200 **fresh** scenes (seeds 1000-1199, sampled by the env's own
placement distribution, never seen in training or in gate 3a), the same seeds for every schedule, so
comparisons are paired. `u:K` = re-query every K steps; `f:K1:K2:T` = every K1 steps before step T,
every K2 after (max 204 steps; successful episodes take ~110-130). Code: `rollout.py --schedule
--seeds`, `benchmarks/analyze_schedules.py`; data `exp1/rollouts/mimicgen/stack/sched_*_fresh.json`.
Queries per episode include the long tails of failures, so "queries < step 60" is also shown.

| schedule | success | queries / ep | queries < step 60 | vs u:15 (95% CI) |
|---|---|---|---|---|
| u:25 | 0.560 | 6.8 | 3 | -0.280 [-0.355, -0.205] |
| f:10:25:40 (dense first 40) | 0.845 | 7.2 | 5 | +0.005 [-0.055, +0.065] |
| f:10:25:60 (dense first 60) | 0.895 | 8.4 | 6 | +0.055 [-0.005, +0.115] |
| u:15 | 0.840 | 8.8 | 4 | 0 |
| u:10 | 0.930 | 11.9 | 6 | +0.090 [+0.035, +0.150] |
| f:25:10:60 (dense *after* 60) | 0.630 | 12.5 | 3 | -0.210 [-0.290, -0.130] |

1. **Early looks carry almost all the value.** Starting from u:25, adding dense looks in the first 60
   steps (f:10:25:60) gains +0.335 [0.255, 0.410]; adding them after step 60 (f:25:10:60) gains
   only +0.070 [0.015, 0.125], despite costing more queries (12.5 vs 8.4).
2. **Front-loading beats uniform at equal or lower cost.** f:10:25:40 matches u:15 (0.845 vs 0.840)
   with 18% fewer queries; f:10:25:60 is +5.5 points over u:15 with slightly fewer queries
   (CI just touches 0). u:10 is still best overall (0.93) but costs 42% more queries than f:10:25:60
   for +3.5 points (f:10:25:60 vs u:10: -0.035 [-0.075, 0.000]).
3. This confirms gate 3a on unseen scenes: the need to look again is concentrated in **when in the
   task**, i.e. approach and first grasp.

Caveats. One task, nominal only, schedule shape chosen from gate 3a stack data (but evaluated on
fresh scenes), T in absolute steps (task-specific). Pilot, not yet the matched-budget sweep with
random timing and cues.

Engineering notes. (a) Do not set PYTHONUNBUFFERED when running rollout.py: it is inherited by the
sim workers and deadlocks the worker pipe protocol at init (both ends block in pipe reads).
(b) Under heavy GPU contention, EGL init can spin; rollout.py now has reset/step watchdogs with
respawn and per-rollout progress lines.

Next. Extend to coffee and square (T as a fraction of typical episode length), add random-timing
and cue-triggered schedules at the f:10:25:60 budget, and a perturbed condition (action noise,
object push), to test whether front-loading still wins when deviations happen later in the episode.

### Gate 3c: perturbations and state-based triggers, stack pilot — 2026-11-14

Question. When something goes wrong mid-task, does a state-based "look now" trigger beat the
front-loaded timetable at the same query budget?

Setup. mimicgen/stack, eval seeds 1000-1199 (fresh scenes), every method on the same seeds and the
same seeded perturbation. Perturbations (timed from the grasp step g, the first step the commanded
gripper closes and stays closed for 3 steps):
- `slip:10:5`: gripper forced open for 5 steps at g+10 (the cube drops).
- `push:40:10`: the base cube (cubeB) moved 10 cm in a random horizontal direction at g+40.
  Smaller or earlier pushes (4-6 cm at g+15/g+30) had no effect: every schedule re-looks before placing.
- `noise:0.1`: N(0, 0.1^2) on the arm dims of every executed action.
Triggers (none needs a policy query; refractory 5 steps; they all score the policy's *commanded* action):
- `track`: accumulated residual since the last query between the actual eef motion and the commanded
  translation times a fitted gain (R^2 0.89, lag 0).
- `grip`: fingers moving against the commanded direction, or closing below a held width.
- `img`: 1 - cosine between the policy's own ResNet features now and at the last query (one backbone pass per step).
- `rand`: random firing at a constant rate (control).
Thresholds are calibrated on separate seeds 2000-2059 under nominal conditions to 8.4 queries
(u:25 + trigger) or 9.4 (timetable + trigger), then kept fixed under every perturbation.
Code: `rollout.py --perturb --trigger`, `benchmarks/calibrate_trigger.py`, `benchmarks/analyze_triggers.py`;
data `exp1/rollouts/mimicgen/stack/sched_*_pilot.json`, thresholds in `calib.json`.

Success (mean queries per episode). Δ = paired difference vs. the timetable f:10:25:60, 95% CI over seeds.

| method | nominal | slip | late push | noise |
|---|---|---|---|---|
| u:25 | 0.560 (6.8) | 0.195 (8.3) | 0.375 (8.2) | 0.535 (7.1) |
| u:15 | 0.840 (8.8) | 0.245 (12.7) | 0.515 (12.0) | 0.675 (10.1) |
| u:10 | 0.930 (11.9) | 0.395 (17.7) | **0.680 (16.3)** | 0.800 (13.8) |
| **timetable f:10:25:60** | **0.895 (8.4)** | 0.325 (10.8) | 0.510 (10.7) | 0.715 (9.3) |
| u:25 + rand | 0.710 (8.4) | 0.265 (10.9) | 0.450 (10.6) | 0.550 (9.3) |
| u:25 + track | 0.600 (8.6) | 0.185 (10.5) | 0.355 (10.2) | 0.570 (10.2) |
| u:25 + grip | 0.590 (8.1) | 0.215 (11.0) | 0.365 (9.6) | 0.555 (10.7) |
| u:25 + img | 0.840 (8.1) | 0.265 (10.7) | 0.560 (10.5) | 0.650 (9.2) |
| timetable + track | 0.905 (9.5) | 0.320 (12.7) | 0.570 (12.4) | 0.730 (11.6) |
| timetable + grip | 0.880 (9.6) | 0.295 (13.6) | 0.495 (12.2) | 0.730 (11.7) |

Paired differences of note (vs. the timetable): late push, u:25+img +0.050 [-0.030, +0.130] and
timetable+track +0.060 [-0.005, +0.125]; u:10 +0.170 [+0.095, +0.245] (at +52% queries). Slip:
timetable+grip -0.030 [-0.095, +0.040], although grip re-looks within 10 steps of 99% of slips.

1. **Nominal: the timetable is the best use of the budget.** The image trigger is the only one clearly
   better than random (0.84 vs 0.71 at the same budget); tracking and gripper triggers are *worse*
   than random, because their nominal firings come at useless moments.
2. **Slip: detection works, recovery doesn't.** The gripper trigger re-looks within 10 steps after
   99% of slips, but success barely moves (u:25 0.195 → 0.215; timetable 0.325 → 0.295). Even u:10
   (98% reaction) recovers only 40%. After a dropped cube the limit is the policy's ability to
   re-grasp, not when it looks.
3. **Late push: the one condition where state cues start to pay.** A fixed timetable stops looking
   densely after step 60, so it loses its advantage over uniform (0.51 vs u:15 0.515), and u:10 is far
   ahead. The image trigger and timetable+track gain about +5-6 points at similar or slightly higher
   cost, with CIs touching 0. Not yet conclusive; more seeds are running.
4. **Noise: frequent looking wins, triggers add ~nothing** (timetable+track/grip +0.015, CIs include 0).

Follow-up runs (same day):
- timetable + img (calibrated to 9.4): nominal 0.880 (9.6), slip 0.325 (12.0), late push 0.530 (12.1),
  noise 0.745 (10.3); all within ±0.03 of the timetable, CIs include 0.
- Late push pooled over 400 seeds (1000-1399; tags `_pilot` + `_pilotB`):

  | method | success | queries | vs timetable | vs u:15 |
  |---|---|---|---|---|
  | timetable | 0.490 | 10.8 | 0 | -0.055 [-0.118, +0.008] |
  | u:15 | 0.545 | 11.8 | +0.055 [-0.008, +0.118] | 0 |
  | u:25 + img | 0.537 | 10.5 | +0.048 [-0.010, +0.105] | -0.007 [-0.065, +0.050] |
  | timetable + img | 0.552 | 12.0 | +0.062 [+0.007, +0.120] | +0.007 [-0.052, +0.065] |
  | timetable + track | 0.570 | 12.5 | +0.080 [+0.030, +0.132] | +0.025 [-0.032, +0.082] |
  | u:10 | 0.670 | 16.4 | +0.180 [+0.128, +0.235] | +0.125 [+0.068, +0.180] |

  Adding a trigger to the timetable does beat the timetable after a late push (+6 to +8 points, CI
  excluding 0), but it spends 1.2-1.7 more queries, and uniform u:15 at a similar budget does just as
  well (differences +0.007 and +0.025, CIs include 0). The gain is from looking more often late, not
  from looking at the right moment.

**Go/no-go for test 1: not met on stack.** No free trigger beats the best fixed schedule at a matched
budget in any condition. The timetable wins nominally; uniform spacing ties the triggers after a late
push; nothing helps much after a slip (the policy can't recover); frequent looking wins under noise.

Interpretation so far. Detecting deviations is easy; what limits the payoff is (a) whether the policy
can recover from the new situation (it mostly can't after a slip), and (b) whether the deviation
happens when the timetable has already gone sparse (late push). State-based triggers are only worth
their cost in case (b), and there the cheapest general cue is image change.

## Plan after gate 4 (agreed 2026-11-15)

Conventions: eval seeds 1000-1199 (200/method; coffee_preparation 100; LIBERO the 50 official inits),
calibration seeds 2000-2059, new branch/training seeds 3000-3049 (split 3000-3024 train /
3025-3049 test). Matched budget = nominal mean queries within ±0.2 of the reference on calibration
seeds. All comparisons paired with 95% seed-bootstrap CIs.

- **Phase 0.** Collect phase-2 runs (coffee test 1); analyse; write test-1 coffee/square and gate-4
  (stage rule, test 2) into this file; re-test the square trigger hints on seeds 1200-1399.
- **Phase 1. Branch dataset v3** (closed-loop oracle with four branch kinds) on stack, square, coffee
  (stride 5, 50 inits), stack_three, LIBERO task7 (stride 10, 50), coffee_preparation (stride 20,
  30), base u:25, seeds 3000-3049, storing per branch point: policy features at u and at the last
  query, proprio, time since query, progress, privileged sim info (gripper-target distance, contact,
  subtask index), and the observation-sensitivity profile of the current chunk.
- **Phase 2. Ceilings.** (a) offline single-extra-look ceiling: oracle best point vs random vs
  stage-rule point vs each cue's top point; (b) privileged stage rule (dense when within D cm of the
  next target or in contact) on all 6 tasks. Gate A decides between learning a stage detector, a
  value head, or stopping on a task.
- **Phase 3. Observation sensitivity** (test-time cousin of gradient conflict): offline stratified
  AUROC for rescue + incremental value over time/stage. Gate B: ≥ 0.6 on ≥ 2 tasks → trigger runs;
  otherwise recorded negative.
- **Phase 4. Learned signals.** (a) stage detector imitating the privileged flag from policy features;
  (b) value-of-looking head trained on branch labels, in-task and cross-task (train stack/square/
  coffee, test stack_three/coffee_preparation/LIBERO). Gate C: beats the stage rule and uniform at
  matched budget on coffee_preparation or LIBERO → method paper; else analysis paper.
- **Phase 5.** Surprise trigger from a learned feature forward model.
- **Phase 6 (optional).** ACT retrained with stale-observation augmentation on stack; rerun nominal + slip.
- **Phase 7.** Update this file after every gate; final method × task × condition table.

### Gate 3c (cont.) and gate 4: coffee, square, stage rule, variable-timing tasks — 2026-11-15

Setup as in gate 3c. Per-task timetable f:10:25:T with T at the same fraction (~0.29) of max steps
(coffee T = 110, square T = 75), fixed a priori. Triggers calibrated on seeds 2000-2059 to the
timetable's nominal budget (u:25 + trigger) or +1 query (timetable + trigger). Perturbation
severities were chosen on seeds 1000-1049 so that u:10 still recovers a share and u:25 is clearly
lower: coffee slip:10:5 (mild) and noise:0.05; square slip:10:2 and noise:0.05. Coffee push was
dropped (moving the free coffee machine even 3 cm gives 0% success for every schedule — likely a
physics artefact of teleporting it); square has no pushable target (fixed peg).

New schedule, **stage rule g:10:25:12**: query every 10 steps while the policy commands the
gripper open (approach) and for 12 steps after each commanded close onset (grasp), every 25 while
holding. Uses only the policy's own commanded gripper, so it re-densifies after a missed grasp.
Step-window timetable w:10:25:<windows>: dense in median [approach start, grasp + 12] windows
measured on calibration rollouts (seeds 2000-2049).

Success (mean queries); Δ vs the task's timetable, 95% CI. 200 seeds per cell (coffee_preparation 100, LIBERO 50 inits).

**Stack** (stage rule added to gate 3c):

| | nominal | slip | late push | noise |
|---|---|---|---|---|
| timetable f:10:25:60 | 0.895 (8.4) | 0.325 (10.8) | 0.510 (10.7) | 0.715 (9.3) |
| stage rule | **0.930 (9.7)** +0.035 [+0.005, +0.070] | 0.290 (13.2) | **0.660 (12.5)** +0.150 [+0.080, +0.225] | **0.795 (11.1)** +0.080 [+0.025, +0.130] |
| u:15 | 0.840 (8.8) | 0.245 (12.7) | 0.515 (12.0) | 0.675 (10.1) |
| u:10 | 0.930 (11.9) | 0.395 (17.7) | 0.680 (16.3) | 0.800 (13.8) |

**Square** (timetable f:10:25:75):

| | nominal | slip:10:2 | noise:0.05 |
|---|---|---|---|
| timetable | 0.560 (12.5) | 0.530 (12.7) | 0.400 (13.3) |
| stage rule | 0.545 (16.0) | 0.525 (16.2) | 0.460 (16.8) |
| u:15 | 0.475 (14.3) | 0.505 (14.0) | 0.360 (15.1) |
| u:10 | 0.615 (19.3) | 0.655 (19.0) | 0.535 (20.3) |
| timetable + img | 0.610 (13.8) +0.050 [-0.010, +0.110] | 0.580 (13.9) | 0.465 (14.5) +0.065 [0.000, +0.130] |
| timetable + grip | 0.565 (13.3) | 0.600 (13.3) +0.070 [+0.020, +0.120] | 0.385 (14.6) |
| u:25 + {rand, track, grip, img} | 0.38 / 0.535 / 0.455 / 0.525 | 0.38 / 0.51 / 0.515 / 0.485 | 0.39 / 0.395 / 0.33 / 0.42 |

**Coffee** (timetable f:10:25:110):

| | nominal | slip:10:5 | noise:0.05 |
|---|---|---|---|
| timetable | 0.660 (17.4) | 0.600 (17.7) | 0.550 (18.2) |
| stage rule | 0.690 (22.4) | 0.660 (22.6) | 0.525 (24.1) |
| u:15 | **0.730 (17.6)** +0.070 [-0.020, +0.160] | **0.715 (18.1)** +0.115 [+0.035, +0.200] | 0.585 (19.7) |
| u:10 | 0.820 (24.6) | 0.795 (25.2) | 0.630 (28.4) |
| timetable + img | **0.775 (18.3)** +0.115 [+0.050, +0.185] | **0.715 (18.6)** +0.115 [+0.050, +0.180] | 0.600 (19.5) +0.050 [-0.020, +0.125] |
| timetable + grip / track | 0.660 / 0.640 | 0.625 / 0.590 | 0.560 / 0.550 |
| u:25 + {rand, track, grip, img} | 0.66 / 0.715 / 0.56 / 0.60 | 0.625 / 0.705 / 0.645 / 0.685 | 0.485 / 0.495 / 0.425 / 0.50 |

**Variable-timing tasks (test 2)**, nominal (three_piece_assembly dropped: 4% success at u:10):

| | stack_three | coffee_preparation | LIBERO task7 |
|---|---|---|---|
| u:25 | 0.160 (17.9) | 0.200 (42.9) | 0.50 (15.6) |
| u:15 | 0.285 (28.3) | 0.300 (66.7) | 0.70 (22.8) |
| u:10 | 0.490 (37.2) | 0.470 (92.6) | 0.60 (37.0) |
| step windows w | 0.375 (25.1) | 0.160 (69.4) | – |
| stage rule | **0.425 (29.7)** vs u:15 +0.140 [+0.055, +0.225] | 0.290 (90.3) | 0.46 (31.6) vs u:15 -0.24 [-0.40, -0.08] |

Timing variability of the screened tasks (successful u:10 episodes): second-grasp onset IQR
172-190 (stack_three) and 482-512 (coffee_preparation); first grasp IQR ≤ 25 steps everywhere.

Findings.
1. **The stage rule is the best schedule on pick-and-place tasks with one object at a time**: on
   stack it matches u:10 with ~20% fewer queries and beats the timetable after a late push (+15
   points) and under noise (+8); on stack_three it beats u:15 by +14 points at the same budget.
2. **It does not transfer**: about even on square, worse than u:15 on coffee (more queries, no
   gain), clearly worse on coffee_preparation and LIBERO task7, where the gripper is open for long
   non-approach stretches (drawer, moving between objects), so "gripper open" is not the right stage.
3. **A fixed step timetable is also task-specific**: on coffee, uniform u:15 beats the timetable at
   the same budget; the step-window timetable fails on coffee_preparation.
4. **Triggers**: the image-change trigger on top of the timetable gains on coffee (+11.5 nominal and
   under slip, CIs excluding 0) and is borderline on square (+5 to +6.5); but uniform u:15 at the
   same budget matches it on coffee. The gripper trigger is +7 [+2, +12] on square slip. Many
   comparisons were made; these need confirmation (phase 0 re-test on seeds 1200-1399).
5. Overall: *where* to put looks matters and a crude stage signal captures it on simple pick-and-place,
   but no hand-written rule works across tasks. That is the opening for a learned stage / value-of-
   looking signal (phases 2-4).

### Phase 0 re-test and phases 1-3 (offline) — 2026-11-15

**Re-test of the square trigger hints on fresh seeds 1200-1399: they do not replicate.**
Timetable + grip under slip: +0.070 [+0.020, +0.120] on 1000-1199 → -0.020 [-0.065, +0.020];
timetable + img under noise: +0.065 → +0.040 [-0.035, +0.115]; nominal +0.050 → +0.015. Treat
them as multiple-comparison noise. (Coffee re-test still running.)

**Branch dataset v3** (`benchmarks/closed_loop_v3.py`, `exp1/closed_loop_v3/<task>/`): seeds
3000-3049, base u:25, branches `query` vs `shift` (+ `restore`, `placebo` on stack). Two bugs
fixed before the full run: branches originally kept the old chunk for its full length instead of
the base k = 25 schedule (restore parity rose from 88% to 98% on the check set; 95% on the full stack
run), and LIBERO restore ran 5 settling steps and did not restore the env step counter (crash
"executing action in terminated episode"; fixed, parity 92.5% on a 3-episode check).

Per task: stack 1310 branch points (base success 0.46), square 1711 (0.40), coffee 2534 (0.42),
stack_three 1693 (0.22); LIBERO task7 and coffee_preparation running.

**Phase 2a, single-extra-look ceiling** (gain = query − shift success at the chosen point, mean per
episode, 95% CI over episodes; `exp1/closed_loop_v3/ceiling_v3.csv`):

| | stack | square | coffee | stack_three |
|---|---|---|---|---|
| oracle (best point per episode) | +0.84 | +0.92 | +1.00 | +0.76 |
| random point | +0.068 | +0.030 | +0.038 | +0.001 |
| stage-rule dense points | +0.108 | +0.025 | +0.015 | -0.005 |
| outside stage-dense points | +0.025 | +0.046 | +0.085 | +0.014 |
| privileged "near object / contact" points | +0.043 | +0.054 | +0.051 | +0.006 |

Chaos floor for the oracle (stack, same max-over-points on placebo − restore): +0.38. So the
oracle's real headroom over chance flips is large (≈ +0.46 per episode on stack), but neither the
stage flag nor privileged proximity finds it: their points gain about as much as random points
(stage beats random only on stack).

**Phase 3, observation sensitivity** (AUROC for rescue among shift-fail points; raw / within
progress bins; `cues_v3.csv`):

| cue | stack | square | coffee | stack_three |
|---|---|---|---|---|
| progress (early) | 0.82 | 0.79 | 0.85 | 0.82 |
| sens_img (next 25 actions) | 0.33 / 0.49 | 0.33 / 0.42 | 0.42 / 0.48 | 0.49 / 0.52 |
| sens_img_ratio | 0.35 / 0.46 | 0.47 / 0.49 | 0.59 / 0.50 | 0.56 / 0.56 |
| sens_qpos | 0.50 / 0.54 | 0.47 / 0.45 | 0.56 / 0.50 | 0.47 / 0.48 |
| disagreement | 0.35 / 0.53 | 0.30 / 0.44 | 0.32 / 0.52 | 0.41 / 0.45 |
| privileged distance | 0.43 / 0.56 | 0.59 / 0.51 | 0.74 / 0.57 | 0.62 / 0.61 |

**Gate B (sensitivity ≥ 0.6 within time on ≥ 2 tasks): not met.** The test-time cousin of gradient
conflict is at chance once episode progress is controlled. The conflict family is closed.

**Gate A (partial):** even privileged proximity/contact is weak within time (0.51-0.61). What
predicts a useful look is overwhelmingly *how early in the episode* it is; within a phase of the
episode no hand-made or privileged cue separates useful from useless looks.

### Phases 0-4 completed on all six tasks — 2026-11-15 (evening)

**Coffee re-test (seeds 1200-1399) replicates:** timetable + img +0.085 [+0.020, +0.150] nominal and
+0.085 [+0.020, +0.155] after slip, for ~+1.1 queries; uniform u:15 at a similar budget +0.035 / +0.025
(CIs include 0). First trigger result that survives replication; square's did not.

**Branch data complete:** coffee_preparation 1197 points (30 episodes, base success 0.30), LIBERO
task7 1533 points (50, 0.46). Both repeat the pattern: oracle +0.97 / +0.90, random +0.025 / +0.028,
stage-dense points +0.037 / +0.012, privileged-near +0.012 / +0.033; sensitivity within time
0.40 / 0.51 (ratio 0.47 / 0.56). **Gate B fails on all six tasks.**

**Phase 4b, learned value-of-looking head** (`benchmarks/learn_value_v3.py`; logistic regression;
train seeds first half / test second half, split by episode; label = rescue among shift-fail points;
`exp1/closed_loop_v3/value_head_v3.csv`). Test AUROC, raw / within progress bins:

| inputs | stack | square | coffee | stack_three | coffee_prep | task7 |
|---|---|---|---|---|---|---|
| time | 0.81 / 0.57 | 0.80 / 0.50 | 0.83 / 0.58 | 0.82 / 0.53 | 0.74 / 0.61 | 0.82 / 0.50 |
| time + stage + proprio | 0.85 / **0.66** | 0.80 / 0.52 | 0.84 / 0.60 | 0.84 / **0.64** | 0.71 / 0.55 | 0.83 / 0.54 |
| + policy features (PCA) | 0.82 / 0.59 | 0.81 / 0.57 | 0.84 / 0.61 | 0.80 / 0.54 | 0.70 / 0.54 | 0.82 / 0.51 |
| policy features only | 0.72 / 0.55 | 0.73 / 0.55 | 0.82 / 0.59 | 0.67 / 0.58 | 0.63 / 0.54 | 0.79 / 0.48 |

1. Almost all predictability is time in the episode (0.74-0.83 from time alone).
2. Stage + proprio add real within-time signal only on stack and stack_three (0.64-0.66), the two
   tasks where the stage rule worked in closed loop — consistent.
3. The policy's own visual features add nothing beyond time + stage on held-out episodes (and less
   than nothing where they overfit). Caveat: 45-163 positive training examples per task; a larger
   dataset could change this.

**Gate C (learned signal beats stage/time at matched budget on coffee_preparation or LIBERO): not met**
offline, so the closed-loop deployment of the learned head was not run.

Where the project stands: re-observation timing matters a lot and is predictable mainly from *time
and task stage*. A stage rule from the commanded gripper wins on single-object pick-and-place; a
fixed step timetable or u:15 is as good elsewhere; image-change on top of the timetable is the only
replicated trigger gain (coffee). Gradient conflict, its test-time sensitivity variant, uncertainty,
disagreement, tracking/gripper triggers, privileged proximity and a learned head on policy features
do not find useful looks beyond time + stage.

## Plan, round 3 (agreed 2026-11-16)
A. Learning curve for the learned head: +150 branch episodes on stack and coffee (seeds 3050-3199),
   train sizes 25/50/100/175 episodes, fixed test seeds 3025-3049, logistic + small MLP. Gate: features
   beat time+stage within time by ≥ 0.05 AUROC → closed-loop deployment; else "not data-limited at 4×".
B. Latency sweep: `--latency L` (new chunk arrives L steps after the query, old chunk continues, new
   chunk starts at index L); stack/coffee/square nominal, L ∈ {2, 5, 10}, u:5/10/15/25, timetable,
   stage rule, timetable+img; success vs queries and vs compute.
C. Privileged stage rule `p:10:25:D` in closed loop on all 6 tasks (D tuned on calibration seeds).
D. Surprise trigger: ridge forward model of policy features since the last query; trigger on residual.
E. Stale-observation augmentation retrain on stack; compare schedules nominal/slip/push.
F. Write-up: figures from saved artefacts only, paper/outline.md and paper/draft.md.

### Round 3 interim results — 2026-11-16 (running; final numbers to follow)
Infrastructure: the machine rebooted 2026-11-15 23:16 and wiped `/tmp`; stream scripts and logs now
live in `exp1/logs/stream_logs/`. Branch collection is resumable per episode. Surprise trigger had two
bugs fixed before any valid result (zero last-look feature; one-action offset).

**A, stack learning curve** (`benchmarks/learn_curve_v3.py`; test seeds 3025-3049, 456 points / 73
rescues; AUROC within progress bins, mean over 5 random training subsets):

| train eps | time | time+stage | +features (logreg) | features only | MLP |
|---|---|---|---|---|---|
| 25 | 0.56 | 0.65 | 0.62 | 0.57 | 0.59 |
| 50 | 0.57 | 0.66 | 0.65 | 0.61 | 0.64 |
| 100 | 0.56 | 0.66 | 0.65 | 0.63 | 0.65 |
| 175 | 0.56 | 0.67 | 0.63 | 0.63 | 0.64 |

Gate at 175: features − time+stage = −0.038 [−0.111, +0.040], MLP −0.026 [−0.093, +0.046]. **Fails
on stack.** Visual features alone improve with data (0.57 → 0.63) but only catch up with time+stage;
they add nothing on top. Coffee pending.

**B, latency, stack** (`benchmarks/analyze_latency.py`, `exp1/rollouts/latency_summary.csv`):
every schedule loses 8-10 points at L=2 and 60-70 at L=10 (u:25 loses less only because it starts
lower); u:5 is the most robust at L=2 (−2). Stage rule and timetable remain the cheapest per success
level at every L, but their margin does not grow with latency.

**C, privileged stage rule** (`p:10:25:D`, D tuned on calibration seeds), nominal, vs. gripper stage
rule at similar budget: stack −22.5 [−30, −15], stack_three −8.5 [−16.5, 0], square +7 [−1.5, +15.5],
coffee +10.5 [+2, +19], coffee_preparation +10 [−3, +23]. On coffee it matches u:10 (79.5 vs 82.0%)
with 20% fewer queries and beats the timetable by +13.5 [+6, +21]. Proximity is a good stage signal
exactly where the gripper signal is not, and vice versa. Many comparisons: needs replication.

**E, stale-observation retraining** (P=0.5, lag ≤ 20; early-stopped at step 16000 like the original):
closed-loop success collapses (u:10 93% → 47%, u:25 56% → 8.5%) although clean validation L1 is only
8% worse (0.390 vs 0.361). Loading path verified bit-identical for the original policy. Remaining
conditions running.

## Round 4 pre-registration: learned stage detector (written 2026-11-16, before any result)
Hypothesis: a stage-gated schedule (dense while "near or touching an object", sparse otherwise) with
the stage detected from the robot's own observations, and the stage signal chosen per task from
branch data, keeps the privileged rule's gains where the gripper rule fails, without losing where it
works.

1. Detector (offline, `benchmarks/stage_detector_v3.py`): label = min eef-object distance < D_task
   or contact, D_task = the calibrated privileged-rule D (stack, stack_three, LIBERO 3 cm; square,
   coffee, coffee_preparation 10 cm). Inputs: pooled policy image features at the branch point
   (`feat_u`, 512) + proprio. L2 logistic regression, C by 5-fold episode-grouped CV. Train on
   branch seeds 3000-3024 plus extra batches (>= 3050); test on 3025-3049 (coffee_preparation
   3000-3014 / 3015-3029). Threshold: predicted-positive rate on train = train prevalence.
   Check 1: held-out balanced accuracy >= 0.85, else the detector fails on that task.
2. Offline preview on test episodes: per-episode mean single-extra-look gain at dense vs sparse
   points for true-near, learned-near, gripper stage; contrast = dense − sparse (95% CI over
   episodes). Stop before closed loop if learned-near keeps < half of the true-near contrast on
   coffee, square and LIBERO.
3. Selection (fixed): per task choose between gripper stage and learned-near by the larger
   dense − sparse contrast on TRAINING episodes (learned-near from out-of-fold predictions).
   Expected: gripper on stack / stack_three, learned-near elsewhere.
4. Closed loop (after current runs): schedule 10 dense / 25 sparse; detector threshold tuned on
   seeds 2000-2059 to the privileged rule's mean queries (±0.2); parity check with the true flag
   reproduces `p:10:25:D`. Seeds 1000-1199 (coffee_preparation 100, LIBERO 50 inits), nominal +
   slip on stack/coffee/square.
5. Success: (i) chosen rule never worse than the gripper rule by more than 5 points (CI lower bound
   > −0.05) on any task; (ii) beats the closest-budget uniform schedule on >= 3 of 6 tasks with CI
   excluding 0; (iii) learned-near keeps >= half of the privileged rule's gain on coffee, square,
   LIBERO. All three → method claim, replicated on seeds 1200-1399 (MimicGen only).

### Round 4 steps 1-3 results (offline) — 2026-11-16
`benchmarks/stage_detector_v3.py` → `exp1/closed_loop_v3/stage_detector_v3.csv`; detectors saved to
`exp1/closed_loop_v3/<task>/stage_detector.npz`.

| task | train eps | AUROC | bal. acc (check ≥ 0.85) | test contrast dense−sparse: true-near / learned-near / gripper | selected (train contrast g / l) |
|---|---|---|---|---|---|
| stack | 175 | 0.92 | 0.84 ✗ | −0.045 / −0.039 / **+0.084** [+0.008, +0.165] | gripper (+0.10 / −0.10) |
| stack_three | 25 | 0.84 | 0.74 ✗ | +0.012 / +0.023 / +0.002 | learned-near (−0.04 / +0.02) |
| square | 25 | 0.89 | 0.81 ✗ | +0.054 / +0.052 / +0.017 | learned-near (−0.06 / −0.02) |
| coffee | 75 | 1.00 | 0.98 ✓ | +0.021 / +0.014 / −0.029 | learned-near (−0.05 / +0.04) |
| coffee_prep | 15 | 0.94 | 0.89 ✓ | −0.036 / −0.001 / +0.060 | learned-near (+0.01 / +0.03) |
| LIBERO task7 | 25 | 0.96 | 0.89 ✓ | +0.012 / +0.055 / −0.041 | learned-near (−0.04 / −0.00) |

1. The stage can be read from the policy's own image features: AUROC 0.84-1.00; check 1 passes on
   coffee, coffee_preparation and LIBERO, narrowly fails on stack (0.84) and square (0.81), fails on
   stack_three (0.74; only 25 training episodes).
2. Where the true-near flag carries signal (square, coffee), the learned flag reproduces it (keeps
   98% / 66% of the contrast). The stop rule (< half on coffee, square, LIBERO) is not triggered.
3. Caveat: the offline single-extra-look contrast is small and its CIs include 0 for every signal
   except the gripper flag on stack — even for the true-near flag on coffee and square, where the
   privileged rule won clearly in closed loop. The offline preview is a weak predictor of
   closed-loop schedule gains, so step 4 is the real test.
4. Selection picks gripper on stack (as expected) and learned-near everywhere else — including
   stack_three, where closed loop favoured the gripper rule (privileged rule −8.5 there). Kept as
   pre-registered; the closed-loop run will show whether that choice costs anything.

## Related work from other fields (collected 2026-11-16, to revisit)
Search strategy: abstract the problem (act on a plan from an old observation; refreshing costs compute /
latency; drift; some moments matter more), find fields with the same problem under another name,
start from foundational papers and follow citations, prefer papers with a solved optimal policy or a
surprising result, exclude same-field robot action-chunking work. Each paper was confirmed by web
search (authors, venue, year, abstract).

### Human motor control and vision science
1. Johansson, Westling, Bäckström, Flanagan, "Eye–Hand Coordination in Object Manipulation",
   J. Neuroscience 2001. People fixate almost only contact landmarks (grasp site, target, support
   surface), never the moving hand; gaze arrives before the hand and leaves at the contact event.
   → Our stage rule, in humans, but anticipatory: time looks to the *predicted* contact.
2. Johansson & Flanagan, "Coding and use of tactile signals from the fingertips in object
   manipulation tasks", Nature Reviews Neuroscience 2009. Manipulation = action phases separated by
   contact events; predicted vs. sensed outcomes compared at each event. → Verification checkpoints at
   phase boundaries; ACT's chunk already predicts when the gripper will close.
3. Ballard, Hayhoe & Pelz, "Memory Representations in Natural Tasks", J. Cognitive Neuroscience 1995.
   People keep little in memory and look again just before the information is needed. → Look just
   before use, not on a clock; cost model of stale plan (memory) vs. new look.
4. Sprague, Ballard & Robinson, "Modeling Embodied Visual Behaviors", ACM Trans. Applied Perception
   2007. Gaze goes to the sub-behaviour with the most expected reward to lose from growing
   uncertainty. → Look score = uncertainty growth × value sensitivity.
5. Gawthrop, Loram, Lakie & Gollee, "Intermittent control: a computational theory of human control",
   Biological Cybernetics 2011. Open-loop stretches restarted by event triggers with a refractory
   period; cheaper than continuous predictive control under delays. → Theory for action chunking and
   our latency results; minimum gap + prediction-based trigger.
6. Zacks, Speer, Swallow, Braver & Reynolds, "Event Perception: A Mind/Brain Perspective",
   Psychological Bulletin 2007. Event boundaries where short-term prediction error spikes; models
   updated only there. → Learned event boundary = stage boundary; links subtask labels and the
   surprise trigger.

### Human factors and aviation
7. Senders, "The Human Operator as a Monitor and Controller of Multidegree of Freedom Systems",
   IEEE Trans. Human Factors in Electronics 1964. Operators as sampled-data, single-channel
   controllers; check frequency tied to signal bandwidth and required precision. → Per-stage look
   interval from how fast the task-relevant state changes.
8. Wickens, Goh, Helleberg, Horrey & Talleur, "Attentional Models of Multitask Pilot Performance Using
   Advanced Display Technology", Human Factors 2003. Expected-value scanning model (SEEV family)
   explained 94% of variance in pilots' scanning. → Two interpretable factors per stage (expectancy,
   value) fittable from branch data.

### Control theory
9. Anta & Tabuada, "To Sample or Not to Sample: Self-Triggered Control for Nonlinear Systems",
   IEEE Trans. Automatic Control 2010. Controller computes its next sampling time from the current
   state; no monitoring in between. → ACT outputs a "valid until" horizon with each chunk.
10. Baumann, Zhu, Martius & Trimpe, "Deep Reinforcement Learning for Event-Triggered Control",
    IEEE CDC 2018. RL learns control and when to communicate, with a communication cost.
    → RL query policy on a frozen ACT with a per-look penalty; simulator restore makes it cheaper.
11. Solowjow & Trimpe, "Event-triggered learning", Automatica 2020. Compare actual trigger rate with
    the model-predicted rate; mismatch → relearn. → Detect perturbations from a change in trigger
    rate; switch to dense looking after slips/pushes.

### Networking and information systems
12. Sun, Uysal-Biyikoglu, Yates, Koksal & Shroff, "Update or Wait: How to Keep Your Data Fresh",
    IEEE Trans. Information Theory 2017. Updating immediately can be far from optimal; waiting is
    better when the staleness penalty grows fast or delays are random/correlated; optimal policy via
    a semi-Markov decision process. → Our latency sweep, formally; solve for the optimal policy from
    branch gain-vs-age curves.
13. Cho & Garcia-Molina, "Effective Page Refresh Policies for Web Crawlers", ACM Trans. Database
    Systems 2003. Uniform refresh beats change-proportional refresh; optimal policy deliberately
    neglects pages that change too fast. → Why uniform spacing is hard to beat; allocate looks by
    marginal gain, not by rate of change.

### Computer vision and ML systems
14. Xu, Fu, Yang & Lee, "Dynamic Video Segmentation Network", CVPR 2018. Small decision network
    predicts the quality of the cheap propagated result; recompute the key frame only when low.
    → Predict the stale plan's outcome quality, not feature change or plan disagreement.
15. Leviathan, Kalman & Matias, "Fast Inference from Transformers via Speculative Decoding",
    ICML 2023. Cheap drafts verified in parallel by the large model; 2-3× faster, identical outputs.
    → Latency: keep a query always in flight (pipelining), or verify the old chunk cheaply.
16. Campos, Jou, Giró-i-Nieto, Torres & Chang, "Skip RNN: Learning to Skip State Updates in Recurrent
    Neural Networks", ICLR 2018. Learned update/copy gate with an update-budget penalty.
    → Learned observation gate inside ACT (our forced stale augmentation hurt badly).

### AI decision theory and metareasoning
17. Harb, Bacon, Klissarov & Precup, "When Waiting Is Not an Option: Learning Options With a
    Deliberation Cost", AAAI 2018. Deliberation cost yields longer, interpretable options via a
    learned termination function. → Chunk = option; termination head with a per-look cost.
18. Hansen & Zilberstein, "Monitoring and control of anytime algorithms: A dynamic programming
    approach", Artificial Intelligence 2001. Non-myopic DP over when to monitor and stop, including
    monitoring cost. → Offline optimal per-stage look schedule from gain-vs-age curves; accounts for
    per-step trigger cost.

### Ecology and medicine
19. Charnov, "Optimal foraging, the marginal value theorem", Theoretical Population Biology 1976.
    Leave a patch when its gain rate drops to the environment's average. → Look again when the
    marginal value of the old chunk falls below the average value of a fresh one.
20. Yoon, Zame & van der Schaar, "Deep Sensing: Active Sensing using Multi-directional Recurrent
    Neural Networks", ICLR 2018. Decide what/when to measure from the value of a real vs. inferred
    measurement at a set cost. → Fix for the surprise trigger: score the inferred observation's
    effect on the action, not feature error.

### Candidate experiments derived from these (ranked by how directly testable)
1. Anticipatory contact looks (1-3): look a few steps before the gripper-close command predicted
   inside ACT's own chunk, and right after. No detector, no simulator state.
2. Optimal schedule from per-stage gain-vs-age curves in the branch data (7, 8, 12, 13, 18, 19);
   includes testing "don't spend looks where state changes too fast to keep fresh".
3. Pipelined / speculative queries under latency (12, 15): one query always in flight; does it
   recover the 8-10 points lost at L=2?
4. Action-space surprise trigger (20): score how much the inferred observation would change the action.
5. Learned gate / valid-until / termination heads inside the policy (9, 16, 17): needs retraining;
   only if 1-4 leave room.

### Round 5 offline checks — 2026-11-16 (`benchmarks/round5_offline.py` → `exp1/closed_loop_v3/round5_exp{1,2}.csv`)
**Exp 1, anticipatory contact looks** (time until ACT's current plan switches the gripper command):
rescue AUROC within progress bins 0.42-0.54 on all six tasks (stage flag 0.48-0.52 on this
protocol). Per-episode gain inside vs. outside a "switch predicted within W steps" window:
negative on stack (W=5: −0.041 [−0.076, −0.005]), positive only on stack_three (W=5: +0.063 [+0.010,
+0.123]), CIs include 0 elsewhere. 18 window × task tests, one positive: consistent with chance.
**Looking just before the plan's predicted grasp/release does not help offline; not taken to closed loop.**

**Exp 2, gain of one look vs. plan age, by gripper stage** (mean per-episode gain, 95% CI):
- stack: dense stage +0.10 → +0.18 as the plan ages 5 → 24 steps; sparse stage ≈ 0 (−0.004 to
  +0.036). Predicted allocation at the stage rule's budget = dense 10 / sparse 25-20, i.e. the
  current rule is on the predicted frontier.
- coffee: the gripper "sparse" stage gains more (+0.10 [+0.06, +0.14] at age 10-14) than the
  "dense" stage (≤ +0.06). Predicted allocation inverts the gripper rule (dense 25 / sparse 10),
  matching why the gripper rule loses on coffee. **Testable: inverted gripper rule on coffee.**
- square, coffee_preparation, LIBERO: gains grow with age in both stages; CIs wide, no clear stage
  preference. stack_three: all bins ≈ 0 (single-look gains too small at stride 10).
Caveat: single-look gains on a u:25 base, not a full schedule simulation.

**B, latency, coffee and square (partial):** same pattern as stack — at L=2 coffee loses 6-20 points
(u:5 −6, u:10 −9, timetable −18.5, u:15 −20), at L=5 29-53; square at L=5 −17 to −34, at L=10 −25 to
−48. Exception: the gripper stage rule on coffee loses only −3 [−11.5, +5.5] at L=2 (69.0 → 66.0%),
now above u:15 and the timetable at L=2. Single result; check when coffee L=5/10 land.

## Round 3-4 final results — 2026-11-17
Compute: local runs plus 3 RunPod pods (≈28 pod-hours, ≈$27; all pods deleted). Pod/local parity
FAILED (identical first actions, trajectories diverge after 12-22 steps; coffee success agreed on
17/20 seeds), so every pod comparison is self-contained: method and baselines on the same pod
(`summary.host` records the machine). Pod files: `*_r4.json`, `*_podref.json`, `*_gi.json`.

### A. Learning curve — gate fails on both tasks (not data-limited at 7× data)
Coffee AUROC within progress bins, mean of 5 subsets (stack table above): 25 eps time 0.57 /
time+stage 0.57 / +features 0.59 / features only 0.60 / MLP 0.60; 175 eps 0.58 / 0.62 / 0.62 / 0.61
/ 0.65. Gate at 175: MLP − time+stage +0.024 [−0.054, +0.100], logistic −0.004 [−0.065, +0.055].
`exp1/closed_loop_v3/learning_curve_v3.csv`, `learning_curve_gate_v3.csv`.

### B. Latency — complete (60 runs; `exp1/rollouts/latency_summary.csv`, `paper/figures/fig_latency`)
Every schedule on every task loses heavily: L=2 −2 to −20 points, L=5 −17 to −53, L=10 −25 to −70.
Looking more often (u:5) is the most robust at L=2. Stage rules keep their place on the frontier but
do not gain relative to uniform spacing; one exception, the gripper rule on coffee at L=2 (−3, n.s.).
The cost-of-looking argument for large models therefore cuts the other way from expected: delay
hurts sparse and smart schedules as much as dense ones.

### D. Surprise trigger — fails (0/20 comparisons better than the image trigger)
Paired vs. the image trigger at the same base schedule and condition (stack nominal/slip/push/noise,
coffee and square nominal/slip/noise): no cell with CI > 0; significantly worse in 5 (stack u:25
nominal −14, coffee timetable nominal −10.5 and slip −9.5, coffee u:25 slip −10, stack u:25 push
−8.5 at the CI edge). Not replicated, per plan. Caveat: coffee u:25+surp used 14.5 looks vs 17.5.

### Round 4 — learned stage detector in closed loop (pre-registered; `benchmarks/analyze_round4.py`,
`exp1/rollouts/round4_verdict.csv`). Chosen rule = gripper on stack, learned-near elsewhere.

| task | learned | gripper | privileged | u:10 | u:15 | chosen − gripper | chosen − nearest uniform |
|---|---|---|---|---|---|---|---|
| stack (chosen: gripper) | 71.0@11.5 | **92.5@9.9** | 73.0@11.4 | 93.5@11.8 | 83.0@8.9 | — | +9.5 [+4, +15] |
| stack_three | 39.0@31.0 | 45.0@29.8 | 39.0@30.1 | 49.0@37.4 | 40.0@26.7 | −6 [−15.5, +3] | −1 [−10, +8] |
| square | 61.5@15.4 | 54.5@16.0 | 58.5@15.9 | 64.5@19.0 | 57.5@13.5 | +7 [−2, +16] | +4 [−3.5, +11.5] |
| square slip | **66.5**@15.3 | 49.5@16.5 | 58.5@16.0 | 63.0@19.2 | 54.5@13.7 | **+17 [+8.5, +25.5]** | **+12 [+4.5, +19.5]** |
| coffee | 79.0@20.0 | 72.5@21.5 | 80.0@19.8 | 81.0@24.9 | 73.5@17.6 | +6.5 [−1, +14] | +5.5 [−2, +13.5] |
| coffee slip | 75.5@20.6 | 69.0@22.1 | 76.5@20.4 | 79.5@25.3 | 69.5@18.2 | +6.5 [−1.5, +14.5] | +6 [−2, +14] |
| coffee_preparation (n=100) | **39.0@64.0** | 27.0@90.0 | 35.0@63.5 | 40.0@96.0 | 19.0@70.5 | +12 [0, +24] | **+20 [+8, +32]** |
| LIBERO task7 (n=50) | 62.0@29.8 | not run | 62.0@24.5 | — | 62.0@24.3 | — | 0 [−20, +20] |

(success % @ mean looks; stack slip: chosen gripper 29.0 vs u:15 26.5, +2.5 [−5, +10].)

Pre-registered verdict: (i) never > 5 points worse than the gripper rule — **fails** (stack_three,
CI lower bound −15.5; LIBERO untestable, gripper baseline not run on the pod); (ii) beats the nearest
uniform on ≥ 3 of 6 tasks — **fails** (2: stack via the gripper rule, coffee_preparation);
(iii) keeps ≥ half of the privileged gain — **met** (square 1.75, coffee 0.87; LIBERO privileged
gain over gripper not measurable). **Method claim not supported as pre-registered.**
Caveat: "nearest uniform" is usually u:15 with 1-2 fewer looks; u:10 has 3-5 more looks and similar
or higher success, so neither is exactly budget-matched.

What it does show: the learned near/contact detector, which uses only the policy's own image
features and proprioception, reproduces (or beats) the privileged distance rule on square, coffee
and coffee_preparation, and beats the gripper rule there (significant on square under slip, +17;
coffee_preparation +12 at the CI edge). It loses on the two stacking tasks, where the gripper rule
remains best; the offline selection step picked wrongly on stack_three.

### Inverted gripper rule on coffee (`gi:8:25:12`, exp-2 prediction)
76.5@18.4 nominal, 73.5@19.0 slip: vs gripper +4 [−4.5, +12.5] / +4.5 [−4, +13.5], vs privileged
−3.5 / −3, vs u:15 +3 / +4 — all CIs include 0. Direction matches the offline prediction; not
significant.

### Where this leaves the project
1. Re-observation timing is predicted by time and task stage; no per-moment signal (gradient
   conflict, sensitivity, uncertainty, disagreement, tracking, gripper mismatch, image change except
   coffee, surprise, learned visual value head even at 7× data) adds to that.
2. The right stage signal is task-dependent: gripper command for stacking; object proximity/contact
   (learnable from the policy's own features) for coffee, square, coffee_preparation. Even choosing
   the better of the two per task in hindsight, a significant win over the nearest uniform schedule
   holds only on stack, coffee_preparation and square under slip; and the pre-registered offline
   selector chose wrongly on stack_three.
3. Inference latency hurts every schedule; it does not favour sparse/smart schedules.
4. Stale-observation retraining (naive augmentation) collapses performance.
Next decision: whether to (a) pursue a better stage-signal selector (closed-loop selection on the
tuning seeds instead of the offline contrast) and replicate on seeds 1200-1399, or (b) write up the
analysis paper with the learned-stage rule as the constructive result on non-stacking tasks.

## Round 6 directions: general models of "where looking matters" (proposed 2026-11-17, not started)
Constraints from rounds 1-5: (1) demos contain no drift, so pure imitation sees almost no cost of a
stale observation; (2) stages are learnable (detector AUROC 0.84-1.00) but per-moment look value is
not (value head ≈ chance within time, even at 7× data); (3) each task has its own ACT, so its image
features are task-specific; (4) the useful boundary is not "contact" itself but the stretch where
small errors cause failure (grasping on stack, pod insertion on coffee).

### G. Post-hoc boundary models (no policy retraining)
- **G1. Demo-precision profile.** Where demos converge (low variance of the end-effector pose in the
  target object's frame) precision matters → look densely there. Uses only demos; would reproduce
  gripper-like timing on stack and proximity-like timing on coffee if right. Runtime needs a
  per-task stage/phase classifier mapping the observation to the demo phase.
  *Offline test (CPU, existing data):* variance profile per task from the demo hdf5 states; does it
  predict the dense-vs-sparse gain contrast and within-time rescue AUROC on the branch data for all 6
  tasks?
- **G2. One shared precision/stage detector on a frozen pretrained vision encoder.** Labels from G1 or
  near/contact; train on 5 tasks, test on the held-out 6th. Needs images re-rendered from stored
  branch states (or saved during new runs).
- **G3. Event segmentation by prediction-error spikes.** Boundary where a forward model's error
  spikes (Zacks et al.). Lowest priority: likely tracks motion changes, like gradient conflict.

### T. Models that learn the boundaries during ACT training
- **T1. Precision head.** ACT predicts a mean and variance per chunk action (Gaussian likelihood
  instead of L1); low predicted variance = precision stretch = look densely. Demos only; the trained
  version of G1. Differs from the failed CVAE-spread cue (latent sampling spread vs. learned per-step
  demo spread). *Offline gate:* predicted variance separates high- and low-gain stretches in branch
  data on all 6 tasks. Cost: small loss/head change, ~1-2 h retraining per task.
- **T2. Auxiliary stage heads inside ACT.** Extra outputs for near/contact (sim labels), MimicGen
  subtask, and the G1 precision score; multi-task over all 6 tasks gives one model and a held-out-task
  test. Cost: multi-task ACT training, several GPU-hours on a pod.
- **T3. Self-segmenting phases.** Discrete phase latent + termination head (CompILE / options with a
  deliberation cost); look at phase boundaries with a per-phase interval. Demos only. Risk: boundaries
  follow motion changes; combine with T1 to decide which phases are dense. Cost: high.
- **T4. Learned observation gate trained on data with drift.** Per-step gate chooses fresh vs. reused
  image with a per-look penalty (Skip-RNN style). Unlike the failed random stale-image training, the
  model picks where staleness is safe. Needs drift in the data: noise-injected demo replays
  (DART-style corrective labels) or on-policy rollouts. Cost: data generation on pods + retraining.
- **T5. RL look policy on a frozen ACT.** Small head decides when to look; reward = success − cost
  per look (deep-RL event-triggered control); inputs from T1/T2 heads + time; sim restore lets
  training start mid-episode. Cost: pod-days.

### Order
1. G1 offline check (free) → if positive, T1 retrain on 2-3 tasks → offline gate → closed loop on pods
   at the gripper-rule budget vs. gripper rule, learned detector, nearest uniform.
2. T2 multi-task with held-out-task test (the generalization question).
3. T4 / T5 only if 1-2 leave a gap; T3 only as an add-on to T1; G2/G3 as cheaper generalization
   checks if T2 is too costly.

### Round 6 pre-registration (written 2026-11-17, before any result)
**M1, closed-loop selection + replication.** Per MimicGen task, run the gripper rule g:10:25:12 and
the learned-detector rule l:10:25:<r4 thr> on tuning seeds 2000-2059 (nominal); choose the higher
success (tie → gripper). Replicate on new seeds 1200-1399 (coffee_preparation 1200-1299), nominal +
slip (stack/coffee slip:10:5, square slip:10:2): chosen, gripper, learned, u:10, u:15, all on the
same pod. LIBERO task7 (50 inits only, no replication possible): g, l, u:15, u:25, p on one pod.
Success = the round-4 criteria (i)-(ii) on the replication seeds with the closed-loop-selected rule.
**M2.** coffee gi:8:25:12 vs. gripper on seeds 1200-1399 nominal + slip, same pod as M1 coffee.
**G1.** Demo-precision profile vs. branch gains: see `benchmarks/demo_precision.py` docstring.
**P1.** Pipelined queries under latency: queries at schedule times even while another is pending;
each chunk activates at its query time + L; the newest activated chunk is used from index
(steps − query time). Compared on the same machine and seeds with the non-pipelined latency runs.
**T1.** ACT with a Laplace scale head (NLL in place of L1); schedule dense where the predicted scale
of the next 10 actions is low, budget-matched to the gripper rule; compared with the same policy
under the gripper rule and uniform schedules.

### Round 6 results

**G1, demo-precision profile: fails, 0/5 tasks, with the reverse sign** (`benchmarks/demo_object_poses.py`
extracts end-effector and object poses from 200 demos per task by restoring the stored sim states;
`benchmarks/demo_precision.py`; `exp1/closed_loop_v3/demo_precision.csv`). The profiles look sensible:
across-demo spread collapses at grasp approach (frame switches to the target cube at the end of the
stack carry segment; to the pod/machine on coffee) and at placement. But looking helps *less* there.
Per-episode gain contrast, high-precision minus low-precision points, at the gripper rule's dense share:

| task | precision | gripper | near |
|---|---|---|---|
| stack | −0.073 [−0.106, −0.040] | +0.100 [+0.066, +0.132] | −0.097 [−0.137, −0.058] |
| stack_three | −0.066 [−0.115, −0.017] | −0.019 [−0.053, +0.013] | +0.032 [−0.012, +0.077] |
| square | −0.038 [−0.116, +0.040] | −0.021 [−0.084, +0.043] | +0.021 [−0.057, +0.094] |
| coffee | −0.045 [−0.072, −0.018] | −0.034 [−0.059, −0.011] | +0.029 [+0.006, +0.052] |
| coffee_preparation | −0.070 [−0.163, +0.021] | +0.032 [−0.044, +0.111] | −0.008 [−0.062, +0.048] |

Within-progress AUROC 0.43–0.49. Post-hoc check: masking the shared start pose (segment 0, first 2
bins) leaves it unchanged (stack −0.090, stack_three −0.094, coffee −0.036). Reading: where the demos
converge, ACT's open-loop plan is already accurate (it learned that stretch well), so a fresh look adds
little. The gain sits where the demos *spread*, i.e. where the policy must commit to one of many ways
of moving and drift accumulates. "Look where precision is needed" is therefore wrong for ACT; if
anything, "look where the demos disagree". T1 is kept as pre-registered, plus an inverted arm
(dense where the predicted scale is high) that is **exploratory, added after G1**.

**M1, closed-loop selection + replication: fails criteria (i) and (ii)** (pods, self-contained;
`exp1/rollouts/round6/<task>/`, `exp1/rollouts/round6_verdict.csv`, `benchmarks/analyze_round6.py`).
Tuning choice (seeds 2000-2059): stack g (0.90 vs 0.65), stack_three g (0.60 vs 0.43; fixes the round-4
mistake), square l (0.60 vs 0.48), coffee l (0.68 vs 0.65), coffee_preparation l (0.28 vs 0.18).
Replication, seeds 1200-1399 (prep 1200-1299, task7 50 inits), nominal, success @ mean queries:

| task | g | l | u:10 | u:15 | chosen − g | chosen − nearest uniform (u:15) |
|---|---|---|---|---|---|---|
| stack | .920@9.9 | .720@11.5 | .945@11.7 | .905@8.4 | (g) | +0.015 [−0.035, +0.065] |
| stack_three | .470@29.3 | .425@30.7 | .485@37.9 | .300@28.1 | (g) | **+0.170 [+0.090, +0.255]** |
| square | .610@15.1 | .535@16.2 | .610@19.4 | .585@13.4 | −0.075 [−0.160, +0.010] | −0.050 [−0.125, +0.025] |
| coffee | .685@22.3 | .775@20.2 | .850@24.2 | .715@17.8 | **+0.090 [+0.015, +0.160]** | +0.060 [−0.010, +0.135] |
| coffee_prep | .230@92.5 | .360@62.9 | .440@93.5 | .280@67.8 | +0.130 [0.000, +0.260] | +0.080 [−0.050, +0.210] |
| task7 | .460@31.6 | .580@32.2 | — | .480@26.3 | +0.120 [−0.060, +0.300] | +0.100 [−0.060, +0.260] |

(task7 also: u:25 .420@15.9, privileged p .520@27.6.) (i) fails on square (the detector was chosen on
60 tuning scenes, and on the new scenes it is 7.5 points worse than the gripper rule) and, marginally, on task7's CI.
(ii) passes only on stack_three. Pattern: closed-loop selection fixes stack_three but
flips on square, i.e. 60 tuning scenes cannot reliably choose between rules ~5-10 points apart. The
best rule per task gives at most modest savings over even spacing at the same budget; u:10 has the
highest success on coffee and coffee_preparation at ~20-50% more queries.
Slip-condition files are in the same folders (not yet in the verdict table).

**M2, inverted gripper on coffee:** gi .710@19.3 vs g .685@22.3, +0.025 [−0.065, +0.120]: not
significant, as in round 4, but with ~3 fewer queries.

**P1, pipelined queries: no effect unless the delay exceeds the look interval**
(`exp1/rollouts/mimicgen/p1_summary.csv`, `benchmarks/analyze_p1.py`; a first version re-queried every step
while a query was pending. It was caught in review, its outputs were kept in `_pipe_buggy/`, then it was fixed and rerun). For L ≤ K,
pipelined = non-pipelined exactly (the previous query has arrived before the next is due). Only u:5 at
L=10 differs: success +0.085 [+0.02, +0.155] stack, +0.02 coffee, +0.06 square, but at ~2× the
queries (+17/+36/+23). Pipelining buys a little success with many more queries; it does not save queries.
Latency remains unsolved.

**T1, Laplace precision head: inconclusive, because the head damages the policy.** Predicted scale
correlates with the gripper-close flag on validation demos (stack 0.39, coffee 0.24, square 0.34).
But Laplace-ACT u:10 vs original u:10: stack 0.735 vs 0.93, coffee 0.785 vs 0.82, square 0.26 vs
0.615. Within the Laplace policy (nominal): stack s .525@12.1, si .635@13.5, g .675@13.1; square s
.105, si .225, g .155 (@~21.3); coffee calibration degenerated (s, si and u:10 all became always-10).
The exploratory inverted arm beats the pre-registered one on stack and square, consistent with G1, but
on a degraded policy. A fair T1 needs the scale head trained without changing the mean loss (e.g.
L1 for the mean + a detached NLL for the scale, or a post-hoc scale head on the frozen original ACT).

**Round 6 cost:** 3 pods, ≈ $23 (A100 ~$13.7, 5090 ~$7.1 on OSMesa, 5080 ~$2.0), all deleted.

**Round 6 bottom line.** No generalized boundary method emerged. Demo precision points the wrong way
(G1); the closed-loop choice of stage signal does not replicate cleanly (M1); pipelining does not cut
queries (P1); the precision head as trained hurts ACT (T1). The robust findings stand: fresh looks matter
closed-loop, their value is set by stage and time, and a task-appropriate stage rule saves a modest
number of queries on some tasks. Open, cheap next steps: T1 with a post-hoc or detached scale head (tests
"look where the demos disagree" without hurting the policy); larger tuning sets for M1 (e.g. 200
scenes); G1 inverted as a demo-only rule ("dense where demos spread"), tested closed-loop against g/l.

### Round 7 pre-registration (written 2026-11-17, before any result): "look where the demos disagree"
**T1b, post-hoc scale head.** The original ACT checkpoints are frozen; only a new linear log-scale head
(on the decoder output, clamped [−7, 3]) is trained, with Laplace NLL on |a − â|, where â is the
*inference-mode* prediction (prior latent z = 0, as at run time). Mean actions are unchanged, which is
verified by u:10 being bit-identical to the original policy on 8 seeds. Schedules si:10:25:q (dense
where the predicted scale is high) and, as control, s:10:25:q.
**G1i, demo-spread rule.** dp:10:25: the round-6 G1 profile (segment = gripper-command switches so
far; position = time since switch / median demo segment length; 10 bins); dense where the demo spread
is high (precision score < threshold). It uses only demos; no policy change.
**Protocol.** All 5 MimicGen tasks. q/threshold calibrated on seeds 2000-2059 to match the gripper rule's
mean queries (±0.5). Evaluated on seeds 1200-1399 (coffee_preparation 1200-1299), nominal, together with
g:10:25:12, l:10:25:<r4 thr>, u:10, u:15, all on the same pod.
**Pass, per rule (si and dp separately):** (a) paired success CI vs the nearest-budget uniform excludes 0
(positive) on ≥ 3/5 tasks, and (b) the point estimate is never more than 5 points below the gripper rule.

### Round 7 results: both rules fail
(`exp1/rollouts/round7_verdict.csv`, `benchmarks/analyze_round7.py`; 3 RTX 5080 pods with EGL, ≈ $7, deleted.)
T1b check: the post-hoc scale head leaves the policy unchanged (per-seed max action diff 0.0 on 8 seeds × 5
tasks). Predicted scale vs gripper-close flag on validation demos: stack 0.45, coffee 0.40, stack_three
0.27, coffee_preparation 0.18, square 0.15. Success @ mean queries, seeds 1200-1399 (prep 1200-1299):

| task | g | l | u:10 | u:15 | dp (G1i) | si (T1b) | s |
|---|---|---|---|---|---|---|---|
| stack | .885@10.0 | .715@11.5 | .930@11.8 | .895@8.4 | .910@10.1 | .850@10.4 | .680@10.7 |
| stack_three | .445@29.7 | .380@31.1 | .470@37.9 | .350@27.8 | .425@27.4 | .255@28.9 | .290@28.9 |
| square | .595@15.2 | .570@16.0 | .615@19.4 | .575@13.5 | .570@18.0 | .530@14.2 | .540@18.8 |
| coffee | .725@21.8 | .715@20.9 | .850@24.5 | .725@17.7 | .795@21.6 | .735@19.1 | .835@24.3 |
| coffee_prep | .290@89.5 | .400@64.2 | .460@93.8 | .240@69.0 | .420@95.2 | .480@92.5 | .450@93.5 |

- **dp, demo-spread rule: fails (a)** (0/5 vs the nearest uniform: stack +0.015 [−0.040, +0.075], stack_three
  +0.075 [−0.010, +0.160], square −0.045, coffee −0.055 [−0.120, +0.010], prep −0.040), **passes (b)**
  (never more than 5 points below g; coffee +0.070, prep +0.130 above g). Of everything tested, it is the
  best demo-only rule, and it uses no labels, but it does not beat even spacing.
- **si, high-scale-dense: fails (a) and (b)** (0/5; stack_three −0.190 [−0.270, −0.105] vs g).
  s (control) is worse still on the stacking tasks.
- **Caveat:** 12/15 calibrations were flagged degenerate (q/threshold hit the end of the bracket, so the
  budget is not matched to g). All three si/s calibrations on stack, stack_three, square and coffee are
  affected, plus dp on stack_three, square and prep. The comparison to the nearest-budget uniform still
  holds; the comparison to g at equal budget is approximate there.
- u:10 again has the highest success on 4/5 tasks; its extra queries buy more than any rule's placement does.

**Bottom line after round 7.** The two remaining "look where the demos disagree" candidates do not beat
even spacing at the same budget. Across rounds 4-7, every adaptive rule (gripper, learned detector,
privileged distance, demo spread, predicted scale) lands within a few points of the nearest-budget uniform
schedule, except one significant task-specific win each (stack_three for g; earlier square-slip for
l). The general conclusion: for ACT, how *often* you look matters much more than *when*; the timing
information that exists (stage/time) is worth at most a few points and is task-specific.

**Why no general rule exists here (interpretation, not a tested result).**
- ACT's errors seem to build up fairly evenly through an episode, rather than at a few points you could
  predict.
- The benefit of a fresh look also grows steadily with how old the current plan is.
- When value is spread out like that and keeps rising with staleness, evenly spaced looks are close to the
  best schedule. Shifting looks around can only gain a little.

### Round 8 pre-registration (written 2026-11-18, before any result): internals set the rate, not the moment
Rationale: at decision time the policy has not seen what changed since its last look, so its internals
can only encode how fast its plan goes stale (stage/time). These tests use internals for rate, cost
and robustness instead of a "look now" trigger. Tasks stack, coffee, square unless stated; evaluation on
seeds 1200-1399, every comparison on the same pod.
- **O1, learned interval policy.** At each query, K = 5 + 20·sigmoid(w·x) (rounded), where x = [8 PCA
  dims of ACT's image features (PCA fit on tuning rollouts), time fraction, gripper command, 1].
  w is found by CEM (population 8, 4 iterations, elite 2, common seeds 2000-2029); the objective is
  success − λ·queries, with λ = the slope of the task's uniform frontier between u:10 and u:25 on the same seeds.
  Control: the same CEM with x = [time fraction, gripper command, 1] (no features). Pass: the feature
  policy beats the uniform frontier interpolated at its query count (paired CI vs nearest uniform > 0)
  on ≥ 2/3 tasks, AND beats the no-feature control by ≥ 3 points at similar budget on ≥ 2/3.
- **O2, conflict sets the rate (offline).** Does each task's gradient-conflict profile (from training)
  predict its best look interval? Measured against the closed-loop marginal value of going from u:25 to u:10.
  Descriptive only (n tasks ≤ 6).
- **O3, cheap looks.** c:25:5: a full query every 25 steps; in between, a cheap re-query every 5 steps that
  reuses the cached image-backbone features from the last full look, with the current proprioception.
  Measure GPU time per full vs cheap query (batch 1). Pass: c:25:5 success ≥ u:10 (within 3 points) at
  ≤ 50% of u:10's compute per episode.
- **O4, on-policy chunk training (DAgger-lite, stack, then coffee if time).** From states visited under u:25
  (seeds 3000-3099), at each look, restore the state and run the policy at u:5 for 50 steps; record those
  actions as the label chunk. Fine-tune ACT on 50% demos + 50% these samples (5k steps). Pass:
  u:25 success +10 points or more vs the original (CI > 0), and u:10 within 3 points.
- **O5, base rate + event trigger.** u:15 + img trigger (min gap 5), threshold calibrated on 2000-2059 so
  queries ≈ u:10's. Pass: ≥ u:10 success at ≤ its queries on ≥ 2/3 tasks, or ≥ u:15 + 5 points.

### Round 8 results
**O2, conflict → look rate: negative.** Conflict stats from the training probes (50 demos per task), against
the closed-loop value of looking more often (u:10 − u:15 success, averaged over the round-6 and round-7 pod
runs): stack +0.038, square +0.033, coffee +0.130, stack_three +0.153, coffee_preparation +0.190.
Median first-peak K (stack 7, stack_three 7, square 5, coffee 4, prep 5) vs Δsuccess: Spearman 0.00;
vs Δsuccess per extra query −0.11. Mean conflict: 0.30 / 0.20. Smoothed-peak position: 0.90 (p = 0.04)
vs Δsuccess, but 0.10 per query, and demo length gives the same 0.90 ranking, so it is episode length,
not conflict. With 5 tasks and 6 tests, nothing here supports conflict as a rate setter.
