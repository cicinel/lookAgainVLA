# When should a chunked policy look again? (working outline)

Status: outline only. Every number in the draft must be read from the listed artefact; open
experiments are marked [pending].

## 1. Introduction
- Action chunking (ACT, π0, VLAs) executes k actions open-loop; k trades reactivity for cost.
- Many recent methods pick "when to replan" from a per-step signal (entropy, attention, disagreement,
  learned heads). They are usually scored offline or against phase labels, rarely against the
  closed-loop value of looking again at matched query budget.
- Contributions:
  1. A closed-loop branch oracle that measures, from states a policy actually reaches, whether a
     fresh look changes the outcome; validated restore fidelity and a chance-flip control.
  2. Evidence that the value of looking again is large but concentrated in time and task stage.
  3. A controlled comparison of ~10 triggers/schedules at matched budget, nominal and perturbed, on
     6 tasks, with replication on fresh seeds.
  4. Negative results: gradient conflict, its test-time sensitivity variant, uncertainty,
     disagreement, tracking/gripper triggers, privileged proximity, and a learned head on policy
     features do not predict useful looks beyond time and stage.
  5. A simple stage rule from the policy's own gripper command that wins on single-object
     pick-and-place, and its failure modes.

## 2. Setup
- ACT policies on MimicGen (stack, square, coffee, stack_three, coffee_preparation) and LIBERO-10
  task7; evaluation harness, fresh scenes, seed sets, paired bootstrap CIs.
  Artefacts: FINDINGS.md, RESEARCH_DIRECTION.md gate 1; exp1/rollouts/*/exec_*.json.

## 3. Case study: gradient conflict across the horizon
- Probe, null/repeatability, confound regression, peak picking; it re-encodes motion and needs
  ground-truth actions. Artefacts: FINDINGS.md; exp1/nulls_*.csv, confound and peaks CSVs.

## 4. Measuring when looking again helps
- Offline (teacher-forced) oracle is near zero because demos do not drift (gate 2; exp1/oracle_*.csv).
- Closed-loop branch oracle: query vs shift, restore and placebo controls; restore parity 95%
  (stack v3). Artefacts: exp1/closed_loop/*, exp1/closed_loop_v3/*.
- Findings: re-query beats shift by +4.5-5.8 points per branch point; benefit concentrated early
  (gate 3a); single-extra-look oracle headroom ≈ +0.46/episode over the chance-flip oracle (phase 2a).

## 5. Fixed schedules
- Uniform k sweep (gate 1), front-loaded timetable (gate 3b), step-window timetable (gate 4).
- Latency sweep [pending: round 3 B].

## 6. Triggers and stage rules at matched budget
- Perturbations (slip, late push, noise) and calibration protocol (gate 3c).
- Table: method × task × condition (gates 3c, 4; exp1/rollouts/*/sched_*_pilot*.json).
- Replication on seeds 1200-1399 (square hints vanish; coffee image trigger replicates).
- Detection vs recovery: slip detection 99%, success unchanged.
- Privileged stage rule [pending: round 3 C].
- Surprise trigger [pending: round 3 D].

## 7. What predicts a useful look?
- Cue AUROCs raw vs within progress bins (gate 3a, phase 3; cues_v3.csv).
- Learned head: time vs time+stage vs policy features; learning curve [pending: round 3 A].

## 8. Does robustness to stale observations change the picture? [pending: round 3 E]

## 9. Limitations
- ACT only; simulation only; restore not bit-exact (parity 92-98%); many comparisons (replication
  used for the trigger claims); 50-200 seeds per cell.

## 10. Conclusion
- When to look again is mostly *when in the task*; per-step signals, including learned ones from
  policy features, add little; recommend stage-aware schedules and closed-loop, budget-matched
  evaluation for future trigger methods.

## Figures (to build with paper/make_figures.py from saved artefacts only)
1. Success vs k per task (gate 1).
2. Branch gain vs episode progress, with placebo (gate 3a / v3).
3. Matched-budget comparison bars per task × condition (gates 3c, 4).
4. Ceiling: oracle vs random vs stage vs privileged vs cue placement (phase 2a).
5. Cue AUROC raw vs within-time (phases 3-4); learning curve (A).
6. Latency frontier (B).
