# Pre-registration: open-weight GPU runs A-1 to A-4

Written 2026-11-27, **before** any of the new data or outputs exist.

**Do not edit after the runs start.** Write any deviation in the "Deviations" section at the end, with a date.

**Setup, shared by all runs:**
- A100 GPUs on a SLURM cluster, bf16, HF backend, greedy decoding, the same prompts and parser as the paper (`rendequiv_infer.py`).
- Correctness and REA use the paper's 5% rule.
- Pie value-read questions are excluded everywhere.
- Bootstrap = paired, instance-level, 1000 resamples.
- "Within type" = the size-weighted mean of per-question-type AUROCs, skipping types where every answer is right or every answer is wrong.

## A-1: text-over-table cross-check (claim: §3, ECS suits deployers who hold the data)

**Data and runs:**
- Seeds 0–2 (Qwen2.5-VL-7B) and 0–4 (Qwen2.5-VL-3B), all instances.
- The model gets the question with the chart's data as a CSV table instead of the image. Same answer-format instructions.

**Signal:** `agree_table` = 1 if the table answer matches the model's chart base answer (5% / exact label), else 0.
An unparseable table answer counts as disagreement.

**Primary test** (Qwen2.5-VL-7B): within-type AUROC of `agree_table` minus that of ECS, with a 95% CI.

**Secondary:**
- table-answer accuracy;
- pooled AUROC;
- IBEM detection at matched FPR 5% and 15%;
- min(REA, agree_table) vs min(REA, ECS);
- the same analyses on Qwen2.5-VL-3B.

**Decision:**
- **CI above 0 for the table check:** §3 must say that, where the data can be given to the model as text, this cross-check beats ECS. ECS's role narrows to settings where only the rendering can be checked.
- **CI includes 0:** state the two as comparable alternatives.
- **CI below 0:** report that ECS beats it.
- **Table answers ≥ 95% correct, regardless of the above:** state that a deployer holding the data could simply answer from the table.

## A-2: power for numeric edits vs the identity edit (claim: §6 and abstract)

**Data:**
- New data seeds 5–28 (24 seeds), from the unchanged generator.
- Only value-read and arithmetic questions are kept and rendered.
- Full pipeline (base + 7 restylings + edits) on Qwen2.5-VL-7B.

**Population:** invariance-blind errors (wrong, REA ≥ 0.75) on these numeric questions that carry zoom and at least one numeric edit.
- On difference questions the offset is an identity edit, so only scale counts there, as in the paper.

**Primary (confirmatory) test:**
- New seeds only.
- One-sided exact sign test that the per-instance share of numeric edits firing exceeds the zoom residual, ignoring ties.
- α = 0.05. No optional stopping: all 24 seeds are analyzed once.

**Secondary:**
- McNemar tests: scale vs zoom and offset vs zoom;
- the same test pooled with seeds 0–2;
- Qwen2.5-VL-3B and InternVL2-8B, if run.

**Decision:**
- **p < 0.05:** the paper may say that numeric edits fire more often than the identity edit on the same errors (primary model), with this p-value.
- **p ≥ 0.05 with ≥ 177 instances:** say that the identity-edit part of the prediction was not confirmed at adequate power.
- **Fewer than 177 instances:** say that it remains underpowered.

## A-3: larger offset (claims: the §4 margin argument; §6 "the margin effect does not explain it")

**Edit:**
- Δ_big is the mean of all plotted values of the chart, rounded to 1 decimal.
- It is built with the unchanged `edit_offset` and rendered in the base style.
- Applied to value-read, mean and sum questions (not differences).
- Seeds 0–2 (7B) and 0–4 (3B, InternVL2).

**Runs:** base + Δ_big edit (`--no-invariance`). The residual is taken against the model's base answer **from the original run**, so that it pairs with the existing zoom and Δ = 10 residuals. Agreement of the re-run base answer with the original is reported as a determinism check.

**Primary test** (7B, numeric IBEM errors):
- exact McNemar, Δ_big residual vs zoom residual;
- exact McNemar, Δ_big vs Δ = 10.
- Both two-sided, α = 0.05.

**Secondary:**
- false flags on correct answers (Δ_big vs Δ = 10);
- AUROC of ECS with Δ_big in place of Δ = 10;
- the other two models.

**Decision:**
- **Δ_big fires more than both zoom and Δ = 10 on the same errors (both p < 0.05)** → the margin effect is real.
  - Revise §6 and recommend an offset scaled to the values.
  - Report the false-flag change.
- **Otherwise:** keep §6 ("the margin effect does not explain it"), now tested directly.

## A-4: answer-only white-box baselines (claim: "ECS is on par with token log-probability")

**Scoring:**
- Teacher-force the existing base answers of Qwen2.5-VL-7B (seeds 0–2) and Qwen2.5-VL-3B (seeds 0–4) on the base image with the paper's prompt.
- Compute, over the answer-value tokens only (after any "Answer:" prefix): mean log-prob (**primary**), min log-prob, and mean token entropy (negated).

**Check:** the mean over all generated tokens must reproduce the stored mean logprob (median absolute difference < 0.01). Otherwise the scoring is wrong, and the analysis stops.

**Primary test:**
- within-type AUROC of answer-only mean log-prob vs ECS (7B);
- min(rank REA, rank X) for X = answer-only mean log-prob vs X = ECS.

**Decision:**
- **The answer-only log-prob beats ECS within type (CI above 0):** change "on par" to "below".
- **Otherwise:** keep "on par".
- Min log-prob and entropy are secondary and reported in full.

## Deviations
None. Every pre-registered test was run once, as written, on the full outputs (2026-11-28; `analyze_gpu_runs_output.txt`).

Notes on applying the rules:
- **A-2:** one of the 2,683 new questions (seed 23, `log_axis_arithmetic_807409781`) has an unparseable base answer.
  The paper's existing rule leaves ECS undefined there, so 2,682 questions enter.
- **A-1:** `agree_table` is binary, so at a 5% budget it has no operating point and reports 0.
  - Its single operating point is reported alongside: 40/60 IBEM at 13.5% FPR (7B) and 65/114 at 19.2% (3B).
  - This is descriptive. The primary test (within-type AUROC) is unaffected.
- **A-4:** the 7B reproduction check failed (median 0.019 > 0.01).
  - As specified, the 7B answer-only scores are not analyzed.
  - The 3B check passed (0.0099).
  - Diagnostic only: the 7B and 3B gap distributions have the same shape (quartiles 0.004/0.019/0.068 vs
    0.003/0.010/0.045), which suggests a numerical cause, not a scoring bug. The rule was followed regardless.
- **A-4 secondary scores** were reported in full as planned. On the 3B, answer-token entropy beats ECS within type,
  +0.043 [0.010, 0.077]. That bootstrap interval was computed after the run, as a descriptive addition.


**Deviation, 2026-11-28 (after the runs; red-team audit, prompt 17).**
- **Finding:** four question templates are ambiguously worded; see `exclusions.py` and `ambiguity_audit_output.txt`.
- **A-2:** grouped-bar mean and difference questions (rule R3) are removed from the new seeds.
  - The registered test is reported both ways:
    - as registered: 276 errors, 154 vs 56, one-sided p = 4.6e-12;
    - after the exclusion: 252 errors, 136 vs 53, p = 6.7e-10.
- **A-1, A-3, A-4:** recomputed on the cleaned population (`analyze_gpu_runs_noamb_output.txt`). The as-registered
  outputs remain in `analyze_gpu_runs_output.txt`.
- **Not pre-registered, added after the runs:** the A-2 comparison over all wrong numeric answers, without the REA
  selection: 423 vs 431, p = 0.81 (`redteam_numbers_output.txt`).
