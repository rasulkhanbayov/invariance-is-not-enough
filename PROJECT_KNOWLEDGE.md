# 3-ACL Project Knowledge

Consolidated notes on what this repo is, its current state, and what I found while
auditing it. `EXPERIMENT_PLAN.md` is the original plan (2026-06-25) and is now stale in
places — this file reconciles it against what's actually in the code and paper today.

## What this is

Paper: **"Invariance Is Not Enough: Equivariance-Consistency as a Label-Free Detector of
Systematic Errors in Vision-Language Figure Reasoning"** — ICLR-targeted follow-up to a
prior paper ("Render-Equivalence" / "2-ACL", cited anonymously as `renderequiv_prior`).

**Core idea:** prior work checks *invariance* — redraw a chart in a different cosmetic
style, same data; a faithful reader's answer shouldn't change. Blind spot: a model that
misreads a figure *systematically* (same wrong way regardless of style) agrees with
itself across restyles, so invariance rates it confidently correct. This paper adds
*equivariance*: edit the underlying **data** in a controlled way (scale, offset,
delete-max, swap-labels, zoom) so the correct answer must change by a **known,
program-computed** amount (`phi_g`). The **Equivariance-Consistency Score (ECS)** checks
whether the model's answer-delta under the edit matches `phi_g` applied to the model's
own base answer — no ground truth needed, so it's label-free and training-free.

**Proposition 1 (commutation):** an equivariance test catches a systematic error iff the
error does not commute with the edit's answer-transform. Invariance = identity
transform, which every style-invariant error commutes with by definition — hence its
blind spot. This is why the edit suite must be algebraically diverse (multiplicative,
additive, ordinal, permutation), not just one edit type.

**REND-EQUIV benchmark:** for every instance, a matched invariance set (K cosmetic
re-renders) and equivariance set (|G| data edits) over the same underlying data,
introducing the measurement of **invariance-blind error mass (IBEM)**: REA ≥ 0.75 (high
invariance-confidence) AND the base answer is wrong.

## Current status: E1 has been run and passed (contradicts EXPERIMENT_PLAN.md)

`EXPERIMENT_PLAN.md` frames Phase 1–4 as "TO BUILD" / "TO RUN", but `main.tex`'s
abstract already reports real measured results, and all the "TO BUILD" scripts exist and
are non-trivial (not stubs). So this project is well past the pilot/E1 gate described in
the plan doc. Reported headline numbers (Qwen2.5-VL-7B, N=900, 3 seeds):

- ECS flags **56.5%** of IBEM vs **0%** for invariance alone (by construction) vs
  self-consistency baseline.
- Combined signal AUROC **0.919** vs **0.841** for invariance alone.
- Per-edit-type: multiplicative/additive edits flag >84% of IBEM; identity (zoom) edit
  flags exactly 0% — matches the commutation prediction exactly.
- Replicated on Qwen2.5-VL-3B (combined AUROC 0.922, IBEM detect. 45.6%) and
  InternVL2-8B (AUROC 0.921, IBEM detect. 43.5%), pooled across seeds.

The **win condition** from the plan (ECS ≥ 50% IBEM detection on ≥ 2 models, CI excludes
zero) appears met on the reported numbers. Do not re-verify this from EXPERIMENT_PLAN.md
alone — it says results are empty; treat main.tex/abstract and the `results/` scored
JSONLs as the source of truth for what has actually been run.

**Caveat:** I have not independently recomputed these numbers from raw scored JSONLs in
this session — this is what the paper draft currently claims. If asked to verify, rerun
`compute_pooled_stats.py` / `compute_b3_stats.py` / `compute_model_stats.py` against
`/ephemeral/3-ACL/results/*_scored.jsonl` (see storage note below — this path is
currently NOT populated on this machine's live disks; see "Where the data actually
lives").

## Repo file map (by actual role, not plan-doc status)

| File | Role |
|---|---|
| `main.tex` | Paper draft (ACL template, ICLR-targeted). Contains real numbers already. |
| `rendeq2.bib` | Bibliography; some author fields still `{{double-brace}}` placeholders. |
| `rendequiv_runbook.txt` | Experiment protocol / ground rules. |
| `rendequiv_metrics.py` | Core metrics: ECS, phi_g transforms by algebraic type, AUROC, risk-coverage, ECE, bootstrap CI, McNemar. Has a synthetic smoke test (`python3 rendequiv_metrics.py`) — NOT a paper result, just a code sanity check. |
| `rendeq_edits.py` | Builds the REND-EQUIV manifest: edit operators (scale/offset/delete_max/swap_labels/zoom) + their `phi_g`, renders edited figures in the base cosmetic style. Enforces label-free discipline (phi_g stored for offline scoring only). |
| `rendequiv_infer.py` | VLM inference harness. Reads manifest, runs base render + each edit image through the model, writes predictions. Deliberately pops `answer`/`phi_answer` immediately after reading a record so inference code can never see ground truth. |
| `rendequiv_selfconsist.py` | B3 baseline: self-consistency (K=8 resamples at T=0.7 on the base render). |
| `rendequiv_score.py` | The ONLY script that loads ground truth. Computes correct_base, REA, ECS per instance, IBEM flag, and the E1–E5 analyses. |
| `compute_b3_stats.py`, `compute_model_stats.py`, `compute_pooled_stats.py`, `score_and_pool_multimodel.py` | Post-hoc stats/aggregation scripts over scored JSONLs, produce LaTeX-ready numbers for the paper tables. Hardcode `/ephemeral/3-ACL/...` paths. |
| `chartqa_ecs_pilot.py` | Local-GPU ChartQA pilot using Qwen2.5-VL directly (`transformers`), reads/writes under `/ephemeral/...`. Untracked, added recently. |
| `chartqa_ecs_openrouter.py` | Same pilot idea but queries GPT-4o/Claude via OpenRouter API instead of local weights. Reads API key from `/home/ubuntu/3-ACL/open_router_key`. Untracked, added recently. |
| `post_3b.sh`, `finalize_internvl.sh`, `finalize_v3_and_update_paper.sh` | Shell drivers that chain infer → score → stats for specific models/seeds. |
| `renderEquiv_paper_bundle.zip` | Bundle of the prior (2-ACL) paper, kept for reference/citation purposes. |
| `EXPERIMENT_PLAN.md` | **Stale.** Written 2026-06-25 before Phase 1–4 were built and run. Useful for the *design* of edit operators, manifest schema, and the phase gates/win-conditions, but wrong about what's done. |

## Where the data actually lives (as of 2026-07-31 audit)

This tripped me up earlier in this session, worth recording clearly:

- All scripts hardcode paths under **`/ephemeral/...`** (`HF_HOME`, `hf_cache`,
  `3-ACL/results`, `3-ACL/rendeq_equiv_v1` etc.) — this is the convention the whole
  pipeline assumes.
- On the current machine, **`/ephemeral` (mounted from `/dev/vdb`, 750G) is essentially
  empty** (just `lost+found`). None of the results/manifests/weights described above are
  actually there right now.
- There is a second attached volume, **`/dev/vdc`** (200G, ext4, NOT in `/etc/fstab`,
  needs journal recovery from an unclean unmount), which does have real data — but it
  turned out to be **mostly a different project's data** (SAM2 checkpoint, video
  interpolation experiment outputs), plus one relevant piece: a fully cached
  **`Qwen/Qwen2.5-VL-7B-Instruct`** under `hf_cache/hub/`.
- **Not found anywhere on this machine**: `Qwen2.5-VL-3B-Instruct` or
  `OpenGVLab/InternVL2-8B` weights, despite EXPERIMENT_PLAN.md claiming all three were
  "already cached," and despite the paper reporting results for all three models. Either
  those were generated on a different machine/session, or the weights were deleted since.
- No other block devices exist on this box (checked `lsblk -a`, `fdisk -l`,
  cloud metadata block-device-mapping) — just `vda` (root), `vdb` (`/ephemeral`, empty),
  `vdc` (has the Qwen-7B cache + unrelated project data).
- **Conclusion:** if you need to re-run or verify anything model-side beyond what's
  already in `results/`, expect to (a) mount/copy `/dev/vdc`'s `hf_cache` into
  `/ephemeral/hf_cache` or repoint `HF_HOME`, and (b) re-download the missing 3B/InternVL
  weights from HuggingFace.

## Git / repo hygiene (as of this audit)

- Single commit (`a39d017`, "first commit"). No secrets in history, `.git` is small
  (1.5MB), no oversized binaries committed.
- Found `open_router_key` (untracked) containing a **live OpenRouter API key**
  (`sk-or-v1-...`), read by `chartqa_ecs_openrouter.py`. No `.gitignore` existed, so a
  `git add -A` would have swept it into the repo.
- Added a `.gitignore` (secrets, `__pycache__`/`*.pyc`, LaTeX build junk, OS junk,
  `.claude/scheduled_tasks.lock`). Confirmed `open_router_key` is now excluded even
  under `git add -A --dry-run`.
- Left already-tracked files as-is per user preference: `main.aux/.bbl/.blg/.log/.out`,
  `.claude/scheduled_tasks.lock`, and tracked `__pycache__/*.pyc` files remain tracked
  (gitignore only stops *new* instances, doesn't untrack existing ones).
- Nothing has been staged, committed, or pushed by me — user pushes manually.

## Running things — what's actually needed

- **OpenRouter path** (`chartqa_ecs_openrouter.py`): works right now, no GPU/local
  weights needed — just the key file (present) and outbound internet.
- **Local VLM path** (`rendequiv_infer.py`, `chartqa_ecs_pilot.py`, using Qwen/InternVL
  directly): needs a CUDA GPU (EXPERIMENT_PLAN.md confirms an A100 80GB was used
  previously — not yet re-verified on the current machine/session), the weights actually
  present under wherever `HF_HOME`/`cache_dir` points, and — for anything beyond the
  already-scored results — the REND-EQUIV manifest/images regenerated or located.

## Open threads / things worth checking before relying on the paper's numbers

- `rendeq2.bib` still has `{{double-brace}}` placeholder authors per the README's
  pre-submission checklist.
- README's own checklist says to re-verify Table 1 (novelty comparison) and do a fresh
  arXiv scoop check before submission — not done in this session.
- The paper's numbers were not independently recomputed by me this session; treat as
  "what the draft currently claims," not as independently re-verified ground truth.
