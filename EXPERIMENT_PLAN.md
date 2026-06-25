# 3-ACL / Render-Equivariance — Experiment Plan
# "Invariance Is Not Enough" — ECS paper

---

## Situation as of 2026-06-25

### Storage layout (corrected)
All prior ephemeral files belonged to the **render-equivalence** (2-ACL / prior paper) project
and have been moved to their correct location:

```
/ephemeral/render-equivalence/   ← all render-equivalence data + results
    rendeq_data/                 ← pilot invariance dataset (350 × K=8)
    rendeq_data_v2/              ← v2 invariance dataset (350 × K=8, paper dataset)
    rendeq_data_v3/              ← v3 invariance dataset (350 × K=8, inferior)
    results/                     ← all render-equivalence experiment results
        e1/, e1_3b/, e1_internvl/   ← invariance E1 results
        e3/, e6/                    ← perception decomp + fine-tuning
        v2_3b/, v2_internvl/        ← 3B and InternVL v2 results
        v2_qwen7b_*.jsonl           ← 7B v2 results
        pilot/                      ← pilot results

/ephemeral/3-ACL/results/        ← EMPTY — 3-ACL has not run any experiments yet
/ephemeral/hf_cache/             ← model weights (shared, already downloaded)
    hub/models--Qwen--Qwen2.5-VL-7B-Instruct/
    hub/models--Qwen--Qwen2.5-VL-3B-Instruct/
    hub/models--OpenGVLab--InternVL2-8B/
```

### What 3-ACL needs that render-equivalence does NOT provide

| Component | Render-equiv has | 3-ACL needs |
|---|---|---|
| Chart generator (data → renders) | ✅ `rendeq_generator.py` | Reuse + extend |
| **Edit operators** (scale/offset/delete-max/swap-labels/zoom + phi_g) | ❌ None | **Build new** |
| **Edited figure renderer** (render g(D) in base style) | ❌ None | **Build new** |
| ECS computation | ✅ `rendequiv_metrics.py` | Already exists |
| Invariance (REA) scorer | ✅ `rendereq_metrics.py` | Reuse |
| Inference harness (VLM → parsed answer) | ✅ `rendereq_infer.py` | Adapt |
| Baselines (B1–B5) | ✅ `rendereq_baselines.py` | Reuse |
| REND-EQUIV matched dataset (invariance + equivariance sets) | ❌ None | **Build new** |
| ECS scoring / analysis scripts | ❌ None | **Build new** |

### Environment (confirmed working)
- GPU: NVIDIA A100 80GB PCIe (CUDA 12.2)
- Python: `/ephemeral/pypackages` on sys.path (auto)
- torch 2.6.0+cu126, transformers 5.12.1, peft 0.19.1
- plotly 5.24.1, kaleido 0.2.1 (for rendering)
- qwen_vl_utils: installed
- Model weights cached at `/ephemeral/hf_cache/`

---

## Critical rules (from runbook)

1. **Run E1 first.** If ECS does NOT beat invariance on the systematic-error subpopulation,
   STOP and reframe as a controlled study of when equivariance helps. Do not build E2–E6 on a
   failed E1.
2. **ECS is label-free.** ECS references the model's OWN base answer φ_g(ŷ_base), never the
   ground truth a*. Ground truth is used ONLY offline for scoring. Never let a* touch the ECS
   computation.
3. **Edit diversity is not optional.** Include edits of at least 3 algebraic types
   (multiplicative, additive, ordinal, permutation). Report detection BY edit type.
4. **Control difficulty.** Edited figures must not be harder than the base on average. Ablate
   this control (E5).
5. **>= 3 seeds.** All reported numbers need mean + 95% bootstrap CI.

---

## Phase 0 — Setup  [COMPLETE]
- GPU confirmed A100 80GB
- Full inference stack confirmed (torch, transformers, peft, plotly/kaleido)
- Model weights for Qwen2.5-VL-7B, Qwen2.5-VL-3B, InternVL2-8B already cached
- `rendequiv_metrics.py` smoke test: all EXPECT lines pass

---

## Phase 1 — Build the REND-EQUIV dataset generator  [TO BUILD]

The render-equivalence `rendeq_generator.py` generates base data + K cosmetic re-renderings.
3-ACL needs to extend it (or write a new script) to also produce:

For each instance (D, q, a*, reads):
1. **K=8 invariance renders**: already exists in render-equivalence generator — reuse
2. **|G|=5 equivariance edits**: NEW — apply edit operators to D, compute phi_g(a*), render
   g(D) in the **base style** (same θ_0 as render 0, not a new style)
3. **Difficulty metadata**: record whether the edited figure is harder (near-ties, more
   series, etc.) — needed for E5 ablation

### Edit operators to implement (from runbook Table 2)

| Edit g | phi_g type | What changes | phi_g(a) |
|---|---|---|---|
| scale series × c | multiplicative | all y-values × c | c × read-off |
| offset series + Δ | additive | all y-values + Δ | mean + Δ |
| delete current max | ordinal | remove argmax series/bar | argmax → runner-up |
| swap labels A↔B | permutation | exchange two series labels | label answer permuted |
| zoom axis range | identity (invariance control) | axis limits only, data unchanged | unchanged |

**Implementation sketch:**
```python
# In rendeq_edits.py (new file)
def apply_scale(data, c):     # returns (g_data, phi_g)
def apply_offset(data, delta): # returns (g_data, phi_g)
def apply_delete_max(data):   # returns (g_data, phi_g) for extremum qtypes
def apply_swap_labels(data, i, j): # returns (g_data, phi_g) for categorical answers
def apply_zoom(data, factor): # returns (g_data, phi_g=identity)
```

Each returns the edited Data object + the answer-transform phi_g (callable).
For qtypes where the edit is not applicable (e.g., delete_max on arithmetic), skip that edit.

**Output format** — extend manifest.jsonl:
```json
{
  "instance_id": "...",
  "question": {...}, "answer": {...},
  "renderings": [...],          // K=8 cosmetic re-renderings (invariance set)
  "edits": [                    // |G| equivariance edits
    {
      "edit_id": "scale_2x",
      "operator": "scale",
      "phi_type": "multiplicative",
      "params": {"c": 2.0},
      "phi_answer": 184.4,      // phi_g(a*) = known correct answer after edit
      "image": "bar-extremum-xxx__edit0.png",
      "difficulty_delta": 0.02  // positive = harder, negative = easier
    },
    ...
  ]
}
```

**Gate:** on 50 bar instances × 5 edits:
- All edited images render without error
- phi_g(a*) is verified correct for 5 hand-checked instances
- Difficulty metadata populated (no NaN)
- systematic-error subpop is non-empty (need REA from render-equiv v2 for the same instances
  OR run a quick REA pilot on the new base renders)

---

## Phase 2 — Build ECS inference harness  [TO BUILD]

Adapt `rendereq_infer.py` from render-equivalence for ECS.

**Key difference from REA inference:** For ECS, the model sees:
1. The **base render** (render 0 of the base data D) → produces ŷ_base
2. Each **edited figure** g(D) in base style → produces ŷ_g

ECS is then computed from (ŷ_base, ŷ_g, phi_g) — no ground truth.

**Script: `rendequiv_infer.py`** (new, in 3-ACL/)
- Input: REND-EQUIV manifest (with edits), model name, seed
- For each instance:
  - Run base render → parse ŷ_base
  - Run each edit image → parse ŷ_g
  - Record: (instance_id, model, seed, base_answer, edit_id, edit_answer, phi_answer)
- NEVER load answer.value during inference
- Output: one JSONL record per (instance, edit)

**Baselines needed:**
- REA (invariance): read from render-equivalence v2 results (already computed for same
  instances IF we reuse v2 data) OR recompute on new REND-EQUIV base renders
- Self-consistency: K=8 resamples at t=0.7 on base render (from rendereq_baselines.py)
- Verbalized confidence: from rendereq_baselines.py
- Token logprob: from base render forward pass

**Gate:** on 50-item pilot:
- parse-success ≥ 95% for base renders
- parse-success ≥ 90% for edit renders (edits may be harder to parse)
- ECS distribution is non-degenerate (not all 0 or all 1)

---

## Phase 3 — Pilot (GATE: is E1 feasible?)  [TO RUN AFTER PHASE 1+2]

- 1 model (Qwen2.5-VL-7B) × bar family × ~100 instances × 5 edits × 1 seed
- Compute: ECS per instance, REA from render-equiv v2 (same instances)
- Check: systematic-error subpop (high-REA, wrong) is non-empty (target ≥ 10 instances)
- Check: ECS is detectably lower in that subpop vs the rest
- If subpop is empty or ECS shows no signal → investigate before full run

**If pilot fails:** check that edits are not too easy (all models correct on edits) or too
hard (all models wrong on edits). Adjust magnitude. Do not scale up until pilot passes.

---

## Phase 4 — E1 (make-or-break)  [TO RUN AFTER PILOT PASSES]

- 3 models: Qwen2.5-VL-7B, Qwen2.5-VL-3B, InternVL2-8B
- REND-EQUIV full dataset: 350 instances × |G|=5 edits × K=8 invariance renders × 3 seeds
- Compute:
  - REA per instance (from K=8 renders)
  - ECS per instance (from 5 edits referenced to ŷ_base)
  - Baselines: B1 (token logprob), B2 (verbalized conf), B3 (self-consistency)
- Define systematic-error subpop: REA ≥ 0.75 AND wrong (offline, needs GT)
- Measure: ECS detection rate on that subpop (flag rate = ECS < threshold)
  - Also measure: B2, B3 detection rate on same subpop (should be ~0 by construction)

**WIN condition:** ECS flags ≥ 50% of systematic-error subpop across ≥ 2 models
(bootstrap 95% CI on flag rate excludes zero).

**STOP condition:** ECS flag rate ≤ B3 flag rate on the systematic subpop → reframe.

---

## Phase 5 — E2–E5 (only if E1 passes)

**E2:** Full-population AUROC (REA-only vs ECS-only vs combined min(REA,ECS)).
- Claim: combined ≥ REA-only on both AUROC and risk-coverage AUC
- Paired bootstrap on AUROC difference

**E3:** Detection by edit algebraic type.
- For each edit type (scale, offset, delete-max, swap, zoom), compute per-type ECS flag rate
  on the systematic subpop
- Claim: no single type catches all; diverse suite > any single type
- This directly tests Proposition 1

**E4:** Calibration.
- ECE and reliability diagrams for REA-only vs combined
- Focus on the high-confidence region (REA ≥ 0.75)

**E5:** Sensitivity.
- Vary |G| ∈ {1, 2, 3, 5}: detection rate on systematic subpop vs inference cost
- Vary edit magnitude (c ∈ {1.5, 2.0, 3.0} for scale): check difficulty-control holds
- Ablate difficulty control: show that without matched difficulty, E5 rate inflates

---

## Phase 6 — E6 (optional)

Label-free equivariance-consistency fine-tuning.
- Objective: reward model when ŷ_g ≈ phi_g(ŷ_base) (no GT needed)
- Watch for the Regime-B trap: model learns to agree on wrong answers
- Hold out edit types and chart families for evaluation
- Report as repair, not detection; honest about failure modes

**Note:** render-equivalence E6 (done) used REA-based pseudo-labels → accuracy collapse.
3-ACL E6 uses ECS-based objective (edit consistency) → different mechanism. Still risky.

---

## Phase 7 — Fill paper and submit

- Replace every `\tbd` and `\todorun` with measured values + 95% CIs
- Update abstract to reflect actual findings
- If E1 WIN: paper argues ECS catches systematic errors invariance misses
- If E1 CONDITIONAL: paper becomes controlled study of when equivariance adds signal
- Fill all `{{double-brace}}` author placeholders in `rendeq2.bib`
- Run arXiv scoop check: "equivariance metamorphic VLM chart", "counterfactual consistency
  reliability chart VLM" — re-check ChartCF 2605.10855, MME-CC 2511.03146, MetaRA 2605.19307

---

## What to build first

**Immediate next step: Phase 1 — `rendeq_edits.py`**

This is the blocking new component. Everything else either exists (inference harness,
metrics, baselines) or can be adapted from render-equivalence. The edits + phi_g
computation is the unique technical contribution of 3-ACL that does not exist anywhere.

File to write: `/home/ubuntu/3-ACL/rendeq_edits.py`
- Edit operators + phi_g for each algebraic type
- Edited-figure renderer (calls into render-equivalence generator's render functions)
- Difficulty metadata computation
- Dataset builder (REND-EQUIV manifest with both invariance + equivariance sets)

Then: pilot inference on 50 bar instances to gate E1.

---

## Key files

| File | Location | Status |
|---|---|---|
| Paper draft | `3-ACL/main.tex` | Written, all placeholders |
| Metrics (ECS, AUROC, etc.) | `3-ACL/rendequiv_metrics.py` | Complete, smoke-test passes |
| Edit operators + dataset builder | `3-ACL/rendeq_edits.py` | **TO BUILD** |
| ECS inference harness | `3-ACL/rendequiv_infer.py` | **TO BUILD** (adapt from render-equiv) |
| ECS scorer / analysis | `3-ACL/rendequiv_score.py` | **TO BUILD** |
| REND-EQUIV dataset | `/ephemeral/3-ACL/rendeq_equiv_v1/` | **TO GENERATE** |
| Experiment results | `/ephemeral/3-ACL/results/` | Empty — nothing run yet |
| Model weights | `/ephemeral/hf_cache/` | All 3 models cached |
| Render-equiv generator (reuse) | `render-equivalence/rendeq_generator.py` | Complete |
| Render-equiv inference (adapt) | `render-equivalence/rendereq_infer.py` | Complete |
| Render-equiv baselines (reuse) | `render-equivalence/rendereq_baselines.py` | Complete |
