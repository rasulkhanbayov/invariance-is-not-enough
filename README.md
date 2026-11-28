# REND-EQUIV and the Equivariance-Consistency Score: code, data and results

Code, data and results for the paper "Consistency Has a Computable Blind Spot: Detecting Vision-Language Chart-Reading
Errors with Equivariance" (under review, 2027).

The paper shows that a label-free reliability check that tests **invariance** (restyle the chart and expect the same
answer) cannot see errors that do not depend on style. It tests **equivariance** instead: edit the chart's underlying
data, so the correct answer must change by a known amount, and check that the model's answer moves accordingly. This
repository contains:
- the REND-EQUIV generator and edit operators;
- the inference and scoring harnesses;
- the manifests and chart data of every instance;
- the raw model outputs;
- the analysis scripts behind every number, table and figure in the paper;
- the paper's LaTeX source (`paper/`) and a script that checks that everything reproduces (`reproduce.py`).

## Layout

All scripts run from the repository root.

```
rendeq_generator.py, rendeq_edits.py      generator and edit operators (scale x2, offset +10, delete-max, swap, zoom)
rendeq_edits_b9.py                        cyclic-relabeling edit (Appendix G)
rendequiv_infer.py                        inference for open-weight models (Hugging Face transformers)
openrouter_engine.py, chartqa_pilot*.py   API models and the ChartQA re-plot pilot (scale and offset edits)
rendequiv_*_infer.py / *_score.py         baselines (self-consistency, semantic entropy, perturbation uncertainty)
baselines.py                              the entropy scorers those baselines use
rendequiv_score.py, rendequiv_metrics.py  ECS, REA, AUROC, matched-FPR detection, intervals and tests
build_per_seed_csv.py                     per-seed, per-instance CSVs from raw outputs
sample_x7b_cases.py, x7b_labeling/        REA-independent hand-inspection sample, labeling page, labels
prep_gpu_runs.py, a1_table_infer.py,      the four pre-registered runs (data preparation, text cross-check,
  a4_teacher_forced.py                      answer-only token scores); the larger-offset and new-seed runs use
                                            rendequiv_infer.py
slurm_jobs/                               SLURM scripts (01-10 main runs, 11-15 pre-registered runs)

rendeq_equiv_v1/, rendeq_equiv_v1_seed{1..4}/   manifests of data seeds 0-4 (+ bigoffset_manifest.jsonl for the
                                                larger-offset run)
rendeq_power_seed{5..28}/                       manifests of the 24 new seeds of the pre-registered run
a_runs/tables_seed{0..4}.jsonl                  data tables for the text cross-check
data/chart_data/seed{S}.jsonl                   plotted values of every released instance (manifests hold questions
                                                and answers only); regenerate with analyses/export_chart_data.py
results/                                        raw model outputs (*_seed*.jsonl), per-seed CSVs, scored summaries,
                                                pre-registered run outputs (power_*, bigoffset_*, a1_table_*,
                                                a4_tf_*), ChartQA pilots, Claude Sonnet 5 run
analyses/                                       one script per group of numbers, with stored outputs, the exclusion
                                                rules and the pre-registration document
figure_scripts/                                 Figures 1 and 3-6, written to figures/ (Figure 2 is TikZ in paper/main.tex)
paper/                                          LaTeX source of the paper and the five figure PDFs it includes
reproduce.py                                    reruns every script and checks each output byte for byte
```

Not included: rendered chart images (regenerate them with the generator, which reproduces every instance id from its
seed), the ChartQA re-plot images, and model weights. The exception is the 12 renderings of the Figure 1 and 3 example
(`rendeq_equiv_v1_seed1/images/log_axis_value_read_728291704__*.png`), so the figure scripts run as released.

## The analysis population

The paper excludes two kinds of question whose wording does not determine what is scored (Appendix B):
- **pie value read-offs**, which are scored against raw values that the chart never prints, are always excluded;
- **ambiguously worded templates** are excluded when `REND_EXCLUDE_AMBIGUOUS=1`, which is the paper's setting. These
  are grouped-bar extremum, comparison, mean and difference questions, line comparisons, and the log-axis trend
  question.

The rules are in `analyses/exclusions.py`. They are decided from the chart data and the question alone, never from
model answers. The resulting list of 142 items over data seeds 0-4 is `analyses/ambiguous_items.json`.
`python analyses/exclusions.py` rebuilds that list.

Output files named `*_noamb_output.txt` hold the paper's numbers. Files named `*_output.txt` without `noamb` come from
the same scripts on the population before the template exclusion, and are kept for the record.

## Reproducing the paper's numbers

```bash
pip install -r requirements-analysis.txt      # exact versions that reproduce every stored output (CPU only)
export REND_EXCLUDE_AMBIGUOUS=1
python analyses/nopie_all_numbers.py .        # any script below; numbers print to stdout
MODE=on bash analyses/run_all_numbers.sh      # reruns the main scripts and rewrites analyses/*_noamb_output.txt
```

To check everything at once, run `python reproduce.py`. It copies the repository to a temporary folder, rebuilds the
exclusion list and the chart data from the generator, reruns every analysis and figure script, and compares each
result byte for byte with the stored file (`python reproduce.py --list` prints the commands). Figures are
byte-stable with `SOURCE_DATE_EPOCH=0`.

Each script's stored output is its full standard output. Some scripts need a specific setting:
- `redteam_numbers.py` and `redteam_numbers2.py` need `REND_EXCLUDE_AMBIGUOUS=1`;
- `integrity_checks.py`, `ambiguity_audit.py` and `chartqa_scope_audit.py` describe the population before the template
  exclusion, so run them without it;
- the answer-transform check regenerates every seed with the generator:
  `for s in 0 1 2 3 4; do echo "== seed $s"; python analyses/verify_edit_transforms.py . $s; done`.

| Paper | Script (in `analyses/`) |
|---|---|
| Table 1, IBEM sizes, edit-type tests | `method_audit_numbers.py`, `math_verification_checks.py` |
| Table 2, matched-FPR detection, AUROC, RC-AUC, calibration, per-seed values (App. C) | `nopie_all_numbers.py`, `claim_evidence_checks.py`, `table_audit.py` |
| Default flag, false flags on correct answers, numeric vs zoom without the REA selection | `redteam_numbers.py`, `redteam_numbers2.py` |
| Within-type AUROC and the checks for alternative explanations (App. F) | `adversarial_within_type.py`, `adversarial_checks.py` |
| Persistence, out-of-class errors, tolerance sweep, threshold gap | `method_audit_numbers.py`, `x2_out_of_class_errors.py`, `x1_tolerance_sweep.py`, `theory_threshold_gap.py` |
| Per-family table (App. E), hand-inspection sample | `nopie_all_numbers.py`, `table_audit.py`, `redteam_numbers2.py` |
| Claude Sonnet 5 (App. F) | `method_audit_numbers.py`, `redteam_numbers.py` |
| Pre-registered runs A-1 to A-4 (App. F) | `preregistration_gpu_runs.md`, `analyze_gpu_runs.py` |
| ChartQA pilot (Sec. 6, App. D), including the question-scope classification | `chartqa_scope_audit.py` |
| Excluded templates (App. B) | `ambiguity_audit.py`, `exclusions.py` |
| Answer-transform verification (App. I) | `verify_edit_transforms.py` |
| Figures 1, 3, 5, 6 | `figure_scripts/make_figures_v2.py` (writes `figures/`) |
| Figure 4 | `REND_EXCLUDE_AMBIGUOUS=1 python figure_scripts/fig_audit.py` |
| Theory checks (App. A: centralizer counts, composition remark) | `theory_checks.py`, `math_verification_checks.py` |
| Every number printed in the paper, matched against the outputs | `check_paper_numbers.py` (lists the few that are not, e.g. counts of excluded items) |

The remaining scripts in `analyses/` document corrections made during revision, for example the pie exclusion and the
Table 2 operating-point fix. Each has its own stored output.

## Pre-registered runs

`analyses/preregistration_gpu_runs.md` fixes the hypotheses, tests and decision rules of the four runs. It was
written, together with `analyses/analyze_gpu_runs.py`, before any of their data were collected. The only later change
to that script is the shared exclusion filter.

Its "Deviations" section records the one change made afterwards: the grouped-bar mean and difference questions were
excluded. The paper reports the affected test both as registered and after that exclusion.

The runs were prepared with `prep_gpu_runs.py tables | bigoffset | power` and submitted with `slurm_jobs/11-15`.

## The paper

`paper/main.tex` builds with pdfLaTeX and BibTeX (`pdflatex main && bibtex main && pdflatex main && pdflatex main`
inside `paper/`). It is the submitted version without the venue's resubmission appendix.

## Setup and inference

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements-inference.txt     # as installed by slurm_jobs/00_setup_env.sh
pip install -r requirements-analysis.txt      # the generator (step 1) and the scorers need matplotlib, pandas, scipy
pip install requests datasets                 # API models and the ChartQA pilot only
```

Inference ran on single A100 GPUs, with greedy decoding and at most 64 new tokens. The API models ran through
OpenRouter at temperature 0:
- the ChartQA scale pilot (2026-08-02) and offset pilot (2026-09-16), with `openai/gpt-4o` and
  `anthropic/claude-sonnet-4` (at most 256 new tokens) and table extraction by `google/gemini-2.5-flash` (at most 512);
- Claude Sonnet 5 (`anthropic/claude-sonnet-5`), with at most 400 new tokens.

OpenRouter serves whichever snapshot of a model is current at call time. The run timestamps are in
`results/chartqa_pilot*_summary.json`. For API models, put your key in a local `.env` file (never committed) and pass
it with `--api-key-file`.

1. Generate instances and edited figures:
   ```bash
   python rendeq_generator.py --out rendeq_equiv_v1 --n 300 --seed 0
   python rendeq_edits.py --manifest rendeq_equiv_v1/manifest.jsonl
   ```
2. Run inference:
   ```bash
   python rendequiv_infer.py --manifest rendeq_equiv_v1/manifest.jsonl --img-dir rendeq_equiv_v1/images \
       --model Qwen/Qwen2.5-VL-7B-Instruct --out results/e1_qwen7b_seed0.jsonl --seed 0
   ```
3. Build the per-seed CSV with `build_per_seed_csv.py`, and score it with `rendequiv_score.py` or the scripts in
   `analyses/`.

The SLURM scripts carry placeholders (`<your-slurm-account>`, `<your-slurm-qos>`, `$HOME/rend-equiv`) that you need to
set for your own cluster.

## Known model integration issues (and fixes)

`rendequiv_infer.py`'s `_HFEngine` fixes three InternVL2-8B integration issues:
1. `AutoProcessor` resolves to `CLIPImageProcessor`, so the tokenizer comes from an explicit `AutoTokenizer` call.
2. Stale `position_ids` across the generation loop caused an attention shape mismatch. They are popped before each
   `generate()` call.
3. `InternVLChatModel` generates from `inputs_embeds`, so outputs contain new tokens only.

`_test_internvl2_fix.py` and `_test_internvl2_tokenizer_only.py` isolate these fixes.

## Label-free discipline

`rendequiv_infer.py` never reads a manifest's `answer` or `phi_answer` fields. They are removed from every record when
the manifest is loaded (`load_model_view`). Ground truth is used only by the offline scorers.

## License

Model and dataset licenses (Qwen2.5-VL, InternVL2-8B, ChartQA) are as stated in the paper's Ethical Considerations
section. Consult each project's own license before redistributing their weights or data. The code is released for
research use.
