"""
Option C: ChartQA real-figure ECS pilot.

Pipeline per instance:
  1. Use Qwen2.5-VL-7B to extract the data table from the real ChartQA image.
  2. Replot in matplotlib (synthetic re-plot of real data).
  3. Apply a ×2 scale edit to all values → replot.
  4. Ask the model the same numeric question on both the base re-plot and the edited re-plot.
  5. ECS check: does the answer shift by ×2? (phi_g = lambda a: 2*a for numeric answers)

This validates ECS on real-figure data (digitization-assisted).
"""
import json, os, re, sys, argparse, traceback
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

HF_HOME = "/ephemeral/hf_cache"
os.environ["HF_HOME"] = HF_HOME

RESULTS_DIR = "/ephemeral/3-ACL/results"
IMG_DIR = "/ephemeral/3-ACL/chartqa_pilot_images"
OUT_FILE = f"{RESULTS_DIR}/chartqa_ecs_pilot.jsonl"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

SCALE_C = 2.0

# ── VLM loader ────────────────────────────────────────────────────────────────

_model = _processor = None

def get_model():
    global _model, _processor
    if _model is not None:
        return _model, _processor
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    import torch
    print("[load] Loading Qwen2.5-VL-7B...")
    _processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct", trust_remote_code=True
    )
    _model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype="auto", device_map="auto", trust_remote_code=True,
    )
    _model.eval()
    print("[load] Done.")
    return _model, _processor


def vlm_query(pil_image, prompt, max_new_tokens=256):
    from qwen_vl_utils import process_vision_info
    import torch
    model, processor = get_model()

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": pil_image},
            {"type": "text", "text": prompt},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    out_ids = ids[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()


# ── Data extraction ────────────────────────────────────────────────────────────

EXTRACT_PROMPT = """Look at this chart carefully. Extract the data as a JSON object with this exact structure:
{"chart_type": "bar", "labels": ["label1", "label2", ...], "values": [v1, v2, ...], "x_unit": ""}

Rules:
- chart_type: one of bar, grouped_bar, line, pie
- labels: category names (strings)
- values: numeric values ONLY (no units, no %)
- x_unit: unit string if any (e.g. "%", "million", ""), else ""
- For grouped/multiple series, flatten to a single series using the primary/most relevant series
- Return ONLY the JSON, no other text

JSON:"""

def extract_data(pil_image):
    raw = vlm_query(pil_image, EXTRACT_PROMPT, max_new_tokens=300)
    # Find JSON in response
    m = re.search(r'\{.*\}', raw, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group())
        if not isinstance(d.get('labels'), list) or not isinstance(d.get('values'), list):
            return None
        if len(d['labels']) < 2 or len(d['values']) < 2:
            return None
        if len(d['labels']) != len(d['values']):
            return None
        # Ensure values are numeric
        d['values'] = [float(v) for v in d['values']]
        return d
    except Exception:
        return None


# ── Chart rendering ────────────────────────────────────────────────────────────

def render_bar(labels, values, title, path, unit=""):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color="#4472C4", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_title(title, fontsize=11)
    if unit:
        ax.set_ylabel(unit, fontsize=9)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                f"{v:g}", ha="center", va="bottom", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()


def open_image(path):
    from PIL import Image
    return Image.open(path).convert("RGB")


# ── Answer extraction ──────────────────────────────────────────────────────────

def ask_question(pil_image, question):
    prompt = f"{question}\n\nAnswer with a single number only. No units, no explanation."
    return vlm_query(pil_image, prompt, max_new_tokens=32)


def parse_number(s):
    s = s.strip().replace(",", "").replace("%", "").split()[0]
    try:
        return float(s)
    except Exception:
        return None


def ecs_check(base_ans, edited_ans, scale_c=SCALE_C, tol=0.15):
    """ECS: does edited_ans ≈ scale_c * base_ans?"""
    if base_ans is None or edited_ans is None:
        return None
    if abs(base_ans) < 1e-9:
        return None
    expected = scale_c * base_ans
    rel_err = abs(edited_ans - expected) / max(abs(expected), 1e-9)
    return rel_err <= tol


# ── Main pipeline ──────────────────────────────────────────────────────────────

def process_instance(idx, chartqa_record, iid):
    pil_image = chartqa_record["image"].convert("RGB")
    question = chartqa_record["query"]
    gt_label = chartqa_record["label"][0] if chartqa_record["label"] else ""
    gt_num = parse_number(gt_label)

    # Step 1: extract data table
    data = extract_data(pil_image)
    if data is None:
        return {"instance_id": iid, "status": "extract_fail", "question": question}

    labels = data["labels"]
    values = data["values"]
    unit = data.get("x_unit", "")

    # Step 2: render base re-plot
    base_path = f"{IMG_DIR}/{iid}_base.png"
    render_bar(labels, values, "Chart", base_path, unit)
    base_img = open_image(base_path)

    # Step 3: render scaled re-plot (×2)
    scaled_values = [v * SCALE_C for v in values]
    edit_path = f"{IMG_DIR}/{iid}_edit.png"
    render_bar(labels, scaled_values, "Chart", edit_path, unit)
    edit_img = open_image(edit_path)

    # Step 4: ask model on both
    base_raw = ask_question(base_img, question)
    edit_raw = ask_question(edit_img, question)

    base_num = parse_number(base_raw)
    edit_num = parse_number(edit_raw)

    # Correctness: does base answer match ground truth?
    correct_base = None
    if gt_num is not None and base_num is not None:
        rel_err = abs(base_num - gt_num) / max(abs(gt_num), 1e-9)
        correct_base = int(rel_err <= 0.05)

    # Step 5: ECS
    ecs_pass = ecs_check(base_num, edit_num)

    # IBEM: REA is always 1.0 here (we only have one rendering, no K re-renderings)
    # We define REA=1.0 (model is style-consistent by construction since it's our re-plot)
    # IBEM = correct_base == 0 AND REA >= 0.75 (i.e., wrong but consistent)
    rea = 1.0
    ibem_flag = (correct_base == 0) if correct_base is not None else None

    return {
        "instance_id": iid,
        "status": "ok",
        "chartqa_idx": idx,
        "question": question,
        "gt_label": gt_label,
        "gt_num": gt_num,
        "extracted_labels": labels,
        "extracted_values": values,
        "base_raw": base_raw,
        "edit_raw": edit_raw,
        "base_num": base_num,
        "edit_num": edit_num,
        "correct_base": correct_base,
        "rea": rea,
        "ecs_pass": ecs_pass,
        "ecs_score": float(ecs_pass) if ecs_pass is not None else None,
        "ibem_flag": ibem_flag,
        "scale_c": SCALE_C,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="Number of instances to process")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offset", type=int, default=0, help="Start from this index in filtered set")
    args = ap.parse_args()

    from datasets import load_dataset
    print("[data] Loading ChartQA test split...")
    ds = load_dataset("HuggingFaceM4/ChartQA", split="test")

    # Filter to numeric-answer instances (needed for scale ECS)
    numeric_indices = []
    for i, r in enumerate(ds):
        label = r["label"][0] if r["label"] else ""
        try:
            float(label.replace(",", "").replace("%", ""))
            numeric_indices.append(i)
        except Exception:
            pass
    print(f"[data] {len(numeric_indices)} numeric-answer instances")

    rng = np.random.default_rng(args.seed)
    selected = rng.choice(numeric_indices, size=min(args.n * 3, len(numeric_indices)), replace=False)
    selected = selected[args.offset:]

    # Load already-done instance IDs
    done = set()
    if Path(OUT_FILE).exists():
        for line in open(OUT_FILE):
            try:
                r = json.loads(line)
                done.add(r["instance_id"])
            except Exception:
                pass
    print(f"[resume] {len(done)} already done")

    n_ok = sum(1 for line in open(OUT_FILE) if json.loads(line).get("status") == "ok") if Path(OUT_FILE).exists() else 0
    target = args.n

    with open(OUT_FILE, "a") as fh:
        for chartqa_idx in selected:
            if n_ok >= target:
                break
            iid = f"chartqa_{chartqa_idx}"
            if iid in done:
                continue
            record = ds[int(chartqa_idx)]
            print(f"[{n_ok+1}/{target}] idx={chartqa_idx} Q={record['query'][:60]}")
            try:
                result = process_instance(int(chartqa_idx), record, iid)
            except Exception as e:
                result = {"instance_id": iid, "status": "error", "error": str(e),
                          "question": record["query"]}
                traceback.print_exc()
            fh.write(json.dumps(result) + "\n")
            fh.flush()
            if result.get("status") == "ok":
                n_ok += 1
                print(f"  base={result['base_raw']!r} edit={result['edit_raw']!r} "
                      f"ecs={result['ecs_pass']} correct={result['correct_base']}")
            else:
                print(f"  SKIP: {result.get('status')}")

    print(f"\n[done] {n_ok} ok instances written to {OUT_FILE}")

    # Print summary stats
    recs = [json.loads(l) for l in open(OUT_FILE) if json.loads(l).get("status") == "ok"]
    if recs:
        correct = [r["correct_base"] for r in recs if r["correct_base"] is not None]
        ecs = [r["ecs_pass"] for r in recs if r["ecs_pass"] is not None]
        ibem = [r for r in recs if r.get("ibem_flag") == True]
        ecs_on_ibem = [r["ecs_pass"] for r in ibem if r["ecs_pass"] is not None]
        print(f"\n=== Summary (N={len(recs)}) ===")
        print(f"Accuracy: {np.mean(correct):.3f}" if correct else "Accuracy: n/a")
        print(f"ECS pass rate (all): {np.mean(ecs):.3f}" if ecs else "ECS: n/a")
        print(f"IBEM: {len(ibem)}/{len(recs)} ({len(ibem)/len(recs):.3f})")
        if ecs_on_ibem:
            print(f"ECS flags IBEM: {np.mean([not e for e in ecs_on_ibem]):.3f} "
                  f"({sum(not e for e in ecs_on_ibem)}/{len(ecs_on_ibem)})")


if __name__ == "__main__":
    main()
