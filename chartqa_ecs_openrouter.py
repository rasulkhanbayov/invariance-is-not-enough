"""
ChartQA ECS pilot via OpenRouter API.

Reuses the same re-plotted base/edit images from chartqa_ecs_pilot.py.
For NEW instances: uses Qwen2.5-VL-7B (local) for data extraction + re-plotting,
then queries the target model (GPT-4o / Claude) via OpenRouter for answering.

This gives us multi-model ECS results on real ChartQA figures.
"""
import json, os, re, sys, argparse, traceback, base64, time
import numpy as np
import requests
from pathlib import Path

OPENROUTER_KEY = open("/home/ubuntu/3-ACL/open_router_key").read().strip()
RESULTS_DIR = "/ephemeral/3-ACL/results"
IMG_DIR = "/ephemeral/3-ACL/chartqa_pilot_images"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

SCALE_C = 2.0

SUPPORTED_MODELS = {
    "gpt4o":   "openai/gpt-4o-2024-08-06",
    "claude":  "anthropic/claude-sonnet-4",
}


def img_to_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def openrouter_query(model_id, pil_or_path, prompt, max_tokens=64, retries=3):
    """Query OpenRouter with a vision model. pil_or_path: PIL image or file path."""
    if hasattr(pil_or_path, "save"):
        import tempfile
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        pil_or_path.save(tmp.name)
        img_path = tmp.name
    else:
        img_path = pil_or_path

    b64 = img_to_b64(img_path)
    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt},
        ],
    }]
    for attempt in range(retries):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_KEY}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/rend-equiv",
                    "X-Title": "rend-equiv-paper",
                },
                json={
                    "model": model_id,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": 0,
                },
                timeout=60,
            )
            if resp.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(3)
    return None


def parse_number(s):
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("%", "").split()[0]
    try:
        return float(s)
    except Exception:
        return None


def ecs_check(base_ans, edited_ans, scale_c=SCALE_C, tol=0.15):
    if base_ans is None or edited_ans is None:
        return None
    if abs(base_ans) < 1e-9:
        return None
    rel_err = abs(edited_ans - scale_c * base_ans) / max(abs(scale_c * base_ans), 1e-9)
    return rel_err <= tol


# ── Local extraction + re-plot (reused from chartqa_ecs_pilot.py) ─────────────

os.environ["HF_HOME"] = "/ephemeral/hf_cache"
_local_model = _local_processor = None

def get_local_model():
    global _local_model, _local_processor
    if _local_model is not None:
        return _local_model, _local_processor
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    import torch
    print("[load] Loading Qwen2.5-VL-7B for extraction...")
    _local_processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct", trust_remote_code=True)
    _local_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype="auto", device_map="auto", trust_remote_code=True)
    _local_model.eval()
    print("[load] Done.")
    return _local_model, _local_processor


def vlm_query_local(pil_image, prompt, max_new_tokens=300):
    from qwen_vl_utils import process_vision_info
    import torch
    model, processor = get_local_model()
    messages = [{"role": "user", "content": [
        {"type": "image", "image": pil_image},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    out_ids = ids[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()


EXTRACT_PROMPT = """Look at this chart carefully. Extract the data as a JSON object with this exact structure:
{"chart_type": "bar", "labels": ["label1", "label2", ...], "values": [v1, v2, ...], "x_unit": ""}

Rules:
- labels: category names (strings)
- values: numeric values ONLY (no units, no %)
- x_unit: unit string if any, else ""
- For multiple series, use the primary/most relevant series
- Return ONLY the JSON, no other text

JSON:"""


def extract_data_local(pil_image):
    raw = vlm_query_local(pil_image, EXTRACT_PROMPT)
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
        d['values'] = [float(v) for v in d['values']]
        return d
    except Exception:
        return None


def render_bar(labels, values, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color="#4472C4", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                f"{v:g}", ha="center", va="bottom", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()


# ── Main pipeline ──────────────────────────────────────────────────────────────

ASK_PROMPT = "{question}\n\nAnswer with a single number only. No units, no explanation."


def process_instance(idx, chartqa_record, iid, model_tag, model_id):
    base_path = f"{IMG_DIR}/{iid}_base.png"
    edit_path = f"{IMG_DIR}/{iid}_edit.png"

    gt_label = chartqa_record["label"][0] if chartqa_record["label"] else ""
    gt_num = parse_number(gt_label)
    question = chartqa_record["query"]

    # Re-use existing images if available, otherwise extract + render
    if not Path(base_path).exists() or not Path(edit_path).exists():
        pil_image = chartqa_record["image"].convert("RGB")
        data = extract_data_local(pil_image)
        if data is None:
            return {"instance_id": iid, "model": model_tag, "status": "extract_fail",
                    "question": question}
        labels, values = data["labels"], data["values"]
        render_bar(labels, values, base_path)
        render_bar(labels, [v * SCALE_C for v in values], edit_path)

    # Query the OpenRouter model on both re-plots
    prompt = ASK_PROMPT.format(question=question)
    base_raw = openrouter_query(model_id, base_path, prompt)
    edit_raw = openrouter_query(model_id, edit_path, prompt)

    base_num = parse_number(base_raw)
    edit_num = parse_number(edit_raw)

    correct_base = None
    if gt_num is not None and base_num is not None:
        rel_err = abs(base_num - gt_num) / max(abs(gt_num), 1e-9)
        correct_base = int(rel_err <= 0.05)

    ecs_pass = ecs_check(base_num, edit_num)
    ibem_flag = (correct_base == 0) if correct_base is not None else None

    return {
        "instance_id": iid,
        "model": model_tag,
        "status": "ok",
        "chartqa_idx": idx,
        "question": question,
        "gt_label": gt_label,
        "gt_num": gt_num,
        "base_raw": base_raw,
        "edit_raw": edit_raw,
        "base_num": base_num,
        "edit_num": edit_num,
        "correct_base": correct_base,
        "rea": 1.0,
        "ecs_pass": ecs_pass,
        "ibem_flag": ibem_flag,
        "scale_c": SCALE_C,
    }


def print_stats(recs, model_tag):
    ok = [r for r in recs if r.get("status") == "ok" and r.get("model") == model_tag]
    if not ok:
        print(f"  {model_tag}: no ok records")
        return
    correct = [r["correct_base"] for r in ok if r["correct_base"] is not None]
    ibem = [r for r in ok if r.get("ibem_flag") == True]
    ecs_on_ibem = [r["ecs_pass"] for r in ibem if r["ecs_pass"] is not None]
    flags = [not e for e in ecs_on_ibem]
    rng = np.random.default_rng(42)
    def bci(arr):
        if not arr: return (float("nan"), float("nan"))
        s = [np.mean(rng.choice(arr, len(arr))) for _ in range(2000)]
        return tuple(np.percentile(s, [2.5, 97.5]))
    lo, hi = bci(flags)
    print(f"\n=== {model_tag} (N={len(ok)}) ===")
    print(f"  Accuracy:      {np.mean(correct):.3f}" if correct else "  Accuracy: n/a")
    print(f"  IBEM:          {len(ibem)}/{len(ok)} ({len(ibem)/len(ok):.3f})")
    if flags:
        print(f"  ECS on IBEM:  {np.mean(flags):.3f} [{lo:.3f}, {hi:.3f}]  ({sum(flags)}/{len(flags)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["gpt4o", "claude", "both"], default="both")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    models = list(SUPPORTED_MODELS.items()) if args.model == "both" else [(args.model, SUPPORTED_MODELS[args.model])]

    from datasets import load_dataset
    print("[data] Loading ChartQA...")
    ds = load_dataset("HuggingFaceM4/ChartQA", split="test")

    # Prefer instances already processed by the Qwen pilot (images exist)
    existing_iids = set()
    pilot_file = f"{RESULTS_DIR}/chartqa_ecs_pilot.jsonl"
    pilot_ok_indices = []
    if Path(pilot_file).exists():
        for line in open(pilot_file):
            r = json.loads(line)
            if r.get("status") == "ok":
                existing_iids.add(r["instance_id"])
                pilot_ok_indices.append(r["chartqa_idx"])

    # Also find numeric-answer instances not yet processed
    rng = np.random.default_rng(args.seed)
    numeric_indices = []
    for i, r in enumerate(ds):
        label = r["label"][0] if r["label"] else ""
        try:
            float(label.replace(",", "").replace("%", ""))
            numeric_indices.append(i)
        except Exception:
            pass

    # Priority: already-rendered instances first, then new ones
    priority = [i for i in pilot_ok_indices if f"chartqa_{i}" in existing_iids]
    rest = [i for i in numeric_indices if i not in set(priority)]
    rng.shuffle(rest)
    selected = priority + list(rest)

    for model_tag, model_id in models:
        out_file = f"{RESULTS_DIR}/chartqa_ecs_{model_tag}.jsonl"
        done = set()
        if Path(out_file).exists():
            for line in open(out_file):
                try:
                    r = json.loads(line)
                    done.add(r["instance_id"])
                except Exception:
                    pass
        print(f"\n[{model_tag}] {len(done)} already done, target {args.n} ok")

        n_ok = sum(1 for line in open(out_file) if json.loads(line).get("status") == "ok") if Path(out_file).exists() else 0

        with open(out_file, "a") as fh:
            for chartqa_idx in selected:
                if n_ok >= args.n:
                    break
                iid = f"chartqa_{chartqa_idx}"
                if iid in done:
                    continue
                record = ds[int(chartqa_idx)]
                print(f"[{model_tag}] [{n_ok+1}/{args.n}] idx={chartqa_idx} Q={record['query'][:55]}")
                try:
                    result = process_instance(int(chartqa_idx), record, iid, model_tag, model_id)
                except Exception as e:
                    result = {"instance_id": iid, "model": model_tag, "status": "error",
                              "error": str(e), "question": record["query"]}
                    traceback.print_exc()
                fh.write(json.dumps(result) + "\n")
                fh.flush()
                if result.get("status") == "ok":
                    n_ok += 1
                    print(f"  base={result['base_raw']!r} edit={result['edit_raw']!r} "
                          f"ecs={result['ecs_pass']} correct={result['correct_base']}")
                else:
                    print(f"  SKIP: {result.get('status')}")

        all_recs = [json.loads(l) for l in open(out_file)]
        print_stats(all_recs, model_tag)


if __name__ == "__main__":
    main()
