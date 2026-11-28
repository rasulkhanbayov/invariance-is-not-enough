"""A-1 (pre-registered): ask a Qwen2.5-VL model each REND-EQUIV question over the chart's data table as TEXT
(no image), with the paper's answer-format instructions and parser. Output: one JSONL record per instance.

  python a1_table_infer.py --model Qwen/Qwen2.5-VL-7B-Instruct --tables a_runs/tables_seed0.jsonl ... --out results/a1_table_qwen7b.jsonl
"""
import argparse, json, time
import torch
from rendequiv_infer import PROMPT_TEMPLATES, parse_answer

CACHE = __import__("os").environ.get("HF_HOME")  # None = the transformers default cache

def build_prompt(r):
    p = PROMPT_TEMPLATES.get(r["qtype"], PROMPT_TEMPLATES["value_read"]).format(question=r["question"])
    p = p.replace("Look at the chart carefully.", "Here is the data behind a chart, as a table:\n" + r["table"] + "\n")
    return p.replace("as it appears in the chart", "as it appears in the table")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tables", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--max-new-tokens", type=int, default=64); ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float16
    proc = AutoProcessor.from_pretrained(a.model, cache_dir=CACHE)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=dt, device_map="auto", cache_dir=CACHE).eval()
    rows = [json.loads(l) for f in a.tables for l in open(f)]
    if a.limit: rows = rows[:a.limit]
    n_ok = 0; t0 = time.time()
    with open(a.out, "w") as fh:
        for i, r in enumerate(rows):
            msgs = [{"role": "user", "content": [{"type": "text", "text": build_prompt(r)}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[text], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=a.max_new_tokens, do_sample=False,
                                     output_scores=True, return_dict_in_generate=True)
            gen = out.sequences[0][inp["input_ids"].shape[1]:]
            raw = proc.decode(gen, skip_special_tokens=True)
            lps = [torch.log_softmax(s[0].float(), -1)[t].item() for s, t in zip(out.scores, gen.tolist())]
            parsed = parse_answer(raw, r["answer_type"]); n_ok += parsed != "__UNPARSEABLE__"
            fh.write(json.dumps({"seed": r["seed"], "instance_id": r["instance_id"], "model": a.model, "table_raw": raw,
                                 "table_parsed": parsed, "table_mean_logprob": sum(lps) / len(lps) if lps else None}) + "\n")
            if (i + 1) % 100 == 0 or i == len(rows) - 1:
                print(f"[a1] {i+1}/{len(rows)} parse={n_ok/(i+1):.1%} {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
