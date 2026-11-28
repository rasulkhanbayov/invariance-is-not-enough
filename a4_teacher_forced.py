"""A-4 (pre-registered): teacher-force the EXISTING base answers of a Qwen2.5-VL model on its base image with the
paper's prompt, and score only the answer-value tokens (after any 'Answer:' prefix).
Per instance: value-token mean/min/sum log-prob, mean token entropy, and the mean over ALL generated tokens incl. the
end token, which must reproduce the stored base_mean_logprob (pre-registered check).

  python a4_teacher_forced.py --model Qwen/Qwen2.5-VL-7B-Instruct --results results/e1_qwen7b_seed0.jsonl ... --out results/a4_tf_qwen7b.jsonl
"""
import argparse, json, os, re, time
import torch
from rendequiv_infer import PROMPT_TEMPLATES, load_image_pil

CACHE = __import__("os").environ.get("HF_HOME")  # None = the transformers default cache
HERE = os.path.dirname(os.path.abspath(__file__))
def img_dir(seed): return os.path.join(HERE, "rendeq_equiv_v1" if int(seed) == 0 else f"rendeq_equiv_v1_seed{seed}", "images")
ANS = re.compile(r"(?i)answer\s*:\s*")

def value_span(raw):
    """Character span of the answer value: text after the last 'Answer:' on its line, else the stripped text."""
    last = None
    for m in ANS.finditer(raw): last = m
    if last is not None:
        end = raw.find("\n", last.end()); end = len(raw) if end < 0 else end
        s, e = last.end(), end
    else:
        s, e = 0, len(raw)
    while s < e and raw[s].isspace(): s += 1
    while e > s and raw[e - 1].isspace(): e -= 1
    return s, e

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float16
    proc = AutoProcessor.from_pretrained(a.model, cache_dir=CACHE); tok = proc.tokenizer
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=dt, device_map="auto", cache_dir=CACHE).eval()
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    base = {}
    for f in a.results:
        for l in open(f):
            r = json.loads(l)
            if r.get("record_type") == "invariance" and int(r.get("style_idx", -1)) == 0:
                base[(int(r["seed"]), r["instance_id"])] = r
    keys = sorted(base)[: a.limit] if a.limit else sorted(base)
    t0 = time.time()
    with open(a.out, "w") as fh:
        for i, k in enumerate(keys):
            r = base[k]; raw = r["base_raw"]
            prompt = PROMPT_TEMPLATES.get(r["qtype"], PROMPT_TEMPLATES["value_read"]).format(question=r["question_text"])
            msgs = [{"role": "user", "content": [{"type": "image", "image": load_image_pil(os.path.join(img_dir(k[0]), r["base_image"]))},
                                                  {"type": "text", "text": prompt}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            imgs, vids = process_vision_info(msgs)
            inp = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt")
            enc = tok(raw, add_special_tokens=False, return_offsets_mapping=True)
            resp = enc["input_ids"] + [end_id]; offs = enc["offset_mapping"] + [(len(raw), len(raw))]
            P = inp["input_ids"].shape[1]
            ids = torch.cat([inp["input_ids"], torch.tensor([resp])], dim=1)
            feed = {kk: v for kk, v in inp.items() if kk not in ("input_ids", "attention_mask")}
            # sequence-aligned extras (e.g. mm_token_type_ids in transformers 5.x) must cover the appended answer tokens
            for kk, v in list(feed.items()):
                if torch.is_tensor(v) and v.dim() == 2 and v.shape == inp["input_ids"].shape:
                    feed[kk] = torch.cat([v, torch.zeros((1, len(resp)), dtype=v.dtype)], dim=1)
            with torch.no_grad():
                logits = model(input_ids=ids.to(model.device), attention_mask=torch.ones_like(ids).to(model.device),
                               **{kk: v.to(model.device) for kk, v in feed.items()}).logits[0, P - 1: P - 1 + len(resp)].float()
            lp = torch.log_softmax(logits, -1); tlp = lp[torch.arange(len(resp)), torch.tensor(resp)].tolist()
            ent = (-(lp.exp() * lp).sum(-1)).tolist()
            s, e = value_span(raw)
            vi = [j for j, (a0, b0) in enumerate(offs[:-1]) if a0 < e and b0 > s]
            rec = {"seed": k[0], "instance_id": k[1], "model": a.model, "stored_mean_logprob": r.get("base_mean_logprob"),
                   "tf_full_mean": sum(tlp) / len(tlp), "tf_mean_no_end": sum(tlp[:-1]) / max(len(tlp) - 1, 1),
                   "n_value_tokens": len(vi),
                   "value_mean": sum(tlp[j] for j in vi) / len(vi) if vi else None,
                   "value_min": min(tlp[j] for j in vi) if vi else None,
                   "value_sum": sum(tlp[j] for j in vi) if vi else None,
                   "value_entropy_mean": sum(ent[j] for j in vi) / len(vi) if vi else None}
            fh.write(json.dumps(rec) + "\n")
            if (i + 1) % 100 == 0 or i == len(keys) - 1:
                print(f"[a4] {i+1}/{len(keys)} {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
