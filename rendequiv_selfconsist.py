"""
Self-consistency baseline (B3) for REND-EQUIV.

Runs the base render K times at temperature T>0 and measures
how often the model gives the same answer (high = confident,
same blind spot as REA for systematic errors).

Output records:
  {instance_id, family, qtype, answer_type, base_image,
   answers_raw: [K strings], answers_parsed: [K parsed],
   sc_rate: float [0,1], model, temperature, k}
"""
import argparse, json, os, sys, time
from collections import Counter
from typing import Optional

sys.path.insert(0, os.path.dirname(__file__))
from rendequiv_infer import (
    load_model_view, build_engine, _run_one,
    parse_answer, UNPARSEABLE, PROMPT_TEMPLATES
)


def run_selfconsist(
    manifest_path: str,
    img_dir: str,
    model_id: str,
    out_path: str,
    k: int = 8,
    temperature: float = 0.7,
    n: Optional[int] = None,
    seed: int = 0,
    backend: str = "hf",
    gpu_mem: float = 0.90,
):
    records = load_model_view(manifest_path, n=n)
    print(f"[sc] {len(records)} instances | model={model_id} T={temperature} K={k}")

    engine = build_engine(model_id, gpu_mem, backend)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        for idx, rec in enumerate(records):
            iid = rec["instance_id"]
            fam = rec["family"]
            q = rec["question"]
            atype = q.get("answer_type", "numeric")
            qtext = q.get("text", "")
            qtype = q.get("qtype", "")

            base_rend = rec["renderings"][0]
            base_img = os.path.join(img_dir, base_rend["image"])

            tmpl = PROMPT_TEMPLATES.get(qtype, PROMPT_TEMPLATES["value_read"])
            prompt = tmpl.format(question=qtext)

            answers_raw, answers_parsed = [], []
            for _ in range(k):
                try:
                    raw, _ = _run_one(engine, prompt, base_img, temperature, 64)
                except Exception as exc:
                    raw = f"ERROR:{exc}"
                parsed = parse_answer(raw, atype)
                answers_raw.append(raw)
                answers_parsed.append(parsed)

            # SC rate: fraction of valid answers that agree with the mode
            valid = [p for p in answers_parsed if p != UNPARSEABLE]
            if valid:
                mode = Counter(valid).most_common(1)[0][0]
                sc_rate = sum(1 for p in valid if p == mode) / len(valid)
            else:
                sc_rate = 0.0

            out_rec = {
                "instance_id": iid,
                "family": fam,
                "qtype": qtype,
                "answer_type": atype,
                "base_image": base_rend["image"],
                "model": model_id,
                "temperature": temperature,
                "k": k,
                "answers_raw": answers_raw,
                "answers_parsed": answers_parsed,
                "sc_rate": sc_rate,
            }
            fh.write(json.dumps(out_rec) + "\n")
            if (idx + 1) % 10 == 0:
                print(f"[sc] {idx+1}/{len(records)} done | sc_mean={sc_rate:.3f}")

    print(f"[sc] DONE -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=["hf", "vllm", "auto"], default="hf")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    args = ap.parse_args()

    run_selfconsist(
        manifest_path=args.manifest,
        img_dir=args.img_dir,
        model_id=args.model,
        out_path=args.out,
        k=args.k,
        temperature=args.temperature,
        n=args.n,
        seed=args.seed,
        backend=args.backend,
        gpu_mem=args.gpu_mem,
    )
