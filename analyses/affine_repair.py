"""Offline test: can the {scale, offset} pair RECOVER a* label-free under the affine error model?
y0=e(a), y1=e(c a), y2=e(a+d) with e(x)=alpha x+beta  =>  a_hat = d (y1-y0) / ((c-1)(y2-y0)).
Policy: keep base answer if ECS is fully consistent; otherwise replace it with a_hat (when defined)."""
import json, sys
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
from rendequiv_score import load_manifest_gt, apply_phi_g, answers_equal, UNPARSEABLE
GB = sys.argv[1]
runs = [(f"{GB}/results/{p}_seed{s}.jsonl", f"{GB}/rendeq_equiv_v1{'' if s==0 else f'_seed{s}'}/manifest.jsonl")
        for p, seeds in [("e1_qwen7b",[0,1,2]),("qwen3b",[0,1,2,3,4]),("internvl2",[0,1,2,3,4])] for s in seeds]
if len(sys.argv) > 2: runs = [(sys.argv[2], f"{GB}/rendeq_equiv_v1/manifest.jsonl")]
def num(x):
    try: return float(str(x).replace(",",""))
    except: return None
tot = defaultdict(int)
for pred, man in runs:
    model = pred.split("/")[-1].split("_seed")[0]
    m = json.load(open(man.replace("manifest.jsonl","build_meta.json"))) if False else None
    gt = load_manifest_gt(man)
    raw = {json.loads(l)["instance_id"]: json.loads(l) for l in open(man)}
    P = defaultdict(list)
    for l in open(pred):
        r = json.loads(l)
        if r.get("record_type","ecs") == "ecs" and r.get("edit_operator"): P[r["instance_id"]].append(r)
    for iid, recs in P.items():
        g = gt.get(iid); 
        if not g or g["answer_type"] != "numeric": continue
        eds = {e["operator"]: e for e in raw[iid]["edits"]}
        if "scale" not in eds or "offset" not in eds: continue
        if eds["scale"]["phi_type"]!="multiplicative" or eds["offset"]["phi_type"]!="additive": continue
        byop = {r["edit_operator"]: r for r in recs}
        if "scale" not in byop or "offset" not in byop: continue
        y0, y1, y2 = num(recs[0]["base_parsed"]), num(byop["scale"]["edit_parsed"]), num(byop["offset"]["edit_parsed"])
        if None in (y0,y1,y2): continue
        c = float(eds["scale"]["params"]["c"]); d = float(eds["offset"]["params"].get("eff_delta", eds["offset"]["params"]["delta"]))
        a = g["answer"]
        base_ok = answers_equal(str(y0), str(a), "numeric")
        cons = answers_equal(str(y1), str(c*y0), "numeric") and answers_equal(str(y2), str(y0+d), "numeric")
        k = f"{model}|{'ok' if base_ok else 'WRONG'}"
        tot[k+"|n"] += 1
        if cons:
            tot[k+"|consistent(kept)"] += 1; final_ok = base_ok
        else:
            tot[k+"|flagged"] += 1
            if abs(y2-y0) < 1e-9: tot[k+"|flagged_alpha0_unrecoverable"] += 1; final_ok = base_ok
            else:
                ah = d*(y1-y0)/((c-1)*(y2-y0)); fix = answers_equal(str(round(ah,4)), str(a), "numeric")
                tot[k+"|flagged_repaired_correct"] += fix; final_ok = fix
        tot[k+"|final_ok"] += final_ok
for k in sorted(tot): print(f"{k:55s} {tot[k]}")
