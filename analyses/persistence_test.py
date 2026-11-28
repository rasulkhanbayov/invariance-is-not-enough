"""Offline, uses ground truth a*. For each WRONG numeric base answer with scale+offset edits:
is there ONE affine map e(x)=alpha x+beta with e(a*)=y0, e(c a*)=y1 AND e(a*+d)=y2?
(alpha,beta) fixed by the first two points; the third is a falsifiable prediction."""
import json, sys
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
from rendequiv_score import load_manifest_gt, answers_equal
GB = sys.argv[1]
runs = [(p, f"{GB}/results/{p}_seed{s}.jsonl", f"{GB}/rendeq_equiv_v1{'' if s==0 else f'_seed{s}'}/manifest.jsonl")
        for p, seeds in [("e1_qwen7b",[0,1,2]),("qwen3b",[0,1,2,3,4]),("internvl2",[0,1,2,3,4])] for s in seeds]
def num(x):
    try: return float(str(x).replace(",",""))
    except: return None
def close(u,v,tol): return abs(u-v) <= tol*max(abs(v),1e-9)
T = defaultdict(lambda: defaultdict(int))
for model, pred, man in runs:
    gt = load_manifest_gt(man); raw = {json.loads(l)["instance_id"]: json.loads(l) for l in open(man)}
    P = defaultdict(dict); B = {}
    for l in open(pred):
        r = json.loads(l)
        if r.get("edit_operator"): P[r["instance_id"]][r["edit_operator"]] = r; B[r["instance_id"]] = r["base_parsed"]
    for iid, by in P.items():
        g = gt.get(iid)
        if not g or g["answer_type"] != "numeric" or "scale" not in by or "offset" not in by: continue
        eds = {e["operator"]: e for e in raw[iid]["edits"]}
        if eds["scale"]["phi_type"]!="multiplicative" or eds["offset"]["phi_type"]!="additive": continue
        a = float(g["answer"]); y0,y1,y2 = num(B[iid]), num(by["scale"]["edit_parsed"]), num(by["offset"]["edit_parsed"])
        if None in (y0,y1,y2) or answers_equal(str(y0), str(a), "numeric"): continue
        c = float(eds["scale"]["params"]["c"]); d = float(eds["offset"]["params"].get("eff_delta", eds["offset"]["params"]["delta"]))
        t = T[model]; t["wrong_n"] += 1
        if iid.startswith('pie_value_read'): t['of_which_pie_value_read'] += 1
        if abs(a) < 1e-9: t["a*=0_skipped"] += 1; continue
        al = (y1-y0)/((c-1)*a); be = y0 - al*a; pred2 = al*(a+d)+be
        const = close(y1,y0,0.05) and close(y2,y0,0.05)
        for tol in (0.05, 0.10):
            if close(y2, pred2, tol) or (abs(pred2)<1e-9 and abs(y2)<1e-9): t[f"affine_persistent@{int(tol*100)}%"] += 1
        t["of_which_constant_answer(alpha~0)"] += const
        t["pure_scale_bias(beta~0,alpha!=1)"] += close(y0, al*a, 0.05) and close(y2, pred2, 0.05) and not close(al,1,0.05)
for m,t in T.items(): print(m, dict(t))
