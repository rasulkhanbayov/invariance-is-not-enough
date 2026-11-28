"""(1) cyclic-relabel vs swap flags split by base correctness; (2) ChartQA pilot: does ECS predict correctness?"""
import json, sys, numpy as np
GB = sys.argv[1]; sys.path.insert(0, GB)
from rendequiv_metrics import auroc
R=[json.loads(l) for l in open(f"{GB}/results/b9_cyclic_qwen7b_seed0_scored.jsonl")]
print("== cyclic relabel vs swap (Qwen2.5-VL-7B, m=6, N=150); flag = ECS<1 for that operator")
for cb in (True, False):
    S=[r for r in R if r['correct_base']==cb]
    print(f"  {'CORRECT' if cb else 'WRONG'} base n={len(S)}: swap flags {sum(r['ecs_by_operator']['swap_labels']<1 for r in S)}, cyclic flags {sum(r['ecs_by_operator']['cyclic_relabel']<1 for r in S)}")
print("== ChartQA pilots (base AND edit are matplotlib RE-PLOTS of the extracted table; correctness vs ChartQA gold)")
A={}; B={}
for f,D in (("chartqa_pilot_n300.jsonl",A),("chartqa_pilot_offset_n300.jsonl",B)):
    for r in map(json.loads, open(f"{GB}/results/{f}")):
        if r.get("status")=="ok" and r.get("ecs") is not None and r.get("correct_base") is not None: D[(r["chartqa_index"],r["model"])]=r
    for m in ("gpt-4o","claude-sonnet-4"):
        S=[r for k,r in D.items() if k[1]==m]; c=np.array([int(r["correct_base"]) for r in S]); e=np.array([float(r["ecs"]) for r in S])
        lp=np.array([r.get("base_mean_logprob") if r.get("base_mean_logprob") is not None else np.nan for r in S],float); ok=~np.isnan(lp)
        lpa = f"{auroc(lp[ok],c[ok]):.3f}" if ok.sum()>10 else "n/a (no logprobs)"
        print(f"  {f[:24]:24s} {m:16s} n={len(S)} acc={c.mean():.3f} AUROC(ECS)={auroc(e,c):.3f} AUROC(logprob)={lpa}")
for m in ("gpt-4o","claude-sonnet-4"):
    ks=[k for k in A if k in B and k[1]==m]; c=np.array([int(A[k]["correct_base"]) for k in ks]); e=np.array([(A[k]["ecs"]+B[k]["ecs"])/2 for k in ks])
    same=np.mean([A[k]["base_parsed"]==B[k]["base_parsed"] for k in ks])
    print(f"  joined two-edit ECS {m:16s} n={len(ks)} AUROC={auroc(e,c):.3f} (base answer identical across the two runs: {same:.3f})")
