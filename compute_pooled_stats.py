"""
Compute pooled 3-seed stats for Qwen2.5-VL-7B across v1, v2, v3.
Prints LaTeX-ready numbers for paper tables.
"""
import json, numpy as np, sys, os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))
from rendequiv_metrics import auroc, bootstrap_ci, risk_coverage

def load_scored(path):
    return [json.loads(l) for l in open(path)]

def pooled_stats(datasets):
    pooled = []
    for ds in datasets:
        pooled.extend(ds)
    n = len(pooled)

    # Accuracy
    acc = np.mean([r['correct_base'] for r in pooled])

    # IBEM
    ibem = [r for r in pooled if r.get('ibem_flag')]
    n_ibem = len(ibem)

    # ECS flag on IBEM
    ecs_ibem = np.array([r['ecs'] for r in ibem])
    ecs_flag_ibem = float(np.mean(ecs_ibem < 0.5)) if n_ibem > 0 else 0.0
    if n_ibem > 0:
        flag_vals = (ecs_ibem < 0.5).astype(float)
        _, ci_lo, ci_hi = bootstrap_ci(flag_vals, stat=np.mean, n_boot=2000, seed=0)
    else:
        ci_lo = ci_hi = 0.0

    # AUROC + RC-AUC
    valid = [r for r in pooled if not np.isnan(r.get('rea', np.nan)) and not np.isnan(r.get('ecs', np.nan))]
    rea_arr = np.array([r['rea'] for r in valid])
    ecs_arr = np.array([r['ecs'] for r in valid])
    correct_arr = np.array([int(r['correct_base']) for r in valid])
    comb_arr = np.minimum(rea_arr, ecs_arr)

    auroc_rea = auroc(rea_arr, correct_arr)
    auroc_ecs = auroc(ecs_arr, correct_arr)
    auroc_comb = auroc(comb_arr, correct_arr)

    _, _, rc_rea = risk_coverage(rea_arr, correct_arr)
    _, _, rc_ecs = risk_coverage(ecs_arr, correct_arr)
    _, _, rc_comb = risk_coverage(comb_arr, correct_arr)

    # E3 by type
    by_type = defaultdict(list)
    for r in ibem:
        for phi_type, ecs_val in (r.get('ecs_by_type') or {}).items():
            by_type[phi_type].append(ecs_val)

    # E4 calibration
    n_hi_conf = sum(1 for r in pooled if r.get('rea', 0) >= 0.75)
    hi_conf = [r for r in pooled if r.get('rea', 0) >= 0.75]
    acc_hi = np.mean([r['correct_base'] for r in hi_conf]) if hi_conf else np.nan

    # ECE (simplified: |mean_signal - acc| in hi-conf region)
    rea_hi = np.mean([r['rea'] for r in hi_conf]) if hi_conf else np.nan
    comb_hi = np.mean([min(r['rea'], r['ecs']) for r in hi_conf if not np.isnan(r.get('ecs', np.nan))]) if hi_conf else np.nan

    return {
        'n': n,
        'acc': acc,
        'n_ibem': n_ibem,
        'ibem_rate': n_ibem / n,
        'ecs_flag_ibem': ecs_flag_ibem,
        'ci_lo': ci_lo,
        'ci_hi': ci_hi,
        'auroc_rea': auroc_rea,
        'auroc_ecs': auroc_ecs,
        'auroc_comb': auroc_comb,
        'rc_rea': rc_rea,
        'rc_ecs': rc_ecs,
        'rc_comb': rc_comb,
        'e3': {t: {'n': len(v), 'flag_rate': np.mean(np.array(v) < 0.5), 'mean_ecs': np.mean(v)}
               for t, v in sorted(by_type.items())},
        'n_hi_conf': n_hi_conf,
        'acc_hi': acc_hi,
    }

def main():
    paths = {
        'v1': '/ephemeral/3-ACL/results/e1_qwen7b_seed0_scored.jsonl',
        'v2': '/ephemeral/3-ACL/results/e1_qwen7b_v2_seed0_scored.jsonl',
        'v3': '/ephemeral/3-ACL/results/e1_qwen7b_v3_seed0_scored.jsonl',
    }

    datasets = {}
    for name, path in paths.items():
        if os.path.exists(path):
            datasets[name] = load_scored(path)
            print(f'[pooled] Loaded {name}: {len(datasets[name])} scored instances')
        else:
            print(f'[pooled] WARNING: {name} not found at {path}')

    if not datasets:
        print('No datasets found!')
        return

    stats = pooled_stats(list(datasets.values()))

    print(f'\n=== POOLED STATS ({", ".join(datasets.keys())}): N={stats["n"]} ===')
    print(f'Accuracy: {stats["acc"]:.3f}')
    print(f'IBEM: {stats["n_ibem"]} ({stats["ibem_rate"]:.3f})')
    print(f'ECS flag on IBEM: {stats["ecs_flag_ibem"]:.3f} [{stats["ci_lo"]:.3f}, {stats["ci_hi"]:.3f}]')
    print(f'AUROC: REA={stats["auroc_rea"]:.3f}, ECS={stats["auroc_ecs"]:.3f}, combined={stats["auroc_comb"]:.3f}')
    print(f'RC-AUC: REA={stats["rc_rea"]:.3f}, ECS={stats["rc_ecs"]:.3f}, combined={stats["rc_comb"]:.3f}')
    print(f'Hi-conf region: N={stats["n_hi_conf"]}, acc={stats["acc_hi"]:.3f}')

    print('\nE3 by edit type:')
    for t, d in stats['e3'].items():
        print(f'  {t:15s}  N={d["n"]:3d}  flag={d["flag_rate"]:.3f}  mean_ECS={d["mean_ecs"]:.3f}')

    print('\n--- LaTeX for Table 1 (pooled) ---')
    print(f'REA     & {stats["auroc_rea"]:.3f} & 0.000 & {stats["rc_rea"]:.3f} \\\\')
    print(f'ECS     & {stats["auroc_ecs"]:.3f} & {stats["ecs_flag_ibem"]:.3f} & {stats["rc_ecs"]:.3f} \\\\')
    print(f'Combined& {stats["auroc_comb"]:.3f} & {stats["ecs_flag_ibem"]:.3f} & {stats["rc_comb"]:.3f} \\\\')

    # Save to JSON
    out = '/ephemeral/3-ACL/results/pooled_qwen7b_stats.json'
    with open(out, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f'\n[pooled] Saved to {out}')

if __name__ == '__main__':
    main()
