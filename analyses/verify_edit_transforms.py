"""Independent check of every edit's answer-transform: regenerate the data of a seed WITHOUT rendering
(same rng stream as rendeq_edits.build_rend_equiv_dataset), recompute a*(g(D)) with the question program on
the edited data, and compare with the stored phi_g(a*). The generator's own check skips arithmetic
scale/offset; this one covers every non-identity edit. Also confirms instance ids match the manifest.
Run from the release root:  python analyses/verify_edit_transforms.py . 0"""
import sys, json
from collections import Counter
GB, SEED = sys.argv[1], int(sys.argv[2]); sys.path.insert(0, GB)
import numpy as np
import rendeq_edits as RE
from rendeq_generator import _answer_from_params
man = f"{GB}/rendeq_equiv_v1{'' if SEED == 0 else f'_seed{SEED}'}/manifest.jsonl"
ids = [json.loads(l)["instance_id"] for l in open(man)]
rng = np.random.default_rng(SEED); got = []; C = Counter(); bad = []
for fam in RE.PLOT_FAMILIES:
    cnt = att = 0
    while cnt < 50 and att < 250:
        att += 1
        diff = RE.Difficulty(n_series=int(rng.integers(3, 6)), n_points=int(rng.integers(5, 9)),
                             precision=int(rng.integers(0, 2)),
                             near_tie_gap=float(rng.choice([1.0, 2.0])) if rng.random() < 0.25 else None,
                             overlap=float(rng.uniform(0, 0.5)))
        inst = RE.make_instance(rng, fam, diff, K=8)
        if RE.self_check_instance(inst): continue
        edits = RE.build_edit_suite(inst.data, inst.question, inst.answer, rng)
        if not edits: continue
        got.append(inst.instance_id); cnt += 1
        q = inst.question
        for e in edits:
            if e.phi_type == "identity": continue
            try: rec = _answer_from_params(e.data, q).value
            except Exception as ex: C[(e.operator, q.qtype, "recompute_error")] += 1; continue
            if q.answer_type == "numeric":
                ok = abs(float(rec) - float(e.phi_answer)) <= 1e-6 * max(1.0, abs(float(e.phi_answer))) + 0.051
            else:
                ok = str(rec) == str(e.phi_answer)
            key = (e.operator, q.qtype + ("/" + q.params.get("op", "") if q.qtype == "arithmetic" else ""))
            C[key + (("ok" if ok else "MISMATCH"),)] += 1
            if not ok: bad.append((inst.instance_id, e.operator, rec, e.phi_answer))
print("instance ids identical to manifest:", got == ids, f"({len(got)} vs {len(ids)})")
for k in sorted(C): print(" ", k, C[k])
print("mismatches:", len(bad)); [print("  ", b) for b in bad[:15]]
