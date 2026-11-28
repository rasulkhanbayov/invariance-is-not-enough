"""Data preparation for the pre-registered GPU runs A-1..A-3
(acl2027_resubmission/analyses/preregistration_gpu_runs.md). Uses the unchanged generator.

  python prep_gpu_runs.py tables      # A-1: CSV table text per instance, seeds 0-4 -> a_runs/tables_seed{S}.jsonl
  python prep_gpu_runs.py bigoffset   # A-3: offset edit with delta = mean plotted value, seeds 0-4
                                      #      -> <seed dir>/bigoffset_manifest.jsonl (+ images in <seed dir>/images)
  python prep_gpu_runs.py power       # A-2: new seeds 5-28, value-read and arithmetic questions only
                                      #      -> rendeq_power_seed{S}/ (manifest.jsonl + images)

Every seed is regenerated with the generator's own rng stream (the same loop as build_rend_equiv_dataset; verified
to reproduce the released instance ids exactly), so instance ids match the released manifests."""
import json, os, sys
import numpy as np
from multiprocessing import Pool
import rendeq_edits as RE
from rendeq_generator import render_instance, _instance_record, _answer_from_params

HERE = os.path.dirname(os.path.abspath(__file__))
def seed_dir(s): return os.path.join(HERE, "rendeq_equiv_v1" if s == 0 else f"rendeq_equiv_v1_seed{s}")

def regenerate(seed, keep=None, render_dir=None, n_per_family=50, K=8):
    """Yield (inst, edits) exactly as build_rend_equiv_dataset builds them. If render_dir is given, kept instances
    are rendered (K styles + edits) there. `keep(inst)` filters what is yielded/rendered; the rng stream is unaffected."""
    rng = np.random.default_rng(seed)
    for fam in RE.PLOT_FAMILIES:
        cnt = att = 0
        while cnt < n_per_family and att < n_per_family * 5:
            att += 1
            diff = RE.Difficulty(n_series=int(rng.integers(3, 6)), n_points=int(rng.integers(5, 9)),
                                 precision=int(rng.integers(0, 2)),
                                 near_tie_gap=float(rng.choice([1.0, 2.0])) if rng.random() < 0.25 else None,
                                 overlap=float(rng.uniform(0, 0.5)))
            inst = RE.make_instance(rng, fam, diff, K=K)
            if RE.self_check_instance(inst): continue
            edits = RE.build_edit_suite(inst.data, inst.question, inst.answer, rng)
            if not edits: continue
            cnt += 1
            if keep is not None and not keep(inst): continue
            yield inst, edits

def fmt(v): return f"{float(v):g}"

def table_text(d):
    v = np.asarray(d.values, float)
    if d.family in ("grouped_bar", "stacked_bar"):
        rows = ["group," + ",".join(f"S{j+1}" for j in range(v.shape[1]))]
        rows += [f"{lab}," + ",".join(fmt(x) for x in v[i]) for i, lab in enumerate(d.labels)]
    elif d.family == "line":
        xs = list(d.x) if d.x is not None else list(range(v.shape[1]))
        rows = ["series," + ",".join(fmt(x) for x in xs)]
        rows += [f"{lab}," + ",".join(fmt(x) for x in v[i]) for i, lab in enumerate(d.labels)]
    else:
        rows = ["label,value"] + [f"{lab},{fmt(x)}" for lab, x in zip(d.labels, v)]
    return "\n".join(rows)

def manifest_ids(seed):
    return [json.loads(l)["instance_id"] for l in open(os.path.join(seed_dir(seed), "manifest.jsonl"))]

def do_tables():
    os.makedirs(os.path.join(HERE, "a_runs"), exist_ok=True)
    for s in range(5):
        out, ids = [], []
        for inst, _ in regenerate(s):
            ids.append(inst.instance_id); q = inst.question
            out.append({"seed": s, "instance_id": inst.instance_id, "family": inst.data.family, "qtype": q.qtype,
                        "answer_type": q.answer_type, "question": q.text, "table": table_text(inst.data)})
        assert ids == manifest_ids(s), f"seed {s}: regenerated ids differ from manifest"
        with open(os.path.join(HERE, "a_runs", f"tables_seed{s}.jsonl"), "w") as fh:
            for r in out: fh.write(json.dumps(r) + "\n")
        print(f"tables seed {s}: {len(out)} instances")

def bigoffset_seed(s):
    sd = seed_dir(s); man = {json.loads(l)["instance_id"]: json.loads(l) for l in open(os.path.join(sd, "manifest.jsonl"))}
    img_dir = os.path.join(sd, "images"); recs, ids, bad = [], [], 0
    for inst, _ in regenerate(s):
        ids.append(inst.instance_id); q = inst.question
        if q.answer_type != "numeric" or q.qtype not in ("value_read", "arithmetic"): continue
        if q.qtype == "arithmetic" and q.params.get("op") == "difference": continue
        if inst.data.family == "pie" and q.qtype == "value_read": continue
        delta = round(float(np.mean(np.asarray(inst.data.values, float))), 1)
        e = RE.edit_offset(inst.data, q, inst.answer, delta=delta)
        if e is None: continue
        e.edit_id = "offset_mean"
        chk = _answer_from_params(e.data, q).value          # independent recomputation of phi_g(a*)
        if abs(float(chk) - float(e.phi_answer)) > 1e-6 * max(1.0, abs(float(e.phi_answer))) + 0.051: bad += 1
        RE.render_edit(e, inst, img_dir)
        rec = dict(man[inst.instance_id]); rec["edits"] = [RE._edit_record(e, img_dir)]
        recs.append(rec)
    assert ids == list(man), f"seed {s}: regenerated ids differ from manifest"
    with open(os.path.join(sd, "bigoffset_manifest.jsonl"), "w") as fh:
        for r in recs: fh.write(json.dumps(r, default=str) + "\n")
    return s, len(recs), bad

def keep_numeric(inst):
    q = inst.question
    return q.answer_type == "numeric" and q.qtype in ("value_read", "arithmetic") and not (inst.data.family == "pie" and q.qtype == "value_read")

def power_seed(s):
    out = os.path.join(HERE, f"rendeq_power_seed{s}"); img = os.path.join(out, "images"); os.makedirs(img, exist_ok=True)
    n = vf = 0
    with open(os.path.join(out, "manifest.jsonl"), "w") as fh:
        for inst, edits in regenerate(s, keep=keep_numeric):
            if RE.verify_edit_suite(inst.data, inst.question, inst.answer, edits): vf += 1
            render_instance(inst, img, prefix="")
            recs = []
            for e in edits:
                RE.render_edit(e, inst, img); recs.append(RE._edit_record(e, img))
            rec = _instance_record(inst); rec["split"] = "in_style"; rec["edits"] = recs
            fh.write(json.dumps(rec, default=str) + "\n"); n += 1
    json.dump({"seed": s, "n_written": n, "n_verify_warnings": vf, "filter": "value_read+arithmetic, no pie value_read",
               "generator": "rendeq_edits.build_rend_equiv_dataset loop, unchanged"}, open(os.path.join(out, "build_meta.json"), "w"), indent=2)
    return s, n, vf

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tables": do_tables()
    elif cmd == "bigoffset":
        with Pool(5) as p:
            for s, n, bad in p.imap_unordered(bigoffset_seed, range(5)): print(f"bigoffset seed {s}: {n} edits, transform mismatches {bad}", flush=True)
    elif cmd == "power":
        seeds = [int(x) for x in sys.argv[2:]] or list(range(5, 29))
        with Pool(min(24, len(seeds))) as p:
            for s, n, vf in p.imap_unordered(power_seed, seeds): print(f"power seed {s}: {n} instances, verify warnings {vf}", flush=True)
