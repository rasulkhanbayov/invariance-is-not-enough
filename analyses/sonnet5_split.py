import json, sys
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
from rendequiv_score import load_manifest_gt, apply_phi_g, answers_equal, UNPARSEABLE
gt = load_manifest_gt(sys.argv[2])
P = defaultdict(list)
for l in open(sys.argv[3]):
    r = json.loads(l); P[r["instance_id"]].append(r)
st = defaultdict(lambda: {"c":[0,0], "w":[0,0]})  # [flagged, n]
inst = {"c":[0,0],"w":[0,0]}
EXCL = len(sys.argv) > 4 and sys.argv[4] == '--exclude-pie-valueread'
for iid, recs in P.items():
    if EXCL and iid.startswith('pie_value_read'): continue
    g = gt.get(iid)
    if not g: continue
    b = recs[0].get("base_parsed", UNPARSEABLE)
    if b in (UNPARSEABLE, None): continue
    ok = "c" if answers_equal(str(b), str(g["answer"]), g["answer_type"]) else "w"
    anyflag = False; anyapp=False
    for r in recs:
        eid, op = r.get("edit_id"), r.get("edit_operator")
        if not eid or not op or eid not in g["edit_phi"]: continue
        e = r.get("edit_parsed", UNPARSEABLE)
        if e in (UNPARSEABLE, None): continue
        ph = g["edit_phi"][eid]; t = apply_phi_g(str(b), ph["phi_type"], ph["params"], g["answer_type"])
        if t in (None, UNPARSEABLE): continue
        f = not answers_equal(str(e), str(t), g["answer_type"])
        st[op][ok][0] += f; st[op][ok][1] += 1; anyflag |= f; anyapp=True
    if anyapp: inst[ok][0]+=anyflag; inst[ok][1]+=1
print(f"base accuracy: {inst['c'][1]}/{inst['c'][1]+inst['w'][1]}")
for op in ["zoom","swap_labels","delete_max","offset","scale"]:
    d=st[op]; print(f"{op:12s} flag|WRONG base {d['w'][0]}/{d['w'][1]}  flag|CORRECT base {d['c'][0]}/{d['c'][1]}")
print(f"ANY edit flags: on wrong {inst['w'][0]}/{inst['w'][1]}  on correct {inst['c'][0]}/{inst['c'][1]}")
