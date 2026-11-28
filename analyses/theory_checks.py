"""Theory audit (prompt 5): machine checks of every algebraic claim kept or added.

1. Centralizer sizes in S_m: swap 2(m-2)!, m-cycle m, constant map to r (delete-max) (m-1)!.
2. Completeness of swap suites: one swap never complete; swaps (A B),(B C) leave (m-3)!;
   a chain of m-1 swaps leaves only the identity (so "no set of swaps is complete" is false).
3. Composed-edit remark: C(f) cap C(g) subset of C(f o g), and the S_5 example.
4. Affine residuals (sympy): scale beta(1-c), offset delta(alpha-1); tolerant thresholds.
"""
import itertools, math
import sympy as sp

def perms(m): return list(itertools.permutations(range(m)))
def comp(p, q): return tuple(p[q[i]] for i in range(len(q)))      # p o q
def cent(G, P):  return [e for e in P if all(comp(e, g) == comp(g, e) for g in G)]
def transp(m, a, b):
    p = list(range(m)); p[a], p[b] = b, a; return tuple(p)
def cycle(m): return tuple((i + 1) % m for i in range(m))

print("1. centralizer sizes")
for m in range(3, 8):
    P = perms(m); s = transp(m, 0, 1); c = cycle(m)
    ns, nc = len(cent([s], P)), len(cent([c], P))
    # constant map to label r: e o const_r = const_e(r), const_r o e = const_r  -> e(r)=r
    nconst = sum(1 for e in P if e[1] == 1)
    print(f"  m={m}: |C(swap)|={ns} pred {2*math.factorial(m-2)}  |C(cycle)|={nc} pred {m}  "
          f"|C(const_r)|={nconst} pred {math.factorial(m-1)}  swap in own C: {s in cent([s],P)}")

print("2. swap suites")
for m in range(3, 8):
    P = perms(m)
    two = cent([transp(m, 0, 1), transp(m, 1, 2)], P)
    chain = cent([transp(m, i, i + 1) for i in range(m - 1)], P)
    print(f"  m={m}: {{(01),(12)}} leaves {len(two)} (pred {math.factorial(m-3)}); "
          f"chain of {m-1} swaps leaves {len(chain)}")

print("3. composition remark (exhaustive over all pairs, m<=5)")
for m in range(3, 6):   # m=6 is 720^2 pairs, too slow to enumerate here
    P = perms(m); bad = 0
    for f in P:
        for g in P:
            if not set(cent([f, g], P)) <= set(cent([comp(f, g)], P)): bad += 1
    print(f"  m={m}: violations of C(f) cap C(g) <= C(f o g): {bad}")
P = perms(5); s = transp(5, 0, 1); c = cycle(5)
print("  S_5 swap+5-cycle jointly:", len(cent([s, c], P)), "| composition:", len(cent([comp(s, c)], P)))

print("4. affine residuals")
a, al, be, c, d, tau = sp.symbols("a alpha beta c delta tau")
e = lambda x: al * x + be
r_scale = sp.simplify(e(c * a) - c * e(a)); r_off = sp.simplify(e(a + d) - (e(a) + d))
print("  scale residual:", sp.factor(r_scale), "| offset residual:", sp.factor(r_off))
print("  joint solution:", sp.solve([r_scale, r_off], [al, be], dict=True), "(c!=1, delta!=0)")
# relative residual d(x,y)=|x-y|/|y| against target y = phi(yhat)
yh = sp.symbols("yhat")
print("  scale: rel = |beta||c-1| / (|c||yhat|); c=2 -> detect iff |beta| > 2 tau |yhat|")
print("  offset: rel = |delta||alpha-1| / |yhat+delta| -> detect iff |alpha-1| > tau|yhat+delta|/|delta|")
for yv in (20, 50, 100):
    print(f"    yhat={yv}: scale needs |beta|>{2*0.05*yv:.1f}; offset(delta=10) needs |alpha-1|>{0.05*(yv+10)/10:.2f}")
