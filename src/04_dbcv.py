"""Verification of DBCV and separation of its row-order effect from that of HDBSCAN."""
import sys; from core import *; from dbcv import *; from dbcv_reference import dbcv_ref
from sklearn.datasets import make_blobs, make_moons
rng = np.random.default_rng(SEED + 30); o = {}
def syn():
    B = lambda c, s, n: rng.normal(c, s, (n, 2))
    yield "Two separated Gaussians", np.vstack([B((0, 0), .5, 120), B((10, 10), .5, 120)]), np.repeat([0, 1], 120)
    X, y = make_moons(240, noise=.05, random_state=0); yield "Two moons, true labels", X, y
    yield "Two moons, split by K-Means-like cut", X, (X[:, 0] > .5).astype(int)
    X, y = make_blobs(240, centers=[(0, 0), (1, 1)], cluster_std=1., random_state=0); yield "Overlapping Gaussians", X, y
    X = np.vstack([B((0, 0), .5, 100), B((10, 10), .5, 100), rng.uniform(-4, 14, (40, 2))]); y = np.r_[np.repeat([0, 1], 100), np.full(40, -1)]; yield "Separated Gaussians + 40 noise points", X, y
    yield "Separated Gaussians, random labels", X[:200], rng.integers(0, 2, 200)
o["synthetic"] = []
for nm, X, y in syn():
    for grid in (None, .5):
        Q = X if grid is None else np.round(X / grid) * grid; P = [np.arange(len(Q))] + [rng.permutation(len(Q)) for _ in range(20)]
        a = [dbcv(Q[i], y[i]) for i in P]; b = [dbcv(Q[i], y[i], "kruskal") for i in P]
        r = [dbcv_ref(Q[i], y[i], t) for t in ("prim", "kruskal", "boruvka") for i in P[:3]]
        o["synthetic"].append(dict(data=nm, rounded=grid is not None, prim=[min(a), np.median(a), max(a)], kruskal=[min(b), np.median(b), max(b)], ref=[min(r), max(r)], maxdiff=float(max(np.ptp(a + b + r), 0)), ref_vs_kr=float(abs(r[3] - b[0]))))
        print(o["synthetic"][-1], flush=True)
d = load(); X = d[F].values.astype(float); Z = zscore(X); N = len(Z); L = labels(Z)
i = np.sort(rng.choice(N, 700, replace=False)); l = labels(Z[i], mcs=5)
o["village_check"] = [dbcv(Z[i], l, "kruskal"), dbcv_ref(Z[i], l, "kruskal"), dbcv(Z[i], l), dbcv_ref(Z[i], l, "prim")]
# tiny jitter removes ties between raw distances; ties created by shared core distances remain
jt = []
for _ in range(30):
    Q = Z + rng.normal(0, 1e-7, Z.shape); q = rng.permutation(N); jt.append([dbcv(Q, L), dbcv(Q, L, "kruskal"), dbcv(Q[q], L[q])])
o["jitter"] = jt; print("jitter agree", np.ptp(np.array(jt), axis=1).max(), np.array(jt)[:, 0].min(), np.array(jt)[:, 0].max())
C1 = Z[L == 1]; D = np.round(cdist(C1, C1)[np.triu_indices(len(C1), 1)], 12); o["ties"] = dict(pairs=len(D), distinct=len(np.unique(D)), zero=int((D == 0).sum()))
u = d.drop_duplicates(F).index.values; o["unique_orders"] = []
for _ in range(50):
    q = rng.permutation(u); o["unique_orders"].append([dbcv(Z[q], L[q]), dbcv(Z[q], L[q], "kruskal")])
z = np.load(RES + "/scheme_labels.npz"); SW = json.load(open(RES + "/05_reliability.json"))["searched"]; W = dict(ref_weights(Z), Searched=np.array(SW[0]))
PM = [rng.permutation(N) for _ in range(200)]; o["schemes"] = {}
for s, w in W.items():
    l = z["15_3|" + s]; Q = Z * np.sqrt(6 * w); r = dict(prim=[], kruskal=[], all=[])
    r["file"] = [dbcv(Q, l), dbcv(Q, l, "kruskal")]
    for q in PM: r["prim"].append(dbcv(Q[q], l[q])); r["kruskal"].append(dbcv(Q[q], l[q], "kruskal"))
    r["all"] = [dbcv(Q[q], l[q], nodes="all") for q in PM[:3]] + [dbcv(Q, l, "kruskal", "all")]
    o["schemes"][s] = r; print(s, np.median(r["prim"]), np.median(r["kruskal"]), r["all"], flush=True)
save("04_dbcv.json", o)
g = []
for me in ("eom", "leaf"):
    for a in (10, 15, 20, 30):
        for b in (3, 5, 10, 15, 20):
            l = labels(Z, W0, a, b, me); v = [dbcv(Z[q], l[q]) for q in PM] if l.max() > 0 else []
            g.append([me, a, b, *(np.quantile(v, [.5, .025, .975]) if v else [None] * 3)])
o["grid"] = g
for ci in (1, 2, 3):
    a, b = CONFIGS[ci]; WW = dict(ref_weights(Z), Searched=np.array(SW[ci]))
    for s, w in WW.items():
        l = z[f"{a}_{b}|{s}"]; Q = Z * np.sqrt(6 * w); v = [dbcv(Q[q], l[q]) for q in PM]; o["schemes"][f"{a}/{b} {s}"] = dict(prim=v)
save("04_dbcv.json", o)
