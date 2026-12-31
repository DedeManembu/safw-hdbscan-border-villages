"""Same row order, same tree algorithm: how far apart are the two separately written DBCV programs?"""
from core import *; from dbcv import *; from dbcv_reference import dbcv_ref
from sklearn.datasets import make_blobs, make_moons
rng = np.random.default_rng(SEED + 31); B = lambda c, s, n: rng.normal(c, s, (n, 2)); S = {}
S["Two separated groups"] = np.vstack([B((0, 0), .5, 120), B((10, 10), .5, 120)]), np.repeat([0, 1], 120)
X, y = make_moons(240, noise=.05, random_state=0); S["Two moons, true labels"] = X, y; S["Two moons, straight cut"] = X, (X[:, 0] > .5).astype(int)
S["Overlapping groups"] = make_blobs(240, centers=[(0, 0), (1, 1)], cluster_std=1., random_state=0)
S["Separated groups + noise"] = np.vstack([B((0, 0), .5, 100), B((10, 10), .5, 100), rng.uniform(-4, 14, (40, 2))]), np.r_[np.repeat([0, 1], 100), np.full(40, -1)]
S["Separated groups, random labels"] = S["Two separated groups"][0], rng.integers(0, 2, 240)
d = load(); Z = zscore(d[F].values.astype(float)); i = np.sort(rng.choice(len(Z), 700, replace=False)); S["700 villages"] = Z[i], labels(Z[i], mcs=5)
o = []
for nm, (X, y) in S.items():
    for r in ((None, .5) if "vill" not in nm else (None,)):
        Q = X if r is None else np.round(X / r) * r; w = {}
        for t in ("prim", "kruskal"):
            w[t] = 0.
            for _ in range(5):
                q = rng.permutation(len(Q)); w[t] = max(w[t], abs(dbcv(Q[q], y[q], t) - dbcv_ref(Q[q], y[q], t)))
        o.append(dict(data=nm, rounded=r is not None, **w)); print(o[-1], flush=True)
# 20 different samples of villages (integer scores, many ties) in file order
D = {t: [] for t in ("prim", "kruskal")}
for _ in range(20):
    i = np.sort(rng.choice(len(Z), 500, replace=False)); l = labels(Z[i], mcs=5)
    if l.max() < 1: continue
    for t in D: D[t].append(abs(dbcv(Z[i], l, t) - dbcv_ref(Z[i], l, t)))
o.append(dict(data="village samples, file order", **{t: [len(v), int(np.sum(np.array(v) < 1e-12)), float(max(v))] for t, v in D.items()})); print(o[-1])
save("04b_dbcv_compare.json", o)
