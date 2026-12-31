"""Where the two Prim-based programs differ, are the trees still equally long?"""
from core import *; from dbcv import *; from dbcv_reference import dbcv_ref; import networkx as nx
d = load(); Z = zscore(d[F].values.astype(float)); rng = np.random.default_rng(5); o = dict(samples=0, differing=0, clusters=0, same_edge_lengths=0, max_rel_length_diff=0.)
for _ in range(20):
    i = np.sort(rng.choice(len(Z), 500, replace=False)); l = labels(Z[i], mcs=5); X = Z[i]
    if l.max() < 1: continue
    df = abs(dbcv(X, l, "prim") - dbcv_ref(X, l, "prim")) > 1e-9; o["samples"] += 1; o["differing"] += int(df)
    for c in range(l.max() + 1):
        Y = np.ascontiguousarray(X[l == c]); cd = core_dist(Y, 6); D = np.maximum(np.maximum.outer(cd, cd), np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(2)))
        g = nx.Graph(); g.add_weighted_edges_from((a, b, D[a, b]) for a in range(len(Y)) for b in range(a + 1, len(Y))); t = nx.minimum_spanning_tree(g, algorithm="prim"); W = prim(Y, cd)[1]
        o["max_rel_length_diff"] = max(o["max_rel_length_diff"], float(abs(W.sum() - t.size(weight="weight")) / W.sum()))
        if df: o["clusters"] += 1; o["same_edge_lengths"] += int(np.allclose(np.sort(W), sorted(x["weight"] for *_, x in t.edges(data=True))))
print(o); save("04c_tree_check.json", o)
