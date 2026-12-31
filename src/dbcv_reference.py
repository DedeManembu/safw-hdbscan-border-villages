"""Second DBCV implementation, written from the published definition with plain loops and networkx trees.
It shares no code with dbcv.py and is used only to check it."""
import math, networkx as nx
def dbcv_ref(X, l, algorithm="kruskal"):
    X = [tuple(map(float, x)) for x in X]; l = list(map(int, l)); n, d = len(X), len(X[0])
    dist = lambda a, b: math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)))
    G = {k: [i for i in range(n) if l[i] == k] for k in sorted(set(l)) if k >= 0}
    core = {}
    for k, I in G.items():
        for i in I:
            s = sum((1 / dist(X[i], X[j])) ** d for j in I if j != i and dist(X[i], X[j]) > 0)
            core[i] = (s / (len(I) - 1)) ** (-1 / d) if s else 0.0
    mr = lambda i, j: max(dist(X[i], X[j]), core[i], core[j])
    inner, sparse = {}, {}
    for k, I in G.items():
        g = nx.Graph(); g.add_nodes_from(I)
        g.add_weighted_edges_from((i, j, mr(i, j)) for a, i in enumerate(I) for j in I[a + 1:])
        t = nx.minimum_spanning_tree(g, algorithm=algorithm)
        inner[k] = [i for i in I if t.degree(i) > 1] or I
        S = set(inner[k]); w = [x["weight"] for a, b, x in t.edges(data=True) if a in S and b in S]
        sparse[k] = max(w) if w else max(x["weight"] for *_, x in t.edges(data=True))
    out = 0.0
    for k in G:
        s = min(mr(i, j) for m in G if m != k for i in inner[k] for j in inner[m])
        out += len(G[k]) / n * (s - sparse[k]) / max(s, sparse[k])
    return out
