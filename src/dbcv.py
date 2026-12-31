"""DBCV (Moulavi et al., 2014) with explicit control of the spanning-tree algorithm.

standard : sparseness = largest MST edge joining two internal nodes; separation = smallest
           mutual-reachability distance between internal nodes of two clusters.
all-node : the same quantities over every node (NOT the published index; reported only as a contrast).
Zero distances: a coincident neighbour contributes 0 (not infinity) to the all-points core distance; the
divisor stays n_c - 1. Distances tied in value are resolved by the order in which edges are visited.
"""
import numpy as np, numba as nb
from scipy.spatial.distance import cdist

@nb.njit(cache=True)
def core_dist(X, d):
    n = X.shape[0]; out = np.empty(n)
    for i in range(n):
        s = 0.0
        for j in range(n):
            q = 0.0
            for k in range(X.shape[1]): q += (X[i, k] - X[j, k]) ** 2
            if q > 0: s += q ** (-d / 2)
        out[i] = (s / (n - 1)) ** (-1.0 / d) if s > 0 else 0.0
    return out

@nb.njit(cache=True)
def _mr(X, c, i, j):
    q = 0.0
    for k in range(X.shape[1]): q += (X[i, k] - X[j, k]) ** 2
    return max(np.sqrt(q), c[i], c[j])

@nb.njit(cache=True)
def prim(X, c):
    n = X.shape[0]; done = np.zeros(n, np.bool_); best = np.full(n, np.inf); par = np.zeros(n, np.int64)
    E = np.empty((n - 1, 2), np.int64); W = np.empty(n - 1); cur = 0; done[0] = True
    for t in range(n - 1):
        nxt = -1; bv = np.inf
        for j in range(n):
            if done[j]: continue
            m = _mr(X, c, cur, j)
            if m < best[j]: best[j] = m; par[j] = cur
            if best[j] < bv: bv = best[j]; nxt = j
        E[t, 0] = par[nxt]; E[t, 1] = nxt; W[t] = bv; done[nxt] = True; cur = nxt
    return E, W

@nb.njit(cache=True)
def _union(I, J, order, W, n):
    p = np.arange(n); E = np.empty((n - 1, 2), np.int64); V = np.empty(n - 1); t = 0
    for o in order:
        a, b = I[o], J[o]
        while p[a] != a: p[a] = p[p[a]]; a = p[a]
        while p[b] != b: p[b] = p[p[b]]; b = p[b]
        if a != b:
            p[a] = b; E[t, 0] = I[o]; E[t, 1] = J[o]; V[t] = W[o]; t += 1
            if t == n - 1: break
    return E, V

def kruskal(X, c):
    D = np.maximum(cdist(X, X), np.maximum.outer(c, c)); n = len(X)
    I, J = np.triu_indices(n, 1); W = D[I, J]
    return _union(I, J, np.argsort(W, kind="stable"), W, n)

@nb.njit(cache=True)
def _sep(X, cx, Y, cy):
    m = np.inf
    for i in range(X.shape[0]):
        for j in range(Y.shape[0]):
            q = 0.0
            for k in range(X.shape[1]): q += (X[i, k] - Y[j, k]) ** 2
            v = max(np.sqrt(q), cx[i], cy[j])
            if v < m: m = v
    return m

def dbcv(X, l, tree="prim", nodes="internal", parts=False):
    X = np.ascontiguousarray(X, float); d = X.shape[1]; n = len(l); P = []
    for k in range(l.max() + 1):
        Y = X[l == k]; c = core_dist(Y, d)
        E, W = prim(Y, c) if tree == "prim" else kruskal(Y, c)
        deg = np.bincount(E.ravel(), minlength=len(Y))
        inn = deg > 1 if nodes == "internal" else np.ones(len(Y), bool)
        if not inn.any(): inn[:] = True
        e = inn[E[:, 0]] & inn[E[:, 1]]
        P.append((Y[inn], c[inn], W[e].max() if e.any() else W.max(), len(Y)))
    if len(P) < 2: return np.nan
    v = 0.0; V = []
    for i, a in enumerate(P):
        s = min(_sep(a[0], a[1], b[0], b[1]) for j, b in enumerate(P) if j != i)
        V.append((s - a[2]) / max(s, a[2])); v += a[3] / n * V[-1]
    return (v, V) if parts else v
