"""Nested province-disjoint validation. Outer: 40 splits of 9 + 9 provinces.
Inner (selection provinces only): (v) 20 random 80% village subsamples, (g) leave-one-province-out refits."""
import sys; from core import *; from joblib import Parallel, delayed
d = load(); X = d[F].values.astype(float); prov = d.prov.values; P = np.unique(prov); N = len(X)
B_IN, B_OUT = 20, 50; OUT = RES + "/nested"; os.makedirs(OUT, exist_ok=True)
def splits():
    rng = np.random.default_rng(SEED + 1); out, seen = [], set()
    while len(out) < 40:
        s = tuple(sorted(rng.choice(P, 9, replace=False))); f = np.isin(prov, s).mean()
        if .4 <= f <= .6 and s not in seen: seen.add(s); out.append(s)
    return out
SP = splits()
def inner(r):
    fn = f"{OUT}/in_{r}.npz"
    if os.path.exists(fn): return
    rng = np.random.default_rng([SEED, r]); m = np.isin(prov, SP[r]); Xs = X[m]; ps = prov[m]; Z = zscore(Xs); n = len(Z)
    W = candidates(Z, rng); V = subs(n, B_IN, rng); G = [np.where(ps != p)[0] for p in SP[r]]
    K = np.zeros((4, 100)); C = K.copy(); S = K.copy(); Av = K.copy(); Ag = K.copy(); Rg = K.copy(); Rv = K.copy(); A6 = K.copy()
    for ci, (mcs, ms) in enumerate(CONFIGS):
        q = scaled_mcs(mcs, n)
        for wi, w in enumerate(W):
            L = labels(Z, w, q, ms); K[ci, wi], C[ci, wi], S[ci, wi] = quality(Z, w, L)
            if not feasible(K[ci, wi], C[ci, wi]) and wi != 96: Av[ci, wi] = Ag[ci, wi] = np.nan; continue
            v = [compare(L[i], labels(Z[i], w, scaled_mcs(mcs, n), ms)) for i in V]
            g = [compare(L[i], labels(Z[i], w, scaled_mcs(mcs, n), ms)) for i in G]
            Av[ci, wi] = np.nanmean([x[0] for x in v]); A6[ci, wi] = np.nanmean([x[0] for x in v[:6]]); Ag[ci, wi] = np.nanmean([x[0] for x in g])
            Rv[ci, wi] = np.mean([x[2].mean() if len(x[2]) else 0 for x in v]); Rg[ci, wi] = np.mean([x[2].mean() if len(x[2]) else 0 for x in g])
    np.savez(fn, W=W, K=K, C=C, S=S, Av=Av, Ag=Ag, Rv=Rv, Rg=Rg, A6=A6, n=n)
if __name__ == "__main__":
    json.dump([list(s) for s in SP], open(RES + "/province_splits.json", "w"), indent=1, ensure_ascii=False)
    Parallel(2)(delayed(inner)(r) for r in range(40)); print("done")
