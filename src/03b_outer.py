"""Outer loop: apply every selected configuration to the nine unseen provinces of each split."""
import importlib; from core import *; from joblib import Parallel, delayed
n3 = importlib.import_module("03_nested"); X, prov, SP = n3.X, n3.prov, n3.SP; OUT = n3.OUT; NM = SCHEMES
sel = lambda A, C, S, q=(.5, .35, .15): q[0] * A + q[1] * C + q[2] * np.maximum(0, np.nan_to_num(S))
def choose(r):
    z = np.load(f"{OUT}/in_{r}.npz"); W, K, C, S = z["W"], z["K"], z["C"], z["S"]
    f = (K >= 2) & (K <= 8) & (C >= .55) & (C <= .99); g = lambda A: np.where(f & np.isfinite(A), sel(A, C, S), -9)
    uv, ug, u6 = g(z["Av"]), g(z["Ag"]), g(z["A6"]); pen = ((W - 1 / 6) ** 2).sum(1); P = {}
    def pick(u, c):                                    # no feasible candidate -> equal weights
        return (c, int(u[c].argmax())) if u[c].max() > -9 else (c, 96)
    for c in range(4):
        for j, s in enumerate(NM): P[f"{s}@{c}"] = (c, 96 + j)
        P[f"Searched-V@{c}"] = pick(uv, c); P[f"Searched-G@{c}"] = pick(ug, c)
    P["Searched-6@0"] = pick(u6, 0)
    def cfg(u): return int(u[:, 96].argmax()) if u[:, 96].max() > -9 else 0
    P["Param-V"] = (cfg(uv), 96); P["Param-G"] = (cfg(ug), 96)
    for t, u in (("V", uv), ("G", ug)):
        P[f"Joint-{t}"] = tuple(int(x) for x in np.unravel_index(u.argmax(), u.shape)); P[f"Seq-{t}"] = pick(u, cfg(u))
    for lam in (0, 1, 2, 5, 10):                        # regularized objective, group-based, pre-specified coefficients
        u = np.where(f & np.isfinite(z["Ag"]), .35 * z["Ag"] + .20 * C + .10 * np.maximum(0, np.nan_to_num(S)) + .35 * z["Rg"] - lam * pen, -9); P[f"Reg{lam}@0"] = pick(u, 0)
        P[f"RegJ{lam}"] = tuple(int(x) for x in np.unravel_index(u.argmax(), u.shape))
    return z, P, f
def outer(r):
    fn = f"{OUT}/out_{r}.json"
    if os.path.exists(fn): return
    z, P, f = choose(r); m = np.isin(prov, SP[r]); Xs, Xv, pv = X[m], X[~m], prov[~m]; n = len(Xv); rng = np.random.default_rng([SEED, r, 9])
    V = subs(n, n3.B_OUT, rng); G = [np.where(pv != p)[0] for p in np.unique(pv)]; cache = {}; o = dict(split=r, n_sel=int(m.sum()), n_val=n, pick={}, res={})
    for std, Zv in (("local", zscore(Xv)), ("transfer", zscore(Xv, Xs))):
        for k, (c, w) in P.items():
            key = (std, c, w)
            if key not in cache:
                mcs, ms = CONFIGS[c]; q = scaled_mcs(mcs, n); L = labels(Zv, z["W"][w], q, ms); a = [compare(L[i], labels(Zv[i], z["W"][w], q, ms)) for i in V]; b = [compare(L[i], labels(Zv[i], z["W"][w], q, ms))[0] for i in G]
                kk, cc, ss = quality(Zv, z["W"][w], L); cache[key] = dict(K=kk, cov=cc, sil=ss, ari=np.nanmean([x[0] for x in a]), core=np.nanmean([x[1] for x in a]), grp=np.nanmean(b), R=np.mean([x[2].mean() if len(x[2]) else 0 for x in a]))
            o["res"][f"{std}|{k}"] = cache[key]
    for k, (c, w) in P.items(): o["pick"][k] = dict(cfg=c, idx=w, w=z["W"][w], K=z["K"][c, w], C=z["C"][c, w], S=z["S"][c, w], Av=z["Av"][c, w], Ag=z["Ag"][c, w], Rg=z["Rg"][c, w], feas=bool(f[c, w]))
    save(f"nested/out_{r}.json", o)
if __name__ == "__main__":
    Parallel(2)(delayed(outer)(r) for r in range(40)); print("done")
