"""Schemes x competitive settings, cluster-level reliability, noise stability, row order, utility coefficients."""
from core import *; from joblib import Parallel, delayed; from itertools import product
from sklearn.cluster._hdbscan import _tree
d = load(); X = d[F].values.astype(float); Z = zscore(X); N = len(Z); rng = np.random.default_rng(SEED + 20)
z = np.load(RES + "/search_full.npz"); W, K, C, S, A, R = [z[k] for k in "W K C S A R".split()]; fe = (K >= 2) & (K <= 8) & (C >= .55) & (C <= .99)
U = lambda a, c, s, q=(.5, .35, .15): q[0] * a + q[1] * c + q[2] * np.maximum(0, np.nan_to_num(s))
o = {"sens": []}
for B in (6, 10, 20, 30, 50):
    for ci in range(4):
        u = np.where(fe[ci], U(A[ci][:, :B].mean(1), C[ci], S[ci]), -9); b = int(u.argmax())
        o["sens"].append(dict(B=B, cfg=CONFIGS[ci], idx=b, w=W[b], K=K[ci, b], cov=C[ci, b], ari=A[ci, b, :B].mean(), eq=A[ci, 96, :B].mean()))
o["optimism"] = []
for B in (6, 10, 20, 30):
    win, op = [], []
    for _ in range(1000):
        q = rng.permutation(50); u = np.where(fe[0], U(A[0][:, q[:B]].mean(1), C[0], S[0]), -9); b = u.argmax(); win.append(b); op.append(A[0, b, q[:B]].mean() - A[0, b, q[-20:]].mean())
    o["optimism"].append([B, len(set(win)), float(np.mean(np.array(win) == np.bincount(win).argmax())), float(np.mean(op))])
best = [int(np.where(fe[c], U(A[c].mean(1), C[c], S[c]), -9).argmax()) for c in range(4)]
ref = ref_weights(Z); SW = [dict(ref, Searched=W[b]) for b in best]; o["searched"] = [W[b] for b in best]
co = [(a / 10, b / 10, (10 - a - b) / 10) for a in range(11) for b in range(11 - a)]
o["coef"] = {}
for ci in range(4):
    v = [int(np.where(fe[ci], U(A[ci].mean(1), C[ci], S[ci], q), -9).argmax()) for q in co]; c_ = pd.Series(v).value_counts()
    o["coef"][str(CONFIGS[ci])] = dict(n=len(c_), main=int(np.sum(np.array(v) == best[ci])), K=[int(K[ci, i]) for i in c_.index], w=[W[i] for i in c_.index], cnt=c_.tolist(), equal=int(np.sum(np.array(v) == 96)))
S100 = subs(N, 100, rng)
def ev(ci, nm, w, prop=False):
    mcs, ms = CONFIGS[ci]; L = labels(Z, w, mcs, ms); k, c, s = quality(Z, w, L); q = max(2, round(.8 * mcs)) if prop else mcs
    r = [compare(L[i], labels(Z[i], w, q, ms)) for i in S100]; sz = np.bincount(L + 1)[1:]; big = sz.argmax()
    zm = np.array([Z[L == x].mean() for x in range(k)]); ext = int(zm.argmin())
    return dict(cfg=CONFIGS[ci], scheme=nm, prop=prop, K=k, noise=int((L < 0).sum()), cov=c, sil=s, sizes=sz, ari=[x[0] for x in r], core=float(np.nanmean([x[1] for x in r])), R=float(np.mean([x[2].mean() for x in r])),
        ext=ext, ext_n=int(sz[ext]), ext_j=[x[2][ext] for x in r], noise_j=float(np.mean([x[3] for x in r])), U=U(np.mean([x[0] for x in r]), c, s), L=L)
e = Parallel(2)(delayed(ev)(ci, nm, w, pr) for pr in (False, True) for ci in range(4) for nm, w in SW[ci].items())
LB = {(x["cfg"], x["scheme"]): x["L"] for x in e if not x["prop"]}
np.savez(RES + "/scheme_labels.npz", **{f"{c[0]}_{c[1]}|{s}": l for (c, s), l in LB.items()})
E0 = {}
for x in e: 
    if not x["prop"]: E0[(x["cfg"], x["scheme"])] = set(np.where(x["L"] == x["ext"])[0])
o["schemes"] = [{k: v for k, v in x.items() if k != "L"} for x in e]
nm = list(SW[0]); b3 = (15, 3)
o["ext_pair"] = [[len(E0[b3, a] & E0[b3, b]) / len(E0[b3, a] | E0[b3, b]) for b in nm] for a in nm]
o["ext_core"] = [len(set.intersection(*[E0[b3, a] for a in nm])), len(set.union(*[E0[b3, a] for a in nm]))]
o["ext_c0_in"] = {f"{c[0]}/{c[1]} {s}": [len(E0[b3, "Equal"] & v), len(v)] for (c, s), v in E0.items()}
o["ext_all"] = [len(set.intersection(*E0.values())), len(set.union(*E0.values()))]
def state(L, big): return np.where(L < 0, 0, np.where(L == big, 1, 2))          # noise / core / small cluster
base = LB[b3, "Equal"]
def trans(a, b):
    p, q = state(a, np.bincount(a[a >= 0]).argmax()), state(b, np.bincount(b[b >= 0]).argmax() if (b >= 0).any() else 0)
    return pd.crosstab(p, q).reindex(index=range(3), columns=range(3), fill_value=0).values
o["trans_scheme"] = {s: trans(base, LB[b3, s]) for s in nm}
T = np.zeros((3, 3)); H = np.zeros((N, 3)); mv = []
for i in S100:
    g = labels(Z[i]); t = trans(base[i], g); T += t; mv.append(1 - np.trace(t) / t.sum()); H[i, state(g, np.bincount(g[g >= 0]).argmax())] += 1
o["trans_sub"] = T / T.sum(1, keepdims=True); o["moved"] = [np.mean(mv), np.quantile(mv, .025), np.quantile(mv, .975)]
P = H / H.sum(1, keepdims=True); bs = state(base, 1); o["never_change"] = float((P[np.arange(N), bs] == 1).mean()); o["noise_freq"] = {str(k): np.quantile(P[bs == k, 0], [.1, .25, .5, .75, .9]) for k in range(3)}
o["noise_always"] = int(((bs == 0) & (P[:, 0] >= .9)).sum()); o["noise_seldom"] = int(((bs == 0) & (P[:, 0] < .5)).sum())
pd.DataFrame(dict(village_code=d.kdesa, base_group=np.where(base < 0, "Noise", ["C%d" % x for x in base]), p_noise=P[:, 0].round(3), p_core=P[:, 1].round(3), p_small=P[:, 2].round(3))).to_csv(RES + "/village_stability.csv", index=False)
o["mcs"] = {}
S200 = subs(N, 200, rng)
for fr in (.8, .9):
    SS = S200 if fr == .8 else subs(N, 200, rng, .9)
    for tag, q in (("fixed", 15), ("proportional", round(15 * fr))):
        J = np.array([compare(base[i], labels(Z[i], W0, q, 3))[2] for i in SS]); n2 = np.array([(base[i] == 2).sum() for i in SS])
        o["mcs"][f"{fr} {tag}"] = dict(q=q, J=J, rec=(J >= .5).mean(0), mean=J.mean(0), n2=n2, rec_ge=float((J[n2 >= q, 2] >= .5).mean()), n_ge=int((n2 >= q).sum()), rec_lt=float((J[n2 < q, 2] >= .5).mean()) if (n2 < q).any() else None)
# persistence = stability / (size x largest lambda), as in the reference HDBSCAN software
m = fit(Z); ct = _tree._condense_tree(m._single_linkage_tree_, 15); cf = pd.DataFrame(dict(p=ct["parent"], c=ct["child"], lam=ct["value"], n=ct["cluster_size"])); births = cf[cf.n > 1].set_index("c").lam
mx = cf.lam[np.isfinite(cf.lam)].max(); o["persist"] = {}
for k in range(3):
    mem = set(np.where(base == k)[0]); par = None
    def leaves(q):
        ch = cf[cf.p == q]; s = set(ch.c[ch.c < N].astype(int))
        for x in ch.c[ch.c >= N]: s |= leaves(x)
        return s
    for q in births.index:
        lv = leaves(q)
        if mem <= lv and (par is None or len(lv) < len(par[1])): par = (q, lv)
    q = par[0]; s = ((cf[cf.p == q].lam - births[q]) * cf[cf.p == q].n).sum(); o["persist"][k] = dict(node=int(q), leaves=len(par[1]), birth=float(births[q]), stability=float(s), rel=float(s / (len(mem) * mx)), life=float(cf[cf.p == q].lam.max() - births[q]))
o["maxlam"] = float(mx)
o["member"] = {k: np.quantile(m.probabilities_[base == k], [0, .1, .25, .5, .75, 1]) for k in range(3)}
U_ = d.drop_duplicates(F).index.values; o["unique"] = {}; o["lopo"] = {}
for s, w in SW[0].items():
    l = LB[b3, s]; g = labels(Z[U_], w); o["unique"][s] = [int(g.max() + 1), int((g < 0).sum()), compare(l[U_], g)[0]]
    o["lopo"][s] = {p: compare(l[d.prov.values != p], labels(Z[d.prov.values != p], w))[0] for p in sorted(d.prov.unique())}
hr = []
for _ in range(200):
    q = rng.permutation(N); g = np.empty(N, int); g[q] = labels(Z[q]); hr.append([compare(base, g)[0], int(g.max() + 1), int((g < 0).sum()), int((base != g).sum())])
o["row_hdbscan"] = hr
save("05_reliability.json", o)
