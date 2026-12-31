"""Audit, 40-setting grid, profiles, context and robustness of the equal-weight baseline."""
from core import *; from joblib import Parallel, delayed
from scipy.stats import chi2_contingency, mannwhitneyu, false_discovery_control
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, OPTICS
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler, QuantileTransformer
d = load(); X = d[F].values.astype(float); Z = zscore(X); N = len(Z); o = {}
m = fit(Z); L = m.labels_; p = m.probabilities_
pd.DataFrame(dict(village_code=d.kdesa, province=d.prov, regency=d.kab, district=d.kec, group=np.where(L < 0, "Noise", ["C%d" % x for x in L]), strength=p.round(4))).to_csv(RES + "/baseline_labels.csv", index=False)
o["audit"] = dict(n=N, missing=int(d.isna().sum().sum()), dup_code=int(d.kdesa.duplicated().sum()), code_type=d.kdesa.str[6].value_counts().to_dict(),
    prefix_mismatch=int((d.kdesa.str[:6] != d.kkec).sum()), max_score_err=float(abs(d[F].sum(axis=1) / 635 * 100 - d.skor).max()), out_of_range=int(((X < 0) | (X > CEIL)).sum()),
    unique=len(d[F].drop_duplicates()), shared=int(d.duplicated(F, keep=False).sum()), prov=d.prov.nunique(), reg=d.kkab.nunique(), dist=d.kkec.nunique(),
    kpp=d.groupby("kpp").kkec.nunique().to_dict(), status_range={k: [v.skor.min(), v.skor.max(), len(v)] for k, v in d.groupby("status")})
rng = np.random.default_rng(SEED + 10); S100 = subs(N, 100, rng)
g = []
def grid(me, mcs, ms):
    l = labels(Z, W0, mcs, ms, me); k, c, s = quality(Z, W0, l)
    a = [compare(l[i], labels(Z[i], W0, mcs, ms, me)) for i in S100] if k > 1 else []
    return dict(rule=me, mcs=mcs, ms=ms, K=k, cov=c, sil=s, ari_base=adjusted_rand_score(L, l), sizes=np.bincount(l + 1)[1:].tolist() if k else [], refit=np.mean([x[0] for x in a]) if a else None, core=np.nanmean([x[1] for x in a]) if a else None)
o["grid"] = Parallel(2)(delayed(grid)(me, a, b) for me in ("eom", "leaf") for a in (10, 15, 20, 30) for b in (3, 5, 10, 15, 20))
nn = NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z)
same = np.array([(d.kkec.values[nn[1][i][nn[1][i] != i][:3]] == d.kkec.values[i]).mean() for i in range(N)])
o["groups"] = {str(k): dict(n=int((L == k).sum()), strength=p[L == k].mean(), local=same[L == k].mean() * 100, districts=int(d.kkec[L == k].nunique()), mean=X[L == k].mean(0), z=Z[L == k].mean(0), knn10=np.median(nn[0][L == k, 10]), status=d.status[L == k].value_counts().to_dict(), prov=d.prov[L == k].value_counts().to_dict(), kpp=d.kpp[L == k].value_counts().to_dict(), topdist=d[L == k].groupby("kec").size().sort_values(ascending=False).head(5).to_dict()) for k in (-1, 0, 1, 2)}
P = [mannwhitneyu(X[L == -1, j], X[L == 1, j]) for j in range(6)]
o["cliff"] = [2 * q.statistic / ((L == -1).sum() * (L == 1).sum()) - 1 for q in P]; o["mw_p"] = false_discovery_control([q.pvalue for q in P])
o["status"] = [adjusted_rand_score(d.status, L), normalized_mutual_info_score(d.status, L)]
def cv(c):
    q = chi2_contingency(c); return [q[0], q[2], q[1], (q[0] / N / (min(c.shape) - 1)) ** .5]
o["kpp"] = cv(pd.crosstab(L, d.kpp)); o["prov"] = cv(pd.crosstab(L, d.prov))
lo = Z[L == -1]; w = lo.argmin(1); o["noise_deficit"] = [int(((w == j) & (lo.min(1) < -.75)).sum()) for j in range(6)] + [int((lo.min(1) >= -.75).sum())]
o["null_cov"] = [float((labels(np.column_stack([rng.permutation(Z[:, j]) for j in range(6)])) >= 0).mean()) for _ in range(200)]
o["remove"] = []
for j in range(6):
    l = labels(np.delete(Z, j, 1), np.full(5, 1 / 6)); sh = []
    for _ in range(50):
        Q = Z.copy(); Q[:, j] = rng.permutation(Q[:, j]); sh.append(adjusted_rand_score(L, labels(Q)))
    o["remove"].append([int(l.max() + 1), float((l < 0).mean() * 100), adjusted_rand_score(L, l), float(np.mean(sh))])
o["scale"] = {}
for nm, Q in (("robust", RobustScaler().fit_transform(X)), ("quantile", QuantileTransformer(n_quantiles=1000, random_state=0).fit_transform(X))):
    l = labels(Q); o["scale"][nm] = [int(l.max() + 1), float((l < 0).mean() * 100), adjusted_rand_score(L, l)]
A = []
for k in (2, 3):
    for nm, est in (("K-Means", KMeans(k, n_init=20, random_state=0)), ("Ward", AgglomerativeClustering(k)), ("Gaussian mixture", GaussianMixture(k, n_init=10, random_state=0))):
        l = est.fit_predict(Z); A.append([nm, k, 100., silhouette_score(Z, l)])
for nm, est in (("DBSCAN (0.8/3)", DBSCAN(eps=.8, min_samples=3)), ("DBSCAN (1.0/8)", DBSCAN(eps=1., min_samples=8)), ("OPTICS (ms = 15)", OPTICS(min_samples=15, xi=.05))):
    l = est.fit_predict(Z); q = l >= 0; A.append([nm, int(l.max() + 1), q.mean() * 100, silhouette_score(Z[q], l[q])])
o["algos"] = A
o["dist_removed"] = []
for kk in sorted(set(d.kkec[np.isin(L, (0, 2))])):
    i = np.where(d.kkec.values != kk)[0]; j = compare(L[i], labels(Z[i]))[2]
    o["dist_removed"].append([d.kec[d.kkec == kk].iloc[0], int(((L == 0) & (d.kkec == kk)).sum()), int(((L == 2) & (d.kkec == kk)).sum()), j[0], j[2]])
save("01_baseline.json", o)
