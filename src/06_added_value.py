"""What the segments add to the official status and total score."""
from core import *; from sklearn.linear_model import LinearRegression
d = load(); X = d[F].values.astype(float); Z = zscore(X); L = labels(Z); s = d.skor.values; st = d.status.values; o = {}
o["r2_total"] = [LinearRegression().fit(s[:, None], Z[:, j]).score(s[:, None], Z[:, j]) for j in range(6)]
o["r2_status"] = [1 - sum(((Z[st == k, j] - Z[st == k, j].mean()) ** 2).sum() for k in np.unique(st)) / len(Z) for j in range(6)]
n1 = (Z < -1).sum(1); low = Z.min(1); o["n_def"] = {}
vt = st == "SANGAT TERTINGGAL"
for nm, m in (("C0", L == 0), ("C2", L == 2), ("Noise VU", vt & (L == -1)), ("C1 VU", vt & (L == 1)), ("All VU", vt), ("C1", L == 1), ("Noise", L == -1)):
    o["n_def"][nm] = dict(n=int(m.sum()), score=[s[m].min(), np.median(s[m]), s[m].max()], share=(Z[m] < -1).mean(0) * 100, mean_def=n1[m].mean(), all6=int((n1[m] == 6).sum()), z=Z[m].mean(0))
o["overlap_total"] = dict(c0_max=float(s[L == 0].max()), others_below=int((vt & ~np.isin(L, (0, 2)) & (s <= s[L == 0].max())).sum()), rank=int((s <= s[L == 0].max()).sum()), c0c2_lowest=int((np.isin(L, (0, 2)) & (s <= np.sort(s)[46])).sum()))
hi = np.isin(st, ["BERKEMBANG", "MAJU", "MANDIRI"])
o["hidden"] = {}
for t in (-1, -1.5, -2):
    o["hidden"][str(t)] = {k: dict(n=int((hi & m).sum()), hit=int((hi & m & (low < t)).sum()), pct=float((low[hi & m] < t).mean() * 100)) for k, m in (("noise", L == -1), ("C1", L == 1))}
for k in ("BERKEMBANG", "MAJU", "MANDIRI"):
    o["hidden"][k] = {g: [int((st[m] == k).sum()), float((low[m & (st == k)] < -1.5).mean() * 100)] for g, m in (("noise", L == -1), ("C1", L == 1))}
sp = Z.max(1) - low; o["spread"] = {k: float(np.median(sp[(L == g) & hi])) for k, g in (("noise", -1), ("C1", 1))}
c1 = L == 1; w = Z.argmin(1); o["c1_need"] = {}
g = np.where(low >= -.75, 6, w)
for j in range(7): 
    m = c1 & (g == j); o["c1_need"][(DIM + ["No marked deficit"])[j]] = dict(n=int(m.sum()), pct=float(m.sum() / c1.sum() * 100), high=int((m & hi).sum()), score=float(np.median(s[m])))
o["rule6"] = dict(rule_all6=int((n1 == 6).sum()), in_c0=int(((n1 == 6) & (L == 0)).sum()), rule5=int((n1 >= 5).sum()), in5_c0=int(((n1 >= 5) & (L == 0)).sum()), in5_c2=int(((n1 >= 5) & (L == 2)).sum()))
same = pd.DataFrame(dict(s=s.round(0), sp=low)); 
save("06_added_value.json", o)
print(json.dumps(json.load(open(RES + "/06_added_value.json")), indent=0)[:7000])
