"""Two data-based checks of the segments. They do not replace a review by experts or field visits.
A. Regencies designated as disadvantaged for 2020-2024 (Presidential Regulation No. 63 of 2020).
B. The version of the 2025 Village Index distributed through the national open data portal (data.go.id).
Usage: OPEN_CSV=/path/indeks-desa.csv python 09_data_checks.py"""
from core import *
rng = np.random.default_rng(SEED + 60)
d = load(); X = d[F].values.astype(float); n = len(d)
lab = labels(zscore(X)); names = {"C0": 0, "C1": 1, "C2": 2, "Noise": -1}
out = {"n": n}

# ---------- A. designated regencies; only provinces of the extract are listed. MTB is now Kepulauan Tanimbar.
LISTED = {"NUSA TENGGARA TIMUR": ["SUMBA BARAT", "SUMBA TIMUR", "KUPANG", "TIMOR TENGAH SELATAN", "BELU", "ALOR", "LEMBATA", "ROTE NDAO",
            "SUMBA TENGAH", "SUMBA BARAT DAYA", "MANGGARAI TIMUR", "SABU RAIJUA", "MALAKA"],
          "SUMATERA UTARA": ["NIAS", "NIAS SELATAN", "NIAS UTARA", "NIAS BARAT"], "SULAWESI TENGAH": ["DONGGALA", "TOJO UNA-UNA", "SIGI"],
          "MALUKU": ["KEPULAUAN TANIMBAR", "KEPULAUAN ARU", "SERAM BAGIAN BARAT", "SERAM BAGIAN TIMUR", "MALUKU BARAT DAYA", "BURU SELATAN"],
          "MALUKU UTARA": ["KEPULAUAN SULA", "PULAU TALIABU"]}
PAPUA = ["TELUK WONDAMA", "TELUK BINTUNI", "SORONG SELATAN", "SORONG", "TAMBRAUW", "MAYBRAT", "MANOKWARI SELATAN", "PEGUNUNGAN ARFAK",
         "JAYAWIJAYA", "NABIRE", "PANIAI", "PUNCAK JAYA", "BOVEN DIGOEL", "MAPPI", "ASMAT", "YAHUKIMO", "PEGUNUNGAN BINTANG", "TOLIKARA", "KEEROM",
         "WAROPEN", "SUPIORI", "MAMBERAMO RAYA", "NDUGA", "LANNY JAYA", "MAMBERAMO TENGAH", "YALIMO", "PUNCAK", "DOGIYAI", "INTAN JAYA", "DEIYAI"]
pap = d.prov.str.startswith("PAPUA").values
des = np.array([(k in PAPUA) if p else (k in LISTED.get(v, [])) for p, v, k in zip(pap, d.prov, d.kab)])
reg = (d.prov + "|" + d.kab + "|" + d.kkab).astype("category").cat.codes.values
R = reg.max() + 1; rd = np.zeros(R, bool); rd[reg] = des; rp = np.zeros(R, bool); rp[reg] = pap
out["regencies"] = int(R); out["designated"] = int(rd.sum()); out["designated_villages"] = int(des.sum())
out["designated_names"] = sorted(set(d.kab[des]))
def share(m): return [int((m & des).sum()), int(m.sum()), float((m & des).sum() / m.sum())]
vu = (d.status.str.upper() == "SANGAT TERTINGGAL").values
out["share"] = {k: share(lab == v) for k, v in names.items()}
out["share_papua"] = {k: share((lab == v) & pap) for k, v in names.items() if ((lab == v) & pap).any()}
out["share_very_under"] = share(vu); out["share_very_under_other"] = share(vu & (lab != 0) & (lab != 2))
out["share_very_under_papua_other"] = share(vu & pap & (lab != 0) & (lab != 2))
# designation permuted among regencies: all, and only inside the Papua / non-Papua strata
def perm(m, strat, B=20000):
    c1 = np.bincount(reg[m], minlength=R); c0 = np.bincount(reg[~m], minlength=R)
    f = lambda z: c1 @ z / c1.sum() - c0 @ z / c0.sum(); o = f(rd.astype(float)); h = 0
    for _ in range(B):
        z = rd.copy()
        for s in ([rp, ~rp] if strat else [np.ones(R, bool)]): z[s] = rng.permutation(z[s])
        h += abs(f(z.astype(float))) >= abs(o) - 1e-12
    return [float(o), (h + 1) / (B + 1)]
for k in ("C0", "C2", "Noise"):
    out[f"perm_{k}"] = {"all": perm(lab == names[k], False), "stratified": perm(lab == names[k], True), "regencies": int(len(set(reg[lab == names[k]])))}

# ---------- B. second published version
o = pd.read_csv(os.environ["OPEN_CSV"], sep=";", dtype=str)
o.columns = ["no", "prov", "kab", "kec", "kode", "desa"] + [f"s{i}" for i in range(13)]
S = o[[f"s{i}" for i in range(13)]].apply(pd.to_numeric, errors="coerce")
O = pd.DataFrame({f: S[[f"s{i}" for i in k]].sum(axis=1, min_count=len(k)) for f, k in zip(F, [(0, 1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)])})
# match by province, district, and village name first: 13 villages have another code and some old codes were reused elsewhere
norm = lambda c: c.fillna("").str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
okey = o.kode.str.strip().str[:2] + norm(o.kec) + "|" + norm(o.desa); mine = d.kdesa.str.strip().str[:2] + norm(d.kec) + "|" + norm(d.desa)
code = {c: i for i, c in enumerate(o.kode.str.strip())}; cand = okey.reset_index().groupby(0)["index"].apply(list).to_dict()
def match(c, q):
    j = cand.get(q, [])
    return code[c] if code.get(c) in j else (j[0] if len(j) == 1 else -1)
idx = np.array([match(c, q) for c, q in zip(d.kdesa.str.strip(), mine)]); assert len(set(idx[idx >= 0])) == (idx >= 0).sum()
out["recoded"] = int(sum(o.kode.str.strip()[j] != c for c, j in zip(d.kdesa.str.strip(), idx) if j >= 0)); out["unmatched"] = int((idx < 0).sum())
Y = np.full((n, 6), np.nan); Y[idx >= 0] = O.values[idx[idx >= 0]]; ok = ~np.isnan(Y).any(1)
out["compared"] = int(ok.sum())
D = Y - X; out["identical"] = int((D[ok] == 0).all(1).sum())
out["corr"] = [float(np.corrcoef(X[ok, i], Y[ok, i])[0, 1]) for i in range(6)]
Zx = (X - X.mean(0)) / X.std(0); Zy = (Y - X.mean(0)) / X.std(0); low = lambda Z, t: Z < t
P = {}
for k, v in names.items():
    m = (lab == v) & ok; dt = D[m].sum(1)
    P[k] = {"n": int(m.sum()), "changed": int((D[m] != 0).any(1).sum()), "total_change_mean": float(dt.mean()), "total_change_iqr": np.percentile(dt, [25, 50, 75]).tolist(),
            "mean_z_decree": Zx[m].mean(0).tolist(), "mean_z_open": Zy[m].mean(0).tolist(),
            "median_abs_change": float(np.median(np.abs(D[m]).sum(1))),
            "deficit15_decree": int(low(Zx[m], -1.5).any(1).sum()), "deficit15_open": int(low(Zy[m], -1.5).any(1).sum()),
            "deficit15_both": int((low(Zx[m], -1.5) & low(Zy[m], -1.5)).any(1).sum()),
            "allsix_decree": int(low(Zx[m], -1).all(1).sum()), "allsix_open": int(low(Zy[m], -1).all(1).sum()), "allsix_both": int((low(Zx[m], -1) & low(Zy[m], -1)).all(1).sum())}
out["profile"] = P
dev = d.status.str.upper().isin(["BERKEMBANG", "MAJU", "MANDIRI"]).values
m = (lab == -1) & dev & ok & low(Zx, -1.5).any(1); out["marked_noise"] = [int(m.sum()), int((low(Zx[m], -1.5) & low(Zy[m], -1.5)).any(1).sum())]
a, b = low(Zx[ok], -1.5).any(1), low(Zy[ok], -1.5).any(1); out["rule_jaccard"] = float((a & b).sum() / (a | b).sum())
# refit on the second version; weights fixed at their values from the decree data
s = np.load(RES + "/search_full.npz", allow_pickle=True)
fit2 = {}
for c in CONFIGS:
    l0 = labels(Zx[ok], W0, *c)
    for nmz, Z in (("local", zscore(Y[ok])), ("decree", Zy[ok])):
        l = labels(Z, W0, *c); r = compare(l0, l); q = quality(Z, W0, l)
        fit2[f"{c[0]}/{c[1]}|{nmz}"] = {"K": q[0], "cov": float(q[1]), "ari": float(r[0]), "core": float(r[1]), "jac": r[2].tolist(), "noise_jac": float(r[3]), "sizes": np.bincount(l + 1).tolist()}
out["refit"] = fit2
U = .5 * s["A"].mean(2) + .35 * s["C"] + .15 * np.nan_to_num(s["S"]); U[(s["K"] < 2) | (s["K"] > 8) | (s["C"] < .55) | (s["C"] > .99)] = -1
sch = {}                                              # same villages, two versions, weights fixed at the values chosen on the decree data
for i, c in enumerate(CONFIGS):
    for nms, w in (("Equal", W0), ("Searched", s["W"][U[i].argmax()])):
        r = compare(labels(zscore(X[ok]), w, *c), labels(zscore(Y[ok]), w, *c)); sch[f"{c[0]}/{c[1]}|{nms}"] = [float(r[0]), float(r[1]), np.round(w, 3).tolist()]
out["schemes"] = sch
l = labels(zscore(Y[ok]), W0, 15, 3); out["cross_15_3"] = pd.crosstab(lab[ok], l).to_dict()
json.dump(out, open(RES + "/09_data_checks.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
