"""Summaries of the nested validation used in the article and supplement."""
from core import *
O = [json.load(open(f"{RES}/nested/out_{r}.json")) for r in range(40)]; rng = np.random.default_rng(SEED + 40)
def boot(v): rng = np.random.default_rng(SEED + 40); v = np.asarray(v, float); v = v[np.isfinite(v)]; return [float(v.mean()), *np.quantile(v[rng.integers(0, len(v), (10000, len(v)))].mean(1), [.025, .975]), int((v > 0).sum()), len(v)]
g = lambda s, k, m: np.array([o["res"][f"{s}|{k}"][m] for o in O], float); pk = lambda k, m: np.array([o["pick"][k][m] for o in O], float)
names = [x.split("|")[1] for x in O[0]["res"] if x.startswith("local")]; out = dict(outer={}, vs_equal_same={}, paired={}, consist={}, std={})
for s in ("local", "transfer"):
    for k in names: out["outer"][f"{s}|{k}"] = {m: float(np.nanmean(g(s, k, m))) for m in ("ari", "core", "grp", "cov", "R", "sil")} | dict(Kmin=int(g(s, k, "K").min()), Kmax=int(g(s, k, "K").max()), d=boot(g(s, k, "ari") - g(s, "Equal@0", "ari")), dg=boot(g(s, k, "grp") - g(s, "Equal@0", "grp")), dc=boot(g(s, k, "core") - g(s, "Equal@0", "core")))
for c in range(4):
    for t in SCHEMES[1:] + ["Searched-V", "Searched-G"]: out["vs_equal_same"][f"{CONFIGS[c][0]}/{CONFIGS[c][1]}|{t}"] = {m: boot(g("local", f"{t}@{c}", m) - g("local", f"Equal@{c}", m)) for m in ("ari", "grp")}
for a, b in (("Joint-G", "Param-G"), ("Joint-V", "Param-V"), ("Seq-G", "Param-G"), ("Seq-V", "Param-V"), ("Searched-V@0", "Searched-6@0")): out["paired"][f"{a}-{b}"] = {m: boot(g("local", a, m) - g("local", b, m)) for m in ("ari", "grp")}
fs = np.array([o["pick"]["Equal@0"]["feas"] for o in O]); K, C = g("local", "Equal@0", "K"), g("local", "Equal@0", "cov"); fv = (K >= 2) & (K <= 8) & (C >= .55) & (C <= .99)
out["feas"] = dict(sel=int(fs.sum()), val=int(fv.sum()), both=int((fs & fv).sum()), why=[int(((pk("Equal@0", "K") < 2)).sum()), int((pk("Equal@0", "K") > 8).sum()), int((pk("Equal@0", "C") < .55).sum()), int((pk("Equal@0", "C") > .99).sum())])
for l, m in (("all", np.ones(40, bool)), ("sel", fs), ("both", fs & fv)):
    for t in "VG": out["consist"][f"{l}|{t}"] = dict(n=int(m.sum()), sel=boot((pk(f"Searched-{t}@0", "A" + t.lower()) - pk("Equal@0", "A" + t.lower()))[m]), val=boot((g("local", f"Searched-{t}@0", "ari") - g("local", "Equal@0", "ari"))[m]))
# like with like: the selection measure is also used on the unseen provinces
out["like"] = {}
for nm, k, b, si, so in (("Weights, village", "Searched-V@0", "Equal@0", "Av", "ari"), ("Weights, province", "Searched-G@0", "Equal@0", "Ag", "grp"), ("Weights, 6 subsamples", "Searched-6@0", "Equal@0", "Av", "ari"), ("Parameters, village", "Param-V", "Equal@0", "Av", "ari"), ("Parameters, province", "Param-G", "Equal@0", "Ag", "grp"), ("Joint vs parameters, village", "Joint-V", "Param-V", "Av", "ari"), ("Joint vs parameters, province", "Joint-G", "Param-G", "Ag", "grp")):
    out["like"][nm] = dict(sel=boot(pk(k, si) - pk(b, si)), val=boot(g("local", k, so) - g("local", b, so)), val_feasible_both=boot((g("local", k, so) - g("local", b, so))[fs & fv]), sel_feasible_both=boot((pk(k, si) - pk(b, si))[fs & fv]))
for k in ("Equal@0", "Searched-V@0", "Searched-G@0", "Param-G", "Joint-G"): out["std"][k] = boot(g("transfer", k, "ari") - g("local", k, "ari"))
W = np.array([o["pick"]["Searched-G@0"]["w"] for o in O]); Wv = np.array([o["pick"]["Searched-V@0"]["w"] for o in O])
out["w"] = dict(G=[W.mean(0), W.std(0)], V=[Wv.mean(0), Wv.std(0)]); out["cfg"] = {k: np.bincount([o["pick"][k]["cfg"] for o in O], minlength=4) for k in ("Param-V", "Param-G", "Joint-V", "Joint-G")}
out["eq_pick"] = {k: int(sum(np.allclose(o["pick"][k]["w"], 1 / 6) for o in O)) for k in names if "Searched" in k or "Joint" in k or "Reg" in k}
out["mcs"] = sorted({scaled_mcs(15, o["n_val"]) for o in O} | {scaled_mcs(15, o["n_sel"]) for o in O}); out["nval"] = [min(o["n_val"] for o in O), max(o["n_val"] for o in O)]
out["R_sel"] = {k: float(np.nanmean(pk(k, "Rg"))) for k in ("Equal@0", "Searched-G@0", "Reg1@0")}
save("08_nested_summary.json", out)
if __name__ == "__main__":
    f = lambda b: f"{b[0]:+.3f} ({b[1]:.3f},{b[2]:.3f}) {b[3]}/{b[4]}"
    for k, v in out["outer"].items(): print(f"{k:26} ari {v['ari']:.3f} core {v['core']:.3f} grp {v['grp']:.3f} cov {v['cov']:.3f} R {v['R']:.3f} K {v['Kmin']}-{v['Kmax']} d {f(v['d'])} dg {f(v['dg'])}")
    for q in ("vs_equal_same", "paired"): [print(k, f(v["ari"]), "| grp", f(v["grp"])) for k, v in out[q].items()]
    [print(k, v["n"], "sel", f(v["sel"]), "val", f(v["val"])) for k, v in out["consist"].items()]; [print("std", k, f(v)) for k, v in out["std"].items()]
    [print("like", k, "| sel", f(v["sel"]), "| val", f(v["val"]), "| 15 common sel", f(v["sel_feasible_both"]), "val", f(v["val_feasible_both"])) for k, v in out["like"].items()]
    print(out["feas"], out["cfg"], out["eq_pick"], np.round(out["w"]["G"], 3), np.round(out["w"]["V"], 3), out["mcs"], out["nval"], out["R_sel"])
