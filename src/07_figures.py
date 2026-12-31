from core import *; import matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
FG = ROOT + "/figures/"; mpl.rcParams.update({"font.family": "Liberation Sans", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "savefig.dpi": 300, "axes.labelsize": 7.5, "legend.fontsize": 6.8, "legend.frameon": False})
BL, OR, GR, GY, RD = "#1F5A8A", "#C8691C", "#3B7D4F", "#7A7F87", "#A23B4A"; COL = [GY, "#C9A227", GR, "#8A63A8", BL]
R = lambda f: json.load(open(RES + "/" + f)); A, D, B = R("01_baseline.json"), R("04_dbcv.json"), R("05_reliability.json"); rng = np.random.default_rng(3)
def done(f, n): f.savefig(FG + n, bbox_inches="tight", pad_inches=.03); plt.close(f)
def workflow():
    f, a = plt.subplots(figsize=(3.35, 4.35)); a.set_xlim(0, 100); a.set_ylim(0, 130); a.axis("off")
    def box(x, y, w, h, t, s="", fc="#FFFFFF", ec="#6E8CA8", tc="#1B2A38", b=True):
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec=ec, lw=.8))
        n = s.count("\n") + 1 if s else 0
        a.text(x + w / 2, y + h - 3.6 if s else y + h / 2, t, ha="center", va="center", fontsize=6.6, weight="bold" if b else "normal", color=tc)
        if s: a.text(x + w / 2, y + (h - 6.2) / 2 + .4, s, ha="center", va="center", fontsize=5.7, color=tc, linespacing=1.25)
    ar = lambda x0, y0, x1, y1: a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=.8, color="#51606E", mutation_scale=7, shrinkA=0, shrinkB=0))
    box(3, 117, 94, 12, "2025 Village Index extract", "2,896 villages · 288 districts · 18 provinces · 6 dimensions", "#E8F0F7")
    box(3, 101, 94, 12, "Provenance and quality audit", "codes · ranges · total score · repeated profiles · coverage", "#E8F0F7"); ar(50, 117, 50, 113)
    box(1, 45, 46, 46, "A. Development", "All villages\n\nStandardize on all villages\n\n4 settings × 100 weight vectors\n50 subsamples of villages\n\nFull-data results\n(descriptive; selection optimism)", "#FBF3EA", "#C8691C")
    box(53, 45, 46, 46, "B. Independent test", "40 splits of 9 + 9 provinces\n\nInner loop: selection provinces\nweights, parameters, or both\n\nOuter loop: unseen provinces\nrefit all schemes\n\nTransfer of weights", "#EAF3EC", "#3B7D4F")
    ar(40, 101, 26, 91.5); ar(60, 101, 74, 91.5)
    a.plot([50, 50], [46, 90], ls=(0, (3, 2)), lw=.9, color="#A23B4A"); a.text(50, 94.2, "no information flow", ha="center", fontsize=5.5, color="#A23B4A", style="italic")
    box(3, 25, 94, 13, "Reliability of the segments", "cluster recovery · noise turnover · DBCV checks · districts", "#E8F0F7"); ar(24, 45, 34, 38.5); ar(76, 45, 66, 38.5)
    box(3, 7, 94, 13, "Contextual reading", "official status · KPP/PPKP · deficits · expert review (pending)", "#E8F0F7"); ar(50, 25, 50, 20.5); done(f, "fig1_workflow.png")
def grid():
    f, a = plt.subplots(figsize=(3.2, 2.15)); g = {(x[0], x[1], x[2]): x for x in D["grid"]}
    for me, c, mk in (("eom", BL, "o"), ("leaf", OR, "s")):
        P = [(x["cov"] * 100, g[me, x["mcs"], x["ms"]][3]) for x in A["grid"] if x["rule"] == me and x["K"] > 1]; a.scatter(*zip(*P), s=16, c=c, marker=mk, alpha=.75, lw=0, label={"eom": "EOM", "leaf": "Leaf"}[me])
    for (mcs, ms), dx, dy, ha in (((15, 3), -4, -.005, "right"), ((15, 5), 2, -.028, "center"), ((15, 10), 4, .018, "left"), ((15, 15), -4, .02, "right")):
        x = next(q["cov"] * 100 for q in A["grid"] if (q["rule"], q["mcs"], q["ms"]) == ("eom", mcs, ms)); y = g["eom", mcs, ms][3]
        a.scatter(x, y, s=42, fc="none", ec="k", lw=.9); a.text(x + dx, y + dy, f"{mcs}/{ms}", fontsize=6.5, ha=ha, va="center")
    a.axhline(0, lw=.6, c="#AAB"); a.set_xlabel("Coverage (%)"); a.set_ylabel("Median DBCV (Prim)"); a.set_xlim(0, 104); a.legend(loc="upper left", handletextpad=.2); done(f, "fig2_grid.png")
def profile():
    f, a = plt.subplots(figsize=(3.3, 1.7)); K = ["0", "1", "2", "-1"]; M = np.array([A["groups"][k]["z"] for k in K]); im = a.imshow(M, cmap="RdBu", vmin=-2.6, vmax=2.6, aspect="auto")
    for i in range(4):
        for j in range(6): a.text(j, i, f"{M[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=6.5, color="white" if abs(M[i, j]) > 1.5 else "#222")
    a.set_yticks(range(4), [f"C0 (28)", "C1 (2,272)", "C2 (19)", "Noise (577)"]); a.set_xticks(range(6), ["Basic\nservices", "Social", "Economic", "Environ-\nment", "Access-\nibility", "Gover-\nnance"], fontsize=5.6); a.tick_params(length=0)
    [s.set_visible(False) for s in a.spines.values()]; c = f.colorbar(im, pad=.02, shrink=.95); c.ax.tick_params(labelsize=6, length=2); c.set_label("Mean z-score", fontsize=6.5); c.outline.set_visible(False); done(f, "fig3_profiles.png")
def dbcvf():
    f, ax = plt.subplots(2, 1, figsize=(3.25, 2.9), sharex=True, gridspec_kw=dict(hspace=.32)); nm = SCHEMES + ["Searched"]
    for a, k, t in zip(ax, ("prim", "kruskal"), ("Prim's algorithm", "Kruskal's algorithm")):
        for i, s in enumerate(nm):
            v = np.array(D["schemes"][s][k]); a.scatter(i + rng.uniform(-.27, .27, len(v)), v, s=3, c=COL[i], alpha=.45, lw=0); a.hlines(np.median(v), i - .33, i + .33, color="k", lw=1.3)
        a.set_title(t, loc="left", fontsize=7.2); a.set_ylabel("DBCV"); a.axhline(0, lw=.5, c="#BBB"); a.set_ylim(-.6, .08)
    ax[1].set_xticks(range(5), ["Equal", "Score-\nshare", "Inverse-\ncorr.", "Mixed", "Searched"]); done(f, "fig4_dbcv.png")
def district():
    f, a = plt.subplots(figsize=(3.2, 2.7)); X = sorted(A["dist_removed"], key=lambda r: (r[4], r[3])); y = np.arange(len(X))
    for i, r in enumerate(X): a.plot([r[3], r[4]], [i, i], lw=.6, c="#CCC", zorder=0)
    a.scatter([r[3] for r in X], y, s=17, c=BL, label="C0 (28 villages)"); a.scatter([r[4] for r in X], y, s=17, c=RD, marker="D", label="C2 (19 villages)"); a.axvline(.5, ls="--", lw=.7, c="#777")
    a.set_yticks(y, [f"{r[0].title()} ({r[1]}/{r[2]})" for r in X], fontsize=6.3); a.set_xlabel("Best-match Jaccard index after removal"); a.set_xlim(-.03, 1.04); a.legend(ncol=2, loc="lower center", bbox_to_anchor=(.42, 1.0), handletextpad=.2, columnspacing=1); done(f, "fig8_district.png")
def reliab():
    f, ax = plt.subplots(2, 1, figsize=(3.25, 3.1), gridspec_kw=dict(height_ratios=[1.45, 1], hspace=.62)); a = ax[0]
    for h, (t, c) in enumerate((("fixed", BL), ("proportional", OR))):
        J = np.array(B["mcs"][f"0.8 {t}"]["J"])
        for k in range(3):
            x = k + (-.2 if h == 0 else .2); a.scatter(x + rng.uniform(-.13, .13, len(J)), J[:, k], s=3, c=c, alpha=.4, lw=0, label=("mcs fixed at 15" if h == 0 else "mcs proportional (12)") if k == 0 else None); a.hlines(np.median(J[:, k]), x - .16, x + .16, color="k", lw=1.3)
            a.text(x, 1.07, f"{(J[:, k] >= .5).mean() * 100:.0f}%", ha="center", fontsize=6.3, color=c)
    a.axhline(.5, ls="--", lw=.7, c="#777"); a.set_xticks(range(3), ["C0", "C1", "C2"]); a.set_ylabel("Best-match Jaccard"); a.set_ylim(-.04, 1.14); l = a.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.13), handletextpad=.1); [setattr(h, "_sizes", [14]) for h in l.legend_handles]; [h.set_alpha(1) for h in l.legend_handles]
    d = load(); Z = zscore(d[F].values.astype(float)); m = fit(Z); a = ax[1]
    for k, c in zip((2, 1, 0), (RD, GY, BL)):
        v = np.sort(m.probabilities_[m.labels_ == k]); a.step(np.r_[.55, v, 1], np.r_[0, np.arange(1, len(v) + 1) / len(v), 1], where="post", c=c, lw=1.2, label=f"C{k}")
    a.set_xlabel("Membership strength"); a.set_ylabel("Cumulative share"); a.legend(loc="upper left", ncol=3); a.set_xlim(.58, 1.005); done(f, "fig7_reliability.png")
def nested():
    # like is compared with like: the measure that drove the selection is also the one shown for the unseen provinces
    O = [R(f"nested/out_{r}.json") for r in range(40)]; f, a = plt.subplots(figsize=(3.3, 2.45)); S = [("Searched-V@0", "Equal@0", "Av", "ari"), ("Searched-G@0", "Equal@0", "Ag", "grp"), ("Param-G", "Equal@0", "Ag", "grp"), ("Joint-G", "Param-G", "Ag", "grp")]
    for i, (k, b, si, so) in enumerate(S):
        q = lambda n: np.array([o["pick"][n][si] for o in O], float); u = lambda n: np.array([o["res"]["local|" + n][so] for o in O], float)
        for h, (v, c) in enumerate(((q(k) - q(b), OR), (u(k) - u(b), BL))):
            v = v[np.isfinite(v)]; x = i + (-.21 if h == 0 else .21); a.boxplot(v, positions=[x], widths=.32, showfliers=False, medianprops=dict(color="k", lw=1.2), boxprops=dict(color=c), whiskerprops=dict(color=c), capprops=dict(color=c)); a.scatter(x + rng.uniform(-.1, .1, len(v)), v, s=4, c=c, alpha=.55, lw=0, label=("Selection provinces (inner)" if h == 0 else "Unseen provinces (outer)") if i == 0 else None)
            a.text(x, -.97, f"n={len(v)}", ha="center", fontsize=5.4)
    a.axhline(0, lw=.6, c="#777"); a.set_ylim(-1.05, 1.0); a.set_xticks(range(4), ["Weights,\nvillage\nselection", "Weights,\nprovince\nselection", "Parameters,\nprovince\nselection", "Joint vs.\nparameters\nonly"], fontsize=6.6); a.set_ylabel("ARI difference"); a.legend(ncol=2, loc="lower center", bbox_to_anchor=(.45, 1), handletextpad=.1, columnspacing=.8, markerscale=1.8); done(f, "fig5_transfer.png")
    f, a = plt.subplots(figsize=(3.3, 2.0)); W = np.array([o["pick"]["Searched-G@0"]["w"] for o in O])
    a.boxplot(W, showfliers=False, widths=.5, medianprops=dict(color="k", lw=1.2), boxprops=dict(color=GY), whiskerprops=dict(color=GY), capprops=dict(color=GY)); [a.scatter(j + 1 + rng.uniform(-.16, .16, 40), W[:, j], s=5, c=BL, alpha=.55, lw=0) for j in range(6)]; a.axhline(1 / 6, ls="--", lw=.8, c=RD); a.text(6.55, 1 / 6 + .004, "1/6", fontsize=6, color=RD, ha="right"); a.set_ylabel("Selected weight"); a.set_xticks(range(1, 7), ["Basic\nservices", "Social", "Economic", "Environ-\nment", "Access-\nibility", "Gover-\nnance"], fontsize=6.6); done(f, "fig6_weights.png")
if __name__ == "__main__":
    import sys
    for g in (sys.argv[1:] or "workflow grid profile dbcvf district reliab nested".split()): globals()[g]()
