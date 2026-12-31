"""Compare the DBCV of this study with three published programs. Run in a separate environment:
   pip install numpy==1.26.4 hdbscan==0.8.44 kDBCV==1.0.0 "git+https://github.com/FelSiq/DBCV"
All programs receive Euclidean distances. Order effects: the same partition with permuted rows."""
import warnings; warnings.filterwarnings("ignore")
import io, contextlib, importlib.metadata as im, time
from core import *; from dbcv import dbcv as own
import importlib.util, sys
def ext(name, attr):                      # 'dbcv' is also the name of our module
    p = [q for q in sys.path if "site-packages" in q]; import glob
    f = next(x for q in p for x in glob.glob(f"{q}/{name}/__init__.py")); keep = sys.modules.pop(name, None)
    s = importlib.util.spec_from_file_location(name, f, submodule_search_locations=[os.path.dirname(f)]); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return getattr(m, attr)
import os
felsiq = ext("dbcv", "dbcv"); from hdbscan.validity import validity_index; from kDBCV import DBCV_score
P = {"own, Prim": lambda X, y: own(X, y, "prim"), "own, Kruskal": lambda X, y: own(X, y, "kruskal"),
     "FelSiq, SciPy tree": lambda X, y: felsiq(X, y, metric="euclidean", check_duplicates=False, n_processes=1),
     "FelSiq, original tree": lambda X, y: felsiq(X, y, metric="euclidean", check_duplicates=False, n_processes=1, use_original_mst_implementation=True),
     "hdbscan": lambda X, y: validity_index(X.copy(), y.astype(np.intp)), "kDBCV": lambda X, y: DBCV_score(X, y)[0]}
def run(X, y, only=None):
    r = {}
    for k, f in P.items():
        if only and k not in only: continue
        t = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()): r[k] = float(f(np.ascontiguousarray(X, float), y))
        except Exception as e: r[k] = None; print("  error", k, repr(e)[:150])
        if time.time() - t > 60: print("  slow", k, round(time.time() - t))
    return r
if __name__ == "__main__":
    from sklearn.datasets import make_blobs, make_moons
    rng = np.random.default_rng(SEED + 32); B = lambda c, s, n: rng.normal(c, s, (n, 2)); S = {}
    a = np.vstack([B((0, 0), .5, 120), B((10, 10), .5, 120)]); X, y = make_moons(240, noise=.05, random_state=0)
    S["Two separated groups"] = a, np.repeat([0, 1], 120); S["Two moons, true labels"] = X, y; S["Two moons, straight cut"] = X, (X[:, 0] > .5).astype(int)
    S["Overlapping groups"] = make_blobs(240, centers=[(0, 0), (1, 1)], cluster_std=1., random_state=0)
    S["Separated groups + noise"] = np.vstack([B((0, 0), .5, 100), B((10, 10), .5, 100), rng.uniform(-4, 14, (40, 2))]), np.r_[np.repeat([0, 1], 100), np.full(40, -1)]
    S["Separated groups, random labels"] = a, rng.integers(0, 2, 240)
    o = dict(versions={k: im.version(k) for k in ("hdbscan", "kDBCV", "dbcv", "numpy", "scipy")}, synthetic={}, villages={}, orders={})
    for k, (X, y) in S.items(): o["synthetic"][k] = run(X, y); print(k, {a: b and round(b, 4) for a, b in o["synthetic"][k].items()}, flush=True)
    d = load(); Z = zscore(d[F].values.astype(float)); L = np.load(RES + "/scheme_labels.npz")["15_3|Equal"]; u = ~d[F].duplicated().values
    for nm, (X, y) in {"all 2,896 villages": (Z, L), "2,835 unique profiles": (Z[u], L[u])}.items(): o["villages"][nm] = run(X, y); print(nm, o["villages"][nm], flush=True)
    save("04d_dbcv_external.json", o)
    fast = [k for k in P if k != "FelSiq, original tree"]; q = {k: [] for k in fast}
    for _ in range(20):
        i = rng.permutation(np.flatnonzero(u)); r = run(Z[i], L[i], fast); [q[k].append(r[k]) for k in fast]
    o["orders"] = q; print({k: (round(np.median(v), 3), round(min(v), 3), round(max(v), 3)) for k, v in q.items() if None not in v}); save("04d_dbcv_external.json", o)
    # kDBCV first sorts the rows by label with an unstable sort. Give our program the rows in that order.
    from kDBCV.DBCV import format_data
    k = {}
    for nm, (X, y) in {**S, "2,835 unique profiles": (Z[u], L[u])}.items():
        g = format_data(np.ascontiguousarray(X, float), y); V, w = g[1][:, :-1], g[1][:, -1].astype(int); n = len(y)
        k[nm] = [own(np.ascontiguousarray(V), w, "kruskal") * len(w) / n, float(DBCV_score(np.ascontiguousarray(X, float), y)[0])]
    o["kdbcv_same_order"] = k; print({a: abs(b[0] - b[1]) for a, b in k.items()}); save("04d_dbcv_external.json", o)
