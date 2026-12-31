"""Core routines shared by every experiment (SAFW evaluation on the 2025 Village Index)."""
import os, json, numpy as np, pandas as pd, numba as nb, warnings
from sklearn.cluster import HDBSCAN
from sklearn.metrics import silhouette_score
warnings.filterwarnings("ignore")
SEED = 20261224
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("VILLAGE_CSV", os.path.join(ROOT, "data", "Data_Desa_2025.csv"))
RES = os.path.join(ROOT, "results")
DIM = ["Basic services", "Social", "Economic", "Environment", "Accessibility", "Governance"]
F = ["LD", "SOS", "EKO", "LING", "AKS", "TK"]
CEIL = np.array([170, 85, 160, 90, 50, 80.0])
W0 = np.full(6, 1 / 6)
CONFIGS = [(15, 3), (15, 5), (15, 10), (15, 15)]     # competitive EOM settings
SCHEMES = ["Equal", "Score-share", "Inverse-corr.", "Mixed"]
LOW, HIGH = 0.06, 0.32                                # bounds of the random candidates

def load():
    d = pd.read_csv(DATA, skiprows=1, dtype=str)
    d.columns = ["no","kprov","prov","kkab","kab","kkec","kec","kdesa","desa",*F,"skor","status","kpp"]
    for c in ["prov","kab","kec","desa","status","kpp"]:
        d[c] = d[c].str.replace(r"\s+", " ", regex=True).str.strip()
    d[F] = d[F].astype(int)
    d["skor"] = d["skor"].str.replace(",", ".").astype(float)
    return d

def zscore(X, ref=None):
    r = X if ref is None else ref
    return (X - r.mean(0)) / r.std(0)

def ref_weights(Z):
    """Reference weights, estimated only from the villages that are passed in."""
    share = CEIL / CEIL.sum()
    R = np.abs(np.corrcoef(Z.T))
    inv = 1 / R.sum(1)                                # diagonal contributes the '1 +'
    inv /= inv.sum()
    return {"Equal": W0.copy(), "Score-share": share, "Inverse-corr.": inv, "Mixed": (share + inv) / 2}

def candidates(Z, rng, n=96):
    """n draws, uniform on the simplex (Dirichlet(1,...,1)), rejected outside [LOW, HIGH]; then 4 references."""
    out = []
    while len(out) < n:
        w = rng.dirichlet(np.ones(6))
        if w.min() >= LOW and w.max() <= HIGH:
            out.append(w)
    return np.vstack([out, *ref_weights(Z).values()])

def fit(Z, w=W0, mcs=15, ms=3, method="eom"):
    m = HDBSCAN(min_cluster_size=mcs, min_samples=ms, cluster_selection_method=method, copy=True)
    return m.fit(Z * np.sqrt(6 * np.asarray(w)))

def labels(*a, **k):
    return fit(*a, **k).labels_

@nb.njit(cache=True)
def _cont(a, b):
    A = a.max() + 2; B = b.max() + 2
    C = np.zeros((A, B), np.int64)
    for i in range(a.size): C[a[i] + 1, b[i] + 1] += 1
    return C                                          # row/col 0 = noise

def _ari(C):
    n = C.sum()
    if n < 2: return np.nan
    c2 = lambda x: (x * (x - 1) / 2).sum()
    s, r, c, t = c2(C), c2(C.sum(1)), c2(C.sum(0)), n * (n - 1) / 2
    e = r * c / t; m = (r + c) / 2
    return 1.0 if m == e else (s - e) / (m - e)

def compare(a, b):
    """ARI (noise = own label), core ARI, and best-match Jaccard of each cluster of a (index 0 = noise)."""
    C = _cont(a.astype(np.int64), b.astype(np.int64)).astype(float)
    J = C / (C.sum(1, keepdims=True) + C.sum(0, keepdims=True) - C + 1e-300)
    jac = J[1:, 1:].max(1) if C.shape[1] > 1 and C.shape[0] > 1 else np.zeros(C.shape[0] - 1)
    return _ari(C), _ari(C[1:, 1:]) if C[1:, 1:].sum() > 1 else np.nan, jac, J[0, 0]

def quality(Z, w, l):
    q = l >= 0; k = l.max() + 1
    s = silhouette_score((Z * np.sqrt(6 * np.asarray(w)))[q], l[q]) if k > 1 else np.nan
    return int(k), q.mean(), s

def feasible(k, c):
    return 2 <= k <= 8 and 0.55 <= c <= 0.99

def scaled_mcs(mcs, n, N=2896):
    return max(5, int(round(mcs * n / N)))

def subs(n, B, rng, frac=0.8):
    return [np.sort(rng.choice(n, int(frac * n), replace=False)) for _ in range(B)]

def save(name, obj):
    os.makedirs(RES, exist_ok=True)
    def dflt(o):
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, np.generic): return o.item()
        raise TypeError(type(o))
    json.dump(obj, open(os.path.join(RES, name), "w"), default=dflt, indent=1)
