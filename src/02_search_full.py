"""Weight/parameter search on all villages: 100 candidates x 4 settings x 50 subsamples."""
from core import *; from joblib import Parallel, delayed
d = load(); Z = zscore(d[F].values.astype(float)); N = len(Z)
rng = np.random.default_rng(SEED)
W = candidates(Z, rng); S = subs(N, 50, rng)
def job(ci, wi):
    mcs, ms = CONFIGS[ci]; w = W[wi]; L = labels(Z, w, mcs, ms); k, c, s = quality(Z, w, L)
    A, R = [], []
    for i in S:
        a, _, j, _ = compare(L[i], labels(Z[i], w, mcs, ms)); A.append(a); R.append(j.mean() if len(j) else 0.)
    return ci, wi, k, c, s, A, R, int(np.bincount(L + 1)[1:].min()) if k else 0
out = Parallel(2, verbose=0)(delayed(job)(c, w) for c in range(4) for w in range(100))
K = np.zeros((4, 100)); C = K.copy(); Sil = K.copy(); Mn = K.copy(); A = np.zeros((4, 100, 50)); R = A.copy()
for ci, wi, k, c, s, a, r, m in out: K[ci, wi], C[ci, wi], Sil[ci, wi], A[ci, wi], R[ci, wi], Mn[ci, wi] = k, c, s, a, r, m
np.savez(RES + "/search_full.npz", W=W, K=K, C=C, S=Sil, A=A, R=R, Mn=Mn)
