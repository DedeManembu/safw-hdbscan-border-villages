# SAFW evaluation for HDBSCAN on Indonesian border villages: reproducibility package

Code, seeds, province splits, and saved results for the article "Limited Geographic Generalization of
Stability-Aware Feature Weighting for HDBSCAN: A Nested Province-Disjoint Evaluation on Indonesian Border Villages".

## Data
The village file is **not included**, because its distribution needs the permission of the data owner.
Place it at `data/Data_Desa_2025.csv`, or set the environment variable `VILLAGE_CSV` to its path.
SHA-256: `f1466e2dc2443a8a3a5077a216bdc63961cb18d474c22a15a04bea3ea55dc4a2`

`results/baseline_labels.csv` and `results/village_stability.csv` contain village codes with cluster labels and
label frequencies, but no scores. Confirm that they may be published before making this package public.

## Run
Python 3.13.18; `pip install -r requirements.txt`; then, inside `src/`:

    python 01_baseline.py        # audit, 40 settings, baseline groups
    python 02_search_full.py     # 100 candidates x 4 settings x 50 subsamples
    python 03_nested.py          # inner loop, 40 splits (about 70 minutes on 2 cores)
    python 03b_outer.py          # outer loop (about 15 minutes)
    python 05_reliability.py     # must precede 04
    python 04_dbcv.py; python 04b_dbcv_compare.py; python 04c_tree_check.py
    python 06_added_value.py
    python 08_summary.py; python 07_figures.py

03 and 03b skip splits that already have a result in `results/nested/`; delete that folder to recompute them.

## Contents
- `src/core.py` shared routines; `src/dbcv.py` DBCV (Prim, Kruskal; internal or all nodes); `src/dbcv_reference.py` second, separately written DBCV
- `results/province_splits.json` list of the 40 splits; `results/*.json`, `*.npz`, `nested/` all results
- `figures/` figures of the article and supplement
- `tools/check_doi.py` checks the reference list against Crossref (`references_doi.json`)

Base seed: 20261224. Derived seeds are listed in Supplementary Table S22.
DBCV has not yet been compared with a published third-party package.
