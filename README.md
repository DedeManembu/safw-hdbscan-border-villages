# SAFW evaluation for HDBSCAN on Indonesian border villages: reproducibility package

Code, seeds, province splits, and saved results for the article "Limited Geographic Generalization of
Stability-Aware Feature Weighting for HDBSCAN: A Nested Province-Disjoint Evaluation on Indonesian Border Villages".

## Data
The village file is **not included**. The scores are published in the annex of Decree No. 343 of 2025 of the Ministry of
Villages and Development of Disadvantaged Regions, Republic of Indonesia (PDF, 3,453 pages, downloaded on 8 June 2026):
https://jdih.kemendesa.go.id/web/regulations/read/status-kemajuan-dan-kemandirian-desa-tahun-2025-343-2025

The authors selected all villages in the KPP and PPKP districts listed in BNPP Regulation No. 4 of 2025 (Tables 3.2 and
3.3) and added the designation. All 2,896 records match the annex (`tools/check_annex.py`).

Place the compiled file at `data/Data_Desa_2025.csv`, or set the environment variable `VILLAGE_CSV` to its path.
SHA-256: `f1466e2dc2443a8a3a5077a216bdc63961cb18d474c22a15a04bea3ea55dc4a2`

`results/baseline_labels.csv` and `results/village_stability.csv` contain village codes with cluster labels and
label frequencies. The labels are statistical results and not an official classification.

## Run
Python 3.13.18; `pip install -r requirements.txt`; then, inside `src/`:

    python 01_baseline.py        # audit, 40 settings, baseline groups
    python 02_search_full.py     # 100 candidates x 4 settings x 50 subsamples
    python 03_nested.py          # inner loop, 40 splits (about 70 minutes on 2 cores)
    python 03b_outer.py          # outer loop (about 15 minutes)
    python 05_reliability.py     # must precede 04
    python 04_dbcv.py; python 04b_dbcv_compare.py; python 04c_tree_check.py
    python 06_added_value.py
    OPEN_CSV=/path/indeks-desa.csv python 09_data_checks.py   # designated regencies; second version of the index
    python 08_summary.py; python 07_figures.py

03 and 03b skip splits that already have a result in `results/nested/`; delete that folder to recompute them.

## Contents
- `src/core.py` shared routines; `src/dbcv.py` DBCV (Prim, Kruskal; internal or all nodes); `src/dbcv_reference.py` second, separately written DBCV
- `results/province_splits.json` list of the 40 splits; `results/*.json`, `*.npz`, `nested/` all results
- `figures/` figures of the article and supplement
- `tools/check_annex.py` compares the compiled file with the annex of the decree
- `tools/check_doi.py` checks the reference list against Crossref (`references_doi.json`)

`09_data_checks.py` compares the segments with the regencies designated as disadvantaged in Presidential Regulation No. 63 of 2020 and
with the version of the Village Index on the national open data portal (https://data.go.id/dataset/dataset/indeks-desa3,
SHA-256 `0e8c49b553fd0ac9d8348fbb237e501f86b8ee90ce8c16909f38018d058b6d34`, not included). These checks do not replace a review by experts
or field visits.

Base seed: 20261224. Derived seeds are listed in Supplementary Table S22.
DBCV was compared with three published programs (`src/04d_dbcv_external.py`, `results/04d_dbcv_external.json`). Run that script in a
separate environment with `requirements-external.txt`; it needs an older NumPy.
