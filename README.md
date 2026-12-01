# RoundaboutCyclistCrossing

Analysis code for the VEHITS 2027 conference paper on cyclist crossings at roundabout entry/exit crosswalks.
Keep this repository private until the acceptance decision is published (double-blind review); the manuscript must not link to it.

This repository is independent of the RoundaboutCyclistCAV journal repository. It does not reuse that repository's code, simulator, figures or numbers.

## Layout

| Folder | Content |
|---|---|
| scripts/openDD | Copies of F:\RoundaboutDataset\openDD\analysis\scripts (k1_*.py exploration, v1_*.py results v1) |
| scripts/rounD | Copies of F:\RoundaboutDataset\rounD_analysis\scripts |
| scripts/varieD | Copies of F:\RoundaboutDataset\varieD_analysis\scripts |
| scripts/tools | Repository checks (check_outputs.py) |
| outputs/ | Aggregate JSON and statistical figures only |

The scripts are copies. The originals stay in place, so existing results can still be traced to the script that produced them. Data paths inside the scripts point to F:\RoundaboutDataset on the analysis machine.

## Script provenance (copied 2026-11-30)

| Folder | Original location | Scripts | Produced |
|---|---|---|---|
| scripts/openDD | F:\RoundaboutDataset\openDD\analysis\scripts | k1_*.py, resume_extract.py | Exploration of 2026-10-21 (inventory, geometry, crosswalks, approach events) |
| scripts/openDD | same | v1_predict.py, v1_budget.py, v1_budget_pool.py | Results v1 of 2026-11-28 |
| scripts/rounD | F:\RoundaboutDataset\rounD_analysis\scripts | r0_*.py, r1_*.py | rounD census of 2026-11-28 |
| scripts/varieD | F:\RoundaboutDataset\varieD_analysis\scripts | c0_check.py, c1_census.py | varieD integrity check and census of 2026-11-28 |
| scripts/openDD | F:\RoundaboutDataset\openDD\analysis\scripts | s_common.py, s2_recall99.py, s3_noise.py | Supplementary analyses S2 and S3 of 2026-11-30 |
| scripts/varieD | F:\RoundaboutDataset\varieD_analysis\scripts | s1_varied_events.py, s1_varied_eval.py | Supplementary analysis S1 (external test) of 2026-11-30; per-event cache written outside shared folders |
| scripts/openDD, scripts/varieD | as above | p_diag_opendd.py, p_diag_varied.py | Post-hoc diagnostics of 2026-12-01 (K+M without hw, r - R, same-pool C3a, budget without zero-vehicle crosswalks) and the varieD S2 / per-site budget items |

The scripts read and write absolute paths under F:\RoundaboutDataset. k1_3a_events.py writes per-event .npy files and v1_budget.py writes JSON with per-vehicle and per-event fields (_v, _ta); both stay on the analysis machine and are excluded from git.

## Data and licences

| Dataset | Local path (analysis machine) | Licence and rules |
|---|---|---|
| openDD v3 | F:\RoundaboutDataset\openDD\extracted\rdb1-7 | CC BY-ND 4.0. Publish aggregate results and statistical figures only; no raw trajectory overlays; no per-record or adapted trajectories. |
| varieD | F:\RoundaboutDataset\varieD | Written approval from Hasselt University; non-commercial research only; raw data must not be published. Publication of aggregate results awaits confirmation by the data provider. Cite the paper and the Zenodo record. |
| rounD v1.1 | F:\RoundaboutDataset\rounD_extracted | fka licence, non-commercial; cite the designated paper; publish only abstract results from which the data cannot be reconstructed. |

## Rules for what may be committed

- No per-record data: no .npy, .csv or .pkl files, and no JSON fields whose names start with an underscore (per-vehicle or per-event values such as _v, _ta).
- Run `python3 scripts/tools/check_outputs.py` before every commit. It fails if a staged file breaks these rules.
- Do not deserialize registry_location*.pkl.

## Environment

- Python 3 with numpy, scipy, scikit-learn, shapely and pyproj (pyproj installed with pip --user on the analysis machine, so do not run Python with -I).
