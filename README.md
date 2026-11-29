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
