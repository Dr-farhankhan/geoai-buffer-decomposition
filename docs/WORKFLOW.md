# Workflow: scripts and the paper

Set `GEOAI_PROJECT_DIR` to the project folder (data from
<https://doi.org/10.5281/zenodo.22786235>) and run the scripts in order.
Each script writes to its own numbered output folder inside the project folder.

| Step | Script(s) in `pipeline/` | What it does | Paper |
|---|---|---|---|
| 1 | `02_extract_patches.py` | 256 × 256 Sentinel-2 / ESA WorldCover patches, Nagpur (1,423) and Wardha (886) | Section 2.1–2.2 |
| 2 | `03_spatial_dependence.py`, `11b_*` | Semivariograms of the predictors, dependence range d_crit = 20 km | Section 3.1, Fig. 2 |
| 3 | `04_buffer_feasibility.py` | k-means folds, feasibility of the 20-km buffer | Section 2.3 |
| 4 | `05_construct_final_splits.py` | Schemes A, B, C with N = 593 | Section 2.3, Table 1 |
| 5 | `06_prepare_wardha_benchmark.py` | Wardha strict (≥ 20 km, 459) and proximal (427) holdouts | Section 2.1 |
| 6 | `07_training_preflight.py` | Data audit and split-integrity checks | Section 2.5 |
| 7 | `08_train_primary_models.py` | U-Net/ResNet-34, Schemes A–C, 5 folds × 3 seeds | Section 2.5, 3.2–3.3 |
| 8 | `09_statistical_analysis.py`, `11a_*`, `12a_*` | Primary statistics, Fig. 3, Table 2 | Section 3.2–3.3 |
| 9 | `13_reanalysis_partA.py` | MAE/RMSE of internal estimates, bias–variance, DI/AOA, energy distance, JSD, TOST | Section 3.2–3.3, Tables S1–S2 |
| 10 | `16_train_extra_seeds_and_matched.py` | Extra seeds; Schemes D and E; training | Section 2.4, 3.4, Table 3, Table S3 |
| 11 | `14_*`, `15_*`, `17_multiseed_per_patch_analysis.py` | Per-patch errors, distance bands, error variogram, class IoU | Section 3.4–3.5, Table 4, Fig. 5a |
| 12 | `18_partition2_and_short_buffers.py` | Second partition; 5- and 10-km buffers | Section 2.4, 3.6, Fig. 4b, Fig. 5b |

The methods used in steps 4, 9, 10 and 11 are also available as reusable
functions in `bufferdecomp/`, which the quick test exercises.
