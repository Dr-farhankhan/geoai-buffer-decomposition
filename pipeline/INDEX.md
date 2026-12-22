# Pipeline scripts

Run in numerical order (see docs/WORKFLOW.md). Set GEOAI_PROJECT_DIR to the folder that holds the data before running.

| Script | Purpose |
|---|---|
| `02_extract_patches.py` | Extract 256 x 256 Sentinel-2 / ESA WorldCover patches for Nagpur and Wardha |
| `03_spatial_dependence.py` | Empirical semivariograms of the predictors and the dependence range (d_crit) |
| `04_buffer_feasibility.py` | k-means spatial folds and buffer feasibility per fold |
| `05_construct_final_splits.py` | Training/validation splits for Schemes A, B and C with a fixed training size |
| `06_prepare_wardha_benchmark.py` | Wardha external holdout and its strict (>= 20 km) and proximal subsets |
| `07_training_preflight.py` | Data audit and split-integrity checks before training |
| `08_train_primary_models.py` | U-Net (ResNet-34) training for Schemes A-C, 5 folds x 3 seeds |
| `09_statistical_analysis.py` | Statistical analysis of the primary runs |
| `10A_construct_buffer_sensitivity_splits.py` |  |
| `10B_train_buffer_sensitivity.py` |  |
| `10C_analyze_buffer_sensitivity.py` |  |
| `11A_generate_primary_results_figure.py` |  |
| `11B_generate_spatial_dependence_figure.py` |  |
| `11C_generate_study_design_figure.py` |  |
| `12A_generate_final_tables.py` |  |
| `13_reanalysis_partA.py` | Accuracy of internal estimates, representativeness (DI/AOA, energy distance, JSD), equivalence tests |
| `14_per_patch_errors_A2.py` | Per-patch confusion matrices and out-of-fold error variogram (seed 42) |
| `15_boundary_miou_by_class.py` | mIoU and class IoU by distance to the nearest training patch |
| `16_train_extra_seeds_and_matched.py` | Extra seeds for B and C; Schemes D and E (composition matching) and their training |
| `17_multiseed_per_patch_analysis.py` | Multi-seed per-patch, distance-band and error-variogram analysis for B, C, D and E |
| `18_partition2_and_short_buffers.py` | Second spatial partition and 5- and 10-km buffers (splits, training, analysis) |
| `check_data_inventory.py` | Read-only inventory of the project folder |
