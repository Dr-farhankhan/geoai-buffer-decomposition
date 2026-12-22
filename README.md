# geoai-buffer-decomposition

Code for the paper **"Beyond spatial blocking: disentangling proximity and
training-composition effects in buffered validation of geospatial AI"**
(Farhan Khan and Minhaj Ahemad Rehman, submitted to *Computers & Geosciences*).

Spatial blocking with a training–validation buffer is widely used to validate
machine-learning models on Earth-observation data. When the buffer lowers the
internal score, two causes are confounded: the buffer removes training data
that are spatially close to the validation fold, and it also changes the
class composition of the training set. This repository contains

1. **`bufferdecomp/`**: a small, reusable Python library that builds the
   validation designs used to separate the two effects and computes the
   statistics reported in the paper;
2. **`examples/quicktest/`**: a self-contained quick test that runs the whole
   workflow on a synthetic landscape in one to two minutes on a laptop CPU;
3. **`pipeline/`**: the complete scripts used for the paper (patch
   extraction, splits, U-Net training, analyses, figures and tables).

## Validation designs

All designs use the same validation folds and the same training-set size N.

| Scheme | Description |
|---|---|
| A | Random split |
| B | Spatial block (k-means fold), no buffer |
| C | Spatial block with an edge-to-edge buffer (20 km in the paper) |
| D | Buffered block whose class composition is matched towards B |
| E | Unbuffered block whose class composition is matched to C; swaps stay within distance bands, so E keeps B's share of nearby training patches |

The buffer effect B − C is decomposed into a **composition effect** B − E and a
**proximity effect** E − C. Intervals come from a hierarchical bootstrap that
resamples folds and then seeds within folds; external equivalence is tested
with bootstrap two one-sided tests (TOST).

## Installation

Python 3.9 or newer.

```bash
git clone https://github.com/<USERNAME>/geoai-buffer-decomposition.git
cd geoai-buffer-decomposition
pip install -r requirements.txt            # library + quick test (CPU only)
```

The full pipeline additionally needs PyTorch and the packages listed in
`requirements-pipeline.txt` (see *Reproducing the paper*).

## Quick test

```bash
python examples/quicktest/run_quicktest.py
```

The script builds a synthetic 61 × 61 km landscape of 576 patches with a
central built-up area and spatially autocorrelated spectral conditions,
creates five k-means folds, constructs Schemes A–E with a fixed N, trains a
random-forest pixel classifier for two seeds, and reports per-scheme mIoU,
the paired contrasts with bootstrap intervals and the semivariogram of
out-of-fold errors. It ends with a list of checks and the line
`QUICK TEST PASSED`. Results are written to `examples/quicktest/output/`;
`examples/quicktest/expected_output.txt` shows a reference run (numbers may
differ slightly between library versions).

The checks verify that the code works as designed: equal N for all schemes,
shared validation patches, the buffer is respected, Scheme E keeps B's share
of nearby training patches, the composition matching moves in the right
direction, and B − E plus E − C equals B − C. The contrasts on the toy
landscape are illustrative only; they are not a test of the paper's findings.

Unit tests (a few seconds):

```bash
pip install pytest
python -m pytest -q tests
```

## Using the library on your own data

```python
import pandas as pd
from bufferdecomp import kmeans_folds, build_fold_designs, paired_contrast

# meta: one row per patch, indexed by patch id, with footprint columns
#       left, bottom, right, top (projected CRS, metres) and a 'fold' column
# counts: one row per patch, one column of pixel counts per class
meta["fold"] = kmeans_folds(meta[["cx", "cy"]].to_numpy(), k=5, seed=42)
designs, qa = build_fold_designs(meta, counts, fold=0, n_train=593, buffer_km=20)
# designs["B"]["train"], designs["E"]["train"], ... -> train your model

# runs: one row per trained model with columns scheme, fold, seed, miou
result, boots = paired_contrast(runs, "E", "C")      # proximity effect
```

## Reproducing the paper

The scripts in `pipeline/` are listed in `pipeline/INDEX.md`, and
`docs/WORKFLOW.md` maps them to the sections, tables and figures of the paper.

1. Download the data (Sentinel-2 / ESA WorldCover patches, patch manifests,
   split files and run results) from Zenodo:
   <https://doi.org/10.5281/zenodo.22786235>, and unpack it into a project
   folder.
2. Point the scripts to that folder:
   `set GEOAI_PROJECT_DIR=D:\path\to\project` (Windows) or
   `export GEOAI_PROJECT_DIR=/path/to/project` (Linux/macOS).
3. Install the pipeline environment: `pip install -r requirements-pipeline.txt`
   (PyTorch with CUDA is recommended for training).
4. Run the scripts in numerical order. Analysis scripts (09, 11–15, 17 and the
   `--analyze` stage of 18) run from the saved results without retraining.

Training all 147 U-Net models (ResNet-34 encoder, 40 epochs, batch size 2)
took several days on a single consumer GPU; each analysis script runs in
minutes on a CPU.

## Repository structure

```
bufferdecomp/          library: geometry, splits (Schemes A–E), statistics, variogram
examples/quicktest/    synthetic end-to-end example and its reference output
tests/                 unit tests
pipeline/              scripts used for the paper (see pipeline/INDEX.md)
docs/WORKFLOW.md       scripts mapped to the paper
tools/                 helper used to assemble pipeline/ from the project folder
```

## Software and hardware

| Item | Details |
|---|---|
| Developer | Farhan Khan, Rungta College of Engineering and Technology, Bhilai, India |
| Contact | <EMAIL> |
| First available | 2026 |
| Language | Python (3.9+) |
| Required software | NumPy, pandas, scikit-learn, SciPy (library and quick test); PyTorch, segmentation-models-pytorch and the packages in `requirements-pipeline.txt` (full pipeline). All open source. |
| Hardware | Any computer with Python for the library and quick test; an NVIDIA GPU with CUDA is recommended for model training |
| License | MIT |

## Citation

If you use this code, please cite the paper (citation will be added on
publication) and this repository (see `CITATION.cff`).

## License

MIT License, see `LICENSE`.
