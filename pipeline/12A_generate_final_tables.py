import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import json
import math
import numpy as np
import pandas as pd

from openpyxl import Workbook
from openpyxl.styles import (
    Font,
    PatternFill,
    Alignment,
    Border,
    Side
)
from openpyxl.utils import get_column_letter


# =============================================================================
# STEP 12A — FINAL MAIN-MANUSCRIPT TABLES
# =============================================================================

BASE_DIR = PROJECT_DIR

OUT_DIR = os.path.join(
    BASE_DIR,
    "12_final_tables"
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)


# =============================================================================
# SOURCE FILES — CURRENT VALIDATED WORKFLOW ONLY
# =============================================================================

NAGPUR_META = os.path.join(
    BASE_DIR,
    "02_patch_extraction",
    "nagpur",
    "nagpur_patch_metadata.csv"
)

WARDHA_META = os.path.join(
    BASE_DIR,
    "02_patch_extraction",
    "wardha",
    "wardha_patch_metadata.csv"
)

STEP3_RANGE = os.path.join(
    BASE_DIR,
    "03_spatial_dependence",
    "step3_range_summary.csv"
)

STEP5_CONFIG = os.path.join(
    BASE_DIR,
    "05_final_splits",
    "step5_configuration.json"
)

STEP6_STRICT = os.path.join(
    BASE_DIR,
    "06_wardha_benchmark",
    "step6_wardha_strict20km_manifest.csv"
)

STEP6_PROX = os.path.join(
    BASE_DIR,
    "06_wardha_benchmark",
    "step6_wardha_proximal_manifest.csv"
)

STEP6_FULL = os.path.join(
    BASE_DIR,
    "06_wardha_benchmark",
    "step6_wardha_full_manifest.csv"
)

STEP9_OVERALL = os.path.join(
    BASE_DIR,
    "09_statistical_analysis",
    "step9_overall_descriptive_summary.csv"
)

STEP9_GAPS = os.path.join(
    BASE_DIR,
    "09_statistical_analysis",
    "step9_generalization_gap_summary.csv"
)

STEP9_PRIMARY = os.path.join(
    BASE_DIR,
    "09_statistical_analysis",
    "step9_primary_B_vs_C_effects.csv"
)

STEP9_FOLD_DIFF = os.path.join(
    BASE_DIR,
    "09_statistical_analysis",
    "step9_B_vs_C_fold_mean_differences.csv"
)

STEP10_SUMMARY = os.path.join(
    BASE_DIR,
    "10_buffer_sensitivity",
    "analysis",
    "step10C_generalization_gap_summary.csv"
)


# =============================================================================
# OUTPUTS
# =============================================================================

TABLE1_CSV = os.path.join(
    OUT_DIR,
    "Table1_study_protocol.csv"
)

TABLE2_CSV = os.path.join(
    OUT_DIR,
    "Table2_primary_results.csv"
)

INFERENCE_CSV = os.path.join(
    OUT_DIR,
    "Table2_primary_inference.csv"
)

QA_CSV = os.path.join(
    OUT_DIR,
    "step12A_table_QA.csv"
)

XLSX_FILE = os.path.join(
    OUT_DIR,
    "Main_tables_FINAL.xlsx"
)


# =============================================================================
# CONSTANTS — LOCKED BEFORE MANUSCRIPT DRAFTING
# =============================================================================

INTERNAL = "Nagpur_internal_validation"
STRICT = "Wardha_strict_20km"

SCHEMES = [
    "A_random",
    "B_spatial",
    "C_buffered"
]

SCHEME_LABELS = {
    "A_random":
        "A — Random",

    "B_spatial":
        "B — Spatial block",

    "C_buffered":
        "C — Spatial block + 20-km buffer"
}

SCHEME_DESIGNS = {
    "A_random":
        "Random patch holdout",

    "B_spatial":
        "Spatial validation fold; no exclusion buffer",

    "C_buffered":
        "Same validation geography as B; training patches ≥20 km from validation"
}

EXPECTED_VAL_COUNTS = [
    317,
    285,
    246,
    289,
    286
]


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def require_file(path):

    if not os.path.exists(path):

        raise FileNotFoundError(
            path
        )


def fmt4(value):

    return f"{float(value):.4f}"


def fmt_signed4(value):

    value = float(value)

    return f"{value:+.4f}"


def fmt_mean_sd(
    mean_value,
    sd_value
):

    return (
        f"{float(mean_value):.4f} "
        f"± {float(sd_value):.4f}"
    )


def fmt_signed_mean_sd(
    mean_value,
    sd_value
):

    return (
        f"{float(mean_value):+.4f} "
        f"± {float(sd_value):.4f}"
    )


def get_val_mask(frame):

    roles = (
        frame["role"]
        .astype(str)
        .str.lower()
    )

    return roles.isin(
        [
            "val",
            "validation"
        ]
    )


def get_train_mask(frame):

    return (
        frame["role"]
        .astype(str)
        .str.lower()
        ==
        "train"
    )


# =============================================================================
# EXACT RECTANGLE EDGE DISTANCE
#
# No centroid approximation.
# Computes true edge-to-edge distance between axis-aligned patch polygons.
# =============================================================================

def minimum_edge_distances(
    training,
    validation
):

    train_left = (
        training["left"]
        .to_numpy(
            dtype=float
        )[:, None]
    )

    train_right = (
        training["right"]
        .to_numpy(
            dtype=float
        )[:, None]
    )

    train_bottom = (
        training["bottom"]
        .to_numpy(
            dtype=float
        )[:, None]
    )

    train_top = (
        training["top"]
        .to_numpy(
            dtype=float
        )[:, None]
    )


    val_left = (
        validation["left"]
        .to_numpy(
            dtype=float
        )[None, :]
    )

    val_right = (
        validation["right"]
        .to_numpy(
            dtype=float
        )[None, :]
    )

    val_bottom = (
        validation["bottom"]
        .to_numpy(
            dtype=float
        )[None, :]
    )

    val_top = (
        validation["top"]
        .to_numpy(
            dtype=float
        )[None, :]
    )


    dx = np.maximum.reduce(
        [
            val_left
            -
            train_right,

            train_left
            -
            val_right,

            np.zeros(
                (
                    len(training),
                    len(validation)
                )
            )
        ]
    )


    dy = np.maximum.reduce(
        [
            val_bottom
            -
            train_top,

            train_bottom
            -
            val_top,

            np.zeros(
                (
                    len(training),
                    len(validation)
                )
            )
        ]
    )


    distances = np.sqrt(
        dx ** 2
        +
        dy ** 2
    )


    return distances.min(
        axis=1
    )


# =============================================================================
# CHECK ALL REQUIRED FILES
# =============================================================================

for path in [
    NAGPUR_META,
    WARDHA_META,
    STEP3_RANGE,
    STEP5_CONFIG,
    STEP6_STRICT,
    STEP6_PROX,
    STEP6_FULL,
    STEP9_OVERALL,
    STEP9_GAPS,
    STEP9_PRIMARY,
    STEP9_FOLD_DIFF
]:

    require_file(
        path
    )


# =============================================================================
# LOAD
# =============================================================================

nagpur = pd.read_csv(
    NAGPUR_META
)

wardha = pd.read_csv(
    WARDHA_META
)

range_summary = pd.read_csv(
    STEP3_RANGE
)

with open(
    STEP5_CONFIG,
    "r",
    encoding="utf-8"
) as f:

    step5_config = json.load(
        f
    )


wardha_strict = pd.read_csv(
    STEP6_STRICT
)

wardha_prox = pd.read_csv(
    STEP6_PROX
)

wardha_full = pd.read_csv(
    STEP6_FULL
)

overall = pd.read_csv(
    STEP9_OVERALL
)

gap_summary = pd.read_csv(
    STEP9_GAPS
)

primary_effects = pd.read_csv(
    STEP9_PRIMARY
)

fold_differences = pd.read_csv(
    STEP9_FOLD_DIFF
)


# =============================================================================
# QA RECORDS
# =============================================================================

qa = []


def record_qa(
    check,
    observed,
    expected,
    passed
):

    qa.append(
        {
            "check":
                check,

            "observed":
                str(
                    observed
                ),

            "expected":
                str(
                    expected
                ),

            "status":
                (
                    "PASS"
                    if passed
                    else "FAIL"
                )
        }
    )

    if not passed:

        raise RuntimeError(
            f"QA FAILURE — {check}\n"
            f"Observed: {observed}\n"
            f"Expected: {expected}"
        )


# =============================================================================
# STEP 2 QA
# =============================================================================

record_qa(
    "Nagpur accepted patches",
    len(
        nagpur
    ),
    1423,
    len(
        nagpur
    )
    ==
    1423
)


record_qa(
    "Wardha accepted patches",
    len(
        wardha
    ),
    886,
    len(
        wardha
    )
    ==
    886
)


# Patch geometry.
widths = (
    nagpur["right"]
    -
    nagpur["left"]
)

heights = (
    nagpur["top"]
    -
    nagpur["bottom"]
)


record_qa(
    "Nagpur patch width",
    sorted(
        widths.unique().tolist()
    ),
    [2560.0],
    (
        widths
        ==
        2560.0
    ).all()
)


record_qa(
    "Nagpur patch height",
    sorted(
        heights.unique().tolist()
    ),
    [2560.0],
    (
        heights
        ==
        2560.0
    ).all()
)


# =============================================================================
# STEP 3 QA
# =============================================================================

stable_variables = [
    "NDBI",
    "B8",
    "B11"
]


stable_ranges = range_summary[
    range_summary[
        "variable"
    ].isin(
        stable_variables
    )
].copy()


record_qa(
    "Stable spatial variables",
    sorted(
        stable_ranges[
            "variable"
        ].tolist()
    ),
    sorted(
        stable_variables
    ),
    (
        sorted(
            stable_ranges[
                "variable"
            ].tolist()
        )
        ==
        sorted(
            stable_variables
        )
    )
)


record_qa(
    "Stable-variable unresolved fits",
    stable_ranges[
        "unresolved_or_near_maxlag_pct"
    ].tolist(),
    [0.0, 0.0, 0.0],
    (
        stable_ranges[
            "unresolved_or_near_maxlag_pct"
        ]
        ==
        0
    ).all()
)


b8_row = (
    range_summary[
        range_summary[
            "variable"
        ]
        ==
        "B8"
    ]
    .iloc[
        0
    ]
)


record_qa(
    "B8 97.5th-percentile range",
    round(
        float(
            b8_row[
                "q975_range_km"
            ]
        ),
        6
    ),
    "approximately 20.024 km",
    abs(
        float(
            b8_row[
                "q975_range_km"
            ]
        )
        -
        20.024395
    )
    <
    0.001
)


ndvi_row = (
    range_summary[
        range_summary[
            "variable"
        ]
        ==
        "NDVI"
    ]
    .iloc[
        0
    ]
)


record_qa(
    "NDVI unresolved/near-max-lag percentage",
    float(
        ndvi_row[
            "unresolved_or_near_maxlag_pct"
        ]
    ),
    30.0,
    abs(
        float(
            ndvi_row[
                "unresolved_or_near_maxlag_pct"
            ]
        )
        -
        30.0
    )
    <
    1e-9
)


# =============================================================================
# STEP 5 CONFIG QA
# =============================================================================

record_qa(
    "dcrit",
    step5_config[
        "dcrit_km"
    ],
    20.0,
    abs(
        float(
            step5_config[
                "dcrit_km"
            ]
        )
        -
        20.0
    )
    <
    1e-9
)


record_qa(
    "Number of spatial experiments",
    step5_config[
        "number_of_experiments"
    ],
    5,
    int(
        step5_config[
            "number_of_experiments"
        ]
    )
    ==
    5
)


record_qa(
    "Primary training N",
    step5_config[
        "global_primary_training_n"
    ],
    593,
    int(
        step5_config[
            "global_primary_training_n"
        ]
    )
    ==
    593
)


# =============================================================================
# STEP 5 SPLIT QA — ALL FIVE FOLDS
# =============================================================================

observed_val_counts = []

B_min_edges_km = []
C_min_edges_km = []

B_within20_pct = []
C_within20_pct = []


for experiment_id in range(
    1,
    6
):

    B_file = os.path.join(
        BASE_DIR,
        "05_final_splits",
        f"experiment_{experiment_id:02d}_B_spatial.csv"
    )

    C_file = os.path.join(
        BASE_DIR,
        "05_final_splits",
        f"experiment_{experiment_id:02d}_C_buffered.csv"
    )


    require_file(
        B_file
    )

    require_file(
        C_file
    )


    B = pd.read_csv(
        B_file
    )

    C = pd.read_csv(
        C_file
    )


    B_train = B[
        get_train_mask(
            B
        )
    ].copy()

    B_val = B[
        get_val_mask(
            B
        )
    ].copy()


    C_train = C[
        get_train_mask(
            C
        )
    ].copy()

    C_val = C[
        get_val_mask(
            C
        )
    ].copy()


    if len(
        B_train
    ) != 593:

        raise RuntimeError(
            f"Experiment {experiment_id}: "
            f"B train N != 593."
        )


    if len(
        C_train
    ) != 593:

        raise RuntimeError(
            f"Experiment {experiment_id}: "
            f"C train N != 593."
        )


    if set(
        B_val[
            "patch_id"
        ]
    ) != set(
        C_val[
            "patch_id"
        ]
    ):

        raise RuntimeError(
            f"Experiment {experiment_id}: "
            f"B/C validation IDs differ."
        )


    observed_val_counts.append(
        len(
            B_val
        )
    )


    B_dist = minimum_edge_distances(
        B_train,
        B_val
    )

    C_dist = minimum_edge_distances(
        C_train,
        C_val
    )


    B_min_edges_km.append(
        float(
            B_dist.min()
            /
            1000.0
        )
    )

    C_min_edges_km.append(
        float(
            C_dist.min()
            /
            1000.0
        )
    )


    B_within20_pct.append(
        float(
            np.mean(
                B_dist
                <
                20000.0
            )
            *
            100.0
        )
    )

    C_within20_pct.append(
        float(
            np.mean(
                C_dist
                <
                20000.0
            )
            *
            100.0
        )
    )


record_qa(
    "Validation patch counts across folds",
    observed_val_counts,
    EXPECTED_VAL_COUNTS,
    observed_val_counts
    ==
    EXPECTED_VAL_COUNTS
)


record_qa(
    "B minimum edge separation",
    [
        round(
            x,
            3
        )
        for x in B_min_edges_km
    ],
    "0 km in each spatial fold",
    all(
        abs(
            x
        )
        <
        1e-9
        for x in B_min_edges_km
    )
)


record_qa(
    "C minimum edge separation",
    [
        round(
            x,
            3
        )
        for x in C_min_edges_km
    ],
    ">=20 km in each spatial fold",
    all(
        x
        >=
        20.0
        for x in C_min_edges_km
    )
)


record_qa(
    "C training patches within 20 km",
    [
        round(
            x,
            3
        )
        for x in C_within20_pct
    ],
    "0% in every fold",
    all(
        abs(
            x
        )
        <
        1e-9
        for x in C_within20_pct
    )
)


# =============================================================================
# STEP 6 QA
# =============================================================================

record_qa(
    "Wardha full patches",
    len(
        wardha_full
    ),
    886,
    len(
        wardha_full
    )
    ==
    886
)


record_qa(
    "Wardha strict >=20-km patches",
    len(
        wardha_strict
    ),
    459,
    len(
        wardha_strict
    )
    ==
    459
)


record_qa(
    "Wardha proximal <20-km patches",
    len(
        wardha_prox
    ),
    427,
    len(
        wardha_prox
    )
    ==
    427
)


strict_ids = set(
    wardha_strict[
        "patch_id"
    ]
)

prox_ids = set(
    wardha_prox[
        "patch_id"
    ]
)

full_ids = set(
    wardha_full[
        "patch_id"
    ]
)


record_qa(
    "Wardha strict/proximal disjoint",
    len(
        strict_ids
        &
        prox_ids
    ),
    0,
    len(
        strict_ids
        &
        prox_ids
    )
    ==
    0
)


record_qa(
    "Wardha strict + proximal reconstruct Full",
    len(
        strict_ids
        |
        prox_ids
    ),
    886,
    (
        strict_ids
        |
        prox_ids
    )
    ==
    full_ids
)


# =============================================================================
# STEP 9 QA
# =============================================================================

record_qa(
    "Generalization-gap rows",
    len(
        gap_summary
    ),
    3,
    len(
        gap_summary
    )
    ==
    3
)


record_qa(
    "Primary B-vs-C table available",
    len(
        primary_effects
    ),
    24,
    len(
        primary_effects
    )
    ==
    24
)


# =============================================================================
# EXTRACT PRIMARY B-vs-C mIoU EFFECTS
# =============================================================================

internal_effect = primary_effects[
    (
        primary_effects[
            "scheme_1"
        ]
        ==
        "B_spatial"
    )
    &
    (
        primary_effects[
            "scheme_2"
        ]
        ==
        "C_buffered"
    )
    &
    (
        primary_effects[
            "evaluation"
        ]
        ==
        INTERNAL
    )
    &
    (
        primary_effects[
            "metric"
        ]
        ==
        "miou"
    )
]


strict_effect = primary_effects[
    (
        primary_effects[
            "scheme_1"
        ]
        ==
        "B_spatial"
    )
    &
    (
        primary_effects[
            "scheme_2"
        ]
        ==
        "C_buffered"
    )
    &
    (
        primary_effects[
            "evaluation"
        ]
        ==
        STRICT
    )
    &
    (
        primary_effects[
            "metric"
        ]
        ==
        "miou"
    )
]


if len(
    internal_effect
) != 1:

    raise RuntimeError(
        "Could not uniquely identify internal "
        "B-vs-C mIoU effect."
    )


if len(
    strict_effect
) != 1:

    raise RuntimeError(
        "Could not uniquely identify strict Wardha "
        "B-vs-C mIoU effect."
    )


internal_effect = internal_effect.iloc[
    0
]

strict_effect = strict_effect.iloc[
    0
]


# =============================================================================
# INTERNAL FOLD CONSISTENCY
# =============================================================================

internal_fold_diff = fold_differences[
    (
        fold_differences[
            "evaluation"
        ]
        ==
        INTERNAL
    )
    &
    (
        fold_differences[
            "metric"
        ]
        ==
        "miou"
    )
].copy()


if len(
    internal_fold_diff
) != 5:

    raise RuntimeError(
        "Expected five internal B-vs-C fold differences."
    )


n_folds_B_gt_C = int(
    (
        internal_fold_diff[
            "difference"
        ]
        >
        0
    ).sum()
)


record_qa(
    "Internal B>C spatial folds",
    n_folds_B_gt_C,
    4,
    n_folds_B_gt_C
    ==
    4
)


# =============================================================================
# STEP 10 SENSITIVITY QA
# =============================================================================

sensitivity_description = (
    "0, 13.4, 15.7, 18.6, and 20.0 km; "
    "five fixed spatial folds; pre-specified seed 42"
)


if os.path.exists(
    STEP10_SUMMARY
):

    sensitivity = pd.read_csv(
        STEP10_SUMMARY
    )

    sensitivity_buffers = sorted(
        sensitivity[
            "buffer_km"
        ]
        .round(
            1
        )
        .unique()
        .tolist()
    )


    record_qa(
        "Sensitivity buffer distances",
        sensitivity_buffers,
        [
            0.0,
            13.4,
            15.7,
            18.6,
            20.0
        ],
        sensitivity_buffers
        ==
        [
            0.0,
            13.4,
            15.7,
            18.6,
            20.0
        ]
    )


# =============================================================================
# BUILD TABLE 1 — STUDY PROTOCOL
# =============================================================================

stable_range_text = (
    "Median effective ranges: "
    f"NDBI {float(range_summary.loc[range_summary['variable']=='NDBI', 'median_range_km'].iloc[0]):.2f} km; "
    f"B8 {float(range_summary.loc[range_summary['variable']=='B8', 'median_range_km'].iloc[0]):.2f} km; "
    f"B11 {float(range_summary.loc[range_summary['variable']=='B11', 'median_range_km'].iloc[0]):.2f} km"
)


table1_rows = [

    {
        "Category":
            "Imagery",

        "Component":
            "Sentinel-2 input",

        "Specification":
            (
                "Sentinel-2 Level-2A Harmonized Surface Reflectance; "
                "B2, B3, B4, B8, B11, B12; 10-m grid; "
                "post-monsoon/dry-period composite"
            )
    },

    {
        "Category":
            "Reference labels",

        "Component":
            "Land-cover reference",

        "Specification":
            (
                "ESA WorldCover 2021 v200 remapped to five classes: "
                "Tree cover, Cropland, Built-up, Open land, Permanent water"
            )
    },

    {
        "Category":
            "Patches",

        "Component":
            "Patch extraction",

        "Specification":
            (
                f"256 × 256 pixels (2.56 × 2.56 km); "
                f"≥95% usable pixels; Nagpur accepted n={len(nagpur)}; "
                f"Wardha accepted n={len(wardha)}"
            )
    },

    {
        "Category":
            "Spatial dependence",

        "Component":
            "Variogram analysis",

        "Specification":
            (
                "10 replicate samples; 2,500 native valid pixels/replicate; "
                "second-order spatial detrending; 30 lag bins to 30 km; "
                "spherical, exponential and Gaussian models compared by AIC"
            )
    },

    {
        "Category":
            "Spatial dependence",

        "Component":
            "Stable ranges",

        "Specification":
            (
                stable_range_text
                +
                "; all stable-variable best fits were exponential"
            )
    },

    {
        "Category":
            "Spatial dependence",

        "Component":
            "Operational threshold",

        "Specification":
            (
                "dcrit = 20 km, selected conservatively from the upper "
                "stable spatial-dependence range before model evaluation; "
                "NDVI excluded from threshold selection because 30% of "
                "replicates were unresolved/near the maximum lag"
            )
    },

    {
        "Category":
            "Validation",

        "Component":
            "Scheme A",

        "Specification":
            (
                "Random patch holdout; training size fixed to 593 patches; "
                "internal validation size matched to the corresponding "
                "spatial-fold validation size"
            )
    },

    {
        "Category":
            "Validation",

        "Component":
            "Scheme B",

        "Specification":
            (
                "Coordinate-defined spatial fold with no separation buffer; "
                "593 selected training patches"
            )
    },

    {
        "Category":
            "Validation",

        "Component":
            "Scheme C",

        "Specification":
            (
                "Same validation geography as Scheme B; "
                "training patches required to be ≥20 km edge-to-edge "
                "from validation; 593 selected training patches"
            )
    },

    {
        "Category":
            "Validation",

        "Component":
            "Spatial replication",

        "Specification":
            (
                "Five coordinate-only K-means spatial folds; "
                "validation n = 317, 285, 246, 289, and 286 patches"
            )
    },

    {
        "Category":
            "External evaluation",

        "Component":
            "Wardha holdout",

        "Specification":
            (
                "Full n=886; strict ≥20-km geographic holdout n=459 "
                "(primary external evaluation); proximal <20-km subset "
                "n=427 (diagnostic)"
            )
    },

    {
        "Category":
            "Model",

        "Component":
            "Architecture",

        "Specification":
            (
                "U-Net with ResNet-34 encoder; random initialization; "
                "6 input channels; 5 output classes"
            )
    },

    {
        "Category":
            "Training",

        "Component":
            "Optimization",

        "Specification":
            (
                "Unweighted cross-entropy loss (ignore index 255); "
                "AdamW, learning rate 1×10^-3, weight decay 1×10^-4; "
                "cosine schedule to 1×10^-5; batch size 2; 40 fixed epochs"
            )
    },

    {
        "Category":
            "Training",

        "Component":
            "Replication/control",

        "Specification":
            (
                "Seeds 42, 123, and 2026; no augmentation; no early stopping; "
                "no validation-based model selection; final-epoch evaluation"
            )
    },

    {
        "Category":
            "Evaluation",

        "Component":
            "Metrics",

        "Specification":
            (
                "Macro mean Intersection-over-Union (mIoU) primary; "
                "class IoU and overall accuracy secondary"
            )
    },

    {
        "Category":
            "Sensitivity",

        "Component":
            "Buffer-distance robustness",

        "Specification":
            sensitivity_description
    }
]


table1 = pd.DataFrame(
    table1_rows
)


table1.to_csv(
    TABLE1_CSV,
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# BUILD TABLE 2 — PRIMARY RESULTS
# =============================================================================

table2_rows = []


for scheme in SCHEMES:

    internal_row = overall[
        (
            overall[
                "scheme"
            ]
            ==
            scheme
        )
        &
        (
            overall[
                "evaluation"
            ]
            ==
            INTERNAL
        )
    ]


    strict_row = overall[
        (
            overall[
                "scheme"
            ]
            ==
            scheme
        )
        &
        (
            overall[
                "evaluation"
            ]
            ==
            STRICT
        )
    ]


    gap_row = gap_summary[
        gap_summary[
            "scheme"
        ]
        ==
        scheme
    ]


    if len(
        internal_row
    ) != 1:

        raise RuntimeError(
            f"Internal result missing/duplicated for {scheme}."
        )


    if len(
        strict_row
    ) != 1:

        raise RuntimeError(
            f"Strict result missing/duplicated for {scheme}."
        )


    if len(
        gap_row
    ) != 1:

        raise RuntimeError(
            f"Gap result missing/duplicated for {scheme}."
        )


    internal_row = internal_row.iloc[
        0
    ]

    strict_row = strict_row.iloc[
        0
    ]

    gap_row = gap_row.iloc[
        0
    ]


    table2_rows.append(
        {
            "Scheme":
                SCHEME_LABELS[
                    scheme
                ],

            "Validation design":
                SCHEME_DESIGNS[
                    scheme
                ],

            "Training patches":
                593,

            "Internal Nagpur mIoU mean":
                float(
                    internal_row[
                        "mean_miou"
                    ]
                ),

            "Internal Nagpur mIoU SD":
                float(
                    internal_row[
                        "sd_miou"
                    ]
                ),

            "Internal Nagpur mIoU":
                fmt_mean_sd(
                    internal_row[
                        "mean_miou"
                    ],
                    internal_row[
                        "sd_miou"
                    ]
                ),

            "Strict Wardha mIoU mean":
                float(
                    strict_row[
                        "mean_miou"
                    ]
                ),

            "Strict Wardha mIoU SD":
                float(
                    strict_row[
                        "sd_miou"
                    ]
                ),

            "Strict Wardha mIoU":
                fmt_mean_sd(
                    strict_row[
                        "mean_miou"
                    ],
                    strict_row[
                        "sd_miou"
                    ]
                ),

            "Internal-minus-strict gap mean":
                float(
                    gap_row[
                        "mean_gap"
                    ]
                ),

            "Internal-minus-strict gap SD":
                float(
                    gap_row[
                        "sd_gap"
                    ]
                ),

            "Internal-minus-strict gap":
                fmt_signed_mean_sd(
                    gap_row[
                        "mean_gap"
                    ],
                    gap_row[
                        "sd_gap"
                    ]
                )
        }
    )


table2 = pd.DataFrame(
    table2_rows
)


table2.to_csv(
    TABLE2_CSV,
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# PRIMARY INFERENCE SECTION
# =============================================================================

inference_rows = [

    {
        "Contrast":
            "B − C, internal Nagpur",

        "Mean B":
            float(
                internal_effect[
                    "mean_scheme_1"
                ]
            ),

        "Mean C":
            float(
                internal_effect[
                    "mean_scheme_2"
                ]
            ),

        "B minus C":
            float(
                internal_effect[
                    "mean_difference_1_minus_2"
                ]
            ),

        "Hierarchical bootstrap 95% CI low":
            float(
                internal_effect[
                    "hierarchical_bootstrap_CI_low"
                ]
            ),

        "Hierarchical bootstrap 95% CI high":
            float(
                internal_effect[
                    "hierarchical_bootstrap_CI_high"
                ]
            ),

        "Bootstrap P(B−C > 0)":
            float(
                internal_effect[
                    "bootstrap_probability_difference_gt_zero"
                ]
            ),

        "Fold direction":
            f"B > C in {n_folds_B_gt_C}/5 folds",

        "Exact fold sign-flip p":
            float(
                internal_effect[
                    "exact_fold_signflip_p"
                ]
            )
    },

    {
        "Contrast":
            "B − C, strict Wardha",

        "Mean B":
            float(
                strict_effect[
                    "mean_scheme_1"
                ]
            ),

        "Mean C":
            float(
                strict_effect[
                    "mean_scheme_2"
                ]
            ),

        "B minus C":
            float(
                strict_effect[
                    "mean_difference_1_minus_2"
                ]
            ),

        "Hierarchical bootstrap 95% CI low":
            float(
                strict_effect[
                    "hierarchical_bootstrap_CI_low"
                ]
            ),

        "Hierarchical bootstrap 95% CI high":
            float(
                strict_effect[
                    "hierarchical_bootstrap_CI_high"
                ]
            ),

        "Bootstrap P(B−C > 0)":
            float(
                strict_effect[
                    "bootstrap_probability_difference_gt_zero"
                ]
            ),

        "Fold direction":
            "Mixed across folds",

        "Exact fold sign-flip p":
            float(
                strict_effect[
                    "exact_fold_signflip_p"
                ]
            )
    }
]


inference = pd.DataFrame(
    inference_rows
)


inference.to_csv(
    INFERENCE_CSV,
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# QA DATAFRAME
# =============================================================================

qa_df = pd.DataFrame(
    qa
)


qa_df.to_csv(
    QA_CSV,
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# MANUSCRIPT-COMPACT TABLE 2
# =============================================================================

compact_table2 = table2[
    [
        "Scheme",
        "Training patches",
        "Internal Nagpur mIoU",
        "Strict Wardha mIoU",
        "Internal-minus-strict gap"
    ]
].copy()


compact_table2 = compact_table2.rename(
    columns={
        "Internal Nagpur mIoU":
            "Internal Nagpur mIoU, mean ± SD",

        "Strict Wardha mIoU":
            "Strict Wardha mIoU, mean ± SD",

        "Internal-minus-strict gap":
            "Internal − strict gap, mean ± SD"
    }
)


# =============================================================================
# EXCEL WORKBOOK
# =============================================================================

wb = Workbook()


# Remove default sheet.
default_sheet = wb.active
wb.remove(
    default_sheet
)


# =============================================================================
# STYLING
# =============================================================================

title_fill = PatternFill(
    fill_type="solid",
    fgColor="1F4E78"
)

header_fill = PatternFill(
    fill_type="solid",
    fgColor="D9EAF7"
)

section_fill = PatternFill(
    fill_type="solid",
    fgColor="E2F0D9"
)

note_fill = PatternFill(
    fill_type="solid",
    fgColor="FFF2CC"
)

thin_gray = Side(
    style="thin",
    color="B7B7B7"
)

border = Border(
    left=thin_gray,
    right=thin_gray,
    top=thin_gray,
    bottom=thin_gray
)


def style_title(
    ws,
    row,
    start_col,
    end_col,
    text
):

    ws.merge_cells(
        start_row=row,
        start_column=start_col,
        end_row=row,
        end_column=end_col
    )

    cell = ws.cell(
        row=row,
        column=start_col
    )

    cell.value = text

    cell.font = Font(
        bold=True,
        color="FFFFFF",
        size=12
    )

    cell.fill = title_fill

    cell.alignment = Alignment(
        horizontal="center",
        vertical="center"
    )

    ws.row_dimensions[
        row
    ].height = 24


def style_headers(
    ws,
    row,
    n_columns
):

    for col in range(
        1,
        n_columns + 1
    ):

        cell = ws.cell(
            row=row,
            column=col
        )

        cell.font = Font(
            bold=True
        )

        cell.fill = header_fill

        cell.alignment = Alignment(
            horizontal="center",
            vertical="center",
            wrap_text=True
        )

        cell.border = border


def style_body(
    ws,
    start_row,
    end_row,
    n_columns
):

    for row in range(
        start_row,
        end_row + 1
    ):

        for col in range(
            1,
            n_columns + 1
        ):

            cell = ws.cell(
                row=row,
                column=col
            )

            cell.border = border

            cell.alignment = Alignment(
                vertical="top",
                wrap_text=True
            )


def auto_width(
    ws,
    widths=None
):

    if widths is not None:

        for col_index, width in enumerate(
            widths,
            start=1
        ):

            ws.column_dimensions[
                get_column_letter(
                    col_index
                )
            ].width = width

        return


    for column_cells in ws.columns:

        max_length = 0

        col_letter = get_column_letter(
            column_cells[
                0
            ].column
        )

        for cell in column_cells:

            if cell.value is not None:

                max_length = max(
                    max_length,
                    len(
                        str(
                            cell.value
                        )
                    )
                )

        ws.column_dimensions[
            col_letter
        ].width = min(
            max_length
            +
            2,
            45
        )


# =============================================================================
# SHEET 1 — TABLE 1
# =============================================================================

ws1 = wb.create_sheet(
    "Table 1 Protocol"
)


style_title(
    ws1,
    1,
    1,
    3,
    "Table 1. Data, spatial-validation design, and locked model-training protocol."
)


headers1 = [
    "Category",
    "Component",
    "Specification"
]


for col, value in enumerate(
    headers1,
    start=1
):

    ws1.cell(
        row=3,
        column=col,
        value=value
    )


style_headers(
    ws1,
    3,
    len(
        headers1
    )
)


for row_index, row in enumerate(
    table1.itertuples(
        index=False
    ),
    start=4
):

    ws1.cell(
        row=row_index,
        column=1,
        value=row.Category
    )

    ws1.cell(
        row=row_index,
        column=2,
        value=row.Component
    )

    ws1.cell(
        row=row_index,
        column=3,
        value=row.Specification
    )


style_body(
    ws1,
    4,
    3
    +
    len(
        table1
    ),
    3
)


ws1.freeze_panes = "A4"

auto_width(
    ws1,
    [
        20,
        28,
        95
    ]
)


# =============================================================================
# SHEET 2 — TABLE 2
# =============================================================================

ws2 = wb.create_sheet(
    "Table 2 Primary"
)


style_title(
    ws2,
    1,
    1,
    5,
    (
        "Table 2. Primary segmentation performance under "
        "the three validation schemes."
    )
)


headers2 = compact_table2.columns.tolist()


for col, value in enumerate(
    headers2,
    start=1
):

    ws2.cell(
        row=3,
        column=col,
        value=value
    )


style_headers(
    ws2,
    3,
    len(
        headers2
    )
)


for row_index, row in enumerate(
    compact_table2.itertuples(
        index=False,
        name=None
    ),
    start=4
):

    for col_index, value in enumerate(
        row,
        start=1
    ):

        ws2.cell(
            row=row_index,
            column=col_index,
            value=value
        )


style_body(
    ws2,
    4,
    6,
    5
)


# Primary inference subsection.
inference_start = 9


ws2.merge_cells(
    start_row=inference_start,
    start_column=1,
    end_row=inference_start,
    end_column=5
)


cell = ws2.cell(
    row=inference_start,
    column=1
)


cell.value = (
    "Primary paired B−C contrast "
    "(hierarchical bootstrap inference)"
)

cell.font = Font(
    bold=True
)

cell.fill = section_fill

cell.alignment = Alignment(
    horizontal="left"
)


inference_headers = [
    "Evaluation",
    "B − C mIoU",
    "Hierarchical-bootstrap 95% CI",
    "Fold consistency",
    "Interpretation"
]


for col, value in enumerate(
    inference_headers,
    start=1
):

    ws2.cell(
        row=inference_start + 1,
        column=col,
        value=value
    )


style_headers(
    ws2,
    inference_start + 1,
    5
)


internal_ci = (
    f"["
    f"{float(internal_effect['hierarchical_bootstrap_CI_low']):.4f}, "
    f"{float(internal_effect['hierarchical_bootstrap_CI_high']):.4f}"
    f"]"
)


strict_ci = (
    f"["
    f"{float(strict_effect['hierarchical_bootstrap_CI_low']):.4f}, "
    f"{float(strict_effect['hierarchical_bootstrap_CI_high']):.4f}"
    f"]"
)


inference_display = [

    [
        "Internal Nagpur",
        fmt_signed4(
            internal_effect[
                "mean_difference_1_minus_2"
            ]
        ),
        internal_ci,
        f"B > C in {n_folds_B_gt_C}/5 folds",
        (
            "Buffering produced a modestly more conservative "
            "internal validation estimate."
        )
    ],

    [
        "Strict Wardha",
        fmt_signed4(
            strict_effect[
                "mean_difference_1_minus_2"
            ]
        ),
        strict_ci,
        "Mixed direction",
        (
            "No material external performance advantage "
            "for buffered training."
        )
    ]
]


for row_offset, values in enumerate(
    inference_display,
    start=inference_start + 2
):

    for col_index, value in enumerate(
        values,
        start=1
    ):

        ws2.cell(
            row=row_offset,
            column=col_index,
            value=value
        )


style_body(
    ws2,
    inference_start + 2,
    inference_start + 3,
    5
)


# Statistical note.
note_row = inference_start + 5


ws2.merge_cells(
    start_row=note_row,
    start_column=1,
    end_row=note_row,
    end_column=5
)


note_cell = ws2.cell(
    row=note_row,
    column=1
)


note_cell.value = (
    "Notes: Performance values are descriptive mean ± SD across "
    "15 fold×seed runs (5 spatial folds × 3 seeds). "
    "Formal B−C uncertainty is reported using the hierarchical bootstrap. "
    "The exact fold-level sign-flip test is retained as a conservative "
    "small-n check but is not used as the primary inferential criterion."
)


note_cell.fill = note_fill

note_cell.alignment = Alignment(
    wrap_text=True,
    vertical="top"
)


note_cell.border = border


ws2.freeze_panes = "A4"

auto_width(
    ws2,
    [
        30,
        18,
        27,
        27,
        32
    ]
)


# =============================================================================
# SHEET 3 — NUMERIC RESULTS
# =============================================================================

ws3 = wb.create_sheet(
    "Table 2 Numeric"
)


style_title(
    ws3,
    1,
    1,
    len(
        table2.columns
    ),
    "Underlying numeric values used to construct Table 2."
)


for col, value in enumerate(
    table2.columns,
    start=1
):

    ws3.cell(
        row=3,
        column=col,
        value=value
    )


style_headers(
    ws3,
    3,
    len(
        table2.columns
    )
)


for row_index, row in enumerate(
    table2.itertuples(
        index=False,
        name=None
    ),
    start=4
):

    for col_index, value in enumerate(
        row,
        start=1
    ):

        ws3.cell(
            row=row_index,
            column=col_index,
            value=value
        )


style_body(
    ws3,
    4,
    3
    +
    len(
        table2
    ),
    len(
        table2.columns
    )
)


auto_width(
    ws3
)


# =============================================================================
# SHEET 4 — INFERENCE
# =============================================================================

ws4 = wb.create_sheet(
    "Primary Inference"
)


style_title(
    ws4,
    1,
    1,
    len(
        inference.columns
    ),
    "Locked primary B−C inferential results."
)


for col, value in enumerate(
    inference.columns,
    start=1
):

    ws4.cell(
        row=3,
        column=col,
        value=value
    )


style_headers(
    ws4,
    3,
    len(
        inference.columns
    )
)


for row_index, row in enumerate(
    inference.itertuples(
        index=False,
        name=None
    ),
    start=4
):

    for col_index, value in enumerate(
        row,
        start=1
    ):

        ws4.cell(
            row=row_index,
            column=col_index,
            value=value
        )


style_body(
    ws4,
    4,
    3
    +
    len(
        inference
    ),
    len(
        inference.columns
    )
)


auto_width(
    ws4
)


# =============================================================================
# SHEET 5 — QA
# =============================================================================

ws5 = wb.create_sheet(
    "Source QA"
)


style_title(
    ws5,
    1,
    1,
    4,
    "Step 12A source and consistency checks."
)


qa_headers = qa_df.columns.tolist()


for col, value in enumerate(
    qa_headers,
    start=1
):

    ws5.cell(
        row=3,
        column=col,
        value=value
    )


style_headers(
    ws5,
    3,
    4
)


for row_index, row in enumerate(
    qa_df.itertuples(
        index=False,
        name=None
    ),
    start=4
):

    for col_index, value in enumerate(
        row,
        start=1
    ):

        ws5.cell(
            row=row_index,
            column=col_index,
            value=value
        )


style_body(
    ws5,
    4,
    3
    +
    len(
        qa_df
    ),
    4
)


auto_width(
    ws5,
    [
        42,
        45,
        45,
        12
    ]
)


# =============================================================================
# SAVE WORKBOOK
# =============================================================================

wb.save(
    XLSX_FILE
)


# =============================================================================
# CONSOLE OUTPUT
# =============================================================================

print("=" * 110)
print("STEP 12A — FINAL TABLE GENERATION")
print("=" * 110)


print("\nAll source QA checks: PASS")


print("\n" + "=" * 110)
print("TABLE 1 — STUDY PROTOCOL")
print("=" * 110)

print(
    table1.to_string(
        index=False
    )
)


print("\n" + "=" * 110)
print("TABLE 2 — PRIMARY RESULTS")
print("=" * 110)

print(
    compact_table2.to_string(
        index=False
    )
)


print("\n" + "=" * 110)
print("PRIMARY B-vs-C INFERENCE")
print("=" * 110)

print(
    inference.to_string(
        index=False
    )
)


print("\n" + "=" * 110)
print("KEY LOCKED VALUES")
print("=" * 110)


print(
    "A gap:",
    fmt_signed4(
        gap_summary.loc[
            gap_summary["scheme"]
            ==
            "A_random",
            "mean_gap"
        ].iloc[
            0
        ]
    )
)


print(
    "B gap:",
    fmt_signed4(
        gap_summary.loc[
            gap_summary["scheme"]
            ==
            "B_spatial",
            "mean_gap"
        ].iloc[
            0
        ]
    )
)


print(
    "C gap:",
    fmt_signed4(
        gap_summary.loc[
            gap_summary["scheme"]
            ==
            "C_buffered",
            "mean_gap"
        ].iloc[
            0
        ]
    )
)


print(
    "Internal B−C:",
    fmt_signed4(
        internal_effect[
            "mean_difference_1_minus_2"
        ]
    ),
    "95% CI",
    internal_ci
)


print(
    "Strict Wardha B−C:",
    fmt_signed4(
        strict_effect[
            "mean_difference_1_minus_2"
        ]
    ),
    "95% CI",
    strict_ci
)


print(
    f"Internal B>C folds: "
    f"{n_folds_B_gt_C}/5"
)


print("\nGenerated files:")

for path in [
    TABLE1_CSV,
    TABLE2_CSV,
    INFERENCE_CSV,
    QA_CSV,
    XLSX_FILE
]:

    print(
        " ",
        path
    )


print("\n" + "=" * 110)
print("STEP 12A PASS — MAIN MANUSCRIPT TABLES FROZEN")
print("=" * 110)