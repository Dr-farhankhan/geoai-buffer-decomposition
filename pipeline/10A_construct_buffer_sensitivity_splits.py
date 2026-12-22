import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import glob
import json
import hashlib

import numpy as np
import pandas as pd
import geopandas as gpd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# =============================================================================
# STEP 10A — CONTROLLED BUFFER-DISTANCE SENSITIVITY SPLITS
# =============================================================================

BASE_DIR = PROJECT_DIR

OUT_DIR = os.path.join(
    BASE_DIR,
    "10_buffer_sensitivity"
)

SPLIT_DIR = os.path.join(
    OUT_DIR,
    "splits"
)

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SPLIT_DIR, exist_ok=True)


# =============================================================================
# LOCKED SETTINGS
# =============================================================================

EXPECTED_N_PATCHES = 1423

N_FOLDS = 5

TRAIN_N = 593

PATCH_SIDE_M = 2560.0

BUFFER_DISTANCES_KM = [
    0.0,
    13.4,
    15.7,
    18.6,
    20.0
]

# These are the exact validation-set sizes from the primary Step 5 experiment.
EXPECTED_VALIDATION_COUNTS = {
    1: 317,
    2: 285,
    3: 246,
    4: 289,
    5: 286
}

KMEANS_RANDOM_STATE = 42
KMEANS_N_INIT = 50


# =============================================================================
# FIND THE CORRECTED NAGPUR METADATA AUTOMATICALLY
# =============================================================================

# =============================================================================
# FIND AND LOAD THE CORRECTED NAGPUR PATCH METADATA
# =============================================================================

REQUIRED_NONSPATIAL_COLUMNS = {
    "patch_id",
    "image_file",
    "mask_file"
}


def load_correct_metadata():

    patterns = [
        os.path.join(
            BASE_DIR,
            "**",
            "*nagpur*patch*metadata*.csv"
        ),
        os.path.join(
            BASE_DIR,
            "**",
            "*nagpur*patch*.gpkg"
        ),
        os.path.join(
            BASE_DIR,
            "**",
            "*patch*footprint*.gpkg"
        )
    ]

    candidate_paths = []

    for pattern in patterns:
        candidate_paths.extend(
            glob.glob(
                pattern,
                recursive=True
            )
        )

    candidate_paths = list(
        dict.fromkeys(candidate_paths)
    )

    print("\nCandidate metadata files found:")

    for p in candidate_paths:
        print(" ", p)

    valid_candidates = []

    for path in candidate_paths:

        try:

            if path.lower().endswith(".csv"):
                temp = pd.read_csv(path)

            elif path.lower().endswith(".gpkg"):
                temp = gpd.read_file(path)

            else:
                continue

        except Exception as e:

            print(
                f"Skipping unreadable file:\n"
                f"  {path}\n"
                f"  Reason: {e}"
            )

            continue

        # -------------------------------------------------------------
        # Must be the corrected 1423-patch dataset
        # -------------------------------------------------------------

        if len(temp) != EXPECTED_N_PATCHES:

            print(
                f"Rejecting {path} "
                f"because rows={len(temp)}, "
                f"expected={EXPECTED_N_PATCHES}"
            )

            continue

        if not REQUIRED_NONSPATIAL_COLUMNS.issubset(
            temp.columns
        ):

            print(
                f"Rejecting {path}: missing one or more of "
                f"{sorted(REQUIRED_NONSPATIAL_COLUMNS)}"
            )

            continue

        if temp["patch_id"].duplicated().any():

            print(
                f"Rejecting {path}: duplicate patch IDs."
            )

            continue

        # -------------------------------------------------------------
        # Obtain centroid coordinates
        # -------------------------------------------------------------

        if (
            "center_x" in temp.columns
            and
            "center_y" in temp.columns
        ):

            pass

        elif isinstance(
            temp,
            gpd.GeoDataFrame
        ) and temp.geometry is not None:

            if temp.crs is None:

                raise RuntimeError(
                    f"{path} has geometry but no CRS."
                )

            # Our corrected patch polygons should already be UTM.
            centroids = temp.geometry.centroid

            temp["center_x"] = centroids.x
            temp["center_y"] = centroids.y

        else:

            print(
                f"Rejecting {path}: no center_x/center_y "
                f"and no usable polygon geometry."
            )

            continue

        if temp[
            [
                "center_x",
                "center_y"
            ]
        ].isna().any().any():

            print(
                f"Rejecting {path}: missing centroid coordinates."
            )

            continue

        valid_candidates.append(
            (
                path,
                temp.copy(),
                os.path.getmtime(path)
            )
        )

    if len(valid_candidates) == 0:

        raise FileNotFoundError(
            "\nNo corrected 1423-patch Nagpur metadata file was found.\n"
            "The file must contain patch_id, img_file, mask_file and "
            "either center_x/center_y or valid patch polygon geometry."
        )

    # Most recently modified valid corrected dataset.
    valid_candidates.sort(
        key=lambda x: x[2],
        reverse=True
    )

    selected_path = valid_candidates[0][0]
    selected_df = valid_candidates[0][1]

    return selected_path, selected_df


META_FILE, df = load_correct_metadata()
# Standardize filename column for downstream Step 10 code.
df = df.rename(
    columns={
        "image_file": "img_file"
    }
)

print("=" * 92)
print("STEP 10A — BUFFER-DISTANCE SENSITIVITY SPLITS")
print("=" * 92)

print("\nSELECTED CORRECTED METADATA:")
print(META_FILE)

print(
    f"\nNagpur accepted patches: {len(df)}"
)

print("=" * 92)
print("STEP 10A — BUFFER-DISTANCE SENSITIVITY SPLITS")
print("=" * 92)

print("\nMetadata file:")
print(META_FILE)


# =============================================================================
# LOAD AND VALIDATE METADATA
# =============================================================================


if len(df) != EXPECTED_N_PATCHES:
    raise ValueError(
        f"Expected {EXPECTED_N_PATCHES} Nagpur patches, "
        f"found {len(df)}."
    )

if df["patch_id"].duplicated().any():
    raise ValueError(
        "Duplicate patch IDs detected."
    )

if df[
    [
        "center_x",
        "center_y"
    ]
].isna().any().any():
    raise ValueError(
        "Missing patch coordinates detected."
    )

print(
    f"\nNagpur accepted patches: {len(df)}"
)


# =============================================================================
# RECONSTRUCT THE SAME FIVE SPATIAL K-MEANS FOLDS
# =============================================================================

coords = df[
    [
        "center_x",
        "center_y"
    ]
].to_numpy(
    dtype=float
)

coords_scaled = StandardScaler().fit_transform(
    coords
)

kmeans = KMeans(
    n_clusters=N_FOLDS,
    random_state=KMEANS_RANDOM_STATE,
    n_init=KMEANS_N_INIT
)

raw_cluster = kmeans.fit_predict(
    coords_scaled
)

df["raw_cluster"] = raw_cluster


# =============================================================================
# MAP RAW K-MEANS LABELS TO PRIMARY EXPERIMENT IDs
#
# Raw KMeans labels themselves are arbitrary.
# The primary validation-set sizes are all unique, so we can map clusters
# to experiment IDs using their exact patch counts.
# =============================================================================

raw_counts = (
    df.groupby(
        "raw_cluster"
    )
    .size()
    .to_dict()
)

expected_size_to_experiment = {
    count: exp_id
    for exp_id, count
    in EXPECTED_VALIDATION_COUNTS.items()
}

observed_sizes = sorted(
    raw_counts.values()
)

expected_sizes = sorted(
    EXPECTED_VALIDATION_COUNTS.values()
)

print("\nObserved KMeans cluster sizes:")
print(observed_sizes)

print("\nExpected primary fold sizes:")
print(expected_sizes)


if observed_sizes != expected_sizes:

    raise RuntimeError(
        "\nSTOP — reconstructed KMeans folds do not match "
        "the primary Step 5 validation sizes.\n"
        f"Observed: {observed_sizes}\n"
        f"Expected: {expected_sizes}\n"
        "Do not continue to training."
    )


cluster_to_experiment = {}

for raw_id, size in raw_counts.items():

    cluster_to_experiment[
        raw_id
    ] = expected_size_to_experiment[
        size
    ]


df["experiment_id"] = (
    df["raw_cluster"]
    .map(
        cluster_to_experiment
    )
    .astype(int)
)


print("\nRecovered validation folds:")

for exp_id in range(1, 6):

    n = int(
        (
            df["experiment_id"]
            ==
            exp_id
        ).sum()
    )

    print(
        f"  Experiment {exp_id}: {n} validation patches"
    )


# =============================================================================
# TRUE PATCH-EDGE DISTANCE
#
# Each accepted patch is a 2.56 km × 2.56 km square.
#
# For two axis-aligned squares:
#
# dx_edge = max(|x1-x2| - 2560, 0)
# dy_edge = max(|y1-y2| - 2560, 0)
#
# distance = sqrt(dx_edge^2 + dy_edge^2)
#
# This gives true patch-edge separation, not centroid separation.
# =============================================================================

def minimum_edge_distances(
    candidate_xy,
    validation_xy
):

    out = np.empty(
        len(candidate_xy),
        dtype=float
    )

    # Chunking avoids unnecessary very large temporary arrays.
    chunk_size = 500

    for start in range(
        0,
        len(candidate_xy),
        chunk_size
    ):

        stop = min(
            start + chunk_size,
            len(candidate_xy)
        )

        c = candidate_xy[
            start:stop
        ]

        dx = np.abs(
            c[:, None, 0]
            -
            validation_xy[
                None,
                :,
                0
            ]
        )

        dy = np.abs(
            c[:, None, 1]
            -
            validation_xy[
                None,
                :,
                1
            ]
        )

        dx_edge = np.maximum(
            dx - PATCH_SIDE_M,
            0.0
        )

        dy_edge = np.maximum(
            dy - PATCH_SIDE_M,
            0.0
        )

        distances = np.sqrt(
            dx_edge ** 2
            +
            dy_edge ** 2
        )

        out[
            start:stop
        ] = distances.min(
            axis=1
        )

    return out


# =============================================================================
# DETERMINISTIC TRAINING PRIORITY
#
# The priority depends only on:
#   experiment ID + patch ID
#
# It does NOT depend on buffer distance.
#
# Therefore increasing the buffer removes newly ineligible patches and
# replaces them using the same pre-fixed priority ordering.
# =============================================================================

def deterministic_priority(
    experiment_id,
    patch_id
):

    key = (
        f"step10|exp{experiment_id}|patch{patch_id}"
    )

    digest = hashlib.sha256(
        key.encode("utf-8")
    ).hexdigest()

    # 64-bit deterministic integer.
    return int(
        digest[:16],
        16
    )


# =============================================================================
# BUILD ALL SENSITIVITY SPLITS
# =============================================================================

assignment_records = []
qa_records = []


for exp_id in range(
    1,
    6
):

    print("\n" + "-" * 92)
    print(
        f"EXPERIMENT {exp_id}"
    )
    print("-" * 92)

    val_mask = (
        df["experiment_id"]
        ==
        exp_id
    )

    validation = (
        df.loc[
            val_mask
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    candidate = (
        df.loc[
            ~val_mask
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    expected_val_n = (
        EXPECTED_VALIDATION_COUNTS[
            exp_id
        ]
    )

    if len(validation) != expected_val_n:

        raise RuntimeError(
            f"Experiment {exp_id}: validation size mismatch."
        )

    candidate_xy = candidate[
        [
            "center_x",
            "center_y"
        ]
    ].to_numpy(
        dtype=float
    )

    validation_xy = validation[
        [
            "center_x",
            "center_y"
        ]
    ].to_numpy(
        dtype=float
    )

    candidate[
        "edge_distance_m"
    ] = minimum_edge_distances(
        candidate_xy,
        validation_xy
    )

    candidate[
        "edge_distance_km"
    ] = (
        candidate[
            "edge_distance_m"
        ]
        /
        1000.0
    )

    candidate[
        "priority"
    ] = [
        deterministic_priority(
            exp_id,
            patch_id
        )
        for patch_id
        in candidate[
            "patch_id"
        ]
    ]

    candidate = candidate.sort_values(
        [
            "priority",
            "patch_id"
        ]
    ).reset_index(
        drop=True
    )

    for buffer_km in BUFFER_DISTANCES_KM:

        eligible = candidate[
            candidate[
                "edge_distance_km"
            ]
            >=
            buffer_km
        ].copy()

        n_eligible = len(
            eligible
        )

        if n_eligible < TRAIN_N:

            raise RuntimeError(
                f"\nExperiment {exp_id}, buffer {buffer_km} km: "
                f"only {n_eligible} eligible training patches, "
                f"but {TRAIN_N} are required."
            )

        selected = (
            eligible
            .head(
                TRAIN_N
            )
            .copy()
        )

        if len(selected) != TRAIN_N:
            raise RuntimeError(
                "Training sample-size control failed."
            )

        selected_ids = set(
            selected[
                "patch_id"
            ].tolist()
        )

        validation_ids = set(
            validation[
                "patch_id"
            ].tolist()
        )

        overlap = (
            selected_ids
            &
            validation_ids
        )

        if len(overlap) != 0:

            raise RuntimeError(
                f"Train-validation overlap detected: {overlap}"
            )

        actual_min_km = float(
            selected[
                "edge_distance_km"
            ].min()
        )

        if (
            actual_min_km
            +
            1e-9
            <
            buffer_km
        ):

            raise RuntimeError(
                f"Buffer violation in experiment {exp_id}, "
                f"{buffer_km} km."
            )

        label = (
            str(buffer_km)
            .replace(
                ".",
                "p"
            )
        )

        # -------------------------------------------------------------
        # SAVE PER-SPLIT FILE
        # -------------------------------------------------------------

        train_export = selected[
            [
                "patch_id",
                "img_file",
                "mask_file",
                "center_x",
                "center_y",
                "edge_distance_km",
                "priority"
            ]
        ].copy()

        train_export[
            "role"
        ] = "train"


        val_export = validation[
            [
                "patch_id",
                "img_file",
                "mask_file",
                "center_x",
                "center_y"
            ]
        ].copy()

        val_export[
            "edge_distance_km"
        ] = np.nan

        val_export[
            "priority"
        ] = np.nan

        val_export[
            "role"
        ] = "validation"


        split_export = pd.concat(
            [
                train_export,
                val_export
            ],
            ignore_index=True
        )

        split_export[
            "experiment_id"
        ] = exp_id

        split_export[
            "buffer_km"
        ] = buffer_km


        per_split_path = os.path.join(
            SPLIT_DIR,
            f"exp{exp_id:02d}_buffer_{label}km.csv"
        )

        split_export.to_csv(
            per_split_path,
            index=False
        )


        # -------------------------------------------------------------
        # MASTER ASSIGNMENT RECORDS
        # -------------------------------------------------------------

        assignment_records.append(
            split_export
        )


        # -------------------------------------------------------------
        # QA RECORD
        # -------------------------------------------------------------

        qa_records.append(
            {
                "experiment_id":
                    exp_id,

                "buffer_km":
                    buffer_km,

                "n_validation":
                    len(
                        validation
                    ),

                "n_candidate_nonvalidation":
                    len(
                        candidate
                    ),

                "n_eligible_after_buffer":
                    n_eligible,

                "n_selected_training":
                    len(
                        selected
                    ),

                "actual_min_selected_edge_km":
                    actual_min_km,

                "median_selected_edge_km":
                    float(
                        selected[
                            "edge_distance_km"
                        ].median()
                    ),

                "n_train_validation_overlap":
                    len(
                        overlap
                    )
            }
        )


        print(
            f"Buffer {buffer_km:>4.1f} km | "
            f"eligible={n_eligible:4d} | "
            f"train={len(selected):3d} | "
            f"val={len(validation):3d} | "
            f"actual min edge={actual_min_km:7.3f} km"
        )


# =============================================================================
# SAVE MASTER OUTPUTS
# =============================================================================

master_assignments = pd.concat(
    assignment_records,
    ignore_index=True
)

qa = pd.DataFrame(
    qa_records
)


MASTER_ASSIGNMENT_FILE = os.path.join(
    OUT_DIR,
    "step10_sensitivity_assignments.csv"
)

QA_FILE = os.path.join(
    OUT_DIR,
    "step10_sensitivity_split_QA.csv"
)


master_assignments.to_csv(
    MASTER_ASSIGNMENT_FILE,
    index=False
)

qa.to_csv(
    QA_FILE,
    index=False
)


# =============================================================================
# FINAL QA
# =============================================================================

if len(qa) != 25:

    raise RuntimeError(
        "Expected 25 fold × buffer combinations."
    )


if not (
    qa[
        "n_selected_training"
    ]
    ==
    TRAIN_N
).all():

    raise RuntimeError(
        "Not every sensitivity split contains 593 training patches."
    )


if not (
    qa[
        "n_train_validation_overlap"
    ]
    ==
    0
).all():

    raise RuntimeError(
        "Train-validation overlap found."
    )


if not (
    qa[
        "actual_min_selected_edge_km"
    ]
    +
    1e-9
    >=
    qa[
        "buffer_km"
    ]
).all():

    raise RuntimeError(
        "At least one buffer constraint failed."
    )


# =============================================================================
# CONFIGURATION
# =============================================================================

config = {

    "analysis":
        "buffer-distance sensitivity",

    "metadata_file":
        META_FILE,

    "n_source_patches":
        int(
            len(df)
        ),

    "n_spatial_folds":
        5,

    "buffer_distances_km":
        BUFFER_DISTANCES_KM,

    "training_n_per_split":
        TRAIN_N,

    "patch_side_m":
        PATCH_SIDE_M,

    "distance_definition":
        "minimum true edge-to-edge distance between "
        "axis-aligned 2.56 km training and validation patch footprints",

    "fold_definition":
        "standardized-coordinate KMeans; random_state=42; n_init=50",

    "training_selection":
        "fixed deterministic SHA256 priority independent of buffer distance",

    "purpose":
        "secondary sensitivity experiment; primary Step 8 results remain unchanged"
}


CONFIG_FILE = os.path.join(
    OUT_DIR,
    "step10_sensitivity_configuration.json"
)

with open(
    CONFIG_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=2
    )


# =============================================================================
# DISPLAY SUMMARY
# =============================================================================

print("\n")
print("=" * 92)
print("STEP 10A QA SUMMARY")
print("=" * 92)

print(
    qa.to_string(
        index=False
    )
)

print("\n")
print("=" * 92)
print("STEP 10A PASS — SENSITIVITY SPLITS READY")
print("=" * 92)

print("\nSaved:")
print(MASTER_ASSIGNMENT_FILE)
print(QA_FILE)
print(CONFIG_FILE)

print(
    f"\nPer-split CSV files saved in:\n{SPLIT_DIR}"
)