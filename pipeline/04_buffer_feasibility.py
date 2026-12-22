import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import json
import math

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from shapely.geometry import box
from shapely.ops import unary_union

from sklearn.cluster import KMeans


# =============================================================================
# STEP 4
# SPATIAL-FOLD CONSTRUCTION + BUFFER-DISTANCE FEASIBILITY
# =============================================================================
#
# PURPOSE
#
# 1. Construct 5 spatially compact Nagpur validation folds.
# 2. Reconstruct the TRUE 2.56 x 2.56 km footprint of every patch.
# 3. Test candidate decorrelation buffers derived from Step 3.
# 4. Measure how many training patches remain after edge-to-edge buffering.
# 5. Check class composition of each spatial validation fold.
#
# IMPORTANT
#
# - Wardha is NOT used anywhere.
# - No model is trained here.
# - No final d_crit is selected automatically.
# - The output will be inspected before Step 5.
# =============================================================================


# =============================================================================
# 1. PATHS
# =============================================================================

BASE_DIR = PROJECT_DIR


NAGPUR_METADATA = os.path.join(
    BASE_DIR,
    "02_patch_extraction",
    "nagpur",
    "nagpur_patch_metadata.csv"
)


STEP3_SUMMARY = os.path.join(
    BASE_DIR,
    "03_spatial_dependence",
    "step3_range_summary.csv"
)


OUT_DIR = os.path.join(
    BASE_DIR,
    "04_buffer_feasibility"
)


os.makedirs(
    OUT_DIR,
    exist_ok=True
)


# =============================================================================
# 2. PARAMETERS
# =============================================================================

RANDOM_SEED = 42

N_SPATIAL_FOLDS = 5


# Variables considered sufficiently stable to inform d_crit.
#
# NDVI is deliberately excluded because Step 3 showed:
#   - strong range instability
#   - 30% unresolved / near-max-lag fits
#
STABLE_VARIABLES = [
    "NDBI",
    "B8",
    "B11"
]


# =============================================================================
# 3. LOAD DATA
# =============================================================================

if not os.path.exists(NAGPUR_METADATA):

    raise FileNotFoundError(
        f"Nagpur metadata not found:\n{NAGPUR_METADATA}"
    )


if not os.path.exists(STEP3_SUMMARY):

    raise FileNotFoundError(
        f"Step 3 summary not found:\n{STEP3_SUMMARY}"
    )


patches = pd.read_csv(
    NAGPUR_METADATA
)


range_summary = pd.read_csv(
    STEP3_SUMMARY
)


print("=" * 90)
print("STEP 4 — BUFFER FEASIBILITY")
print("=" * 90)


print(
    "\nNagpur accepted patches:",
    len(patches)
)


# =============================================================================
# 4. VERIFY REQUIRED COLUMNS
# =============================================================================

required_columns = [

    "patch_id",

    "center_x",
    "center_y",

    "left",
    "bottom",
    "right",
    "top",

    "pct_class_1",
    "pct_class_2",
    "pct_class_3",
    "pct_class_4",
    "pct_class_5",

    "usable_fraction"
]


missing = [

    c
    for c in required_columns
    if c not in patches.columns
]


if missing:

    raise ValueError(
        "Missing required columns: "
        + str(missing)
    )


# =============================================================================
# 5. RECONSTRUCT TRUE PATCH POLYGONS
# =============================================================================

geometry = [

    box(
        row.left,
        row.bottom,
        row.right,
        row.top
    )

    for row in patches.itertuples()

]


gdf = gpd.GeoDataFrame(

    patches.copy(),

    geometry=geometry,

    crs="EPSG:32644"
)


# Verify geometry.
widths = (
    gdf["right"]
    -
    gdf["left"]
)


heights = (
    gdf["top"]
    -
    gdf["bottom"]
)


print(
    "\nPatch width range (m):",
    widths.min(),
    "to",
    widths.max()
)


print(
    "Patch height range (m):",
    heights.min(),
    "to",
    heights.max()
)


# =============================================================================
# 6. DERIVE CANDIDATE BUFFER DISTANCES FROM STEP 3
# =============================================================================

stable_summary = range_summary[

    range_summary[
        "variable"
    ].isin(
        STABLE_VARIABLES
    )

].copy()


if len(stable_summary) != 3:

    raise ValueError(
        "Expected NDBI, B8 and B11 "
        "in Step 3 range summary."
    )


# Candidate 1:
# smallest stable-variable median
candidate_low = float(

    stable_summary[
        "median_range_km"
    ].min()

)


# Candidate 2:
# largest median across stable variables
candidate_median_max = float(

    stable_summary[
        "median_range_km"
    ].max()

)


# Candidate 3:
# largest 75th percentile across stable variables
candidate_q75_max = float(

    stable_summary[
        "q75_range_km"
    ].max()

)


# Candidate 4:
# largest 97.5th percentile across stable variables
candidate_q975_max = float(

    stable_summary[
        "q975_range_km"
    ].max()

)


# Round to one decimal km for operational testing.
candidate_distances_km = sorted(

    set([

        round(
            candidate_low,
            1
        ),

        round(
            candidate_median_max,
            1
        ),

        round(
            candidate_q75_max,
            1
        ),

        round(
            candidate_q975_max,
            1
        )

    ])

)


print(
    "\nStable variables:",
    STABLE_VARIABLES
)


print(
    "\nCandidate buffer distances (km):",
    candidate_distances_km
)


# Save derivation.
candidate_table = pd.DataFrame({

    "criterion": [

        "minimum stable median",

        "maximum stable median",

        "maximum stable q75",

        "maximum stable q975"
    ],

    "buffer_km": [

        round(candidate_low, 1),

        round(candidate_median_max, 1),

        round(candidate_q75_max, 1),

        round(candidate_q975_max, 1)
    ]

})


candidate_table.to_csv(

    os.path.join(
        OUT_DIR,
        "step4_candidate_buffer_distances.csv"
    ),

    index=False
)


# =============================================================================
# 7. CREATE FIVE SPATIALLY COMPACT FOLDS
# =============================================================================
#
# IMPORTANT:
#
# Clustering uses only spatial coordinates.
#
# No class labels, NDVI, NDBI, model outputs,
# or Wardha information are used.
# =============================================================================

xy = gdf[
    [
        "center_x",
        "center_y"
    ]
].values.astype(
    np.float64
)


# Standardize coordinates so Easting/Northing scales
# contribute equally.
xy_standardized = (

    xy
    -
    xy.mean(
        axis=0
    )

) / xy.std(
    axis=0
)


kmeans = KMeans(

    n_clusters=N_SPATIAL_FOLDS,

    random_state=RANDOM_SEED,

    n_init=50
)


fold_raw = kmeans.fit_predict(
    xy_standardized
)


# =============================================================================
# 8. GIVE FOLDS STABLE GEOGRAPHIC ORDER
# =============================================================================
#
# KMeans labels themselves are arbitrary.
#
# We reorder clusters geographically by:
#   1. mean Northing descending
#   2. mean Easting ascending
#
# This produces stable fold IDs 1...5.
# =============================================================================

temp = pd.DataFrame({

    "cluster":
        fold_raw,

    "x":
        gdf[
            "center_x"
        ].values,

    "y":
        gdf[
            "center_y"
        ].values

})


cluster_centres = (

    temp

    .groupby(
        "cluster",
        as_index=False
    )

    .agg(
        mean_x=("x", "mean"),
        mean_y=("y", "mean")
    )

)


cluster_centres = cluster_centres.sort_values(

    [
        "mean_y",
        "mean_x"
    ],

    ascending=[
        False,
        True
    ]

).reset_index(
    drop=True
)


cluster_centres[
    "spatial_fold"
] = (

    np.arange(
        len(
            cluster_centres
        )
    )

    + 1

)


fold_mapping = dict(

    zip(

        cluster_centres[
            "cluster"
        ],

        cluster_centres[
            "spatial_fold"
        ]
    )

)


gdf[
    "spatial_fold"
] = [

    fold_mapping[
        x
    ]

    for x in fold_raw
]


# =============================================================================
# 9. FOLD SIZE SUMMARY
# =============================================================================

fold_size = (

    gdf

    .groupby(
        "spatial_fold"
    )

    .size()

    .reset_index(
        name="n_validation_patches"
    )

)


fold_size[
    "validation_pct"
] = (

    100.0

    *

    fold_size[
        "n_validation_patches"
    ]

    /

    len(
        gdf
    )

)


print(
    "\nSPATIAL FOLD SIZES:\n"
)


print(

    fold_size.to_string(
        index=False
    )

)


fold_size.to_csv(

    os.path.join(
        OUT_DIR,
        "step4_spatial_fold_sizes.csv"
    ),

    index=False
)


# =============================================================================
# 10. CLASS COMPOSITION OF EACH VALIDATION FOLD
# =============================================================================

class_columns = [

    "pct_class_1",
    "pct_class_2",
    "pct_class_3",
    "pct_class_4",
    "pct_class_5"
]


class_names = {

    "pct_class_1":
        "Tree_cover",

    "pct_class_2":
        "Cropland",

    "pct_class_3":
        "Built_up",

    "pct_class_4":
        "Open_land",

    "pct_class_5":
        "Permanent_water"
}


fold_class_records = []


for fold in sorted(

    gdf[
        "spatial_fold"
    ].unique()

):


    val = gdf[
        gdf[
            "spatial_fold"
        ]
        == fold
    ]


    for class_column in class_columns:


        fold_class_records.append({

            "spatial_fold":
                int(fold),

            "class":
                class_names[
                    class_column
                ],

            "mean_pixel_fraction":
                float(
                    val[
                        class_column
                    ].mean()
                ),

            "mean_pixel_pct":
                float(
                    100.0
                    *
                    val[
                        class_column
                    ].mean()
                )

        })


fold_classes = pd.DataFrame(
    fold_class_records
)


fold_classes.to_csv(

    os.path.join(
        OUT_DIR,
        "step4_validation_fold_class_composition.csv"
    ),

    index=False
)


# =============================================================================
# 11. BUFFER FEASIBILITY
# =============================================================================
#
# Distances are calculated between COMPLETE patch polygons.
#
# A training patch is retained only when:
#
#     distance(training polygon, validation union) >= buffer
#
# This is EDGE-TO-EDGE separation.
# =============================================================================

feasibility_records = []


for fold in sorted(

    gdf[
        "spatial_fold"
    ].unique()

):


    print(
        "\n" + "-" * 90
    )


    print(
        f"Testing spatial fold {fold}"
    )


    print(
        "-" * 90
    )


    validation = gdf[

        gdf[
            "spatial_fold"
        ]
        == fold

    ].copy()


    candidate_training = gdf[

        gdf[
            "spatial_fold"
        ]
        != fold

    ].copy()


    validation_union = unary_union(

        validation.geometry.tolist()
    )


    # ---------------------------------------------------------
    # Calculate TRUE edge-to-edge distance once.
    # ---------------------------------------------------------

    training_distance_m = np.array([

        geom.distance(
            validation_union
        )

        for geom in candidate_training.geometry

    ])


    # ---------------------------------------------------------
    # Baseline spatial-block design: no buffer
    # ---------------------------------------------------------

    zero_distance_n = int(

        np.sum(
            training_distance_m
            == 0
        )

    )


    print(
        "Validation patches:",
        len(validation)
    )


    print(
        "Candidate training patches before buffer:",
        len(candidate_training)
    )


    print(
        "Training patches touching validation region:",
        zero_distance_n
    )


    # ---------------------------------------------------------
    # Evaluate each candidate distance
    # ---------------------------------------------------------

    for buffer_km in candidate_distances_km:


        buffer_m = (

            buffer_km
            *
            1000.0
        )


        keep = (

            training_distance_m
            >= buffer_m

        )


        retained = candidate_training[
            keep
        ]


        excluded_n = int(
            (~keep).sum()
        )


        retained_n = int(
            keep.sum()
        )


        retained_pct_candidate = (

            100.0

            *

            retained_n

            /

            len(
                candidate_training
            )
        )


        retained_pct_total = (

            100.0

            *

            retained_n

            /

            len(
                gdf
            )
        )


        # Actual minimum separation after filtering.
        if retained_n > 0:


            min_retained_distance_km = float(

                training_distance_m[
                    keep
                ].min()

                /

                1000.0
            )


            median_retained_distance_km = float(

                np.median(

                    training_distance_m[
                        keep
                    ]

                )

                /

                1000.0
            )


        else:


            min_retained_distance_km = np.nan

            median_retained_distance_km = np.nan


        record = {

            "spatial_fold":
                int(fold),

            "validation_patches":
                int(
                    len(validation)
                ),

            "candidate_training_patches":
                int(
                    len(
                        candidate_training
                    )
                ),

            "buffer_km":
                float(
                    buffer_km
                ),

            "buffer_excluded_patches":
                excluded_n,

            "retained_training_patches":
                retained_n,

            "retained_pct_of_candidate_training":
                retained_pct_candidate,

            "retained_pct_of_all_nagpur":
                retained_pct_total,

            "minimum_actual_edge_distance_km":
                min_retained_distance_km,

            "median_actual_edge_distance_km":
                median_retained_distance_km,

            "unbuffered_touching_training_patches":
                zero_distance_n

        }


        feasibility_records.append(
            record
        )


        print(
            f"Buffer {buffer_km:5.1f} km | "
            f"retained = {retained_n:4d} | "
            f"excluded = {excluded_n:4d} | "
            f"candidate retained = "
            f"{retained_pct_candidate:6.2f}%"
        )


feasibility = pd.DataFrame(
    feasibility_records
)


feasibility_csv = os.path.join(

    OUT_DIR,

    "step4_buffer_feasibility_by_fold.csv"
)


feasibility.to_csv(
    feasibility_csv,
    index=False
)


# =============================================================================
# 12. SUMMARY ACROSS FIVE FOLDS
# =============================================================================

buffer_summary = (

    feasibility

    .groupby(
        "buffer_km",
        as_index=False
    )

    .agg(

        min_training_n=(
            "retained_training_patches",
            "min"
        ),

        mean_training_n=(
            "retained_training_patches",
            "mean"
        ),

        max_training_n=(
            "retained_training_patches",
            "max"
        ),

        min_retained_pct=(
            "retained_pct_of_candidate_training",
            "min"
        ),

        mean_retained_pct=(
            "retained_pct_of_candidate_training",
            "mean"
        ),

        max_retained_pct=(
            "retained_pct_of_candidate_training",
            "max"
        ),

        mean_excluded_n=(
            "buffer_excluded_patches",
            "mean"
        ),

        min_actual_edge_distance_km=(
            "minimum_actual_edge_distance_km",
            "min"
        )

    )

)


print(
    "\n" + "=" * 90
)


print(
    "BUFFER FEASIBILITY SUMMARY"
)


print(
    "=" * 90
)


print(

    buffer_summary.to_string(
        index=False
    )

)


buffer_summary_csv = os.path.join(

    OUT_DIR,

    "step4_buffer_feasibility_summary.csv"
)


buffer_summary.to_csv(
    buffer_summary_csv,
    index=False
)


# =============================================================================
# 13. SAVE PATCH-TO-FOLD ASSIGNMENTS
# =============================================================================

assignments = gdf[

    [
        "patch_id",

        "center_x",
        "center_y",

        "left",
        "bottom",
        "right",
        "top",

        "spatial_fold"
    ]

].copy()


assignments.drop(

    columns=[],

    errors="ignore"

).to_csv(

    os.path.join(
        OUT_DIR,
        "step4_spatial_fold_assignments.csv"
    ),

    index=False
)


# Also save spatial polygons.
gdf.to_file(

    os.path.join(
        OUT_DIR,
        "step4_spatial_folds.gpkg"
    ),

    layer="spatial_folds",

    driver="GPKG"
)


# =============================================================================
# 14. DIAGNOSTIC MAP OF THE FIVE FOLDS
# =============================================================================

fig, ax = plt.subplots(

    figsize=(
        9,
        8
    )
)


gdf.plot(

    column="spatial_fold",

    categorical=True,

    legend=True,

    ax=ax,

    edgecolor="black",

    linewidth=0.15

)


ax.set_title(

    "Nagpur spatial validation folds",
    fontsize=14

)


ax.set_xlabel(
    "UTM Easting (m)"
)


ax.set_ylabel(
    "UTM Northing (m)"
)


plt.tight_layout()


fold_figure = os.path.join(

    OUT_DIR,

    "Figure_step4_spatial_folds.png"
)


plt.savefig(

    fold_figure,

    dpi=300,

    bbox_inches="tight"
)


plt.close()


# =============================================================================
# 15. BUFFER RETENTION FIGURE
# =============================================================================

fig, ax = plt.subplots(

    figsize=(
        8,
        5
    )
)


for fold in sorted(

    feasibility[
        "spatial_fold"
    ].unique()

):


    sub = feasibility[

        feasibility[
            "spatial_fold"
        ]
        == fold

    ]


    ax.plot(

        sub[
            "buffer_km"
        ],

        sub[
            "retained_training_patches"
        ],

        marker="o",

        label=f"Fold {fold}"
    )


ax.set_xlabel(
    "Edge-to-edge buffer distance (km)"
)


ax.set_ylabel(
    "Retained training patches"
)


ax.set_title(
    "Training-data retention under candidate spatial buffers"
)


ax.legend()


ax.grid(
    alpha=0.3
)


plt.tight_layout()


retention_figure = os.path.join(

    OUT_DIR,

    "Figure_step4_buffer_retention.png"
)


plt.savefig(

    retention_figure,

    dpi=300,

    bbox_inches="tight"
)


plt.close()


# =============================================================================
# 16. SAVE CONFIGURATION
# =============================================================================

configuration = {

    "source_domain":
        "Nagpur",

    "external_domain_used":
        False,

    "spatial_folds":
        N_SPATIAL_FOLDS,

    "fold_method":
        "coordinate_only_kmeans",

    "fold_random_seed":
        RANDOM_SEED,

    "buffer_geometry":
        "true_patch_polygon_edge_to_edge",

    "stable_variables":
        STABLE_VARIABLES,

    "NDVI_used_for_buffer_selection":
        False,

    "candidate_buffer_distances_km":
        candidate_distances_km

}


with open(

    os.path.join(
        OUT_DIR,
        "step4_configuration.json"
    ),

    "w",

    encoding="utf-8"

) as f:


    json.dump(

        configuration,

        f,

        indent=2
    )


# =============================================================================
# 17. FINISH
# =============================================================================

print("\n")
print("=" * 90)
print("STEP 4 COMPLETE")
print("=" * 90)


print(
    "\nDo NOT choose the final buffer automatically."
)


print(
    "Upload the Step 4 feasibility outputs for review."
)


print(
    "\nFiles to upload:"
)


print(
    "step4_buffer_feasibility_summary.csv"
)


print(
    "step4_buffer_feasibility_by_fold.csv"
)


print(
    "step4_spatial_fold_sizes.csv"
)


print(
    "step4_validation_fold_class_composition.csv"
)


print(
    "Figure_step4_spatial_folds.png"
)


print(
    "Figure_step4_buffer_retention.png"
)