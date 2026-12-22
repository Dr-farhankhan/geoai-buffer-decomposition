import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import json

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from shapely.geometry import box
from shapely.ops import unary_union


# =============================================================================
# STEP 5
# FINAL CONTROLLED EXPERIMENTAL SPLITS
# =============================================================================
#
# PRIMARY EXPERIMENT
#
# Scheme A
#   Random train/validation allocation
#
# Scheme B
#   Spatial-fold validation
#   No exclusion buffer
#
# Scheme C
#   Same spatial validation fold as B
#   Training patches must be >= 20 km edge-to-edge from validation region
#
#
# CRITICAL CONTROL
#
# All schemes use the SAME training sample size:
#
#   N = minimum number of eligible Scheme-C training patches
#       across the five spatial folds.
#
# Expected from Step 4:
#
#   N = 593
#
#
# Wardha is NOT accessed in this script.
# =============================================================================


# =============================================================================
# 1. PATHS
# =============================================================================

BASE_DIR = PROJECT_DIR


PATCH_DIR = os.path.join(
    BASE_DIR,
    "02_patch_extraction",
    "nagpur"
)


METADATA_FILE = os.path.join(
    PATCH_DIR,
    "nagpur_patch_metadata.csv"
)


FOLD_FILE = os.path.join(
    BASE_DIR,
    "04_buffer_feasibility",
    "step4_spatial_fold_assignments.csv"
)


OUT_DIR = os.path.join(
    BASE_DIR,
    "05_final_splits"
)


os.makedirs(
    OUT_DIR,
    exist_ok=True
)


IMAGE_DIR = os.path.join(
    PATCH_DIR,
    "images"
)


MASK_DIR = os.path.join(
    PATCH_DIR,
    "masks"
)


# =============================================================================
# 2. PARAMETERS
# =============================================================================

DCRIT_KM = 20.0

DCRIT_M = (
    DCRIT_KM
    * 1000.0
)


N_EXPERIMENTS = 5


# Separate split seeds from future model-training seeds.
BASE_RANDOM_SPLIT_SEED = 12000

BASE_BLOCK_SAMPLE_SEED = 22000

BASE_BUFFER_SAMPLE_SEED = 32000


EXPECTED_CRS = "EPSG:32644"


CLASS_COLUMNS = [
    "pct_class_1",
    "pct_class_2",
    "pct_class_3",
    "pct_class_4",
    "pct_class_5"
]


CLASS_NAMES = {
    "pct_class_1": "Tree_cover",
    "pct_class_2": "Cropland",
    "pct_class_3": "Built_up",
    "pct_class_4": "Open_land",
    "pct_class_5": "Permanent_water"
}


# =============================================================================
# 3. LOAD PATCH METADATA
# =============================================================================

if not os.path.exists(
    METADATA_FILE
):

    raise FileNotFoundError(
        f"Metadata not found:\n"
        f"{METADATA_FILE}"
    )


if not os.path.exists(
    FOLD_FILE
):

    raise FileNotFoundError(
        f"Spatial-fold assignment file not found:\n"
        f"{FOLD_FILE}"
    )


patches = pd.read_csv(
    METADATA_FILE
)


folds = pd.read_csv(
    FOLD_FILE
)


print("=" * 90)
print("STEP 5 — FINAL CONTROLLED SPLITS")
print("=" * 90)


print(
    "\nNagpur patches:",
    len(patches)
)


# =============================================================================
# 4. MERGE LOCKED SPATIAL FOLDS
# =============================================================================

if "spatial_fold" in patches.columns:

    patches = patches.drop(
        columns=[
            "spatial_fold"
        ]
    )


patches = patches.merge(

    folds[
        [
            "patch_id",
            "spatial_fold"
        ]
    ],

    on="patch_id",

    how="left",

    validate="one_to_one"
)


if patches[
    "spatial_fold"
].isna().any():

    raise ValueError(
        "Some Nagpur patches have no "
        "Step-4 spatial-fold assignment."
    )


patches[
    "spatial_fold"
] = patches[
    "spatial_fold"
].astype(
    int
)


# =============================================================================
# 5. RECONSTRUCT TRUE PATCH GEOMETRY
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

    crs=EXPECTED_CRS
)


# =============================================================================
# 6. ADD FULL LOCAL FILE PATHS
# =============================================================================

gdf[
    "image_path"
] = gdf[
    "image_file"
].apply(

    lambda name:
        os.path.join(
            IMAGE_DIR,
            name
        )

)


gdf[
    "mask_path"
] = gdf[
    "mask_file"
].apply(

    lambda name:
        os.path.join(
            MASK_DIR,
            name
        )

)


# Check all files exist.
missing_images = [

    p
    for p in gdf[
        "image_path"
    ]
    if not os.path.exists(p)

]


missing_masks = [

    p
    for p in gdf[
        "mask_path"
    ]
    if not os.path.exists(p)

]


if missing_images:

    raise FileNotFoundError(
        f"{len(missing_images)} image patches are missing."
    )


if missing_masks:

    raise FileNotFoundError(
        f"{len(missing_masks)} mask patches are missing."
    )


print(
    "All image and mask files found."
)


# =============================================================================
# 7. DETERMINE BUFFER-ELIGIBLE POOL FOR EACH SPATIAL FOLD
# =============================================================================

fold_information = {}


for fold in range(
    1,
    N_EXPERIMENTS + 1
):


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


    edge_distances = np.array([

        geom.distance(
            validation_union
        )

        for geom
        in candidate_training.geometry

    ])


    candidate_training[
        "distance_to_validation_m"
    ] = edge_distances


    buffered_eligible = candidate_training[

        candidate_training[
            "distance_to_validation_m"
        ]
        >= DCRIT_M

    ].copy()


    fold_information[
        fold
    ] = {

        "validation":
            validation,

        "candidate_training":
            candidate_training,

        "buffered_eligible":
            buffered_eligible,

        "validation_union":
            validation_union
    }


    print(
        f"\nFold {fold}:"
    )


    print(
        "  Validation patches:",
        len(validation)
    )


    print(
        "  Unbuffered candidate training:",
        len(candidate_training)
    )


    print(
        "  Buffered eligible training:",
        len(buffered_eligible)
    )


# =============================================================================
# 8. LOCK GLOBAL TRAINING SAMPLE SIZE
# =============================================================================

buffered_pool_sizes = {

    fold:
        len(
            info[
                "buffered_eligible"
            ]
        )

    for fold, info
    in fold_information.items()

}


GLOBAL_TRAIN_N = min(

    buffered_pool_sizes.values()

)


print("\n" + "=" * 90)

print(
    "LOCKED PRIMARY TRAINING SIZE:",
    GLOBAL_TRAIN_N
)

print("=" * 90)


if GLOBAL_TRAIN_N < 500:

    raise RuntimeError(
        "Buffered training population is "
        "unexpectedly small. Stop and review."
    )


# Expected from Step 4.
if GLOBAL_TRAIN_N != 593:

    print(
        "\nWARNING:"
    )

    print(
        "Step 4 suggested N=593, but this script obtained:",
        GLOBAL_TRAIN_N
    )

    print(
        "Continue only after checking why."
    )


# =============================================================================
# 9. HELPER — RANDOM SAMPLE WITHOUT REPLACEMENT
# =============================================================================

def select_rows(
    df,
    n,
    seed
):


    if n > len(df):

        raise ValueError(
            f"Requested {n} rows from only "
            f"{len(df)} available."
        )


    rng = np.random.default_rng(
        seed
    )


    indices = rng.choice(

        df.index.to_numpy(),

        size=n,

        replace=False
    )


    return df.loc[
        indices
    ].copy()


# =============================================================================
# 10. HELPER — EDGE DISTANCE TO VALIDATION REGION
# =============================================================================

def add_distance_to_validation(
    training_df,
    validation_df
):


    validation_union = unary_union(

        validation_df.geometry.tolist()

    )


    training_df = training_df.copy()


    training_df[
        "distance_to_validation_m"
    ] = [

        geom.distance(
            validation_union
        )

        for geom
        in training_df.geometry

    ]


    training_df[
        "distance_to_validation_km"
    ] = (

        training_df[
            "distance_to_validation_m"
        ]

        /

        1000.0
    )


    return training_df


# =============================================================================
# 11. HELPER — CLASS COMPOSITION
# =============================================================================

def class_composition(
    df
):


    # Weight by actual usable pixels,
    # not simply by number of patches.

    usable = df[
        "usable_pixels"
    ].to_numpy(
        dtype=np.float64
    )


    total_usable = usable.sum()


    result = {}


    for column in CLASS_COLUMNS:


        estimated_class_pixels = (

            df[
                column
            ].to_numpy(
                dtype=np.float64
            )

            *

            usable
        )


        result[
            CLASS_NAMES[
                column
            ]
        ] = float(

            estimated_class_pixels.sum()

            /

            total_usable

        )


    return result


# =============================================================================
# 12. CONSTRUCT PRIMARY SCHEMES
# =============================================================================

manifest_records = []

qa_records = []

class_records = []


for experiment_id in range(
    1,
    N_EXPERIMENTS + 1
):


    print("\n" + "=" * 90)

    print(
        f"EXPERIMENT {experiment_id}"
    )

    print("=" * 90)


    spatial_validation = fold_information[
        experiment_id
    ][
        "validation"
    ].copy()


    n_validation = len(
        spatial_validation
    )


    # =========================================================================
    # SCHEME C
    # BUFFERED SPATIAL HOLDOUT
    # =========================================================================

    c_pool = fold_information[
        experiment_id
    ][
        "buffered_eligible"
    ].copy()


    c_train = select_rows(

        c_pool,

        GLOBAL_TRAIN_N,

        BASE_BUFFER_SAMPLE_SEED
        +
        experiment_id
    )


    c_val = spatial_validation.copy()


    c_train = add_distance_to_validation(

        c_train,

        c_val
    )


    # Hard safety requirement.
    if (

        c_train[
            "distance_to_validation_m"
        ].min()

        < DCRIT_M

    ):

        raise RuntimeError(

            f"Scheme C experiment "
            f"{experiment_id} violates dcrit."

        )


    # =========================================================================
    # SCHEME B
    # UNBUFFERED SPATIAL HOLDOUT
    # =========================================================================

    b_pool = fold_information[
        experiment_id
    ][
        "candidate_training"
    ].copy()


    b_train = select_rows(

        b_pool,

        GLOBAL_TRAIN_N,

        BASE_BLOCK_SAMPLE_SEED
        +
        experiment_id
    )


    # SAME validation patches as Scheme C.
    b_val = spatial_validation.copy()


    b_train = add_distance_to_validation(

        b_train,

        b_val
    )


    # =========================================================================
    # SCHEME A
    # RANDOM HOLDOUT
    #
    # Validation N is matched to the corresponding spatial fold.
    # Training N is exactly GLOBAL_TRAIN_N.
    # =========================================================================

    rng_a = np.random.default_rng(

        BASE_RANDOM_SPLIT_SEED
        +
        experiment_id

    )


    all_indices = gdf.index.to_numpy()


    random_val_indices = rng_a.choice(

        all_indices,

        size=n_validation,

        replace=False

    )


    a_val = gdf.loc[

        random_val_indices

    ].copy()


    remaining_indices = np.setdiff1d(

        all_indices,

        random_val_indices

    )


    random_train_indices = rng_a.choice(

        remaining_indices,

        size=GLOBAL_TRAIN_N,

        replace=False

    )


    a_train = gdf.loc[

        random_train_indices

    ].copy()


    a_train = add_distance_to_validation(

        a_train,

        a_val

    )


    # =========================================================================
    # VERIFY NO PATCH-ID OVERLAP
    # =========================================================================

    for scheme_name, train_df, val_df in [

        (
            "A_random",
            a_train,
            a_val
        ),

        (
            "B_spatial",
            b_train,
            b_val
        ),

        (
            "C_buffered",
            c_train,
            c_val
        )

    ]:


        overlap = set(

            train_df[
                "patch_id"
            ]

        ).intersection(

            set(
                val_df[
                    "patch_id"
                ]
            )

        )


        if overlap:

            raise RuntimeError(

                f"Patch overlap found in "
                f"{scheme_name}, "
                f"experiment {experiment_id}"

            )


        # ---------------------------------------------------------------------
        # Manifest
        # ---------------------------------------------------------------------

        for role, subset in [

            (
                "train",
                train_df
            ),

            (
                "validation",
                val_df
            )

        ]:


            for row in subset.itertuples():


                manifest_records.append({

                    "experiment_id":
                        experiment_id,

                    "scheme":
                        scheme_name,

                    "role":
                        role,

                    "patch_id":
                        int(
                            row.patch_id
                        ),

                    "spatial_fold":
                        int(
                            row.spatial_fold
                        ),

                    "image_path":
                        row.image_path,

                    "mask_path":
                        row.mask_path,

                    "center_x":
                        float(
                            row.center_x
                        ),

                    "center_y":
                        float(
                            row.center_y
                        ),

                    "left":
                        float(
                            row.left
                        ),

                    "bottom":
                        float(
                            row.bottom
                        ),

                    "right":
                        float(
                            row.right
                        ),

                    "top":
                        float(
                            row.top
                        )

                })


        # ---------------------------------------------------------------------
        # QA statistics
        # ---------------------------------------------------------------------

        distances_km = train_df[
            "distance_to_validation_km"
        ].to_numpy(
            dtype=np.float64
        )


        qa_records.append({

            "experiment_id":
                experiment_id,

            "scheme":
                scheme_name,

            "n_train":
                len(
                    train_df
                ),

            "n_validation":
                len(
                    val_df
                ),

            "minimum_train_validation_edge_km":
                float(
                    np.min(
                        distances_km
                    )
                ),

            "q25_train_validation_edge_km":
                float(
                    np.quantile(
                        distances_km,
                        0.25
                    )
                ),

            "median_train_validation_edge_km":
                float(
                    np.median(
                        distances_km
                    )
                ),

            "q75_train_validation_edge_km":
                float(
                    np.quantile(
                        distances_km,
                        0.75
                    )
                ),

            "n_training_within_dcrit":
                int(
                    np.sum(
                        distances_km
                        <
                        DCRIT_KM
                    )
                ),

            "pct_training_within_dcrit":
                float(

                    100.0

                    *

                    np.mean(
                        distances_km
                        <
                        DCRIT_KM
                    )

                )

        })


        # ---------------------------------------------------------------------
        # Class composition
        # ---------------------------------------------------------------------

        for role_name, subset in [

            (
                "train",
                train_df
            ),

            (
                "validation",
                val_df
            )

        ]:


            composition = class_composition(
                subset
            )


            for class_name, fraction in composition.items():


                class_records.append({

                    "experiment_id":
                        experiment_id,

                    "scheme":
                        scheme_name,

                    "role":
                        role_name,

                    "class":
                        class_name,

                    "pixel_fraction":
                        fraction,

                    "pixel_pct":
                        100.0
                        *
                        fraction

                })


    # =========================================================================
    # SAVE FULL B/C POOLS FOR LATER SENSITIVITY ANALYSIS
    # =========================================================================

    b_full = b_pool.copy()


    c_full = c_pool.copy()


    b_full[
        [
            "patch_id"
        ]
    ].to_csv(

        os.path.join(

            OUT_DIR,

            f"experiment_{experiment_id:02d}_"
            f"B_full_training_pool.csv"

        ),

        index=False
    )


    c_full[
        [
            "patch_id"
        ]
    ].to_csv(

        os.path.join(

            OUT_DIR,

            f"experiment_{experiment_id:02d}_"
            f"C_full_training_pool.csv"

        ),

        index=False
    )


# =============================================================================
# 13. SAVE COMBINED MANIFEST
# =============================================================================

manifest = pd.DataFrame(
    manifest_records
)


manifest_path = os.path.join(

    OUT_DIR,

    "step5_primary_split_manifest.csv"

)


manifest.to_csv(
    manifest_path,
    index=False
)


# =============================================================================
# 14. SAVE ONE CSV PER EXPERIMENT × SCHEME
# =============================================================================

for experiment_id in range(
    1,
    N_EXPERIMENTS + 1
):


    for scheme_name in [

        "A_random",
        "B_spatial",
        "C_buffered"

    ]:


        subset = manifest[

            (
                manifest[
                    "experiment_id"
                ]
                ==
                experiment_id
            )

            &

            (
                manifest[
                    "scheme"
                ]
                ==
                scheme_name
            )

        ]


        subset.to_csv(

            os.path.join(

                OUT_DIR,

                f"experiment_{experiment_id:02d}_"
                f"{scheme_name}.csv"

            ),

            index=False
        )


# =============================================================================
# 15. SAVE QA SUMMARY
# =============================================================================

qa = pd.DataFrame(
    qa_records
)


qa_path = os.path.join(

    OUT_DIR,

    "step5_split_qa_summary.csv"

)


qa.to_csv(
    qa_path,
    index=False
)


# =============================================================================
# 16. SAVE CLASS COMPOSITION
# =============================================================================

class_df = pd.DataFrame(
    class_records
)


class_path = os.path.join(

    OUT_DIR,

    "step5_split_class_composition.csv"

)


class_df.to_csv(
    class_path,
    index=False
)


# =============================================================================
# 17. SUMMARY OF SCHEME C DISTANCE REQUIREMENT
# =============================================================================

c_qa = qa[

    qa[
        "scheme"
    ]
    ==
    "C_buffered"

]


if (

    c_qa[
        "minimum_train_validation_edge_km"
    ].min()

    <
    DCRIT_KM

):

    raise RuntimeError(
        "Final Scheme-C QA failed."
    )


# =============================================================================
# 18. DIAGNOSTIC DISTANCE FIGURE
# =============================================================================

fig, ax = plt.subplots(

    figsize=(
        10,
        6
    )

)


plot_data = []


plot_labels = []


for scheme_name in [

    "A_random",
    "B_spatial",
    "C_buffered"

]:


    values = qa[

        qa[
            "scheme"
        ]
        ==
        scheme_name

    ][
        "median_train_validation_edge_km"
    ].values


    plot_data.append(
        values
    )


    plot_labels.append(
        scheme_name
    )


ax.boxplot(

    plot_data,

    tick_labels=plot_labels

)


ax.axhline(

    DCRIT_KM,

    linestyle="--",

    label=(
        f"dcrit = "
        f"{DCRIT_KM:.1f} km"
    )

)


ax.set_ylabel(
    "Median training-to-validation "
    "edge distance (km)"
)


ax.set_title(
    "Spatial separation achieved by "
    "the three validation schemes"
)


ax.legend()


plt.tight_layout()


figure_path = os.path.join(

    OUT_DIR,

    "Figure_step5_split_separation_QA.png"

)


plt.savefig(

    figure_path,

    dpi=300,

    bbox_inches="tight"

)


plt.close()


# =============================================================================
# 19. CONFIGURATION RECORD
# =============================================================================

configuration = {

    "dcrit_km":
        DCRIT_KM,

    "dcrit_basis":
        (
            "conservative upper spatial-dependence "
            "scale from stable NDBI, B8 and B11 "
            "variogram estimates"
        ),

    "number_of_experiments":
        N_EXPERIMENTS,

    "global_primary_training_n":
        int(
            GLOBAL_TRAIN_N
        ),

    "sample_size_control":
        True,

    "scheme_A":
        "random holdout",

    "scheme_B":
        "spatial fold, no buffer",

    "scheme_C":
        "same spatial fold as B, >=20 km edge buffer",

    "wardha_used":
        False,

    "random_split_seed_base":
        BASE_RANDOM_SPLIT_SEED,

    "block_sampling_seed_base":
        BASE_BLOCK_SAMPLE_SEED,

    "buffer_sampling_seed_base":
        BASE_BUFFER_SAMPLE_SEED

}


configuration_path = os.path.join(

    OUT_DIR,

    "step5_configuration.json"

)


with open(

    configuration_path,

    "w",

    encoding="utf-8"

) as f:


    json.dump(

        configuration,

        f,

        indent=2

    )


# =============================================================================
# 20. CONSOLE OUTPUT
# =============================================================================

print("\n")
print("=" * 90)
print("STEP 5 COMPLETE")
print("=" * 90)


print(
    "\nPrimary training N:",
    GLOBAL_TRAIN_N
)


print(
    "\nSplit QA:\n"
)


print(

    qa.to_string(
        index=False
    )

)


print(
    "\nScheme-C minimum separation across "
    "all experiments:"
)


print(

    c_qa[
        "minimum_train_validation_edge_km"
    ].min()

)


print(
    "\nFiles created:"
)


print(
    manifest_path
)

print(
    qa_path
)

print(
    class_path
)

print(
    figure_path
)

print(
    configuration_path
)


print(
    "\nDo NOT start model training yet."
)

print(
    "Upload the QA outputs for verification first."
)