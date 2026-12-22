import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import json

import numpy as np
import pandas as pd

from tqdm import tqdm


# =============================================================================
# STEP 7
# COMPLETE PRE-TRAINING DATA AUDIT
# =============================================================================
#
# No model training occurs here.
#
# Purpose:
#   - verify the actual .npy files used by PyTorch
#   - verify labels and image dimensions
#   - calculate exact class-pixel counts
#   - verify A/B/C split integrity
#   - verify Wardha benchmark integrity
#
# =============================================================================


# =============================================================================
# 1. PATHS
# =============================================================================

BASE_DIR = PROJECT_DIR


STEP5_MANIFEST = os.path.join(
    BASE_DIR,
    "05_final_splits",
    "step5_primary_split_manifest.csv"
)


STEP5_CONFIG = os.path.join(
    BASE_DIR,
    "05_final_splits",
    "step5_configuration.json"
)


WARDHA_FULL_MANIFEST = os.path.join(
    BASE_DIR,
    "06_wardha_benchmark",
    "step6_wardha_full_manifest.csv"
)


WARDHA_STRICT_MANIFEST = os.path.join(
    BASE_DIR,
    "06_wardha_benchmark",
    "step6_wardha_strict20km_manifest.csv"
)


WARDHA_PROXIMAL_MANIFEST = os.path.join(
    BASE_DIR,
    "06_wardha_benchmark",
    "step6_wardha_proximal_manifest.csv"
)


OUT_DIR = os.path.join(
    BASE_DIR,
    "07_training_preflight"
)


os.makedirs(
    OUT_DIR,
    exist_ok=True
)


# =============================================================================
# 2. EXPECTED DATA FORMAT
# =============================================================================

EXPECTED_IMAGE_SHAPE = (
    6,
    256,
    256
)


EXPECTED_MASK_SHAPE = (
    256,
    256
)


VALID_CLASSES = [
    0,
    1,
    2,
    3,
    4
]


IGNORE_INDEX = 255


CLASS_NAMES = {

    0: "Tree_cover",

    1: "Cropland",

    2: "Built_up",

    3: "Open_land",

    4: "Permanent_water"

}


# Step-2 spectral NoData after /10000 scaling.
SPECTRAL_NODATA_SCALED = -0.9999


N_EXPERIMENTS = 5

EXPECTED_TRAIN_N = 593


SCHEMES = [

    "A_random",

    "B_spatial",

    "C_buffered"

]


# =============================================================================
# 3. LOAD INPUT TABLES
# =============================================================================

required_files = [

    STEP5_MANIFEST,

    STEP5_CONFIG,

    WARDHA_FULL_MANIFEST,

    WARDHA_STRICT_MANIFEST,

    WARDHA_PROXIMAL_MANIFEST

]


for path in required_files:

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Required file missing:\n{path}"
        )


nagpur_manifest = pd.read_csv(
    STEP5_MANIFEST
)


wardha_full = pd.read_csv(
    WARDHA_FULL_MANIFEST
)


wardha_strict = pd.read_csv(
    WARDHA_STRICT_MANIFEST
)


wardha_proximal = pd.read_csv(
    WARDHA_PROXIMAL_MANIFEST
)


with open(
    STEP5_CONFIG,
    "r",
    encoding="utf-8"
) as f:

    step5_config = json.load(f)


print("=" * 90)
print("STEP 7 — PRE-TRAINING DATA AUDIT")
print("=" * 90)


print(
    "\nNagpur split-manifest rows:",
    len(nagpur_manifest)
)


print(
    "Wardha full patches:",
    len(wardha_full)
)


print(
    "Wardha strict patches:",
    len(wardha_strict)
)


print(
    "Wardha proximal patches:",
    len(wardha_proximal)
)


# =============================================================================
# 4. VERIFY LOCKED CONFIGURATION
# =============================================================================

if float(
    step5_config[
        "dcrit_km"
    ]
) != 20.0:

    raise ValueError(
        "Unexpected dcrit in Step 5 configuration."
    )


if int(
    step5_config[
        "global_primary_training_n"
    ]
) != EXPECTED_TRAIN_N:

    raise ValueError(
        "Unexpected locked training sample size."
    )


if bool(
    step5_config[
        "wardha_used"
    ]
):

    raise ValueError(
        "Wardha must not have been used "
        "for Nagpur split construction."
    )


# =============================================================================
# 5. VERIFY STEP-5 SPLIT STRUCTURE
# =============================================================================

split_qa_records = []


for experiment_id in range(
    1,
    N_EXPERIMENTS + 1
):


    experiment = nagpur_manifest[

        nagpur_manifest[
            "experiment_id"
        ]
        ==
        experiment_id

    ]


    for scheme in SCHEMES:


        subset = experiment[

            experiment[
                "scheme"
            ]
            ==
            scheme

        ]


        train = subset[
            subset[
                "role"
            ]
            ==
            "train"
        ]


        val = subset[
            subset[
                "role"
            ]
            ==
            "validation"
        ]


        if len(
            train
        ) != EXPECTED_TRAIN_N:

            raise ValueError(

                f"Experiment {experiment_id}, "
                f"{scheme}: "
                f"training N = {len(train)}, "
                f"expected {EXPECTED_TRAIN_N}"

            )


        train_ids = set(
            train[
                "patch_id"
            ]
        )


        val_ids = set(
            val[
                "patch_id"
            ]
        )


        overlap = train_ids.intersection(
            val_ids
        )


        if overlap:

            raise ValueError(

                f"Experiment {experiment_id}, "
                f"{scheme}: train-validation overlap found."

            )


        split_qa_records.append({

            "experiment_id":
                experiment_id,

            "scheme":
                scheme,

            "n_train":
                len(train),

            "n_validation":
                len(val),

            "overlap_n":
                len(overlap)

        })


    # -------------------------------------------------------------------------
    # B and C MUST use exactly the same validation patch IDs
    # -------------------------------------------------------------------------

    b_val = set(

        experiment[

            (
                experiment[
                    "scheme"
                ]
                ==
                "B_spatial"
            )

            &

            (
                experiment[
                    "role"
                ]
                ==
                "validation"
            )

        ][
            "patch_id"
        ]

    )


    c_val = set(

        experiment[

            (
                experiment[
                    "scheme"
                ]
                ==
                "C_buffered"
            )

            &

            (
                experiment[
                    "role"
                ]
                ==
                "validation"
            )

        ][
            "patch_id"
        ]

    )


    if b_val != c_val:

        raise ValueError(

            f"Experiment {experiment_id}: "
            f"B and C validation sets differ."

        )


print(
    "\nStep-5 split structure: PASS"
)


# =============================================================================
# 6. VERIFY WARDHA BENCHMARK PARTITION
# =============================================================================

full_ids = set(
    wardha_full[
        "patch_id"
    ]
)


strict_ids = set(
    wardha_strict[
        "patch_id"
    ]
)


proximal_ids = set(
    wardha_proximal[
        "patch_id"
    ]
)


if not strict_ids.issubset(
    full_ids
):

    raise ValueError(
        "Strict Wardha is not a subset "
        "of full Wardha."
    )


if not proximal_ids.issubset(
    full_ids
):

    raise ValueError(
        "Proximal Wardha is not a subset "
        "of full Wardha."
    )


if strict_ids.intersection(
    proximal_ids
):

    raise ValueError(
        "Strict and proximal Wardha overlap."
    )


if strict_ids.union(
    proximal_ids
) != full_ids:

    raise ValueError(
        "Strict + proximal Wardha "
        "does not reconstruct full Wardha."
    )


if (

    wardha_strict[
        "distance_to_nagpur_km"
    ].min()

    <
    20.0

):

    raise ValueError(
        "Strict Wardha contains a patch <20 km."
    )


if (

    wardha_proximal[
        "distance_to_nagpur_km"
    ].max()

    >=
    20.0

):

    raise ValueError(
        "Proximal Wardha contains a patch >=20 km."
    )


print(
    "Wardha benchmark partition: PASS"
)


# =============================================================================
# 7. BUILD UNIQUE NAGPUR FILE TABLE
# =============================================================================
#
# The same Nagpur patch appears in multiple experiments/schemes.
# We inspect every physical .npy file only once.
# =============================================================================

nagpur_unique = (

    nagpur_manifest[

        [
            "patch_id",
            "image_path",
            "mask_path"
        ]

    ]

    .drop_duplicates(
        subset=[
            "patch_id"
        ]
    )

    .sort_values(
        "patch_id"
    )

    .reset_index(
        drop=True
    )

)


wardha_unique = (

    wardha_full[

        [
            "patch_id",
            "image_path",
            "mask_path"
        ]

    ]

    .drop_duplicates(
        subset=[
            "patch_id"
        ]
    )

    .sort_values(
        "patch_id"
    )

    .reset_index(
        drop=True
    )

)


print(
    "\nUnique Nagpur physical patches to inspect:",
    len(nagpur_unique)
)


print(
    "Unique Wardha physical patches to inspect:",
    len(wardha_unique)
)


# =============================================================================
# 8. PHYSICAL NPY AUDIT
# =============================================================================

def inspect_patch_files(
    table,
    site_name
):


    records = []


    for row in tqdm(

        table.itertuples(
            index=False
        ),

        total=len(table),

        desc=f"Auditing {site_name}"

    ):


        image_path = row.image_path

        mask_path = row.mask_path


        # ---------------------------------------------------------------------
        # File existence
        # ---------------------------------------------------------------------

        if not os.path.exists(
            image_path
        ):

            raise FileNotFoundError(
                f"Missing image:\n{image_path}"
            )


        if not os.path.exists(
            mask_path
        ):

            raise FileNotFoundError(
                f"Missing mask:\n{mask_path}"
            )


        # ---------------------------------------------------------------------
        # Load arrays
        # ---------------------------------------------------------------------

        image = np.load(
            image_path,
            mmap_mode="r"
        )


        mask = np.load(
            mask_path,
            mmap_mode="r"
        )


        # ---------------------------------------------------------------------
        # Shape check
        # ---------------------------------------------------------------------

        if tuple(
            image.shape
        ) != EXPECTED_IMAGE_SHAPE:

            raise ValueError(

                f"{site_name} patch {row.patch_id}: "
                f"unexpected image shape {image.shape}"

            )


        if tuple(
            mask.shape
        ) != EXPECTED_MASK_SHAPE:

            raise ValueError(

                f"{site_name} patch {row.patch_id}: "
                f"unexpected mask shape {mask.shape}"

            )


        # ---------------------------------------------------------------------
        # Mask-value check
        # ---------------------------------------------------------------------

        unique_mask_values = np.unique(
            mask
        )


        allowed = set(
            VALID_CLASSES
            +
            [
                IGNORE_INDEX
            ]
        )


        unexpected_mask = set(

            int(x)
            for x
            in unique_mask_values

        ) - allowed


        if unexpected_mask:

            raise ValueError(

                f"{site_name} patch {row.patch_id}: "
                f"unexpected mask values "
                f"{sorted(unexpected_mask)}"

            )


        valid_mask = (

            mask
            !=
            IGNORE_INDEX

        )


        valid_pixel_count = int(
            valid_mask.sum()
        )


        ignored_pixel_count = int(
            (
                ~valid_mask
            ).sum()
        )


        if valid_pixel_count == 0:

            raise ValueError(

                f"{site_name} patch {row.patch_id}: "
                f"no valid class pixels."

            )


        # ---------------------------------------------------------------------
        # Valid spectral values
        # ---------------------------------------------------------------------

        # Shape after boolean indexing:
        # bands x valid pixels
        valid_spectral = np.asarray(
            image[
                :,
                valid_mask
            ],
            dtype=np.float64
        )


        if not np.all(
            np.isfinite(
                valid_spectral
            )
        ):

            raise ValueError(

                f"{site_name} patch {row.patch_id}: "
                f"NaN/Inf in valid spectral pixels."

            )


        # A scaled -9999 NoData value should NEVER sit
        # underneath a valid reference label.

        nodata_under_valid = np.isclose(

            valid_spectral,

            SPECTRAL_NODATA_SCALED,

            atol=1e-6

        ).any()


        if nodata_under_valid:

            raise ValueError(

                f"{site_name} patch {row.patch_id}: "
                f"spectral NoData occurs under "
                f"a valid reference pixel."

            )


        # ---------------------------------------------------------------------
        # Exact class-pixel counts
        # ---------------------------------------------------------------------

        class_counts = {

            c:
                int(
                    np.sum(
                        mask
                        ==
                        c
                    )
                )

            for c
            in VALID_CLASSES

        }


        record = {

            "site":
                site_name,

            "patch_id":
                int(
                    row.patch_id
                ),

            "valid_pixels":
                valid_pixel_count,

            "ignored_pixels":
                ignored_pixel_count,

            "valid_fraction":
                (
                    valid_pixel_count
                    /
                    mask.size
                )

        }


        for c in VALID_CLASSES:


            record[
                f"class_{c}_pixels"
            ] = class_counts[
                c
            ]


        # ---------------------------------------------------------------------
        # Per-band valid-pixel range
        # ---------------------------------------------------------------------

        band_names = [

            "B2",
            "B3",
            "B4",
            "B8",
            "B11",
            "B12"

        ]


        for band_idx, band_name in enumerate(
            band_names
        ):


            values = valid_spectral[
                band_idx
            ]


            record[
                f"{band_name}_min"
            ] = float(
                values.min()
            )


            record[
                f"{band_name}_max"
            ] = float(
                values.max()
            )


            record[
                f"{band_name}_mean"
            ] = float(
                values.mean()
            )


            record[
                f"{band_name}_std"
            ] = float(
                values.std()
            )


        records.append(
            record
        )


    return pd.DataFrame(
        records
    )


# =============================================================================
# 9. RUN PHYSICAL AUDIT
# =============================================================================

nagpur_audit = inspect_patch_files(

    nagpur_unique,

    "Nagpur"

)


wardha_audit = inspect_patch_files(

    wardha_unique,

    "Wardha"

)


print(
    "\nPhysical .npy audit: PASS"
)


# =============================================================================
# 10. SAVE PATCH-LEVEL AUDIT
# =============================================================================

nagpur_audit_path = os.path.join(

    OUT_DIR,

    "step7_nagpur_patch_data_audit.csv"

)


wardha_audit_path = os.path.join(

    OUT_DIR,

    "step7_wardha_patch_data_audit.csv"

)


nagpur_audit.to_csv(

    nagpur_audit_path,

    index=False

)


wardha_audit.to_csv(

    wardha_audit_path,

    index=False

)


# =============================================================================
# 11. EXACT CLASS COMPOSITION FROM THE ACTUAL MASKS
# =============================================================================

audit_index = nagpur_audit.set_index(
    "patch_id"
)


def exact_class_composition(
    patch_ids
):


    patch_ids = list(
        patch_ids
    )


    selected = audit_index.loc[
        patch_ids
    ]


    counts = np.array(

        [

            selected[
                f"class_{c}_pixels"
            ].sum()

            for c
            in VALID_CLASSES

        ],

        dtype=np.int64

    )


    total = int(
        counts.sum()
    )


    output = {}


    for c, count in zip(
        VALID_CLASSES,
        counts
    ):


        output[
            c
        ] = {

            "count":
                int(count),

            "fraction":
                float(
                    count
                    /
                    total
                )

        }


    return (
        output,
        total
    )


split_class_records = []


for experiment_id in range(
    1,
    N_EXPERIMENTS + 1
):


    for scheme in SCHEMES:


        for role in [

            "train",

            "validation"

        ]:


            subset = nagpur_manifest[

                (
                    nagpur_manifest[
                        "experiment_id"
                    ]
                    ==
                    experiment_id
                )

                &

                (
                    nagpur_manifest[
                        "scheme"
                    ]
                    ==
                    scheme
                )

                &

                (
                    nagpur_manifest[
                        "role"
                    ]
                    ==
                    role
                )

            ]


            composition, total = (
                exact_class_composition(
                    subset[
                        "patch_id"
                    ]
                )
            )


            for c in VALID_CLASSES:


                split_class_records.append({

                    "experiment_id":
                        experiment_id,

                    "scheme":
                        scheme,

                    "role":
                        role,

                    "class_id":
                        c,

                    "class_name":
                        CLASS_NAMES[
                            c
                        ],

                    "pixel_count":
                        composition[
                            c
                        ][
                            "count"
                        ],

                    "pixel_fraction":
                        composition[
                            c
                        ][
                            "fraction"
                        ],

                    "pixel_pct":
                        100.0
                        *
                        composition[
                            c
                        ][
                            "fraction"
                        ],

                    "total_valid_pixels":
                        total

                })


split_class_df = pd.DataFrame(
    split_class_records
)


split_class_path = os.path.join(

    OUT_DIR,

    "step7_exact_nagpur_split_class_counts.csv"

)


split_class_df.to_csv(

    split_class_path,

    index=False

)


# =============================================================================
# 12. EXACT WARDHA CLASS COUNTS
# =============================================================================

wardha_audit_index = (
    wardha_audit.set_index(
        "patch_id"
    )
)


def wardha_exact_composition(
    manifest,
    benchmark_name
):


    selected = wardha_audit_index.loc[

        manifest[
            "patch_id"
        ].tolist()

    ]


    counts = np.array(

        [

            selected[
                f"class_{c}_pixels"
            ].sum()

            for c
            in VALID_CLASSES

        ],

        dtype=np.int64

    )


    total = int(
        counts.sum()
    )


    output = []


    for c, count in zip(
        VALID_CLASSES,
        counts
    ):


        output.append({

            "benchmark":
                benchmark_name,

            "class_id":
                c,

            "class_name":
                CLASS_NAMES[
                    c
                ],

            "pixel_count":
                int(
                    count
                ),

            "pixel_fraction":
                float(
                    count
                    /
                    total
                ),

            "pixel_pct":
                float(
                    100.0
                    *
                    count
                    /
                    total
                ),

            "total_valid_pixels":
                total

        })


    return output


wardha_class_records = []


wardha_class_records.extend(

    wardha_exact_composition(

        wardha_full,

        "Wardha_full"

    )

)


wardha_class_records.extend(

    wardha_exact_composition(

        wardha_strict,

        "Wardha_strict_20km"

    )

)


wardha_class_records.extend(

    wardha_exact_composition(

        wardha_proximal,

        "Wardha_proximal_lt20km"

    )

)


wardha_class_df = pd.DataFrame(
    wardha_class_records
)


wardha_class_path = os.path.join(

    OUT_DIR,

    "step7_exact_wardha_class_counts.csv"

)


wardha_class_df.to_csv(

    wardha_class_path,

    index=False

)


# =============================================================================
# 13. GLOBAL SPECTRAL QA SUMMARY
# =============================================================================

band_names = [

    "B2",
    "B3",
    "B4",
    "B8",
    "B11",
    "B12"

]


spectral_records = []


for site_name, audit in [

    (
        "Nagpur",
        nagpur_audit
    ),

    (
        "Wardha",
        wardha_audit
    )

]:


    for band in band_names:


        spectral_records.append({

            "site":
                site_name,

            "band":
                band,

            "minimum_valid_reflectance":
                float(
                    audit[
                        f"{band}_min"
                    ].min()
                ),

            "maximum_valid_reflectance":
                float(
                    audit[
                        f"{band}_max"
                    ].max()
                ),

            "mean_of_patch_means":
                float(
                    audit[
                        f"{band}_mean"
                    ].mean()
                ),

            "mean_of_patch_stds":
                float(
                    audit[
                        f"{band}_std"
                    ].mean()
                )

        })


spectral_df = pd.DataFrame(
    spectral_records
)


spectral_path = os.path.join(

    OUT_DIR,

    "step7_spectral_range_summary.csv"

)


spectral_df.to_csv(

    spectral_path,

    index=False

)


# =============================================================================
# 14. SPLIT QA TABLE
# =============================================================================

split_qa_df = pd.DataFrame(
    split_qa_records
)


split_qa_path = os.path.join(

    OUT_DIR,

    "step7_split_integrity_summary.csv"

)


split_qa_df.to_csv(

    split_qa_path,

    index=False

)


# =============================================================================
# 15. FINAL CONFIGURATION FOR NEXT STEP
# =============================================================================

configuration = {

    "training_image_shape":
        list(
            EXPECTED_IMAGE_SHAPE
        ),

    "mask_shape":
        list(
            EXPECTED_MASK_SHAPE
        ),

    "input_channels":
        [
            "B2",
            "B3",
            "B4",
            "B8",
            "B11",
            "B12"
        ],

    "input_values":
        (
            "Sentinel-2 reflectance already "
            "scaled by division by 10000 "
            "during Step 2"
        ),

    "additional_zscore_normalization":
        False,

    "ignore_index":
        IGNORE_INDEX,

    "valid_model_classes":
        CLASS_NAMES,

    "primary_external_benchmark":
        "Wardha_strict_20km",

    "secondary_external_benchmark":
        "Wardha_full",

    "diagnostic_external_benchmark":
        "Wardha_proximal_lt20km",

    "model_training_started":
        False

}


config_path = os.path.join(

    OUT_DIR,

    "step7_pretraining_configuration.json"

)


with open(

    config_path,

    "w",

    encoding="utf-8"

) as f:


    json.dump(

        configuration,

        f,

        indent=2

    )


# =============================================================================
# 16. FINAL OUTPUT
# =============================================================================

print("\n")
print("=" * 90)
print("STEP 7 COMPLETE — NO MODEL HAS BEEN TRAINED")
print("=" * 90)


print(
    "\nExact strict-Wardha class composition:\n"
)


print(

    wardha_class_df[

        wardha_class_df[
            "benchmark"
        ]
        ==
        "Wardha_strict_20km"

    ][
        [
            "class_name",
            "pixel_count",
            "pixel_pct"
        ]
    ].to_string(
        index=False
    )

)


print(
    "\nSpectral QA:\n"
)


print(

    spectral_df.to_string(
        index=False
    )

)


print(
    "\nOutputs to upload:"
)


print(
    split_qa_path
)

print(
    split_class_path
)

print(
    wardha_class_path
)

print(
    spectral_path
)

print(
    config_path
)


print(
    "\nDo NOT start model training until "
    "these outputs are reviewed."
)