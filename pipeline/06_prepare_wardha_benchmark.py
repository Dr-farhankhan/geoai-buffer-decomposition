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
# STEP 6
# PREPARE AND FREEZE THE EXTERNAL WARDHA BENCHMARK
# =============================================================================
#
# PURPOSE
#
# Create:
#
#   1. Full Wardha geographic benchmark
#
#   2. Strict Wardha OOD benchmark:
#
#      Wardha patch edge must be >= 20 km from the complete
#      accepted Nagpur patch footprint.
#
#
# IMPORTANT
#
# No model outputs are accessed.
#
# No Nagpur split is modified.
#
# dcrit remains locked at 20 km.
#
# =============================================================================


# =============================================================================
# 1. PATHS
# =============================================================================

BASE_DIR = PROJECT_DIR


NAGPUR_DIR = os.path.join(
    BASE_DIR,
    "02_patch_extraction",
    "nagpur"
)


WARDHA_DIR = os.path.join(
    BASE_DIR,
    "02_patch_extraction",
    "wardha"
)


NAGPUR_METADATA = os.path.join(
    NAGPUR_DIR,
    "nagpur_patch_metadata.csv"
)


WARDHA_METADATA = os.path.join(
    WARDHA_DIR,
    "wardha_patch_metadata.csv"
)


WARDHA_IMAGE_DIR = os.path.join(
    WARDHA_DIR,
    "images"
)


WARDHA_MASK_DIR = os.path.join(
    WARDHA_DIR,
    "masks"
)


OUT_DIR = os.path.join(
    BASE_DIR,
    "06_wardha_benchmark"
)


os.makedirs(
    OUT_DIR,
    exist_ok=True
)


# =============================================================================
# 2. PARAMETERS
# =============================================================================

DCRIT_KM = 20.0

DCRIT_M = (
    DCRIT_KM
    * 1000.0
)


EXPECTED_CRS = "EPSG:32644"


CLASS_COLUMNS = [

    "pct_class_1",
    "pct_class_2",
    "pct_class_3",
    "pct_class_4",
    "pct_class_5"

]


CLASS_NAMES = {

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


# =============================================================================
# 3. LOAD METADATA
# =============================================================================

if not os.path.exists(
    NAGPUR_METADATA
):

    raise FileNotFoundError(
        f"Nagpur metadata missing:\n"
        f"{NAGPUR_METADATA}"
    )


if not os.path.exists(
    WARDHA_METADATA
):

    raise FileNotFoundError(
        f"Wardha metadata missing:\n"
        f"{WARDHA_METADATA}"
    )


nagpur = pd.read_csv(
    NAGPUR_METADATA
)


wardha = pd.read_csv(
    WARDHA_METADATA
)


print("=" * 90)
print("STEP 6 — WARDHA EXTERNAL BENCHMARK")
print("=" * 90)


print(
    "\nNagpur accepted patches:",
    len(nagpur)
)


print(
    "Wardha accepted patches:",
    len(wardha)
)


# =============================================================================
# 4. RECONSTRUCT TRUE PATCH POLYGONS
# =============================================================================

nagpur_geometry = [

    box(
        row.left,
        row.bottom,
        row.right,
        row.top
    )

    for row
    in nagpur.itertuples()

]


wardha_geometry = [

    box(
        row.left,
        row.bottom,
        row.right,
        row.top
    )

    for row
    in wardha.itertuples()

]


nagpur_gdf = gpd.GeoDataFrame(

    nagpur.copy(),

    geometry=nagpur_geometry,

    crs=EXPECTED_CRS
)


wardha_gdf = gpd.GeoDataFrame(

    wardha.copy(),

    geometry=wardha_geometry,

    crs=EXPECTED_CRS
)


# =============================================================================
# 5. VERIFY WARDHA IMAGE/MASK FILES
# =============================================================================

wardha_gdf[
    "image_path"
] = wardha_gdf[
    "image_file"
].apply(

    lambda x:
        os.path.join(
            WARDHA_IMAGE_DIR,
            x
        )

)


wardha_gdf[
    "mask_path"
] = wardha_gdf[
    "mask_file"
].apply(

    lambda x:
        os.path.join(
            WARDHA_MASK_DIR,
            x
        )

)


missing_images = [

    p

    for p in wardha_gdf[
        "image_path"
    ]

    if not os.path.exists(p)

]


missing_masks = [

    p

    for p in wardha_gdf[
        "mask_path"
    ]

    if not os.path.exists(p)

]


if missing_images:

    raise FileNotFoundError(

        f"{len(missing_images)} "
        f"Wardha image files missing."

    )


if missing_masks:

    raise FileNotFoundError(

        f"{len(missing_masks)} "
        f"Wardha mask files missing."

    )


print(
    "\nAll Wardha image/mask files found."
)


# =============================================================================
# 6. BUILD NAGPUR SOURCE-DOMAIN UNION
# =============================================================================
#
# This deliberately uses ALL accepted Nagpur patches,
# rather than one particular experiment's training subset.
#
# Therefore the strict Wardha benchmark is separated from
# every patch that could possibly enter any Nagpur model.
# =============================================================================

print(
    "\nBuilding Nagpur source-domain footprint..."
)


nagpur_union = unary_union(

    nagpur_gdf.geometry.tolist()

)


# =============================================================================
# 7. CALCULATE TRUE EDGE-TO-EDGE DISTANCE
# =============================================================================

print(
    "Calculating Wardha-to-Nagpur "
    "edge distances..."
)


distances_m = np.array([

    geom.distance(
        nagpur_union
    )

    for geom
    in wardha_gdf.geometry

])


wardha_gdf[
    "distance_to_nagpur_m"
] = distances_m


wardha_gdf[
    "distance_to_nagpur_km"
] = (

    distances_m
    /
    1000.0

)


# =============================================================================
# 8. ASSIGN BENCHMARK STATUS
# =============================================================================

wardha_gdf[
    "strict_ood"
] = (

    wardha_gdf[
        "distance_to_nagpur_m"
    ]

    >=

    DCRIT_M

)


wardha_gdf[
    "benchmark_zone"
] = np.where(

    wardha_gdf[
        "strict_ood"
    ],

    "strict_ood",

    "proximal_wardha"

)


full_wardha = wardha_gdf.copy()


strict_wardha = wardha_gdf[

    wardha_gdf[
        "strict_ood"
    ]

].copy()


proximal_wardha = wardha_gdf[

    ~wardha_gdf[
        "strict_ood"
    ]

].copy()


# =============================================================================
# 9. BASIC DISTANCE QA
# =============================================================================

print("\n")
print("=" * 90)
print("WARDHA DISTANCE QA")
print("=" * 90)


print(
    "\nFull Wardha patches:",
    len(
        full_wardha
    )
)


print(
    "Strict >=20 km Wardha patches:",
    len(
        strict_wardha
    )
)


print(
    "Wardha patches <20 km:",
    len(
        proximal_wardha
    )
)


print(
    "\nStrict benchmark fraction (%):",
    round(
        100.0
        *
        len(
            strict_wardha
        )
        /
        len(
            full_wardha
        ),
        2
    )
)


print(
    "\nWardha distance range (km):",
    round(
        wardha_gdf[
            "distance_to_nagpur_km"
        ].min(),
        3
    ),
    "to",
    round(
        wardha_gdf[
            "distance_to_nagpur_km"
        ].max(),
        3
    )
)


if len(
    strict_wardha
) > 0:

    print(
        "Strict benchmark minimum distance (km):",
        round(
            strict_wardha[
                "distance_to_nagpur_km"
            ].min(),
            3
        )
    )


# =============================================================================
# 10. PIXEL-WEIGHTED CLASS COMPOSITION
# =============================================================================

def class_composition(
    df,
    benchmark_name
):


    if len(df) == 0:

        return []


    usable_pixels = df[
        "usable_pixels"
    ].to_numpy(
        dtype=np.float64
    )


    total_usable_pixels = (
        usable_pixels.sum()
    )


    records = []


    for column in CLASS_COLUMNS:


        estimated_pixels = (

            df[
                column
            ].to_numpy(
                dtype=np.float64
            )

            *

            usable_pixels

        )


        fraction = (

            estimated_pixels.sum()

            /

            total_usable_pixels

        )


        records.append({

            "benchmark":
                benchmark_name,

            "class":
                CLASS_NAMES[
                    column
                ],

            "pixel_fraction":
                float(
                    fraction
                ),

            "pixel_pct":
                float(
                    fraction
                    *
                    100.0
                )

        })


    return records


class_records = []


class_records.extend(

    class_composition(

        full_wardha,

        "Wardha_full"

    )

)


class_records.extend(

    class_composition(

        strict_wardha,

        "Wardha_strict_20km"

    )

)


class_records.extend(

    class_composition(

        proximal_wardha,

        "Wardha_proximal_lt20km"

    )

)


class_df = pd.DataFrame(
    class_records
)


# =============================================================================
# 11. SUMMARY TABLE
# =============================================================================

summary_records = []


for benchmark_name, subset in [

    (
        "Wardha_full",
        full_wardha
    ),

    (
        "Wardha_strict_20km",
        strict_wardha
    ),

    (
        "Wardha_proximal_lt20km",
        proximal_wardha
    )

]:


    if len(subset) == 0:


        summary_records.append({

            "benchmark":
                benchmark_name,

            "n_patches":
                0,

            "min_distance_km":
                np.nan,

            "median_distance_km":
                np.nan,

            "mean_distance_km":
                np.nan,

            "max_distance_km":
                np.nan

        })


    else:


        values = subset[
            "distance_to_nagpur_km"
        ]


        summary_records.append({

            "benchmark":
                benchmark_name,

            "n_patches":
                len(
                    subset
                ),

            "min_distance_km":
                float(
                    values.min()
                ),

            "median_distance_km":
                float(
                    values.median()
                ),

            "mean_distance_km":
                float(
                    values.mean()
                ),

            "max_distance_km":
                float(
                    values.max()
                )

        })


summary_df = pd.DataFrame(
    summary_records
)


# =============================================================================
# 12. CHECK CLASS PRESENCE
# =============================================================================

strict_class_support = class_df[

    class_df[
        "benchmark"
    ]
    ==
    "Wardha_strict_20km"

].copy()


if len(strict_wardha) > 0:


    print(
        "\nStrict Wardha class composition:"
    )


    print(

        strict_class_support[
            [
                "class",
                "pixel_pct"
            ]
        ].to_string(
            index=False
        )

    )


    missing_classes = strict_class_support[

        strict_class_support[
            "pixel_fraction"
        ]
        <=
        0

    ]


    if len(
        missing_classes
    ) > 0:


        print(
            "\nWARNING:"
        )


        print(
            "At least one class is absent "
            "from the strict benchmark."
        )


# =============================================================================
# 13. SAVE MANIFESTS
# =============================================================================

manifest_columns = [

    "patch_id",

    "image_path",
    "mask_path",

    "center_x",
    "center_y",

    "left",
    "bottom",
    "right",
    "top",

    "usable_pixels",
    "usable_fraction",

    "distance_to_nagpur_km",

    "strict_ood",
    "benchmark_zone"

]


full_manifest_path = os.path.join(

    OUT_DIR,

    "step6_wardha_full_manifest.csv"

)


strict_manifest_path = os.path.join(

    OUT_DIR,

    "step6_wardha_strict20km_manifest.csv"

)


proximal_manifest_path = os.path.join(

    OUT_DIR,

    "step6_wardha_proximal_manifest.csv"

)


full_wardha[
    manifest_columns
].to_csv(

    full_manifest_path,

    index=False
)


strict_wardha[
    manifest_columns
].to_csv(

    strict_manifest_path,

    index=False
)


proximal_wardha[
    manifest_columns
].to_csv(

    proximal_manifest_path,

    index=False
)


# =============================================================================
# 14. SAVE QA TABLES
# =============================================================================

summary_path = os.path.join(

    OUT_DIR,

    "step6_wardha_benchmark_summary.csv"

)


class_path = os.path.join(

    OUT_DIR,

    "step6_wardha_class_composition.csv"

)


summary_df.to_csv(

    summary_path,

    index=False
)


class_df.to_csv(

    class_path,

    index=False
)


# =============================================================================
# 15. DISTANCE DISTRIBUTION FIGURE
# =============================================================================

fig, ax = plt.subplots(

    figsize=(
        8,
        5
    )

)


ax.hist(

    wardha_gdf[
        "distance_to_nagpur_km"
    ],

    bins=30

)


ax.axvline(

    DCRIT_KM,

    linestyle="--",

    label=(
        f"dcrit = "
        f"{DCRIT_KM:.1f} km"
    )

)


ax.set_xlabel(
    "Wardha patch edge distance "
    "from Nagpur source domain (km)"
)


ax.set_ylabel(
    "Number of Wardha patches"
)


ax.set_title(
    "Spatial independence of the "
    "Wardha external benchmark"
)


ax.legend()


plt.tight_layout()


distance_figure = os.path.join(

    OUT_DIR,

    "Figure_step6_wardha_distance_distribution.png"

)


plt.savefig(

    distance_figure,

    dpi=300,

    bbox_inches="tight"

)


plt.close()


# =============================================================================
# 16. SPATIAL MAP
# =============================================================================

fig, ax = plt.subplots(

    figsize=(
        10,
        8
    )

)


nagpur_gdf.plot(

    ax=ax,

    facecolor="none",

    edgecolor="0.7",

    linewidth=0.2,

    label="Nagpur source patches"

)


if len(
    proximal_wardha
) > 0:


    proximal_wardha.plot(

        ax=ax,

        linewidth=0.2,

        label="Wardha <20 km"

    )


if len(
    strict_wardha
) > 0:


    strict_wardha.plot(

        ax=ax,

        linewidth=0.2,

        label="Wardha strict OOD >=20 km"

    )


ax.set_title(
    "Nagpur source domain and "
    "Wardha external benchmark"
)


ax.set_xlabel(
    "UTM Easting (m)"
)


ax.set_ylabel(
    "UTM Northing (m)"
)


ax.legend()


plt.tight_layout()


map_figure = os.path.join(

    OUT_DIR,

    "Figure_step6_wardha_spatial_independence.png"

)


plt.savefig(

    map_figure,

    dpi=300,

    bbox_inches="tight"

)


plt.close()


# =============================================================================
# 17. SAVE CONFIGURATION
# =============================================================================

configuration = {

    "dcrit_km":
        DCRIT_KM,

    "source_domain":
        "Nagpur",

    "external_domain":
        "Wardha",

    "source_geometry":
        (
            "union of all accepted "
            "Nagpur patch footprints"
        ),

    "strict_ood_definition":
        (
            "Wardha patch edge distance "
            "from Nagpur source geometry "
            ">= 20 km"
        ),

    "model_outputs_used":
        False,

    "performance_used_for_selection":
        False

}


configuration_path = os.path.join(

    OUT_DIR,

    "step6_configuration.json"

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
# 18. FINAL OUTPUT
# =============================================================================

print("\n")
print("=" * 90)
print("STEP 6 COMPLETE")
print("=" * 90)


print(
    "\nBenchmark summary:\n"
)


print(

    summary_df.to_string(
        index=False
    )

)


print(
    "\nFiles to upload for verification:"
)


print(
    summary_path
)

print(
    class_path
)

print(
    distance_figure
)

print(
    map_figure
)

print(
    configuration_path
)


print(
    "\nDo NOT train models yet."
)