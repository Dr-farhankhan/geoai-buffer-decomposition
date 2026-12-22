import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import json
import math

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from rasterio.windows import Window
from rasterio.windows import bounds as window_bounds

from shapely.geometry import box

from tqdm import tqdm


# =============================================================================
# STEP 2
# LOCAL RASTER AUDIT + CORRECTED PATCH EXTRACTION
# =============================================================================

BASE_DIR = PROJECT_DIR

NAGPUR_TIF = os.path.join(
    BASE_DIR,
    "nagpur_s2_stack.tif"
)

WARDHA_TIF = os.path.join(
    BASE_DIR,
    "wardha_ood_stack.tif"
)

OUT_ROOT = os.path.join(
    BASE_DIR,
    "02_patch_extraction"
)

os.makedirs(
    OUT_ROOT,
    exist_ok=True
)


# =============================================================================
# ANALYSIS PARAMETERS
# =============================================================================

# Sentinel-2 output grid = 10 m
EXPECTED_RESOLUTION = 10.0

# 256 pixels x 10 m = 2.56 km
PATCH_SIZE = 256

# At least 95% of patch pixels must have:
#   valid spectral observations AND
#   one of reference classes 1-5.
#
# This avoids the excessively strict old rule that removed a whole patch
# whenever even one invalid label pixel occurred.
MIN_USABLE_FRACTION = 0.95

SPECTRAL_NODATA = -9999

EXPECTED_BANDS = 7

BAND_NAMES = [
    "B2",
    "B3",
    "B4",
    "B8",
    "B11",
    "B12"
]

CLASS_NAMES = {
    0: "Tree_cover",
    1: "Cropland",
    2: "Built_up",
    3: "Open_land",
    4: "Permanent_water"
}

IGNORE_INDEX = 255


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def check_stack(path, site_name):

    print("\n" + "=" * 90)
    print(f"CHECKING INPUT STACK: {site_name}")
    print("=" * 90)

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Missing raster: {path}"
        )

    with rasterio.open(path) as src:

        print(
            "Size:",
            src.width,
            "x",
            src.height
        )

        print(
            "Bands:",
            src.count
        )

        print(
            "CRS:",
            src.crs
        )

        print(
            "Resolution:",
            src.res
        )

        print(
            "Data types:",
            src.dtypes
        )

        print(
            "NoData:",
            src.nodata
        )


        # ---------------------------------------------------------
        # Structural checks
        # ---------------------------------------------------------

        if src.count != EXPECTED_BANDS:

            raise ValueError(
                f"{site_name}: expected 7 bands, "
                f"found {src.count}"
            )


        if src.crs is None:

            raise ValueError(
                f"{site_name}: CRS is missing."
            )


        if not src.crs.is_projected:

            raise ValueError(
                f"{site_name}: CRS must be projected."
            )


        xres = abs(src.res[0])
        yres = abs(src.res[1])


        if not np.isclose(
            xres,
            EXPECTED_RESOLUTION,
            atol=0.01
        ):

            raise ValueError(
                f"{site_name}: unexpected X resolution "
                f"{xres}"
            )


        if not np.isclose(
            yres,
            EXPECTED_RESOLUTION,
            atol=0.01
        ):

            raise ValueError(
                f"{site_name}: unexpected Y resolution "
                f"{yres}"
            )


        patch_width_m = (
            PATCH_SIZE * xres
        )

        patch_height_m = (
            PATCH_SIZE * yres
        )


        print(
            "Patch dimensions:",
            f"{patch_width_m / 1000:.3f} km x",
            f"{patch_height_m / 1000:.3f} km"
        )


        print(
            "Patch area:",
            f"{patch_width_m * patch_height_m / 1e6:.4f} km²"
        )


        return {
            "crs": src.crs,
            "resolution_x": xres,
            "resolution_y": yres,
            "width": src.width,
            "height": src.height
        }


# =============================================================================
# PATCH EXTRACTION FUNCTION
# =============================================================================

def extract_site(
    site_name,
    raster_path,
    output_name
):


    site_dir = os.path.join(
        OUT_ROOT,
        output_name
    )

    image_dir = os.path.join(
        site_dir,
        "images"
    )

    mask_dir = os.path.join(
        site_dir,
        "masks"
    )


    os.makedirs(
        image_dir,
        exist_ok=True
    )

    os.makedirs(
        mask_dir,
        exist_ok=True
    )


    records = []

    rejection_records = []


    with rasterio.open(
        raster_path
    ) as src:


        transform = src.transform
        crs = src.crs

        width = src.width
        height = src.height


        # ---------------------------------------------------------
        # Only full non-overlapping patches
        # ---------------------------------------------------------

        n_cols = width // PATCH_SIZE
        n_rows = height // PATCH_SIZE


        total_candidate_patches = (
            n_cols * n_rows
        )


        print("\n" + "=" * 90)

        print(
            f"{site_name} PATCH EXTRACTION"
        )

        print("=" * 90)


        print(
            "Candidate full patches:",
            total_candidate_patches
        )


        patch_id = 0

        accepted_count = 0

        rejected_count = 0


        for row_index in tqdm(
            range(n_rows),
            desc=f"{site_name} rows"
        ):


            for col_index in range(
                n_cols
            ):


                # -------------------------------------------------
                # Define exact raster window
                # -------------------------------------------------

                x_offset = (
                    col_index
                    * PATCH_SIZE
                )

                y_offset = (
                    row_index
                    * PATCH_SIZE
                )


                window = Window(
                    x_offset,
                    y_offset,
                    PATCH_SIZE,
                    PATCH_SIZE
                )


                data = src.read(
                    window=window
                )


                # -------------------------------------------------
                # Separate spectral bands / reference label
                # -------------------------------------------------

                spectral = data[
                    0:6,
                    :,
                    :
                ].astype(
                    np.float32
                )


                reference_raw = data[
                    6,
                    :,
                    :
                ].astype(
                    np.int16
                )


                # -------------------------------------------------
                # Determine valid spectral pixels
                # -------------------------------------------------

                spectral_valid = np.all(
                    np.isfinite(
                        spectral
                    ),
                    axis=0
                )


                spectral_valid &= np.all(
                    spectral != SPECTRAL_NODATA,
                    axis=0
                )


                # -------------------------------------------------
                # Valid reference classes = 1...5
                # -------------------------------------------------

                reference_valid = (
                    (reference_raw >= 1)
                    &
                    (reference_raw <= 5)
                )


                # -------------------------------------------------
                # Pixel usable only when BOTH spectral + label valid
                # -------------------------------------------------

                usable = (
                    spectral_valid
                    &
                    reference_valid
                )


                usable_pixels = int(
                    usable.sum()
                )


                total_pixels = (
                    PATCH_SIZE
                    * PATCH_SIZE
                )


                usable_fraction = (
                    usable_pixels
                    / total_pixels
                )


                # -------------------------------------------------
                # Reject insufficiently supported patches
                # -------------------------------------------------

                if (
                    usable_fraction
                    < MIN_USABLE_FRACTION
                ):


                    rejection_records.append({

                        "row_index":
                            row_index,

                        "col_index":
                            col_index,

                        "usable_fraction":
                            usable_fraction,

                        "reason":
                            "usable_fraction_below_threshold"
                    })


                    rejected_count += 1

                    continue


                # -------------------------------------------------
                # Convert spectral data to reflectance
                # -------------------------------------------------

                spectral_scaled = (
                    spectral
                    / 10000.0
                )


                # Invalid spectral pixels -> NaN for statistics only
                spectral_stats = (
                    spectral_scaled.copy()
                )


                spectral_stats[
                    :,
                    ~usable
                ] = np.nan


                # -------------------------------------------------
                # Prepare ML mask
                #
                # WorldCover:
                #   1-5
                #
                # ML:
                #   0-4
                #
                # invalid:
                #   255
                # -------------------------------------------------

                ml_mask = np.full(
                    reference_raw.shape,
                    IGNORE_INDEX,
                    dtype=np.uint8
                )


                for original_class in range(
                    1,
                    6
                ):

                    ml_mask[
                        usable
                        &
                        (
                            reference_raw
                            == original_class
                        )
                    ] = (
                        original_class
                        - 1
                    )


                # -------------------------------------------------
                # Spectral indices
                # -------------------------------------------------

                # Band positions:
                #
                # 0 = B2
                # 1 = B3
                # 2 = B4
                # 3 = B8
                # 4 = B11
                # 5 = B12

                red = spectral_stats[
                    2
                ]

                nir = spectral_stats[
                    3
                ]

                swir1 = spectral_stats[
                    4
                ]


                # NDVI
                ndvi = (
                    nir - red
                ) / (
                    nir
                    + red
                    + 1e-8
                )


                # NDBI
                ndbi = (
                    swir1 - nir
                ) / (
                    swir1
                    + nir
                    + 1e-8
                )


                mean_ndvi = float(
                    np.nanmean(
                        ndvi
                    )
                )


                std_ndvi = float(
                    np.nanstd(
                        ndvi
                    )
                )


                mean_ndbi = float(
                    np.nanmean(
                        ndbi
                    )
                )


                std_ndbi = float(
                    np.nanstd(
                        ndbi
                    )
                )


                # -------------------------------------------------
                # Mean spectral values
                # -------------------------------------------------

                mean_bands = {}

                std_bands = {}


                for band_position, band_name in enumerate(
                    BAND_NAMES
                ):


                    mean_bands[
                        f"mean_{band_name}"
                    ] = float(
                        np.nanmean(
                            spectral_stats[
                                band_position
                            ]
                        )
                    )


                    std_bands[
                        f"std_{band_name}"
                    ] = float(
                        np.nanstd(
                            spectral_stats[
                                band_position
                            ]
                        )
                    )


                # -------------------------------------------------
                # Class composition
                # -------------------------------------------------

                valid_labels = (
                    reference_raw[
                        usable
                    ]
                )


                class_fraction = {}


                for original_class in range(
                    1,
                    6
                ):


                    class_fraction[
                        f"pct_class_{original_class}"
                    ] = float(

                        np.mean(
                            valid_labels
                            == original_class
                        )

                    )


                # -------------------------------------------------
                # Dominant class
                # -------------------------------------------------

                class_counts = np.array([

                    np.sum(
                        valid_labels
                        == c
                    )

                    for c in range(
                        1,
                        6
                    )

                ])


                dominant_original_class = (
                    int(
                        np.argmax(
                            class_counts
                        )
                    )
                    + 1
                )


                dominant_ml_class = (
                    dominant_original_class
                    - 1
                )


                # -------------------------------------------------
                # Shannon class entropy
                #
                # 0 = nearly one class
                # higher = heterogeneous patch
                # -------------------------------------------------

                proportions = (
                    class_counts
                    / class_counts.sum()
                )


                nonzero_p = proportions[
                    proportions > 0
                ]


                class_entropy = float(

                    -np.sum(
                        nonzero_p
                        * np.log(
                            nonzero_p
                        )
                    )

                )


                # Normalized entropy 0-1
                normalized_entropy = float(

                    class_entropy
                    / np.log(5)

                )


                # -------------------------------------------------
                # TRUE PATCH POLYGON FOOTPRINT
                # -------------------------------------------------

                left, bottom, right, top = (
                    window_bounds(
                        window,
                        transform
                    )
                )


                patch_polygon = box(
                    left,
                    bottom,
                    right,
                    top
                )


                centroid = (
                    patch_polygon.centroid
                )


                patch_area_m2 = float(
                    patch_polygon.area
                )


                # -------------------------------------------------
                # Save image / mask
                # -------------------------------------------------

                image_filename = (
                    f"{site_name.lower()}_"
                    f"patch_{patch_id:05d}_img.npy"
                )


                mask_filename = (
                    f"{site_name.lower()}_"
                    f"patch_{patch_id:05d}_mask.npy"
                )


                np.save(
                    os.path.join(
                        image_dir,
                        image_filename
                    ),
                    spectral_scaled.astype(
                        np.float32
                    )
                )


                np.save(
                    os.path.join(
                        mask_dir,
                        mask_filename
                    ),
                    ml_mask
                )


                # -------------------------------------------------
                # Metadata record
                # -------------------------------------------------

                record = {

                    "site":
                        site_name,

                    "patch_id":
                        patch_id,

                    "row_index":
                        row_index,

                    "col_index":
                        col_index,

                    "image_file":
                        image_filename,

                    "mask_file":
                        mask_filename,

                    "center_x":
                        float(
                            centroid.x
                        ),

                    "center_y":
                        float(
                            centroid.y
                        ),

                    "left":
                        float(left),

                    "bottom":
                        float(bottom),

                    "right":
                        float(right),

                    "top":
                        float(top),

                    "patch_area_m2":
                        patch_area_m2,

                    "patch_area_km2":
                        patch_area_m2
                        / 1e6,

                    "usable_pixels":
                        usable_pixels,

                    "total_pixels":
                        total_pixels,

                    "usable_fraction":
                        usable_fraction,

                    "ignored_fraction":
                        1.0
                        - usable_fraction,

                    "mean_ndvi":
                        mean_ndvi,

                    "std_ndvi":
                        std_ndvi,

                    "mean_ndbi":
                        mean_ndbi,

                    "std_ndbi":
                        std_ndbi,

                    "dominant_reference_class":
                        dominant_original_class,

                    "dominant_ml_class":
                        dominant_ml_class,

                    "normalized_class_entropy":
                        normalized_entropy,

                    "geometry":
                        patch_polygon
                }


                record.update(
                    class_fraction
                )


                record.update(
                    mean_bands
                )


                record.update(
                    std_bands
                )


                records.append(
                    record
                )


                patch_id += 1

                accepted_count += 1


        # ---------------------------------------------------------
        # Build GeoDataFrame
        # ---------------------------------------------------------

        gdf = gpd.GeoDataFrame(

            records,

            geometry="geometry",

            crs=crs
        )


        # ---------------------------------------------------------
        # Save GeoPackage
        # ---------------------------------------------------------

        gpkg_path = os.path.join(

            site_dir,

            f"{output_name}_patch_metadata.gpkg"
        )


        gdf.to_file(
            gpkg_path,
            layer="patches",
            driver="GPKG"
        )


        # ---------------------------------------------------------
        # Save CSV without geometry
        # ---------------------------------------------------------

        csv_path = os.path.join(

            site_dir,

            f"{output_name}_patch_metadata.csv"
        )


        csv_df = pd.DataFrame(
            gdf.drop(
                columns="geometry"
            )
        )


        csv_df.to_csv(
            csv_path,
            index=False
        )


        # ---------------------------------------------------------
        # Rejection table
        # ---------------------------------------------------------

        rejected_path = os.path.join(

            site_dir,

            f"{output_name}_rejected_patches.csv"
        )


        pd.DataFrame(
            rejection_records
        ).to_csv(
            rejected_path,
            index=False
        )


        # ---------------------------------------------------------
        # Summary
        # ---------------------------------------------------------

        summary = {

            "site":
                site_name,

            "source_raster":
                raster_path,

            "crs":
                str(crs),

            "patch_size_pixels":
                PATCH_SIZE,

            "patch_size_m":
                PATCH_SIZE
                * abs(
                    src.res[0]
                ),

            "candidate_full_patches":
                total_candidate_patches,

            "accepted_patches":
                accepted_count,

            "rejected_patches":
                rejected_count,

            "minimum_usable_fraction":
                MIN_USABLE_FRACTION,

            "ignore_index":
                IGNORE_INDEX
        }


        summary_path = os.path.join(

            site_dir,

            f"{output_name}_summary.json"
        )


        with open(
            summary_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                summary,
                f,
                indent=2
            )


        print("\n")
        print("-" * 80)

        print(
            f"{site_name} COMPLETE"
        )

        print("-" * 80)

        print(
            "Candidate patches:",
            total_candidate_patches
        )

        print(
            "Accepted patches:",
            accepted_count
        )

        print(
            "Rejected patches:",
            rejected_count
        )

        print(
            "Acceptance rate:",
            round(
                100
                * accepted_count
                / total_candidate_patches,
                2
            ),
            "%"
        )

        print(
            "Metadata:",
            gpkg_path
        )


        return gdf, summary


# =============================================================================
# 1. VERIFY BOTH INPUT STACKS
# =============================================================================

nagpur_info = check_stack(
    NAGPUR_TIF,
    "Nagpur"
)

wardha_info = check_stack(
    WARDHA_TIF,
    "Wardha"
)


# =============================================================================
# 2. CROSS-SITE COMPATIBILITY CHECK
# =============================================================================

if (
    str(
        nagpur_info["crs"]
    )
    !=
    str(
        wardha_info["crs"]
    )
):

    raise ValueError(
        "Nagpur and Wardha CRS do not match."
    )


if not np.isclose(
    nagpur_info["resolution_x"],
    wardha_info["resolution_x"],
    atol=0.01
):

    raise ValueError(
        "Nagpur and Wardha X resolution differs."
    )


if not np.isclose(
    nagpur_info["resolution_y"],
    wardha_info["resolution_y"],
    atol=0.01
):

    raise ValueError(
        "Nagpur and Wardha Y resolution differs."
    )


print("\n")
print("=" * 90)
print("INPUT STACK COMPATIBILITY: PASS")
print("=" * 90)


# =============================================================================
# 3. EXTRACT NAGPUR PATCHES
# =============================================================================

nagpur_gdf, nagpur_summary = extract_site(

    site_name="Nagpur",

    raster_path=NAGPUR_TIF,

    output_name="nagpur"
)


# =============================================================================
# 4. EXTRACT WARDHA PATCHES
# =============================================================================

wardha_gdf, wardha_summary = extract_site(

    site_name="Wardha",

    raster_path=WARDHA_TIF,

    output_name="wardha"
)


# =============================================================================
# 5. FINAL CROSS-SITE SUMMARY
# =============================================================================

summary_table = pd.DataFrame([

    nagpur_summary,

    wardha_summary

])


summary_csv = os.path.join(

    OUT_ROOT,

    "step2_patch_extraction_summary.csv"
)


summary_table.to_csv(
    summary_csv,
    index=False
)


print("\n")
print("=" * 90)
print("STEP 2 COMPLETE")
print("=" * 90)

print(
    summary_table[
        [
            "site",
            "candidate_full_patches",
            "accepted_patches",
            "rejected_patches",
            "minimum_usable_fraction"
        ]
    ].to_string(
        index=False
    )
)

print("\nSummary saved to:")

print(
    summary_csv
)