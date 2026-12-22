import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import json
import warnings

import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree
from scipy.optimize import curve_fit


# =============================================================================
# STEP 3
# ROBUST SPATIAL-DEPENDENCE / SEMIVARIOGRAM ANALYSIS
# =============================================================================
#
# PURPOSE
#
# Estimate the spatial dependence scale of the SOURCE DOMAIN (Nagpur)
# without using Wardha in any way.
#
# Variables:
#   NDVI
#   NDBI
#   B8  (NIR)
#   B11 (SWIR-1)
#
# Procedure:
#   1. Randomly sample valid native 10-m pixels from Nagpur.
#   2. Remove broad second-order spatial trend.
#   3. Estimate empirical semivariograms using spatial pixel pairs.
#   4. Fit spherical, exponential and Gaussian models.
#   5. Repeat over multiple independent subsamples.
#   6. Quantify uncertainty of the effective spatial range.
#
# IMPORTANT:
#   This script DOES NOT select the final d_crit.
#   That decision will be made in Step 4 after inspecting the outputs.
# =============================================================================


# =============================================================================
# 1. PATHS
# =============================================================================

BASE_DIR = PROJECT_DIR

NAGPUR_TIF = os.path.join(
    BASE_DIR,
    "nagpur_s2_stack.tif"
)

OUT_DIR = os.path.join(
    BASE_DIR,
    "03_spatial_dependence"
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)


# =============================================================================
# 2. PARAMETERS
# =============================================================================

RANDOM_SEED = 42


# Number of valid Nagpur native pixels retained in the master sampling pool.
POOL_SIZE = 12000


# Number of pixels used per independent variogram replicate.
SUBSAMPLE_SIZE = 2500


# Number of independent spatial subsamples.
N_REPLICATES = 10


# Maximum spatial lag examined.
#
# The old workflow used only 10 km.
# We now use 30 km so we can detect whether the empirical variogram
# actually approaches a sill at longer distance.
MAX_LAG_M = 30000.0


# Number of lag bins.
N_LAGS = 30


# Maximum number of pixel pairs retained PER LAG BIN.
#
# This prevents very large pair sets from dominating memory/runtime
# while retaining strong statistical support at each distance.
MAX_PAIRS_PER_BIN = 50000


# Minimum number of pairs required for one empirical lag bin.
MIN_PAIRS_PER_BIN = 50


# Variables to evaluate.
VARIABLES = [
    "NDVI",
    "NDBI",
    "B8",
    "B11"
]


# Candidate theoretical semivariogram models.
MODELS = [
    "spherical",
    "exponential",
    "gaussian"
]


# =============================================================================
# 3. CHECK SOURCE RASTER
# =============================================================================

if not os.path.exists(NAGPUR_TIF):

    raise FileNotFoundError(
        f"Nagpur raster not found:\n{NAGPUR_TIF}"
    )


with rasterio.open(NAGPUR_TIF) as src:

    print("=" * 90)
    print("STEP 3 — NAGPUR SOURCE RASTER")
    print("=" * 90)

    print("Raster:")
    print(NAGPUR_TIF)

    print("\nBands:", src.count)
    print("CRS:", src.crs)
    print("Resolution:", src.res)
    print("Dimensions:", src.width, "x", src.height)

    if src.count != 7:

        raise ValueError(
            "Expected 7-band Nagpur stack."
        )

    if src.crs is None:

        raise ValueError(
            "Nagpur CRS is missing."
        )

    if not src.crs.is_projected:

        raise ValueError(
            "Nagpur raster must use a projected CRS."
        )


# =============================================================================
# 4. RANDOMLY SAMPLE VALID NATIVE PIXELS
# =============================================================================

def sample_valid_pixel_pool(
    raster_path,
    target_n,
    random_seed
):

    rng = np.random.default_rng(
        random_seed
    )

    records = []

    seen_pixel_ids = set()


    with rasterio.open(
        raster_path
    ) as src:


        width = src.width
        height = src.height
        transform = src.transform


        print("\nSampling valid native pixels...")


        iteration = 0


        while len(records) < target_n:


            iteration += 1


            if iteration > 100:

                raise RuntimeError(
                    "Unable to collect sufficient valid pixels."
                )


            remaining = (
                target_n
                - len(records)
            )


            # Draw substantially more candidates than required.
            n_draw = max(
                remaining * 4,
                20000
            )


            rows = rng.integers(
                0,
                height,
                size=n_draw
            )


            cols = rng.integers(
                0,
                width,
                size=n_draw
            )


            pixel_ids = (
                rows.astype(np.int64)
                * width
                + cols.astype(np.int64)
            )


            # Remove duplicates within this draw.
            _, unique_idx = np.unique(
                pixel_ids,
                return_index=True
            )


            rows = rows[
                unique_idx
            ]

            cols = cols[
                unique_idx
            ]

            pixel_ids = pixel_ids[
                unique_idx
            ]


            # Convert pixel coordinates to UTM coordinates.
            xs, ys = rasterio.transform.xy(
                transform,
                rows,
                cols,
                offset="center"
            )


            coordinates = list(
                zip(
                    xs,
                    ys
                )
            )


            # Read:
            #
            # band 3 = B4
            # band 4 = B8
            # band 5 = B11
            # band 7 = label

            sampled = np.array(
                list(
                    src.sample(
                        coordinates,
                        indexes=[
                            3,
                            4,
                            5,
                            7
                        ]
                    )
                )
            )


            if sampled.size == 0:

                continue


            b4 = sampled[:, 0].astype(
                np.float64
            )

            b8 = sampled[:, 1].astype(
                np.float64
            )

            b11 = sampled[:, 2].astype(
                np.float64
            )

            label = sampled[:, 3].astype(
                np.int16
            )


            # Valid pixels:
            #
            # - reference class 1-5
            # - no spectral -9999
            # - finite spectral values

            valid = (
                (label >= 1)
                &
                (label <= 5)
                &
                (b4 != -9999)
                &
                (b8 != -9999)
                &
                (b11 != -9999)
                &
                np.isfinite(b4)
                &
                np.isfinite(b8)
                &
                np.isfinite(b11)
            )


            valid_positions = np.where(
                valid
            )[0]


            for i in valid_positions:


                pid = int(
                    pixel_ids[i]
                )


                if pid in seen_pixel_ids:

                    continue


                seen_pixel_ids.add(
                    pid
                )


                red = (
                    b4[i]
                    / 10000.0
                )

                nir = (
                    b8[i]
                    / 10000.0
                )

                swir1 = (
                    b11[i]
                    / 10000.0
                )


                ndvi = (
                    nir - red
                ) / (
                    nir
                    + red
                    + 1e-8
                )


                ndbi = (
                    swir1 - nir
                ) / (
                    swir1
                    + nir
                    + 1e-8
                )


                if not (
                    np.isfinite(ndvi)
                    and
                    np.isfinite(ndbi)
                ):

                    continue


                # Extreme index values usually indicate numerical
                # instability around near-zero denominators.
                if (
                    abs(ndvi) > 1.2
                    or
                    abs(ndbi) > 1.2
                ):

                    continue


                records.append({

                    "pixel_id":
                        pid,

                    "row":
                        int(rows[i]),

                    "col":
                        int(cols[i]),

                    "x":
                        float(xs[i]),

                    "y":
                        float(ys[i]),

                    "label":
                        int(label[i]),

                    "B4":
                        red,

                    "B8":
                        nir,

                    "B11":
                        swir1,

                    "NDVI":
                        float(ndvi),

                    "NDBI":
                        float(ndbi)

                })


                if len(records) >= target_n:

                    break


            print(
                f"\rValid sampled pixels: "
                f"{len(records):,}/{target_n:,}",
                end=""
            )


    print("\nPixel sampling complete.")


    df = pd.DataFrame(
        records
    )


    return df


pool = sample_valid_pixel_pool(

    raster_path=NAGPUR_TIF,

    target_n=POOL_SIZE,

    random_seed=RANDOM_SEED
)


# =============================================================================
# 5. REMOVE BROAD SPATIAL TREND
# =============================================================================
#
# A district-scale spectral gradient is not the same thing as short-range
# spatial dependence.
#
# We therefore fit a second-order polynomial trend:
#
# z = b0 + b1*x + b2*y + b3*x² + b4*y² + b5*x*y
#
# and use the residuals for semivariogram modelling.
#
# Original values are retained in the output CSV.
# =============================================================================

def detrend_spatial_variable(
    x,
    y,
    z
):


    x = np.asarray(
        x,
        dtype=np.float64
    )

    y = np.asarray(
        y,
        dtype=np.float64
    )

    z = np.asarray(
        z,
        dtype=np.float64
    )


    # Standardize coordinates for numerical stability.
    xn = (
        x - np.mean(x)
    ) / np.std(x)


    yn = (
        y - np.mean(y)
    ) / np.std(y)


    design = np.column_stack([

        np.ones_like(xn),

        xn,

        yn,

        xn ** 2,

        yn ** 2,

        xn * yn

    ])


    coefficients, _, _, _ = np.linalg.lstsq(

        design,

        z,

        rcond=None
    )


    fitted = (
        design
        @ coefficients
    )


    residual = (
        z
        - fitted
    )


    return (
        residual,
        fitted,
        coefficients
    )


trend_info = {}


for variable in VARIABLES:


    residual, fitted, coefficients = (
        detrend_spatial_variable(

            pool["x"].values,

            pool["y"].values,

            pool[variable].values
        )
    )


    pool[
        variable
        + "_resid"
    ] = residual


    trend_info[
        variable
    ] = {

        "coefficients":
            coefficients.tolist(),

        "original_variance":
            float(
                np.var(
                    pool[variable].values
                )
            ),

        "residual_variance":
            float(
                np.var(
                    residual
                )
            )

    }


# Save master spatial sample.
pool_csv = os.path.join(

    OUT_DIR,

    "step3_native_pixel_pool.csv"
)


pool.to_csv(
    pool_csv,
    index=False
)


# Save detrending information.
trend_json = os.path.join(

    OUT_DIR,

    "step3_detrending_information.json"
)


with open(
    trend_json,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        trend_info,
        f,
        indent=2
    )


# =============================================================================
# 6. THEORETICAL SEMIVARIOGRAM MODELS
# =============================================================================

def spherical_model(
    h,
    nugget,
    partial_sill,
    effective_range
):


    h = np.asarray(
        h,
        dtype=np.float64
    )


    ratio = (
        h
        / effective_range
    )


    structure = np.where(

        h <= effective_range,

        (
            1.5 * ratio
            -
            0.5 * ratio ** 3
        ),

        1.0
    )


    return (
        nugget
        +
        partial_sill
        * structure
    )


def exponential_model(
    h,
    nugget,
    partial_sill,
    effective_range
):

    # Parameterization chosen so that approximately
    # 95% of structural sill is reached at effective_range.

    return (
        nugget
        +
        partial_sill
        *
        (
            1.0
            -
            np.exp(
                -3.0
                * h
                / effective_range
            )
        )
    )


def gaussian_model(
    h,
    nugget,
    partial_sill,
    effective_range
):

    # Approx. 95% structural sill at effective_range.

    return (
        nugget
        +
        partial_sill
        *
        (
            1.0
            -
            np.exp(
                -3.0
                *
                (
                    h
                    / effective_range
                ) ** 2
            )
        )
    )


MODEL_FUNCTIONS = {

    "spherical":
        spherical_model,

    "exponential":
        exponential_model,

    "gaussian":
        gaussian_model
}


# =============================================================================
# 7. CONSTRUCT DISTANCE-BIN PAIRS
# =============================================================================

def build_pair_bins(
    coordinates,
    rng
):


    tree = cKDTree(
        coordinates
    )


    # All point pairs separated by <= MAX_LAG_M.
    pairs = tree.query_pairs(

        r=MAX_LAG_M,

        output_type="ndarray"
    )


    if len(pairs) == 0:

        raise RuntimeError(
            "No spatial pairs found."
        )


    delta = (
        coordinates[
            pairs[:, 0]
        ]
        -
        coordinates[
            pairs[:, 1]
        ]
    )


    distances = np.sqrt(

        np.sum(
            delta ** 2,
            axis=1
        )
    )


    valid_pair = (
        distances > 0
    )


    pairs = pairs[
        valid_pair
    ]

    distances = distances[
        valid_pair
    ]


    lag_edges = np.linspace(

        0,

        MAX_LAG_M,

        N_LAGS + 1
    )


    bin_number = np.digitize(

        distances,

        lag_edges,

        right=False
    ) - 1


    result = []


    for lag_bin in range(
        N_LAGS
    ):


        idx = np.where(

            bin_number
            == lag_bin

        )[0]


        if len(idx) < MIN_PAIRS_PER_BIN:

            continue


        # Limit extremely large bins while maintaining equal
        # representation across distance classes.
        if len(idx) > MAX_PAIRS_PER_BIN:

            idx = rng.choice(

                idx,

                size=MAX_PAIRS_PER_BIN,

                replace=False
            )


        selected_pairs = pairs[
            idx
        ]


        selected_distances = distances[
            idx
        ]


        result.append({

            "lag_bin":
                lag_bin,

            "distance_mean":
                float(
                    np.mean(
                        selected_distances
                    )
                ),

            "distance_min":
                float(
                    lag_edges[
                        lag_bin
                    ]
                ),

            "distance_max":
                float(
                    lag_edges[
                        lag_bin + 1
                    ]
                ),

            "pair_count":
                int(
                    len(
                        selected_pairs
                    )
                ),

            "pairs":
                selected_pairs
        })


    return result


# =============================================================================
# 8. EMPIRICAL SEMIVARIOGRAM
# =============================================================================

def empirical_variogram(
    values,
    pair_bins
):


    records = []


    for b in pair_bins:


        pairs = b[
            "pairs"
        ]


        difference = (

            values[
                pairs[:, 0]
            ]

            -

            values[
                pairs[:, 1]
            ]
        )


        semivariance = (

            0.5
            *
            np.mean(
                difference ** 2
            )
        )


        records.append({

            "lag_bin":
                b[
                    "lag_bin"
                ],

            "distance_mean":
                b[
                    "distance_mean"
                ],

            "distance_min":
                b[
                    "distance_min"
                ],

            "distance_max":
                b[
                    "distance_max"
                ],

            "pair_count":
                b[
                    "pair_count"
                ],

            "semivariance":
                float(
                    semivariance
                )
        })


    return pd.DataFrame(
        records
    )


# =============================================================================
# 9. FIT THEORETICAL MODEL
# =============================================================================

def fit_variogram_model(
    empirical_df,
    model_name
):


    df = empirical_df.copy()


    df = df[
        np.isfinite(
            df["semivariance"]
        )
    ]


    h = df[
        "distance_mean"
    ].values


    gamma = df[
        "semivariance"
    ].values


    pair_count = df[
        "pair_count"
    ].values.astype(
        np.float64
    )


    if len(h) < 8:

        raise RuntimeError(
            "Insufficient empirical lag bins for model fitting."
        )


    function = MODEL_FUNCTIONS[
        model_name
    ]


    gamma_max = float(
        np.max(
            gamma
        )
    )


    gamma_min = float(
        np.min(
            gamma
        )
    )


    nugget_initial = max(
        gamma_min * 0.5,
        1e-10
    )


    total_sill_initial = max(

        np.percentile(
            gamma,
            80
        ),

        gamma_max * 0.5
    )


    partial_sill_initial = max(

        total_sill_initial
        -
        nugget_initial,

        1e-10
    )


    range_initial = (
        MAX_LAG_M
        / 3.0
    )


    initial = [

        nugget_initial,

        partial_sill_initial,

        range_initial
    ]


    upper_variance = max(

        gamma_max
        * 10.0,

        1e-6
    )


    lower_bounds = [

        0.0,

        1e-12,

        100.0
    ]


    upper_bounds = [

        upper_variance,

        upper_variance,

        MAX_LAG_M
        * 2.0
    ]


    # Give higher-weight lag bins a smaller sigma.
    sigma = (

        1.0

        /

        np.sqrt(
            np.maximum(
                pair_count,
                1
            )
        )
    )


    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore"
        )


        parameters, _ = curve_fit(

            function,

            h,

            gamma,

            p0=initial,

            bounds=(
                lower_bounds,
                upper_bounds
            ),

            sigma=sigma,

            absolute_sigma=False,

            maxfev=50000
        )


    nugget = float(
        parameters[0]
    )

    partial_sill = float(
        parameters[1]
    )

    effective_range = float(
        parameters[2]
    )


    fitted = function(

        h,

        *parameters
    )


    residual = (

        gamma
        -
        fitted
    )


    rmse = float(

        np.sqrt(
            np.mean(
                residual ** 2
            )
        )
    )


    weights = (

        pair_count

        /

        pair_count.sum()
    )


    weighted_rmse = float(

        np.sqrt(

            np.sum(

                weights

                *

                residual ** 2
            )
        )
    )


    rss = float(

        np.sum(
            residual ** 2
        )
    )


    n = len(
        gamma
    )


    k = 3


    # Avoid log(0).
    rss_safe = max(
        rss,
        1e-30
    )


    aic = float(

        n
        *
        np.log(
            rss_safe
            / n
        )

        +

        2 * k
    )


    range_near_maxlag = (

        effective_range

        >=

        0.90
        * MAX_LAG_M
    )


    return {

        "model":
            model_name,

        "nugget":
            nugget,

        "partial_sill":
            partial_sill,

        "total_sill":
            nugget
            + partial_sill,

        "effective_range_m":
            effective_range,

        "effective_range_km":
            effective_range
            / 1000.0,

        "rmse":
            rmse,

        "weighted_rmse":
            weighted_rmse,

        "aic":
            aic,

        "range_near_maxlag":
            bool(
                range_near_maxlag
            )
    }


# =============================================================================
# 10. REPEATED SEMIVARIOGRAM ANALYSIS
# =============================================================================

rng_master = np.random.default_rng(
    RANDOM_SEED
)


fit_records = []

empirical_records = []


for replicate in range(
    N_REPLICATES
):


    print("\n" + "=" * 90)

    print(
        f"SEMIVARIOGRAM REPLICATE "
        f"{replicate + 1}/{N_REPLICATES}"
    )

    print("=" * 90)


    replicate_seed = (

        RANDOM_SEED
        +
        replicate
        * 1000

    )


    rng = np.random.default_rng(
        replicate_seed
    )


    subset_indices = rng.choice(

        len(pool),

        size=SUBSAMPLE_SIZE,

        replace=False
    )


    subset = pool.iloc[
        subset_indices
    ].reset_index(
        drop=True
    )


    coordinates = subset[
        [
            "x",
            "y"
        ]
    ].values.astype(
        np.float64
    )


    pair_bins = build_pair_bins(

        coordinates,

        rng
    )


    print(
        "Usable lag bins:",
        len(
            pair_bins
        )
    )


    print(
        "Total retained spatial pairs:",
        sum(
            b[
                "pair_count"
            ]
            for b in pair_bins
        )
    )


    for variable in VARIABLES:


        residual_values = subset[
            variable
            + "_resid"
        ].values.astype(
            np.float64
        )


        empirical = empirical_variogram(

            residual_values,

            pair_bins
        )


        empirical[
            "replicate"
        ] = replicate


        empirical[
            "variable"
        ] = variable


        empirical_records.extend(

            empirical.to_dict(
                orient="records"
            )
        )


        for model_name in MODELS:


            try:


                fit = fit_variogram_model(

                    empirical,

                    model_name
                )


                fit.update({

                    "replicate":
                        replicate,

                    "replicate_seed":
                        replicate_seed,

                    "variable":
                        variable,

                    "n_pixels":
                        SUBSAMPLE_SIZE

                })


                fit_records.append(
                    fit
                )


                print(
                    f"{variable:5s} | "
                    f"{model_name:11s} | "
                    f"range = "
                    f"{fit['effective_range_km']:.2f} km | "
                    f"AIC = {fit['aic']:.2f}"
                )


            except Exception as error:


                print(
                    f"FIT FAILED: "
                    f"{variable} / "
                    f"{model_name}: "
                    f"{error}"
                )


# =============================================================================
# 11. SAVE ALL MODEL FITS
# =============================================================================

fits_df = pd.DataFrame(
    fit_records
)


fits_csv = os.path.join(

    OUT_DIR,

    "step3_all_variogram_model_fits.csv"
)


fits_df.to_csv(
    fits_csv,
    index=False
)


empirical_df = pd.DataFrame(
    empirical_records
)


empirical_csv = os.path.join(

    OUT_DIR,

    "step3_empirical_semivariograms.csv"
)


empirical_df.to_csv(
    empirical_csv,
    index=False
)


# =============================================================================
# 12. SELECT BEST MODEL WITHIN EACH VARIABLE × REPLICATE
# =============================================================================

best_df = (

    fits_df

    .sort_values(
        "aic"
    )

    .groupby(
        [
            "replicate",
            "variable"
        ],
        as_index=False
    )

    .first()

)


best_csv = os.path.join(

    OUT_DIR,

    "step3_best_models_by_replicate.csv"
)


best_df.to_csv(
    best_csv,
    index=False
)


# =============================================================================
# 13. SUMMARIZE RANGE STABILITY
# =============================================================================

summary_records = []


for variable in VARIABLES:


    sub = best_df[
        best_df[
            "variable"
        ]
        == variable
    ].copy()


    ranges = sub[
        "effective_range_km"
    ].values


    model_counts = (
        sub[
            "model"
        ]
        .value_counts()
    )


    modal_model = (
        model_counts
        .index[0]
    )


    unresolved_pct = (

        100.0

        *

        np.mean(
            sub[
                "range_near_maxlag"
            ].astype(
                bool
            )
        )
    )


    summary_records.append({

        "variable":
            variable,

        "n_replicates":
            len(sub),

        "modal_best_model":
            modal_model,

        "median_range_km":
            float(
                np.median(
                    ranges
                )
            ),

        "mean_range_km":
            float(
                np.mean(
                    ranges
                )
            ),

        "sd_range_km":
            float(
                np.std(
                    ranges,
                    ddof=1
                )
            )
            if len(ranges) > 1
            else np.nan,

        "q025_range_km":
            float(
                np.quantile(
                    ranges,
                    0.025
                )
            ),

        "q25_range_km":
            float(
                np.quantile(
                    ranges,
                    0.25
                )
            ),

        "q75_range_km":
            float(
                np.quantile(
                    ranges,
                    0.75
                )
            ),

        "q975_range_km":
            float(
                np.quantile(
                    ranges,
                    0.975
                )
            ),

        "min_range_km":
            float(
                np.min(
                    ranges
                )
            ),

        "max_range_km":
            float(
                np.max(
                    ranges
                )
            ),

        "unresolved_or_near_maxlag_pct":
            float(
                unresolved_pct
            )

    })


range_summary = pd.DataFrame(
    summary_records
)


range_summary_csv = os.path.join(

    OUT_DIR,

    "step3_range_summary.csv"
)


range_summary.to_csv(
    range_summary_csv,
    index=False
)


# =============================================================================
# 14. DIAGNOSTIC FIGURE
# =============================================================================
#
# This is NOT yet the final manuscript Figure.
# It is only for inspecting whether the empirical semivariograms and fitted
# models behave sensibly.
# =============================================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(11, 8)
)


axes = axes.flatten()


replicate_to_plot = 0


for ax, variable in zip(
    axes,
    VARIABLES
):


    empirical = empirical_df[
        (
            empirical_df[
                "replicate"
            ]
            == replicate_to_plot
        )
        &
        (
            empirical_df[
                "variable"
            ]
            == variable
        )
    ].copy()


    best = best_df[
        (
            best_df[
                "replicate"
            ]
            == replicate_to_plot
        )
        &
        (
            best_df[
                "variable"
            ]
            == variable
        )
    ].iloc[0]


    ax.scatter(

        empirical[
            "distance_mean"
        ]
        / 1000.0,

        empirical[
            "semivariance"
        ],

        label="Empirical"
    )


    h_plot = np.linspace(

        0,

        MAX_LAG_M,

        500
    )


    model_function = MODEL_FUNCTIONS[
        best[
            "model"
        ]
    ]


    fitted_plot = model_function(

        h_plot,

        best[
            "nugget"
        ],

        best[
            "partial_sill"
        ],

        best[
            "effective_range_m"
        ]
    )


    ax.plot(

        h_plot
        / 1000.0,

        fitted_plot,

        label=(
            best[
                "model"
            ]
            +
            " fit"
        )
    )


    ax.axvline(

        best[
            "effective_range_km"
        ],

        linestyle="--",

        label=(
            "range = "
            +
            f"{best['effective_range_km']:.2f} km"
        )
    )


    ax.set_title(
        variable
    )


    ax.set_xlabel(
        "Lag distance (km)"
    )


    ax.set_ylabel(
        "Semivariance"
    )


    ax.legend(
        fontsize=8
    )


plt.tight_layout()


diagnostic_figure = os.path.join(

    OUT_DIR,

    "Figure_step3_variogram_diagnostic.png"
)


plt.savefig(

    diagnostic_figure,

    dpi=300,

    bbox_inches="tight"
)


plt.close()


# =============================================================================
# 15. SAVE RUN CONFIGURATION
# =============================================================================

configuration = {

    "source_domain":
        "Nagpur",

    "ood_domain_used_in_variogram":
        False,

    "pool_size":
        POOL_SIZE,

    "subsample_size":
        SUBSAMPLE_SIZE,

    "n_replicates":
        N_REPLICATES,

    "max_lag_m":
        MAX_LAG_M,

    "n_lags":
        N_LAGS,

    "max_pairs_per_bin":
        MAX_PAIRS_PER_BIN,

    "min_pairs_per_bin":
        MIN_PAIRS_PER_BIN,

    "variables":
        VARIABLES,

    "candidate_models":
        MODELS,

    "trend_removal":
        "second_order_spatial_polynomial",

    "random_seed":
        RANDOM_SEED

}


configuration_path = os.path.join(

    OUT_DIR,

    "step3_configuration.json"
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
# 16. FINAL CONSOLE OUTPUT
# =============================================================================

print("\n")
print("=" * 90)
print("STEP 3 COMPLETE")
print("=" * 90)


print("\nBEST-MODEL RANGE SUMMARY:\n")


print(

    range_summary.to_string(
        index=False
    )

)


print("\nOutputs:")

print(
    fits_csv
)

print(
    best_csv
)

print(
    range_summary_csv
)

print(
    empirical_csv
)

print(
    diagnostic_figure
)

print(
    configuration_path
)


print("\nIMPORTANT:")

print(
    "Do NOT convert any of these ranges into a final buffer yet."
)

print(
    "Step 4 will evaluate model stability and select the defensible d_crit."
)