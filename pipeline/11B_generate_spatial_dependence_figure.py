import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# STEP 11B — FINAL SPATIAL-DEPENDENCE FIGURE
# =============================================================================

BASE_DIR = PROJECT_DIR

STEP3_DIR = os.path.join(
    BASE_DIR,
    "03_spatial_dependence"
)

OUT_DIR = os.path.join(
    BASE_DIR,
    "11_final_figures"
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)


RANGE_FILE = os.path.join(
    STEP3_DIR,
    "step3_range_summary.csv"
)

BEST_FILE = os.path.join(
    STEP3_DIR,
    "step3_best_models_by_replicate.csv"
)

EMPIRICAL_FILE = os.path.join(
    STEP3_DIR,
    "step3_empirical_semivariograms.csv"
)


# =============================================================================
# LOCKED DEFINITIONS
# =============================================================================

VARIABLES = [
    "NDVI",
    "NDBI",
    "B8",
    "B11"
]

STABLE_VARIABLES = [
    "NDBI",
    "B8",
    "B11"
]

DCRIT_KM = 20.0

EXPECTED_REPLICATES = 10
EXPECTED_LAGS = 30


# =============================================================================
# LOAD
# =============================================================================

ranges = pd.read_csv(
    RANGE_FILE
)

best = pd.read_csv(
    BEST_FILE
)

emp = pd.read_csv(
    EMPIRICAL_FILE
)


print("=" * 100)
print("STEP 11B — SPATIAL DEPENDENCE FIGURE")
print("=" * 100)


# =============================================================================
# QA
# =============================================================================

if len(ranges) != 4:
    raise RuntimeError(
        f"Expected 4 range-summary rows, found {len(ranges)}."
    )

if len(best) != 40:
    raise RuntimeError(
        f"Expected 40 best-model rows, found {len(best)}."
    )

if len(emp) != 1200:
    raise RuntimeError(
        f"Expected 1200 empirical-semivariogram rows, found {len(emp)}."
    )


if sorted(ranges["variable"].tolist()) != sorted(VARIABLES):
    raise RuntimeError(
        "Unexpected variables in range summary."
    )


rep_counts = (
    best.groupby("variable")["replicate"]
    .nunique()
)

if not (
    rep_counts == EXPECTED_REPLICATES
).all():
    raise RuntimeError(
        "Expected 10 replicates for every variable."
    )


lag_counts = (
    emp.groupby(
        [
            "variable",
            "replicate"
        ]
    )["lag_bin"]
    .nunique()
)

if not (
    lag_counts == EXPECTED_LAGS
).all():
    raise RuntimeError(
        "Expected 30 lag bins for every variable × replicate."
    )


# Stable variables should not have unresolved/near-max-lag fits.
stable_summary = ranges[
    ranges["variable"].isin(
        STABLE_VARIABLES
    )
]

if not (
    stable_summary[
        "unresolved_or_near_maxlag_pct"
    ]
    ==
    0
).all():
    raise RuntimeError(
        "One or more stable variables contain unresolved fits."
    )


print("\nStep-3 QA: PASS")
print("4 variables × 10 replicates × 30 lag bins confirmed.")
print("Stable variables: NDBI, B8, B11")
print("Stable-variable unresolved fits: 0%")


# =============================================================================
# MODEL FUNCTION USING EFFECTIVE RANGE
#
# effective_range_m is defined as the practical/effective range.
#
# Exponential:
#   gamma(h) = nugget + psill * [1 - exp(-3 h / r_eff)]
#
# Gaussian:
#   gamma(h) = nugget + psill * [1 - exp(-3 h^2 / r_eff^2)]
#
# Spherical:
#   r_eff is the finite range.
# =============================================================================

def fitted_semivariance(
    distance_m,
    model,
    nugget,
    partial_sill,
    effective_range_m
):

    h = np.asarray(
        distance_m,
        dtype=float
    )

    r = float(
        effective_range_m
    )


    if r <= 0:
        raise RuntimeError(
            "Non-positive effective range encountered."
        )


    model = str(
        model
    ).lower()


    if model == "exponential":

        structural = (
            1.0
            -
            np.exp(
                -3.0 * h / r
            )
        )


    elif model == "gaussian":

        structural = (
            1.0
            -
            np.exp(
                -3.0 * (h / r) ** 2
            )
        )


    elif model == "spherical":

        ratio = (
            h / r
        )

        structural = np.where(
            ratio < 1.0,
            (
                1.5 * ratio
                -
                0.5 * ratio ** 3
            ),
            1.0
        )


    else:

        raise RuntimeError(
            f"Unsupported model type: {model}"
        )


    return (
        float(nugget)
        +
        float(partial_sill)
        *
        structural
    )


# =============================================================================
# NORMALIZE EMPIRICAL SEMIVARIANCE BY EACH REPLICATE'S FITTED TOTAL SILL
#
# This allows NDBI, B8 and B11 to be compared in one panel despite
# differing absolute semivariance scales.
# =============================================================================

merge_cols = best[
    [
        "replicate",
        "variable",
        "model",
        "nugget",
        "partial_sill",
        "total_sill",
        "effective_range_m",
        "effective_range_km",
        "range_near_maxlag"
    ]
].copy()


emp_norm = emp.merge(
    merge_cols,
    on=[
        "replicate",
        "variable"
    ],
    how="left",
    validate="many_to_one"
)


if emp_norm[
    "total_sill"
].isna().any():

    raise RuntimeError(
        "Failed to merge empirical semivariograms "
        "with fitted model parameters."
    )


emp_norm[
    "normalized_semivariance"
] = (
    emp_norm[
        "semivariance"
    ]
    /
    emp_norm[
        "total_sill"
    ]
)


# =============================================================================
# AGGREGATE EMPIRICAL SEMIVARIOGRAMS ACROSS 10 REPLICATES
# =============================================================================

stable_emp = emp_norm[
    emp_norm["variable"].isin(
        STABLE_VARIABLES
    )
].copy()


emp_summary = (
    stable_emp.groupby(
        [
            "variable",
            "lag_bin"
        ],
        as_index=False
    )
    .agg(
        mean_distance_m=(
            "distance_mean",
            "mean"
        ),
        median_normalized_semivariance=(
            "normalized_semivariance",
            "median"
        ),
        q25_normalized_semivariance=(
            "normalized_semivariance",
            lambda x:
                np.quantile(
                    x,
                    0.25
                )
        ),
        q75_normalized_semivariance=(
            "normalized_semivariance",
            lambda x:
                np.quantile(
                    x,
                    0.75
                )
        ),
        mean_pair_count=(
            "pair_count",
            "mean"
        )
    )
)


emp_summary.to_csv(
    os.path.join(
        OUT_DIR,
        "Figure2_empirical_semivariogram_summary.csv"
    ),
    index=False
)


# =============================================================================
# GENERATE REPLICATE FITTED CURVES, THEN TAKE MEDIAN ACROSS REPLICATES
# =============================================================================

distance_grid_m = np.linspace(
    0,
    30000,
    301
)


curve_records = []


for variable in STABLE_VARIABLES:

    sub = best[
        best["variable"]
        ==
        variable
    ].copy()


    for _, row in sub.iterrows():

        gamma = fitted_semivariance(
            distance_grid_m,
            row["model"],
            row["nugget"],
            row["partial_sill"],
            row["effective_range_m"]
        )


        normalized_gamma = (
            gamma
            /
            row["total_sill"]
        )


        for distance, value in zip(
            distance_grid_m,
            normalized_gamma
        ):

            curve_records.append(
                {
                    "variable":
                        variable,

                    "replicate":
                        int(
                            row["replicate"]
                        ),

                    "distance_m":
                        distance,

                    "normalized_fitted_semivariance":
                        value
                }
            )


curves = pd.DataFrame(
    curve_records
)


curve_summary = (
    curves.groupby(
        [
            "variable",
            "distance_m"
        ],
        as_index=False
    )
    .agg(
        median_fitted=(
            "normalized_fitted_semivariance",
            "median"
        ),
        q25_fitted=(
            "normalized_fitted_semivariance",
            lambda x:
                np.quantile(
                    x,
                    0.25
                )
        ),
        q75_fitted=(
            "normalized_fitted_semivariance",
            lambda x:
                np.quantile(
                    x,
                    0.75
                )
        )
    )
)


# =============================================================================
# RANGE TABLE FOR FIGURE
# =============================================================================

figure_range_table = ranges[
    [
        "variable",
        "modal_best_model",
        "median_range_km",
        "q025_range_km",
        "q25_range_km",
        "q75_range_km",
        "q975_range_km",
        "min_range_km",
        "max_range_km",
        "unresolved_or_near_maxlag_pct"
    ]
].copy()


figure_range_table.to_csv(
    os.path.join(
        OUT_DIR,
        "Figure2_effective_range_summary.csv"
    ),
    index=False
)


# =============================================================================
# PRINT KEY VALUES
# =============================================================================

print("\n" + "=" * 100)
print("EFFECTIVE RANGE SUMMARY")
print("=" * 100)

print(
    figure_range_table.to_string(
        index=False
    )
)


print("\nStable-variable best-model frequencies:")

print(
    best[
        best["variable"].isin(
            STABLE_VARIABLES
        )
    ]
    .groupby(
        [
            "variable",
            "model"
        ]
    )
    .size()
    .to_string()
)


# =============================================================================
# FIGURE
# =============================================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(
        14.0,
        4.7
    )
)


cycle = plt.rcParams[
    "axes.prop_cycle"
].by_key()[
    "color"
]


variable_colors = {
    "NDBI": cycle[0],
    "B8": cycle[1],
    "B11": cycle[2],
    "NDVI": cycle[3]
}


# =============================================================================
# PANEL A — NORMALIZED EMPIRICAL SEMIVARIOGRAMS
# =============================================================================

ax = axes[0]


for variable in STABLE_VARIABLES:

    e = (
        emp_summary[
            emp_summary["variable"]
            ==
            variable
        ]
        .sort_values(
            "lag_bin"
        )
    )


    c = (
        curve_summary[
            curve_summary["variable"]
            ==
            variable
        ]
        .sort_values(
            "distance_m"
        )
    )


    color = variable_colors[
        variable
    ]


    # IQR across 10 replicate empirical semivariograms.
    ax.fill_between(
        e["mean_distance_m"] / 1000.0,
        e["q25_normalized_semivariance"],
        e["q75_normalized_semivariance"],
        alpha=0.10,
        color=color
    )


    # Median empirical points.
    ax.plot(
        e["mean_distance_m"] / 1000.0,
        e["median_normalized_semivariance"],
        marker="o",
        markersize=3.2,
        linewidth=0.8,
        alpha=0.65,
        color=color
    )


    # Median fitted theoretical curve.
    ax.plot(
        c["distance_m"] / 1000.0,
        c["median_fitted"],
        linewidth=2.0,
        color=color,
        label=variable
    )


ax.axvline(
    DCRIT_KM,
    linestyle="--",
    linewidth=1.1,
    alpha=0.7
)


ax.axhline(
    1.0,
    linestyle=":",
    linewidth=0.9,
    alpha=0.55
)


ax.set_xlim(
    0,
    30
)

ax.set_xlabel(
    "Lag distance (km)"
)

ax.set_ylabel(
    "Semivariance / fitted total sill"
)

ax.set_title(
    "(a) Stable-variable semivariograms"
)

ax.legend(
    frameon=False,
    fontsize=9
)

ax.grid(
    alpha=0.16
)


# =============================================================================
# PANEL B — REPLICATE EFFECTIVE RANGES
# =============================================================================

ax = axes[1]


x_positions = np.arange(
    len(STABLE_VARIABLES)
)


for x_position, variable in zip(
    x_positions,
    STABLE_VARIABLES
):

    vals = (
        best[
            best["variable"]
            ==
            variable
        ]
        .sort_values(
            "replicate"
        )[
            "effective_range_km"
        ]
        .to_numpy()
    )


    jitter = np.linspace(
        -0.10,
        0.10,
        len(vals)
    )


    color = variable_colors[
        variable
    ]


    ax.scatter(
        np.full(
            len(vals),
            x_position
        )
        +
        jitter,
        vals,
        s=30,
        alpha=0.52,
        color=color,
        zorder=3
    )


    median_value = float(
        np.median(
            vals
        )
    )


    q25 = float(
        np.quantile(
            vals,
            0.25
        )
    )

    q75 = float(
        np.quantile(
            vals,
            0.75
        )
    )


    ax.errorbar(
        x_position,
        median_value,
        yerr=[
            [
                median_value
                -
                q25
            ],
            [
                q75
                -
                median_value
            ]
        ],
        marker="D",
        markersize=7,
        linewidth=2.1,
        capsize=5,
        color=color,
        zorder=5
    )


ax.axhline(
    DCRIT_KM,
    linestyle="--",
    linewidth=1.2
)


ax.text(
    2.42,
    DCRIT_KM + 0.35,
    "20-km threshold",
    ha="right",
    va="bottom",
    fontsize=8.5
)


ax.set_xticks(
    x_positions
)

ax.set_xticklabels(
    STABLE_VARIABLES
)

ax.set_ylabel(
    "Effective range (km)"
)

ax.set_title(
    "(b) Range estimates across replicates"
)

ax.set_ylim(
    7,
    22
)

ax.grid(
    axis="y",
    alpha=0.16
)


# =============================================================================
# PANEL C — MEDIAN AND 95% RANGE SUMMARY
# =============================================================================

ax = axes[2]


all_variables_display = [
    "NDBI",
    "B8",
    "B11",
    "NDVI"
]


y_positions = np.arange(
    len(
        all_variables_display
    )
)


for y_position, variable in zip(
    y_positions,
    all_variables_display
):

    row = ranges[
        ranges["variable"]
        ==
        variable
    ].iloc[0]


    median_value = float(
        row[
            "median_range_km"
        ]
    )

    low = float(
        row[
            "q025_range_km"
        ]
    )

    high = float(
        row[
            "q975_range_km"
        ]
    )


    color = variable_colors[
        variable
    ]


    marker = (
        "o"
        if variable != "NDVI"
        else "s"
    )


    facecolor = (
        color
        if variable != "NDVI"
        else "none"
    )


    ax.errorbar(
        median_value,
        y_position,
        xerr=[
            [
                median_value
                -
                low
            ],
            [
                high
                -
                median_value
            ]
        ],
        marker=marker,
        markersize=7,
        linewidth=2.0,
        capsize=4,
        color=color,
        markerfacecolor=facecolor,
        markeredgecolor=color,
        zorder=4
    )


ax.axvline(
    DCRIT_KM,
    linestyle="--",
    linewidth=1.2
)


ax.set_yticks(
    y_positions
)

ax.set_yticklabels(
    all_variables_display
)

ax.invert_yaxis()


ax.set_xlabel(
    "Effective range (km)"
)

ax.set_title(
    "(c) Median and 95% replicate interval"
)


# NDVI instability note.
ndvi_row = ranges[
    ranges["variable"]
    ==
    "NDVI"
].iloc[0]


ax.text(
    31.0,
    2.72,
    (
        "NDVI: "
        f"{int(ndvi_row['unresolved_or_near_maxlag_pct'])}% "
        "unresolved/near max lag"
    ),
    ha="center",
    va="bottom",
    fontsize=8
)


ax.set_xlim(
    5,
    55
)

ax.grid(
    axis="x",
    alpha=0.16
)


# =============================================================================
# COMMON FORMATTING
# =============================================================================

for ax in axes:

    ax.tick_params(
        labelsize=9
    )


fig.tight_layout(
    w_pad=2.2
)


# =============================================================================
# SAVE
# =============================================================================

PNG_FILE = os.path.join(
    OUT_DIR,
    "Figure2_spatial_dependence_FINAL_300dpi.png"
)

PDF_FILE = os.path.join(
    OUT_DIR,
    "Figure2_spatial_dependence_FINAL.pdf"
)


fig.savefig(
    PNG_FILE,
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    PDF_FILE,
    bbox_inches="tight"
)

plt.close(fig)


print("\n" + "=" * 100)
print("GENERATED")
print("=" * 100)

print(PNG_FILE)
print(PDF_FILE)

print("\nSTEP 11B PASS — FIGURE 2 GENERATED")