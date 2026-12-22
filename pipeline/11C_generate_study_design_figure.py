import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import geopandas as gpd
from shapely.geometry import box
from shapely.ops import unary_union


# =============================================================================
# STEP 11C — FINAL STUDY-DESIGN / SPLIT-TOPOLOGY FIGURE
# =============================================================================

BASE_DIR = PROJECT_DIR

STEP2_NAGPUR = os.path.join(
    BASE_DIR,
    "02_patch_extraction",
    "nagpur",
    "nagpur_patch_metadata.csv"
)

STEP2_WARDHA = os.path.join(
    BASE_DIR,
    "02_patch_extraction",
    "wardha",
    "wardha_patch_metadata.csv"
)

STEP5_DIR = os.path.join(
    BASE_DIR,
    "05_final_splits"
)

STEP6_DIR = os.path.join(
    BASE_DIR,
    "06_wardha_benchmark"
)

OUT_DIR = os.path.join(
    BASE_DIR,
    "11_final_figures"
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)


B_FILE = os.path.join(
    STEP5_DIR,
    "experiment_01_B_spatial.csv"
)

C_FILE = os.path.join(
    STEP5_DIR,
    "experiment_01_C_buffered.csv"
)

WARDHA_STRICT_FILE = os.path.join(
    STEP6_DIR,
    "step6_wardha_strict20km_manifest.csv"
)

WARDHA_PROX_FILE = os.path.join(
    STEP6_DIR,
    "step6_wardha_proximal_manifest.csv"
)


# =============================================================================
# LOCKED VALUES
# =============================================================================

CRS = "EPSG:32644"

DCRIT_M = 20000.0
DCRIT_KM = 20.0

EXPERIMENT_ID = 1

EXPECTED_NAGPUR = 1423
EXPECTED_WARDHA = 886
EXPECTED_STRICT = 459
EXPECTED_PROXIMAL = 427

EXPECTED_TRAIN_N = 593
EXPECTED_VAL_N = 317


# =============================================================================
# HELPERS
# =============================================================================

def polygons_from_bounds(
    frame
):

    required = {
        "left",
        "bottom",
        "right",
        "top"
    }

    if not required.issubset(
        frame.columns
    ):

        raise RuntimeError(
            "Patch bounds are missing."
        )

    geometry = [
        box(
            row.left,
            row.bottom,
            row.right,
            row.top
        )
        for row in frame.itertuples()
    ]

    return gpd.GeoDataFrame(
        frame.copy(),
        geometry=geometry,
        crs=CRS
    )


def find_validation_role(
    frame
):

    roles = set(
        frame["role"]
        .astype(str)
        .str.lower()
        .unique()
    )

    for candidate in [
        "validation",
        "val"
    ]:

        if candidate in roles:
            return candidate

    raise RuntimeError(
        f"Could not identify validation role. "
        f"Observed roles: {sorted(roles)}"
    )


# =============================================================================
# LOAD DATA
# =============================================================================

nagpur = pd.read_csv(
    STEP2_NAGPUR
)

wardha = pd.read_csv(
    STEP2_WARDHA
)

B = pd.read_csv(
    B_FILE
)

C = pd.read_csv(
    C_FILE
)

strict_manifest = pd.read_csv(
    WARDHA_STRICT_FILE
)

prox_manifest = pd.read_csv(
    WARDHA_PROX_FILE
)


print("=" * 100)
print("STEP 11C — FINAL STUDY-DESIGN FIGURE")
print("=" * 100)


# =============================================================================
# BASIC QA
# =============================================================================

if len(nagpur) != EXPECTED_NAGPUR:
    raise RuntimeError(
        f"Nagpur expected {EXPECTED_NAGPUR}, "
        f"found {len(nagpur)}."
    )

if len(wardha) != EXPECTED_WARDHA:
    raise RuntimeError(
        f"Wardha expected {EXPECTED_WARDHA}, "
        f"found {len(wardha)}."
    )

if len(strict_manifest) != EXPECTED_STRICT:
    raise RuntimeError(
        f"Wardha strict expected {EXPECTED_STRICT}, "
        f"found {len(strict_manifest)}."
    )

if len(prox_manifest) != EXPECTED_PROXIMAL:
    raise RuntimeError(
        f"Wardha proximal expected {EXPECTED_PROXIMAL}, "
        f"found {len(prox_manifest)}."
    )


# =============================================================================
# IDENTIFY ROLES
# =============================================================================

B["role_lower"] = (
    B["role"]
    .astype(str)
    .str.lower()
)

C["role_lower"] = (
    C["role"]
    .astype(str)
    .str.lower()
)


B_val_role = find_validation_role(B)
C_val_role = find_validation_role(C)


B_train = B[
    B["role_lower"]
    ==
    "train"
].copy()

B_val = B[
    B["role_lower"]
    ==
    B_val_role
].copy()


C_train = C[
    C["role_lower"]
    ==
    "train"
].copy()

C_val = C[
    C["role_lower"]
    ==
    C_val_role
].copy()


if len(B_train) != EXPECTED_TRAIN_N:
    raise RuntimeError(
        f"B training N expected {EXPECTED_TRAIN_N}, "
        f"found {len(B_train)}."
    )

if len(C_train) != EXPECTED_TRAIN_N:
    raise RuntimeError(
        f"C training N expected {EXPECTED_TRAIN_N}, "
        f"found {len(C_train)}."
    )

if len(B_val) != EXPECTED_VAL_N:
    raise RuntimeError(
        f"B validation N expected {EXPECTED_VAL_N}, "
        f"found {len(B_val)}."
    )

if len(C_val) != EXPECTED_VAL_N:
    raise RuntimeError(
        f"C validation N expected {EXPECTED_VAL_N}, "
        f"found {len(C_val)}."
    )


# =============================================================================
# B/C VALIDATION IDENTITY — CRITICAL QA
# =============================================================================

B_val_ids = set(
    B_val["patch_id"]
    .astype(int)
)

C_val_ids = set(
    C_val["patch_id"]
    .astype(int)
)


if B_val_ids != C_val_ids:

    raise RuntimeError(
        "CRITICAL ERROR: B and C validation "
        "patch IDs are not identical."
    )


print("\nB/C validation identity: PASS")
print(
    f"Shared Experiment-1 validation patches: "
    f"{len(B_val_ids)}"
)


# =============================================================================
# CREATE GEOMETRIES
# =============================================================================

nagpur_gdf = polygons_from_bounds(
    nagpur
)

wardha_gdf = polygons_from_bounds(
    wardha
)

B_train_gdf = polygons_from_bounds(
    B_train
)

B_val_gdf = polygons_from_bounds(
    B_val
)

C_train_gdf = polygons_from_bounds(
    C_train
)

C_val_gdf = polygons_from_bounds(
    C_val
)


# =============================================================================
# EXACT VALIDATION UNION AND EDGE DISTANCES
# =============================================================================

validation_union = unary_union(
    list(
        B_val_gdf.geometry
    )
)


def edge_distances_to_validation(
    training_gdf
):

    return np.asarray(
        [
            geom.distance(
                validation_union
            )
            for geom in training_gdf.geometry
        ],
        dtype=float
    )


B_dist_m = edge_distances_to_validation(
    B_train_gdf
)

C_dist_m = edge_distances_to_validation(
    C_train_gdf
)


B_min_km = float(
    B_dist_m.min()
    /
    1000.0
)

C_min_km = float(
    C_dist_m.min()
    /
    1000.0
)


B_within20_n = int(
    (
        B_dist_m
        <
        DCRIT_M
    ).sum()
)

C_within20_n = int(
    (
        C_dist_m
        <
        DCRIT_M
    ).sum()
)


B_within20_pct = (
    B_within20_n
    /
    len(B_dist_m)
    *
    100.0
)

C_within20_pct = (
    C_within20_n
    /
    len(C_dist_m)
    *
    100.0
)


print("\n" + "=" * 100)
print("EXPERIMENT-1 GEOMETRIC QA")
print("=" * 100)

print(
    f"B selected training patches: "
    f"{len(B_train_gdf)}"
)

print(
    f"C selected training patches: "
    f"{len(C_train_gdf)}"
)

print(
    f"Validation patches: "
    f"{len(B_val_gdf)}"
)

print(
    f"B minimum train-validation edge distance: "
    f"{B_min_km:.3f} km"
)

print(
    f"B training patches <20 km: "
    f"{B_within20_n}/{len(B_dist_m)} "
    f"({B_within20_pct:.2f}%)"
)

print(
    f"C minimum train-validation edge distance: "
    f"{C_min_km:.3f} km"
)

print(
    f"C training patches <20 km: "
    f"{C_within20_n}/{len(C_dist_m)} "
    f"({C_within20_pct:.2f}%)"
)


# Strict numerical validation against locked Step 5.
if abs(
    B_min_km
    -
    0.0
) > 1e-6:

    raise RuntimeError(
        "Experiment-1 B minimum distance "
        "does not reproduce 0 km."
    )


if abs(
    C_min_km
    -
    20.48
) > 0.05:

    raise RuntimeError(
        "Experiment-1 C minimum distance "
        "does not reproduce approximately 20.48 km."
    )


if B_within20_n != 170:

    raise RuntimeError(
        f"Experiment-1 B expected 170 selected "
        f"training patches within 20 km, "
        f"found {B_within20_n}."
    )


if C_within20_n != 0:

    raise RuntimeError(
        "Experiment-1 C contains training patches "
        "within 20 km."
    )


print(
    "\nExperiment-1 geometric QA: PASS"
)


# =============================================================================
# WARDHA STRICT / PROXIMAL MEMBERSHIP
# =============================================================================

strict_ids = set(
    strict_manifest[
        "patch_id"
    ].astype(int)
)

prox_ids = set(
    prox_manifest[
        "patch_id"
    ].astype(int)
)

wardha_ids = set(
    wardha[
        "patch_id"
    ].astype(int)
)


if strict_ids & prox_ids:

    raise RuntimeError(
        "Wardha strict/proximal overlap detected."
    )


if (
    strict_ids
    |
    prox_ids
) != wardha_ids:

    raise RuntimeError(
        "Strict + proximal Wardha subsets "
        "do not reconstruct full Wardha."
    )


wardha_gdf[
    "evaluation_group"
] = np.where(
    wardha_gdf[
        "patch_id"
    ].astype(int).isin(
        strict_ids
    ),
    "Strict holdout",
    "Proximal diagnostic"
)


# =============================================================================
# 20-km EXCLUSION ZONE
#
# Edge-distance criterion:
# candidate training patch geometry must be >=20 km
# from the validation polygon union.
# =============================================================================

buffer_outer = (
    validation_union.buffer(
        DCRIT_M
    )
)


buffer_ring = (
    buffer_outer.difference(
        validation_union
    )
)


# Clip visual buffer to the accepted Nagpur patch footprint.
nagpur_footprint = unary_union(
    list(
        nagpur_gdf.geometry
    )
)


buffer_ring_clipped = (
    buffer_ring.intersection(
        nagpur_footprint
    )
)


buffer_gdf = gpd.GeoDataFrame(
    {
        "name": [
            "20-km exclusion zone"
        ]
    },
    geometry=[
        buffer_ring_clipped
    ],
    crs=CRS
)


# =============================================================================
# FIGURE
# =============================================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(
        14.5,
        5.0
    )
)


cycle = plt.rcParams[
    "axes.prop_cycle"
].by_key()[
    "color"
]


source_color = cycle[0]
strict_color = cycle[1]

train_color = cycle[0]
validation_color = cycle[3]
buffer_color = cycle[1]

background_color = "0.88"
proximal_color = "0.72"


# =============================================================================
# PANEL A — NAGPUR / WARDHA STUDY DESIGN
# =============================================================================

ax = axes[0]


# Nagpur accepted patches.
ax.scatter(
    nagpur[
        "center_x"
    ] / 1000.0,
    nagpur[
        "center_y"
    ] / 1000.0,
    s=7,
    alpha=0.42,
    color=source_color,
    label=(
        f"Nagpur development "
        f"(n={len(nagpur)})"
    )
)


# Wardha proximal diagnostic patches.
wardha_prox_plot = wardha_gdf[
    wardha_gdf[
        "evaluation_group"
    ]
    ==
    "Proximal diagnostic"
]


ax.scatter(
    wardha_prox_plot[
        "center_x"
    ] / 1000.0,
    wardha_prox_plot[
        "center_y"
    ] / 1000.0,
    s=8,
    alpha=0.45,
    color=proximal_color,
    label=(
        f"Wardha proximal "
        f"(n={len(wardha_prox_plot)})"
    )
)


# Wardha strict primary holdout.
wardha_strict_plot = wardha_gdf[
    wardha_gdf[
        "evaluation_group"
    ]
    ==
    "Strict holdout"
]


ax.scatter(
    wardha_strict_plot[
        "center_x"
    ] / 1000.0,
    wardha_strict_plot[
        "center_y"
    ] / 1000.0,
    s=10,
    alpha=0.65,
    color=strict_color,
    label=(
        f"Wardha strict holdout "
        f"(n={len(wardha_strict_plot)})"
    )
)


# Domain labels.
nagpur_center_x = (
    nagpur["center_x"].mean()
    /
    1000.0
)

nagpur_center_y = (
    nagpur["center_y"].mean()
    /
    1000.0
)

wardha_center_x = (
    wardha["center_x"].mean()
    /
    1000.0
)

wardha_center_y = (
    wardha["center_y"].mean()
    /
    1000.0
)


ax.text(
    nagpur_center_x,
    nagpur_center_y,
    "NAGPUR",
    ha="center",
    va="center",
    fontsize=9,
    fontweight="bold"
)


ax.text(
    wardha_center_x,
    wardha_center_y,
    "WARDHA",
    ha="center",
    va="center",
    fontsize=9,
    fontweight="bold"
)


ax.set_title(
    "(a) Development and external evaluation domains"
)

ax.set_xlabel(
    "UTM Easting (km)"
)

ax.set_ylabel(
    "UTM Northing (km)"
)

ax.set_aspect(
    "equal",
    adjustable="box"
)

ax.legend(
    frameon=False,
    fontsize=8,
    loc="best"
)

ax.grid(
    alpha=0.12
)


# =============================================================================
# PANEL B — SCHEME B
# =============================================================================

ax = axes[1]


# Full accepted source-patch footprint as context.
ax.scatter(
    nagpur[
        "center_x"
    ] / 1000.0,
    nagpur[
        "center_y"
    ] / 1000.0,
    s=6,
    color=background_color,
    alpha=0.45,
    zorder=1
)


# Selected training patches.
ax.scatter(
    B_train[
        "center_x"
    ] / 1000.0,
    B_train[
        "center_y"
    ] / 1000.0,
    s=10,
    color=train_color,
    alpha=0.62,
    zorder=2
)


# Validation patches.
ax.scatter(
    B_val[
        "center_x"
    ] / 1000.0,
    B_val[
        "center_y"
    ] / 1000.0,
    s=13,
    color=validation_color,
    alpha=0.78,
    zorder=3
)


ax.text(
    0.03,
    0.03,
    (
        f"Train n={len(B_train)}\n"
        f"Validation n={len(B_val)}\n"
        f"Min edge distance = {B_min_km:.2f} km\n"
        f"<20 km: {B_within20_pct:.1f}% of train"
    ),
    transform=ax.transAxes,
    ha="left",
    va="bottom",
    fontsize=8.2,
    bbox=dict(
        boxstyle="round,pad=0.3",
        facecolor="white",
        alpha=0.85,
        edgecolor="0.75"
    )
)


ax.set_title(
    "(b) Scheme B: spatial block, no buffer"
)

ax.set_xlabel(
    "UTM Easting (km)"
)

ax.set_aspect(
    "equal",
    adjustable="box"
)

ax.grid(
    alpha=0.12
)


# =============================================================================
# PANEL C — SCHEME C
# =============================================================================

ax = axes[2]


# Full accepted source-patch footprint.
ax.scatter(
    nagpur[
        "center_x"
    ] / 1000.0,
    nagpur[
        "center_y"
    ] / 1000.0,
    s=6,
    color=background_color,
    alpha=0.42,
    zorder=1
)


# 20-km geometric exclusion zone.
buffer_plot = buffer_gdf.copy()

buffer_plot[
    "geometry"
] = buffer_plot.geometry.scale(
    xfact=0.001,
    yfact=0.001,
    origin=(0, 0)
)


buffer_plot.plot(
    ax=ax,
    color=buffer_color,
    alpha=0.12,
    edgecolor=buffer_color,
    linewidth=1.0,
    zorder=2
)


# Selected C training patches.
ax.scatter(
    C_train[
        "center_x"
    ] / 1000.0,
    C_train[
        "center_y"
    ] / 1000.0,
    s=10,
    color=train_color,
    alpha=0.62,
    zorder=3
)


# Identical validation patches.
ax.scatter(
    C_val[
        "center_x"
    ] / 1000.0,
    C_val[
        "center_y"
    ] / 1000.0,
    s=13,
    color=validation_color,
    alpha=0.78,
    zorder=4
)


ax.text(
    0.03,
    0.03,
    (
        f"Train n={len(C_train)}\n"
        f"Validation n={len(C_val)}\n"
        f"Min edge distance = {C_min_km:.2f} km\n"
        f"<20 km: {C_within20_pct:.1f}% of train"
    ),
    transform=ax.transAxes,
    ha="left",
    va="bottom",
    fontsize=8.2,
    bbox=dict(
        boxstyle="round,pad=0.3",
        facecolor="white",
        alpha=0.85,
        edgecolor="0.75"
    )
)


ax.set_title(
    "(c) Scheme C: same block + 20-km buffer"
)

ax.set_xlabel(
    "UTM Easting (km)"
)

ax.set_aspect(
    "equal",
    adjustable="box"
)

ax.grid(
    alpha=0.12
)


# =============================================================================
# FORCE IDENTICAL EXTENT FOR PANELS B AND C
# =============================================================================

xmin = (
    nagpur["left"].min()
    /
    1000.0
)

xmax = (
    nagpur["right"].max()
    /
    1000.0
)

ymin = (
    nagpur["bottom"].min()
    /
    1000.0
)

ymax = (
    nagpur["top"].max()
    /
    1000.0
)


xpad = (
    xmax
    -
    xmin
) * 0.03

ypad = (
    ymax
    -
    ymin
) * 0.03


for ax in [
    axes[1],
    axes[2]
]:

    ax.set_xlim(
        xmin - xpad,
        xmax + xpad
    )

    ax.set_ylim(
        ymin - ypad,
        ymax + ypad
    )


# =============================================================================
# SHARED LEGEND FOR PANELS B/C
# =============================================================================

split_legend = [
    Patch(
        facecolor=train_color,
        label="Selected training"
    ),
    Patch(
        facecolor=validation_color,
        label="Validation"
    ),
    Patch(
        facecolor=background_color,
        label="Other accepted patches"
    ),
    Patch(
        facecolor=buffer_color,
        alpha=0.18,
        label="20-km exclusion zone"
    )
]


fig.legend(
    handles=split_legend,
    loc="lower center",
    bbox_to_anchor=(
        0.67,
        0.01
    ),
    ncol=4,
    frameon=False,
    fontsize=8.5
)


# =============================================================================
# COMMON STYLE
# =============================================================================

for ax in axes:

    ax.tick_params(
        labelsize=8.5
    )


fig.tight_layout(
    rect=[
        0,
        0.07,
        1,
        1
    ],
    w_pad=1.8
)


# =============================================================================
# SAVE
# =============================================================================

PNG_FILE = os.path.join(
    OUT_DIR,
    "Figure1_study_design_FINAL_300dpi.png"
)

PDF_FILE = os.path.join(
    OUT_DIR,
    "Figure1_study_design_FINAL.pdf"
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

plt.close(
    fig
)


print("\n" + "=" * 100)
print("GENERATED")
print("=" * 100)

print(PNG_FILE)
print(PDF_FILE)

print("\nSTEP 11C PASS — FIGURE 1 GENERATED")