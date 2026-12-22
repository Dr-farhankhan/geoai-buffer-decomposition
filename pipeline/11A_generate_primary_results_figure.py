import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# STEP 11A — PRIMARY RESULTS FIGURE
# =============================================================================

BASE_DIR = PROJECT_DIR

INPUT_FILE = os.path.join(
    BASE_DIR,
    "08_model_training",
    "step8_all_run_metrics.csv"
)

OUT_DIR = os.path.join(
    BASE_DIR,
    "11_final_figures"
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)


# =============================================================================
# LOCKED DEFINITIONS
# =============================================================================

SCHEME_ORDER = [
    "A_random",
    "B_spatial",
    "C_buffered"
]

SCHEME_LABELS = {
    "A_random": "A: Random",
    "B_spatial": "B: Spatial block",
    "C_buffered": "C: Block + 20-km buffer"
}

INTERNAL = "Nagpur_internal_validation"
STRICT = "Wardha_strict_20km"

EXPECTED_FOLDS = [1, 2, 3, 4, 5]
EXPECTED_SEEDS = [42, 123, 2026]


# =============================================================================
# LOAD AND QA
# =============================================================================

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

print("=" * 96)
print("STEP 11A — PRIMARY RESULTS FIGURE")
print("=" * 96)

print("\nInput:")
print(INPUT_FILE)

print("\nRows:", len(df))
print("Columns:")
print(df.columns.tolist())


required = {
    "scheme",
    "evaluation",
    "experiment_id",
    "seed",
    "miou"
}

if not required.issubset(df.columns):

    raise RuntimeError(
        "\nExpected columns are missing.\n"
        f"Required: {sorted(required)}\n"
        f"Found: {df.columns.tolist()}"
    )


# Numeric conversion.
df["experiment_id"] = pd.to_numeric(
    df["experiment_id"]
).astype(int)

df["seed"] = pd.to_numeric(
    df["seed"]
).astype(int)

df["miou"] = pd.to_numeric(
    df["miou"]
)


# =============================================================================
# PRIMARY DATA ONLY
# =============================================================================

primary = df[
    df["scheme"].isin(SCHEME_ORDER)
    &
    df["evaluation"].isin([INTERNAL, STRICT])
].copy()


# Expected:
# 3 schemes × 2 evaluations × 5 folds × 3 seeds = 90 rows.

if len(primary) != 90:

    raise RuntimeError(
        f"Expected 90 primary metric rows, found {len(primary)}."
    )


if sorted(primary["experiment_id"].unique().tolist()) != EXPECTED_FOLDS:

    raise RuntimeError(
        "Unexpected experiment/fold IDs."
    )


if sorted(primary["seed"].unique().tolist()) != EXPECTED_SEEDS:

    raise RuntimeError(
        "Unexpected training seeds."
    )


if sorted(primary["scheme"].unique().tolist()) != sorted(SCHEME_ORDER):

    raise RuntimeError(
        "Unexpected scheme names."
    )


# Ensure one result per scheme × evaluation × fold × seed.
counts = (
    primary.groupby(
        [
            "scheme",
            "evaluation",
            "experiment_id",
            "seed"
        ]
    )
    .size()
)

if not (counts == 1).all():

    raise RuntimeError(
        "Duplicate or missing primary model results detected."
    )


print("\nPrimary data QA: PASS")
print("3 schemes × 2 evaluations × 5 folds × 3 seeds = 90 rows")


# =============================================================================
# FOLD MEANS
#
# Seeds are averaged WITHIN each spatial fold first.
# The five fold means are the descriptive replication units used in this plot.
# =============================================================================

fold_means = (
    primary.groupby(
        [
            "scheme",
            "evaluation",
            "experiment_id"
        ],
        as_index=False
    )
    .agg(
        fold_mean_miou=("miou", "mean"),
        fold_sd_across_seeds=("miou", "std")
    )
)


if len(fold_means) != 30:

    raise RuntimeError(
        f"Expected 30 fold means, found {len(fold_means)}."
    )


fold_means.to_csv(
    os.path.join(
        OUT_DIR,
        "Figure3_fold_level_primary_values.csv"
    ),
    index=False
)


# =============================================================================
# SCHEME SUMMARY — MEAN ± SD ACROSS FIVE FOLD MEANS
# =============================================================================

scheme_summary = (
    fold_means.groupby(
        [
            "scheme",
            "evaluation"
        ],
        as_index=False
    )
    .agg(
        mean_miou=("fold_mean_miou", "mean"),
        sd_across_folds=("fold_mean_miou", "std"),
        min_fold_miou=("fold_mean_miou", "min"),
        max_fold_miou=("fold_mean_miou", "max")
    )
)


scheme_summary.to_csv(
    os.path.join(
        OUT_DIR,
        "Figure3_primary_scheme_summary.csv"
    ),
    index=False
)


# =============================================================================
# GENERALIZATION GAP
#
# Gap = internal Nagpur mIoU − strict Wardha mIoU
# computed WITHIN scheme and spatial fold.
# =============================================================================

gap_wide = (
    fold_means.pivot(
        index=[
            "scheme",
            "experiment_id"
        ],
        columns="evaluation",
        values="fold_mean_miou"
    )
    .reset_index()
)

gap_wide.columns.name = None

gap_wide["generalization_gap"] = (
    gap_wide[INTERNAL]
    -
    gap_wide[STRICT]
)


gap_wide.to_csv(
    os.path.join(
        OUT_DIR,
        "Figure3_fold_level_generalization_gaps.csv"
    ),
    index=False
)


gap_summary = (
    gap_wide.groupby(
        "scheme",
        as_index=False
    )
    .agg(
        mean_gap=("generalization_gap", "mean"),
        sd_gap=("generalization_gap", "std")
    )
)


gap_summary.to_csv(
    os.path.join(
        OUT_DIR,
        "Figure3_generalization_gap_summary.csv"
    ),
    index=False
)


# =============================================================================
# PAIRED B − C EFFECTS BY FOLD
#
# B and C use the same validation geography.
# These fold differences are descriptive here.
# Formal bootstrap inference remains the locked Step-9 analysis.
# =============================================================================

bc = fold_means[
    fold_means["scheme"].isin(
        [
            "B_spatial",
            "C_buffered"
        ]
    )
].copy()


bc_wide = (
    bc.pivot(
        index=[
            "evaluation",
            "experiment_id"
        ],
        columns="scheme",
        values="fold_mean_miou"
    )
    .reset_index()
)

bc_wide.columns.name = None

bc_wide["B_minus_C"] = (
    bc_wide["B_spatial"]
    -
    bc_wide["C_buffered"]
)


bc_wide.to_csv(
    os.path.join(
        OUT_DIR,
        "Figure3_B_minus_C_fold_differences.csv"
    ),
    index=False
)


# =============================================================================
# PRINT EXACT NUMERICAL CHECKS
# =============================================================================

print("\n" + "=" * 96)
print("PRIMARY SCHEME SUMMARY")
print("=" * 96)

print(
    scheme_summary.to_string(
        index=False
    )
)


print("\n" + "=" * 96)
print("GENERALIZATION GAP SUMMARY")
print("=" * 96)

print(
    gap_summary.to_string(
        index=False
    )
)


print("\n" + "=" * 96)
print("B − C FOLD DIFFERENCES")
print("=" * 96)

print(
    bc_wide.to_string(
        index=False
    )
)

# =============================================================================
# FIGURE — FINAL PUBLICATION VERSION
# =============================================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(13.8, 4.6)
)

# Use Matplotlib's normal color cycle, but lock the same colors
# to the same concepts throughout the figure.
cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

internal_color = cycle[0]
strict_color = cycle[1]

scheme_colors = {
    "A_random": cycle[0],
    "B_spatial": cycle[1],
    "C_buffered": cycle[2]
}


# =============================================================================
# PANEL A — INTERNAL VS STRICT EXTERNAL PERFORMANCE
# =============================================================================

ax = axes[0]

x = np.arange(
    len(SCHEME_ORDER)
)

offset = 0.13


evaluation_styles = [
    (
        INTERNAL,
        -offset,
        "o",
        "Internal Nagpur",
        internal_color
    ),
    (
        STRICT,
        +offset,
        "s",
        "Strict Wardha",
        strict_color
    )
]


for (
    evaluation_name,
    dx,
    marker,
    label,
    plot_color
) in evaluation_styles:

    for scheme_index, scheme in enumerate(
        SCHEME_ORDER
    ):

        vals = (
            fold_means[
                (
                    fold_means["scheme"] == scheme
                )
                &
                (
                    fold_means["evaluation"]
                    == evaluation_name
                )
            ]
            .sort_values(
                "experiment_id"
            )[
                "fold_mean_miou"
            ]
            .to_numpy()
        )


        xpos = (
            scheme_index
            +
            dx
        )


        jitter = np.linspace(
            -0.035,
            0.035,
            len(vals)
        )


        ax.scatter(
            np.full(
                len(vals),
                xpos
            )
            +
            jitter,
            vals,
            marker=marker,
            s=28,
            alpha=0.42,
            color=plot_color,
            zorder=2
        )


        ax.errorbar(
            xpos,
            float(
                np.mean(vals)
            ),
            yerr=float(
                np.std(
                    vals,
                    ddof=1
                )
            ),
            marker=marker,
            markersize=7,
            linewidth=2.1,
            capsize=4,
            color=plot_color,
            zorder=4
        )


# Correct legend using the same actual plot colors.
ax.scatter(
    [],
    [],
    marker="o",
    s=45,
    color=internal_color,
    label="Internal Nagpur"
)

ax.scatter(
    [],
    [],
    marker="s",
    s=45,
    color=strict_color,
    label="Strict Wardha"
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    [
        "A\nRandom",
        "B\nSpatial block",
        "C\nBlock + 20-km buffer"
    ]
)

ax.set_ylabel(
    "mIoU"
)

ax.set_ylim(
    0.54,
    0.71
)

ax.set_title(
    "(a) Internal and external performance"
)

ax.grid(
    axis="y",
    alpha=0.18
)

ax.legend(
    frameon=False,
    fontsize=9
)


# =============================================================================
# PANEL B — GENERALIZATION GAP
# =============================================================================

ax = axes[1]


for scheme_index, scheme in enumerate(
    SCHEME_ORDER
):

    vals = (
        gap_wide[
            gap_wide["scheme"]
            ==
            scheme
        ]
        .sort_values(
            "experiment_id"
        )[
            "generalization_gap"
        ]
        .to_numpy()
    )


    jitter = np.linspace(
        -0.045,
        0.045,
        len(vals)
    )


    color = scheme_colors[
        scheme
    ]


    ax.scatter(
        np.full(
            len(vals),
            scheme_index
        )
        +
        jitter,
        vals,
        s=30,
        alpha=0.48,
        color=color,
        zorder=2
    )


    ax.errorbar(
        scheme_index,
        float(
            np.mean(vals)
        ),
        yerr=float(
            np.std(
                vals,
                ddof=1
            )
        ),
        marker="o",
        markersize=7,
        linewidth=2.2,
        capsize=4,
        color=color,
        zorder=4
    )


ax.axhline(
    0,
    linestyle=":",
    linewidth=1.1
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    [
        "A\nRandom",
        "B\nSpatial block",
        "C\nBlock + 20-km buffer"
    ]
)

ax.set_ylabel(
    "Internal − strict external mIoU"
)

ax.set_title(
    "(b) Validation generalization gap"
)

ax.grid(
    axis="y",
    alpha=0.18
)


# =============================================================================
# PANEL C — PAIRED B − C EFFECT
# =============================================================================

ax = axes[2]


internal_bc = (
    bc_wide[
        bc_wide["evaluation"]
        ==
        INTERNAL
    ]
    .sort_values(
        "experiment_id"
    )
)


strict_bc = (
    bc_wide[
        bc_wide["evaluation"]
        ==
        STRICT
    ]
    .sort_values(
        "experiment_id"
    )
)


positions = [
    0,
    1
]

datasets = [
    internal_bc,
    strict_bc
]

labels = [
    "Internal\nNagpur",
    "Strict\nWardha"
]

plot_colors = [
    internal_color,
    strict_color
]


for position, subset, plot_color in zip(
    positions,
    datasets,
    plot_colors
):

    vals = subset[
        "B_minus_C"
    ].to_numpy()


    jitter = np.linspace(
        -0.055,
        0.055,
        len(vals)
    )


    ax.scatter(
        np.full(
            len(vals),
            position
        )
        +
        jitter,
        vals,
        s=32,
        alpha=0.52,
        color=plot_color,
        zorder=3
    )


    ax.errorbar(
        position,
        float(
            np.mean(vals)
        ),
        yerr=float(
            np.std(
                vals,
                ddof=1
            )
        ),
        marker="D",
        markersize=7,
        linewidth=2.2,
        capsize=4,
        color=plot_color,
        zorder=5
    )


ax.axhline(
    0,
    linestyle=":",
    linewidth=1.1
)


ax.set_xticks(
    positions
)

ax.set_xticklabels(
    labels
)

ax.set_ylabel(
    "B − C mIoU"
)

ax.set_title(
    "(c) Additional effect of 20-km buffer"
)

ax.grid(
    axis="y",
    alpha=0.18
)


# =============================================================================
# COMMON STYLE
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
    "Figure3_primary_results_FINAL_300dpi.png"
)

PDF_FILE = os.path.join(
    OUT_DIR,
    "Figure3_primary_results_FINAL.pdf"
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


print("\n" + "=" * 96)
print("GENERATED")
print("=" * 96)

print(PNG_FILE)
print(PDF_FILE)

print("\nSTEP 11A PASS — PRIMARY RESULTS FIGURE GENERATED")