import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# =============================================================================
# STEP 10C — BUFFER-DISTANCE SENSITIVITY ANALYSIS
# =============================================================================

BASE_DIR = PROJECT_DIR

TRAINING_DIR = os.path.join(
    BASE_DIR,
    "10_buffer_sensitivity",
    "model_training"
)

INPUT_FILE = os.path.join(
    TRAINING_DIR,
    "step10_all_run_metrics.csv"
)

OUT_DIR = os.path.join(
    BASE_DIR,
    "10_buffer_sensitivity",
    "analysis"
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)


EXPECTED_BUFFERS = [
    0.0,
    13.4,
    15.7,
    18.6,
    20.0
]

EXPECTED_EXPERIMENTS = [
    1,
    2,
    3,
    4,
    5
]

EXPECTED_SEED = 42

EXPECTED_EVALUATIONS = [
    "Nagpur_internal_validation",
    "Wardha_strict_20km",
    "Wardha_full",
    "Wardha_proximal_lt20km"
]

INTERNAL_NAME = (
    "Nagpur_internal_validation"
)

STRICT_NAME = (
    "Wardha_strict_20km"
)


# =============================================================================
# LOAD
# =============================================================================

if not os.path.exists(
    INPUT_FILE
):

    raise FileNotFoundError(
        INPUT_FILE
    )


df = pd.read_csv(
    INPUT_FILE
)


required_columns = {
    "run_id",
    "experiment_id",
    "buffer_km",
    "seed",
    "evaluation",
    "miou",
    "overall_accuracy"
}


if not required_columns.issubset(
    df.columns
):

    raise RuntimeError(
        "Input file is missing required columns.\n"
        f"Required: {sorted(required_columns)}\n"
        f"Found: {df.columns.tolist()}"
    )


df["buffer_km"] = (
    pd.to_numeric(
        df["buffer_km"]
    )
    .round(1)
)


# =============================================================================
# STRICT QA
# =============================================================================

print("=" * 94)
print("STEP 10C — BUFFER-DISTANCE SENSITIVITY ANALYSIS")
print("=" * 94)


print(
    f"\nInput rows: {len(df)}"
)

print(
    f"Unique model runs: {df['run_id'].nunique()}"
)


if len(
    df
) != 100:

    raise RuntimeError(
        f"Expected 100 metric rows "
        f"(25 models x 4 evaluations), "
        f"found {len(df)}."
    )


if df[
    "run_id"
].nunique() != 25:

    raise RuntimeError(
        "Expected exactly 25 unique models."
    )


observed_seeds = sorted(
    df[
        "seed"
    ]
    .unique()
    .tolist()
)


if observed_seeds != [
    EXPECTED_SEED
]:

    raise RuntimeError(
        f"Expected only seed 42, "
        f"found {observed_seeds}."
    )


observed_buffers = sorted(
    df[
        "buffer_km"
    ]
    .unique()
    .tolist()
)


if observed_buffers != EXPECTED_BUFFERS:

    raise RuntimeError(
        "Unexpected buffer set.\n"
        f"Expected: {EXPECTED_BUFFERS}\n"
        f"Found: {observed_buffers}"
    )


observed_experiments = sorted(
    df[
        "experiment_id"
    ]
    .unique()
    .tolist()
)


if observed_experiments != EXPECTED_EXPERIMENTS:

    raise RuntimeError(
        "Unexpected experiment IDs."
    )


observed_evaluations = set(
    df[
        "evaluation"
    ]
)


if observed_evaluations != set(
    EXPECTED_EVALUATIONS
):

    raise RuntimeError(
        "Unexpected evaluation sets.\n"
        f"Expected: {EXPECTED_EVALUATIONS}\n"
        f"Found: {sorted(observed_evaluations)}"
    )


# Every experiment-buffer combination should
# contain exactly four evaluation rows.

combination_counts = (
    df.groupby(
        [
            "experiment_id",
            "buffer_km"
        ]
    )
    .size()
)


if not (
    combination_counts
    ==
    4
).all():

    raise RuntimeError(
        "One or more model runs do not "
        "have exactly four evaluations."
    )


# No duplicate evaluation records.

duplicate_check = df.duplicated(
    subset=[
        "experiment_id",
        "buffer_km",
        "seed",
        "evaluation"
    ]
)


if duplicate_check.any():

    raise RuntimeError(
        "Duplicate metric rows detected."
    )


print(
    "25-model sensitivity dataset: PASS"
)

print(
    "5 buffers x 5 folds x seed 42: PASS"
)

print(
    "Four evaluations/model: PASS"
)

print(
    "Duplicate check: PASS"
)


# =============================================================================
# 1. DESCRIPTIVE SUMMARY ACROSS FIVE SPATIAL FOLDS
# =============================================================================

summary = (
    df.groupby(
        [
            "buffer_km",
            "evaluation"
        ],
        as_index=False
    )
    .agg(
        n_folds=(
            "miou",
            "count"
        ),

        mean_miou=(
            "miou",
            "mean"
        ),

        sd_miou=(
            "miou",
            "std"
        ),

        min_miou=(
            "miou",
            "min"
        ),

        max_miou=(
            "miou",
            "max"
        ),

        mean_overall_accuracy=(
            "overall_accuracy",
            "mean"
        ),

        sd_overall_accuracy=(
            "overall_accuracy",
            "std"
        )
    )
)


summary_file = os.path.join(
    OUT_DIR,
    "step10C_buffer_descriptive_summary.csv"
)


summary.to_csv(
    summary_file,
    index=False
)


# =============================================================================
# 2. CORE FOLD-LEVEL TRAJECTORIES
# =============================================================================

core = df[
    df[
        "evaluation"
    ].isin(
        [
            INTERNAL_NAME,
            STRICT_NAME
        ]
    )
][
    [
        "experiment_id",
        "buffer_km",
        "evaluation",
        "miou",
        "overall_accuracy"
    ]
].copy()


wide = (
    core.pivot(
        index=[
            "experiment_id",
            "buffer_km"
        ],
        columns="evaluation",
        values="miou"
    )
    .reset_index()
)


wide.columns.name = None


wide = wide.rename(
    columns={
        INTERNAL_NAME:
            "nagpur_internal_miou",

        STRICT_NAME:
            "wardha_strict_miou"
    }
)


wide[
    "generalization_gap_internal_minus_strict"
] = (
    wide[
        "nagpur_internal_miou"
    ]
    -
    wide[
        "wardha_strict_miou"
    ]
)


trajectory_file = os.path.join(
    OUT_DIR,
    "step10C_fold_level_trajectories.csv"
)


wide.to_csv(
    trajectory_file,
    index=False
)


# =============================================================================
# 3. GENERALIZATION GAP SUMMARY
# =============================================================================

gap_summary = (
    wide.groupby(
        "buffer_km",
        as_index=False
    )
    .agg(
        mean_internal_miou=(
            "nagpur_internal_miou",
            "mean"
        ),

        sd_internal_miou=(
            "nagpur_internal_miou",
            "std"
        ),

        mean_strict_miou=(
            "wardha_strict_miou",
            "mean"
        ),

        sd_strict_miou=(
            "wardha_strict_miou",
            "std"
        ),

        mean_gap=(
            "generalization_gap_internal_minus_strict",
            "mean"
        ),

        sd_gap=(
            "generalization_gap_internal_minus_strict",
            "std"
        )
    )
)


gap_file = os.path.join(
    OUT_DIR,
    "step10C_generalization_gap_summary.csv"
)


gap_summary.to_csv(
    gap_file,
    index=False
)


# =============================================================================
# 4. PAIRED 0-vs-20 km CHANGES BY FOLD
#
# IMPORTANT:
# Descriptive only.
# No p-values are calculated here because Step 10 uses
# one pre-specified seed and is a secondary sensitivity analysis.
# =============================================================================

paired_records = []


for evaluation_name in EXPECTED_EVALUATIONS:

    sub = df[
        df[
            "evaluation"
        ]
        ==
        evaluation_name
    ]


    pivot = sub.pivot(
        index="experiment_id",
        columns="buffer_km",
        values="miou"
    )


    if (
        0.0
        not in pivot.columns
        or
        20.0
        not in pivot.columns
    ):

        raise RuntimeError(
            f"Missing 0 or 20 km values "
            f"for {evaluation_name}."
        )


    for experiment_id in EXPECTED_EXPERIMENTS:

        value_0 = float(
            pivot.loc[
                experiment_id,
                0.0
            ]
        )

        value_20 = float(
            pivot.loc[
                experiment_id,
                20.0
            ]
        )


        paired_records.append(
            {
                "experiment_id":
                    experiment_id,

                "evaluation":
                    evaluation_name,

                "miou_0km":
                    value_0,

                "miou_20km":
                    value_20,

                "change_20_minus_0":
                    value_20
                    -
                    value_0,

                "change_miou_points":
                    (
                        value_20
                        -
                        value_0
                    )
                    *
                    100.0
            }
        )


paired = pd.DataFrame(
    paired_records
)


# Add paired generalization-gap change.

gap_pivot = wide.pivot(
    index="experiment_id",
    columns="buffer_km",
    values=(
        "generalization_gap_internal_minus_strict"
    )
)


gap_change_records = []


for experiment_id in EXPECTED_EXPERIMENTS:

    gap_0 = float(
        gap_pivot.loc[
            experiment_id,
            0.0
        ]
    )

    gap_20 = float(
        gap_pivot.loc[
            experiment_id,
            20.0
        ]
    )


    gap_change_records.append(
        {
            "experiment_id":
                experiment_id,

            "gap_0km":
                gap_0,

            "gap_20km":
                gap_20,

            "gap_change_20_minus_0":
                gap_20
                -
                gap_0,

            "gap_change_miou_points":
                (
                    gap_20
                    -
                    gap_0
                )
                *
                100.0
        }
    )


gap_change = pd.DataFrame(
    gap_change_records
)


paired_file = os.path.join(
    OUT_DIR,
    "step10C_paired_0_vs_20km_changes.csv"
)


paired.to_csv(
    paired_file,
    index=False
)


gap_change_file = os.path.join(
    OUT_DIR,
    "step10C_paired_gap_changes.csv"
)


gap_change.to_csv(
    gap_change_file,
    index=False
)


# =============================================================================
# 5. CLASSWISE BUFFER SUMMARY
# =============================================================================

class_columns = [
    c
    for c in df.columns
    if c.startswith(
        "iou_"
    )
]


if class_columns:

    class_long = df.melt(
        id_vars=[
            "experiment_id",
            "buffer_km",
            "seed",
            "evaluation"
        ],

        value_vars=class_columns,

        var_name="class",

        value_name="iou"
    )


    class_long[
        "class"
    ] = (
        class_long[
            "class"
        ]
        .str.replace(
            "iou_",
            "",
            regex=False
        )
    )


    class_summary = (
        class_long.groupby(
            [
                "buffer_km",
                "evaluation",
                "class"
            ],
            as_index=False
        )
        .agg(
            n_folds=(
                "iou",
                "count"
            ),

            mean_iou=(
                "iou",
                "mean"
            ),

            sd_iou=(
                "iou",
                "std"
            ),

            min_iou=(
                "iou",
                "min"
            ),

            max_iou=(
                "iou",
                "max"
            )
        )
    )


    class_summary_file = os.path.join(
        OUT_DIR,
        "step10C_classwise_buffer_summary.csv"
    )


    class_summary.to_csv(
        class_summary_file,
        index=False
    )


# =============================================================================
# 6. PUBLICATION FIGURE — FINAL VERSION
# =============================================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(14.2, 4.6)
)

fold_linewidth = 0.9
fold_alpha = 0.30

mean_linewidth = 2.4
mean_marker_size = 5.5

# -------------------------------------------------------------------------
# Panel A — Internal Nagpur
# -------------------------------------------------------------------------

ax = axes[0]

for experiment_id in EXPECTED_EXPERIMENTS:

    fold_data = (
        wide[
            wide["experiment_id"] == experiment_id
        ]
        .sort_values("buffer_km")
    )

    ax.plot(
        fold_data["buffer_km"],
        fold_data["nagpur_internal_miou"],
        marker="o",
        markersize=4,
        linewidth=fold_linewidth,
        alpha=fold_alpha
    )


mean_internal = (
    wide.groupby("buffer_km")["nagpur_internal_miou"]
    .agg(["mean", "std"])
    .reindex(EXPECTED_BUFFERS)
)


ax.errorbar(
    EXPECTED_BUFFERS,
    mean_internal["mean"],
    yerr=mean_internal["std"],
    marker="o",
    markersize=mean_marker_size,
    linewidth=mean_linewidth,
    capsize=3,
    label="Mean ± SD"
)


ax.axvline(
    20.0,
    linestyle="--",
    linewidth=1.0,
    alpha=0.65
)


ax.text(
    19.65,
    0.705,
    "20-km $d_{crit}$",
    rotation=90,
    ha="right",
    va="top",
    fontsize=8
)


ax.set_title(
    "(a) Internal Nagpur validation",
    fontsize=11
)

ax.set_ylabel(
    "mIoU",
    fontsize=10
)

ax.set_ylim(
    0.50,
    0.71
)


# -------------------------------------------------------------------------
# Panel B — Strict Wardha
# -------------------------------------------------------------------------

ax = axes[1]

for experiment_id in EXPECTED_EXPERIMENTS:

    fold_data = (
        wide[
            wide["experiment_id"] == experiment_id
        ]
        .sort_values("buffer_km")
    )

    ax.plot(
        fold_data["buffer_km"],
        fold_data["wardha_strict_miou"],
        marker="o",
        markersize=4,
        linewidth=fold_linewidth,
        alpha=fold_alpha
    )


mean_strict = (
    wide.groupby("buffer_km")["wardha_strict_miou"]
    .agg(["mean", "std"])
    .reindex(EXPECTED_BUFFERS)
)


ax.errorbar(
    EXPECTED_BUFFERS,
    mean_strict["mean"],
    yerr=mean_strict["std"],
    marker="o",
    markersize=mean_marker_size,
    linewidth=mean_linewidth,
    capsize=3,
    label="Mean ± SD"
)


ax.axvline(
    20.0,
    linestyle="--",
    linewidth=1.0,
    alpha=0.65
)


ax.text(
    19.65,
    0.705,
    "20-km $d_{crit}$",
    rotation=90,
    ha="right",
    va="top",
    fontsize=8
)


ax.set_title(
    "(b) Strict Wardha holdout",
    fontsize=11
)

# Same y-scale as Panel A.
ax.set_ylim(
    0.50,
    0.71
)


# -------------------------------------------------------------------------
# Panel C — Generalization gap
# -------------------------------------------------------------------------

ax = axes[2]

for experiment_id in EXPECTED_EXPERIMENTS:

    fold_data = (
        wide[
            wide["experiment_id"] == experiment_id
        ]
        .sort_values("buffer_km")
    )

    ax.plot(
        fold_data["buffer_km"],
        fold_data[
            "generalization_gap_internal_minus_strict"
        ],
        marker="o",
        markersize=4,
        linewidth=fold_linewidth,
        alpha=fold_alpha
    )


mean_gap = (
    wide.groupby("buffer_km")[
        "generalization_gap_internal_minus_strict"
    ]
    .agg(["mean", "std"])
    .reindex(EXPECTED_BUFFERS)
)


ax.errorbar(
    EXPECTED_BUFFERS,
    mean_gap["mean"],
    yerr=mean_gap["std"],
    marker="o",
    markersize=mean_marker_size,
    linewidth=mean_linewidth,
    capsize=3,
    label="Mean ± SD"
)


ax.axhline(
    0.0,
    linestyle=":",
    linewidth=1.0
)


ax.axvline(
    20.0,
    linestyle="--",
    linewidth=1.0,
    alpha=0.65
)


ax.text(
    19.65,
    0.097,
    "20-km $d_{crit}$",
    rotation=90,
    ha="right",
    va="top",
    fontsize=8
)


ax.set_title(
    "(c) Internal − strict external gap",
    fontsize=11
)

ax.set_ylabel(
    "mIoU difference",
    fontsize=10
)


# -------------------------------------------------------------------------
# Common formatting
# -------------------------------------------------------------------------

for ax in axes:

    ax.set_xticks(
        EXPECTED_BUFFERS
    )

    ax.set_xticklabels(
        [
            "0",
            "13.4",
            "15.7",
            "18.6",
            "20.0"
        ],
        rotation=32,
        ha="right"
    )

    # Extra room after 20 km prevents collision with frame.
    ax.set_xlim(
        -1.0,
        21.3
    )

    ax.grid(
        alpha=0.18
    )

    ax.tick_params(
        labelsize=9
    )


# One shared legend instead of three repeated legends.

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.995),
    frameon=False,
    fontsize=9
)


fig.supxlabel(
    "Training–validation edge separation (km)",
    fontsize=10,
    y=0.02
)


fig.tight_layout(
    rect=[
        0,
        0.06,
        1,
        0.94
    ],
    w_pad=2.0
)


FIGURE_PNG = os.path.join(
    OUT_DIR,
    "Figure_step10C_buffer_sensitivity_FINAL_300dpi.png"
)

FIGURE_PDF = os.path.join(
    OUT_DIR,
    "Figure_step10C_buffer_sensitivity_FINAL.pdf"
)


fig.savefig(
    FIGURE_PNG,
    dpi=300,
    bbox_inches="tight"
)


fig.savefig(
    FIGURE_PDF,
    bbox_inches="tight"
)


plt.close(fig)


# =============================================================================
# 7. KEY NUMERICAL RESULTS
# =============================================================================

def get_mean(
    buffer_km,
    evaluation_name
):

    sub = summary[
        (
            summary[
                "buffer_km"
            ]
            ==
            buffer_km
        )
        &
        (
            summary[
                "evaluation"
            ]
            ==
            evaluation_name
        )
    ]


    if len(
        sub
    ) != 1:

        raise RuntimeError(
            "Could not uniquely obtain summary value."
        )


    return float(
        sub.iloc[
            0
        ][
            "mean_miou"
        ]
    )


internal_0 = get_mean(
    0.0,
    INTERNAL_NAME
)

internal_20 = get_mean(
    20.0,
    INTERNAL_NAME
)

strict_0 = get_mean(
    0.0,
    STRICT_NAME
)

strict_20 = get_mean(
    20.0,
    STRICT_NAME
)


internal_change = (
    internal_20
    -
    internal_0
)

strict_change = (
    strict_20
    -
    strict_0
)


gap_0 = (
    internal_0
    -
    strict_0
)

gap_20 = (
    internal_20
    -
    strict_20
)


internal_pair = paired[
    paired[
        "evaluation"
    ]
    ==
    INTERNAL_NAME
]


strict_pair = paired[
    paired[
        "evaluation"
    ]
    ==
    STRICT_NAME
]


n_internal_lower_20 = int(
    (
        internal_pair[
            "change_20_minus_0"
        ]
        <
        0
    ).sum()
)


n_strict_higher_20 = int(
    (
        strict_pair[
            "change_20_minus_0"
        ]
        >
        0
    ).sum()
)


# =============================================================================
# 8. SAVE MACHINE-READABLE NOTES
# =============================================================================

analysis_notes = {

    "analysis_role":
        "secondary descriptive sensitivity analysis",

    "number_of_models":
        25,

    "number_of_spatial_folds":
        5,

    "training_seed":
        42,

    "buffer_distances_km":
        EXPECTED_BUFFERS,

    "formal_inference_source":
        "Step 9 three-seed primary B-vs-C analysis",

    "step10_significance_testing":
        False,

    "internal_miou_0km":
        internal_0,

    "internal_miou_20km":
        internal_20,

    "internal_change_20_minus_0":
        internal_change,

    "strict_wardha_miou_0km":
        strict_0,

    "strict_wardha_miou_20km":
        strict_20,

    "strict_change_20_minus_0":
        strict_change,

    "gap_0km":
        gap_0,

    "gap_20km":
        gap_20,

    "n_folds_internal_20_lower_than_0":
        n_internal_lower_20,

    "n_folds_strict_20_higher_than_0":
        n_strict_higher_20
}


notes_file = os.path.join(
    OUT_DIR,
    "step10C_analysis_notes.json"
)


with open(
    notes_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        analysis_notes,
        f,
        indent=2
    )


# =============================================================================
# CONSOLE RESULTS
# =============================================================================

print("\n")
print("=" * 94)
print("STEP 10C KEY RESULTS")
print("=" * 94)


print(
    f"\nInternal Nagpur:"
)

print(
    f"  0 km  = {internal_0:.6f}"
)

print(
    f" 20 km  = {internal_20:.6f}"
)

print(
    f" change = {internal_change:+.6f} "
    f"({internal_change * 100:+.3f} mIoU points)"
)

print(
    f" folds with 20 km < 0 km: "
    f"{n_internal_lower_20}/5"
)


print(
    f"\nStrict Wardha:"
)

print(
    f"  0 km  = {strict_0:.6f}"
)

print(
    f" 20 km  = {strict_20:.6f}"
)

print(
    f" change = {strict_change:+.6f} "
    f"({strict_change * 100:+.3f} mIoU points)"
)

print(
    f" folds with 20 km > 0 km: "
    f"{n_strict_higher_20}/5"
)


print(
    "\nInternal minus strict external gap:"
)

print(
    f"  0 km = {gap_0:+.6f}"
)

print(
    f" 20 km = {gap_20:+.6f}"
)


print("\n")
print("Buffer-level core summary:")
print(
    gap_summary.to_string(
        index=False
    )
)


print("\n")
print("Paired 0-vs-20 km fold changes:")
print(
    paired[
        paired[
            "evaluation"
        ].isin(
            [
                INTERNAL_NAME,
                STRICT_NAME
            ]
        )
    ].to_string(
        index=False
    )
)


print("\n")
print("Generated files:")

for path in [
    summary_file,
    trajectory_file,
    gap_file,
    paired_file,
    gap_change_file,
    notes_file,
    FIGURE_PNG,
    FIGURE_PDF
]:

    print(
        " ",
        path
    )


print("\n")
print("=" * 94)
print("STEP 10C PASS — SENSITIVITY ANALYSIS COMPLETE")
print("=" * 94)