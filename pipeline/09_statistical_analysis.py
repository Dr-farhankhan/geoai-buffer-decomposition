import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import itertools

import numpy as np
import pandas as pd


# =============================================================================
# STEP 9 — STATISTICAL ANALYSIS
# =============================================================================

BASE_DIR = PROJECT_DIR

INPUT_FILE = os.path.join(
    BASE_DIR,
    "08_model_training",
    "step8_all_run_metrics.csv"
)

OUT_DIR = os.path.join(
    BASE_DIR,
    "09_statistical_analysis"
)

os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# SETTINGS
# =============================================================================

N_BOOT = 20000
RANDOM_SEED = 2026

EXPECTED_EXPERIMENTS = 5
EXPECTED_SEEDS = 3

SCHEMES = [
    "A_random",
    "B_spatial",
    "C_buffered"
]

EVALUATIONS = [
    "Nagpur_internal_validation",
    "Wardha_strict_20km",
    "Wardha_full",
    "Wardha_proximal_lt20km"
]

CLASS_COLUMNS = [
    "iou_Tree_cover",
    "iou_Cropland",
    "iou_Built_up",
    "iou_Open_land",
    "iou_Permanent_water"
]


# =============================================================================
# LOAD
# =============================================================================

df = pd.read_csv(INPUT_FILE)

print("=" * 90)
print("STEP 9 — STATISTICAL ANALYSIS")
print("=" * 90)

print("\nRows:", len(df))


# =============================================================================
# INTEGRITY
# =============================================================================

expected_rows = (
    5 * 3 * 3 * 4
)

if len(df) != expected_rows:
    raise ValueError(
        f"Expected {expected_rows} result rows, found {len(df)}."
    )


counts = (
    df.groupby(
        ["scheme", "evaluation"]
    )
    .size()
    .reset_index(name="n_runs")
)

if not np.all(
    counts["n_runs"].values == 15
):
    raise ValueError(
        "Not every scheme/evaluation combination has 15 runs."
    )


duplicate_count = df.duplicated(
    subset=[
        "experiment_id",
        "scheme",
        "seed",
        "evaluation"
    ]
).sum()

if duplicate_count != 0:
    raise ValueError(
        "Duplicate model/evaluation records detected."
    )


print("Integrity check: PASS")


# =============================================================================
# DESCRIPTIVE SUMMARY
# =============================================================================

summary = (
    df.groupby(
        ["scheme", "evaluation"],
        as_index=False
    )
    .agg(
        n_runs=("miou", "count"),
        mean_miou=("miou", "mean"),
        sd_miou=("miou", "std"),
        median_miou=("miou", "median"),
        min_miou=("miou", "min"),
        max_miou=("miou", "max"),
        mean_OA=("overall_accuracy", "mean"),
        sd_OA=("overall_accuracy", "std")
    )
)

summary.to_csv(
    os.path.join(
        OUT_DIR,
        "step9_overall_descriptive_summary.csv"
    ),
    index=False
)


# =============================================================================
# FOLD × SCHEME SUMMARY
# =============================================================================

fold_summary = (
    df.groupby(
        [
            "experiment_id",
            "scheme",
            "evaluation"
        ],
        as_index=False
    )
    .agg(
        mean_miou=("miou", "mean"),
        sd_across_seeds=("miou", "std")
    )
)

fold_summary.to_csv(
    os.path.join(
        OUT_DIR,
        "step9_fold_level_summary.csv"
    ),
    index=False
)


# =============================================================================
# HIERARCHICAL PAIRED BOOTSTRAP
# =============================================================================
#
# Resampling unit:
#   first spatial experiment/fold,
#   then training seed within fold.
#
# This respects the crossed five-fold × three-seed design better
# than treating all 15 observations as completely independent.
# =============================================================================

def hierarchical_paired_bootstrap(
    paired,
    diff_column,
    n_boot=N_BOOT,
    seed=RANDOM_SEED
):

    rng = np.random.default_rng(seed)

    experiments = sorted(
        paired["experiment_id"].unique()
    )

    boot_means = []

    for _ in range(n_boot):

        sampled_experiments = rng.choice(
            experiments,
            size=len(experiments),
            replace=True
        )

        sampled_diffs = []

        for experiment_id in sampled_experiments:

            fold_data = paired[
                paired["experiment_id"]
                ==
                experiment_id
            ]

            fold_values = fold_data[
                diff_column
            ].to_numpy()

            sampled_values = rng.choice(
                fold_values,
                size=len(fold_values),
                replace=True
            )

            sampled_diffs.extend(
                sampled_values.tolist()
            )

        boot_means.append(
            np.mean(sampled_diffs)
        )

    boot_means = np.asarray(
        boot_means
    )

    return {
        "ci_low":
            float(
                np.quantile(
                    boot_means,
                    0.025
                )
            ),

        "ci_high":
            float(
                np.quantile(
                    boot_means,
                    0.975
                )
            ),

        "prob_gt_zero":
            float(
                np.mean(
                    boot_means > 0
                )
            )
    }


# =============================================================================
# EXACT FOLD-LEVEL SIGN-FLIP TEST
# =============================================================================
#
# Training seeds are first averaged within each spatial experiment.
#
# With five folds there are exactly 2^5 = 32 sign combinations.
# =============================================================================

def exact_sign_flip_test(
    fold_differences
):

    values = np.asarray(
        fold_differences,
        dtype=float
    )

    observed = abs(
        np.mean(values)
    )

    null_statistics = []

    for signs in itertools.product(
        [-1, 1],
        repeat=len(values)
    ):

        signed = (
            values
            *
            np.asarray(signs)
        )

        null_statistics.append(
            abs(
                np.mean(signed)
            )
        )

    null_statistics = np.asarray(
        null_statistics
    )

    p_value = np.mean(
        null_statistics
        >=
        observed
    )

    return float(p_value)


# =============================================================================
# PAIRED COMPARISON FUNCTION
# =============================================================================

def compare_schemes(
    data,
    scheme_1,
    scheme_2,
    evaluation,
    metric
):

    subset = data[
        data["evaluation"]
        ==
        evaluation
    ]

    left = subset[
        subset["scheme"]
        ==
        scheme_1
    ][
        [
            "experiment_id",
            "seed",
            metric
        ]
    ].rename(
        columns={
            metric: "value_1"
        }
    )

    right = subset[
        subset["scheme"]
        ==
        scheme_2
    ][
        [
            "experiment_id",
            "seed",
            metric
        ]
    ].rename(
        columns={
            metric: "value_2"
        }
    )

    paired = left.merge(
        right,
        on=[
            "experiment_id",
            "seed"
        ],
        how="inner",
        validate="one_to_one"
    )

    if len(paired) != 15:
        raise ValueError(
            f"Expected 15 paired observations, found {len(paired)}."
        )

    # Positive = scheme_1 higher.
    paired["difference"] = (
        paired["value_1"]
        -
        paired["value_2"]
    )

    fold_diff = (
        paired.groupby(
            "experiment_id",
            as_index=False
        )["difference"]
        .mean()
    )

    bootstrap = (
        hierarchical_paired_bootstrap(
            paired,
            "difference"
        )
    )

    signflip_p = (
        exact_sign_flip_test(
            fold_diff[
                "difference"
            ].values
        )
    )

    return {
        "scheme_1":
            scheme_1,

        "scheme_2":
            scheme_2,

        "evaluation":
            evaluation,

        "metric":
            metric,

        "n_paired_runs":
            len(paired),

        "n_spatial_folds":
            len(fold_diff),

        "mean_scheme_1":
            float(
                paired[
                    "value_1"
                ].mean()
            ),

        "mean_scheme_2":
            float(
                paired[
                    "value_2"
                ].mean()
            ),

        "mean_difference_1_minus_2":
            float(
                paired[
                    "difference"
                ].mean()
            ),

        "sd_paired_difference":
            float(
                paired[
                    "difference"
                ].std(
                    ddof=1
                )
            ),

        "hierarchical_bootstrap_CI_low":
            bootstrap[
                "ci_low"
            ],

        "hierarchical_bootstrap_CI_high":
            bootstrap[
                "ci_high"
            ],

        "bootstrap_probability_difference_gt_zero":
            bootstrap[
                "prob_gt_zero"
            ],

        "exact_fold_signflip_p":
            signflip_p
    }, paired, fold_diff


# =============================================================================
# PRIMARY B vs C COMPARISONS
# =============================================================================
#
# B vs C is the PRIMARY inferential comparison because they use
# identical validation geometry for internal Nagpur validation.
# =============================================================================

primary_records = []

paired_detail_records = []

fold_detail_records = []


metrics = [
    "miou"
] + CLASS_COLUMNS


for evaluation in EVALUATIONS:

    for metric in metrics:

        result, paired, fold_diff = compare_schemes(
            df,
            "B_spatial",
            "C_buffered",
            evaluation,
            metric
        )

        primary_records.append(
            result
        )

        paired = paired.copy()

        paired[
            "evaluation"
        ] = evaluation

        paired[
            "metric"
        ] = metric

        paired_detail_records.append(
            paired
        )

        fold_diff = fold_diff.copy()

        fold_diff[
            "evaluation"
        ] = evaluation

        fold_diff[
            "metric"
        ] = metric

        fold_detail_records.append(
            fold_diff
        )


primary_df = pd.DataFrame(
    primary_records
)


primary_df.to_csv(
    os.path.join(
        OUT_DIR,
        "step9_primary_B_vs_C_effects.csv"
    ),
    index=False
)


pd.concat(
    paired_detail_records,
    ignore_index=True
).to_csv(
    os.path.join(
        OUT_DIR,
        "step9_B_vs_C_paired_run_differences.csv"
    ),
    index=False
)


pd.concat(
    fold_detail_records,
    ignore_index=True
).to_csv(
    os.path.join(
        OUT_DIR,
        "step9_B_vs_C_fold_mean_differences.csv"
    ),
    index=False
)


# =============================================================================
# EXTERNAL A vs B AND A vs C
# =============================================================================
#
# We compare A with B/C inferentially only for the identical
# Wardha evaluation sets.
#
# Internal A validation geometry differs from B/C, therefore
# internal A/B/C differences remain primarily descriptive.
# =============================================================================

external_evaluations = [
    "Wardha_strict_20km",
    "Wardha_full",
    "Wardha_proximal_lt20km"
]


external_records = []


for evaluation in external_evaluations:

    for comparison in [

        (
            "A_random",
            "B_spatial"
        ),

        (
            "A_random",
            "C_buffered"
        )

    ]:

        for metric in metrics:

            result, _, _ = compare_schemes(
                df,
                comparison[0],
                comparison[1],
                evaluation,
                metric
            )

            external_records.append(
                result
            )


external_df = pd.DataFrame(
    external_records
)


external_df.to_csv(
    os.path.join(
        OUT_DIR,
        "step9_external_scheme_comparisons.csv"
    ),
    index=False
)


# =============================================================================
# CLASS-WISE DESCRIPTIVE SUMMARY
# =============================================================================

class_records = []


for scheme in SCHEMES:

    for evaluation in EVALUATIONS:

        subset = df[
            (
                df["scheme"]
                ==
                scheme
            )
            &
            (
                df["evaluation"]
                ==
                evaluation
            )
        ]

        for column in CLASS_COLUMNS:

            values = subset[
                column
            ]

            class_records.append({

                "scheme":
                    scheme,

                "evaluation":
                    evaluation,

                "class":
                    column.replace(
                        "iou_",
                        ""
                    ),

                "n_runs":
                    len(values),

                "mean_iou":
                    float(
                        values.mean()
                    ),

                "sd_iou":
                    float(
                        values.std(
                            ddof=1
                        )
                    ),

                "median_iou":
                    float(
                        values.median()
                    )

            })


class_summary = pd.DataFrame(
    class_records
)


class_summary.to_csv(
    os.path.join(
        OUT_DIR,
        "step9_classwise_descriptive_summary.csv"
    ),
    index=False
)


# =============================================================================
# INTERNAL → STRICT-WARDHA GENERALIZATION GAP
# =============================================================================

internal = df[
    df["evaluation"]
    ==
    "Nagpur_internal_validation"
][
    [
        "experiment_id",
        "scheme",
        "seed",
        "miou"
    ]
].rename(
    columns={
        "miou":
            "internal_miou"
    }
)


strict = df[
    df["evaluation"]
    ==
    "Wardha_strict_20km"
][
    [
        "experiment_id",
        "scheme",
        "seed",
        "miou"
    ]
].rename(
    columns={
        "miou":
            "strict_wardha_miou"
    }
)


gap = internal.merge(
    strict,
    on=[
        "experiment_id",
        "scheme",
        "seed"
    ],
    validate="one_to_one"
)


gap[
    "internal_minus_strict_gap"
] = (
    gap[
        "internal_miou"
    ]
    -
    gap[
        "strict_wardha_miou"
    ]
)


gap.to_csv(
    os.path.join(
        OUT_DIR,
        "step9_internal_external_gap_by_run.csv"
    ),
    index=False
)


gap_summary = (
    gap.groupby(
        "scheme",
        as_index=False
    )
    .agg(
        n_runs=(
            "internal_minus_strict_gap",
            "count"
        ),

        mean_internal_miou=(
            "internal_miou",
            "mean"
        ),

        mean_strict_wardha_miou=(
            "strict_wardha_miou",
            "mean"
        ),

        mean_gap=(
            "internal_minus_strict_gap",
            "mean"
        ),

        sd_gap=(
            "internal_minus_strict_gap",
            "std"
        )
    )
)


gap_summary.to_csv(
    os.path.join(
        OUT_DIR,
        "step9_generalization_gap_summary.csv"
    ),
    index=False
)


# =============================================================================
# MOST IMPORTANT CONSOLE RESULTS
# =============================================================================

print("\n")
print("=" * 90)
print("PRIMARY B vs C — MACRO mIoU")
print("=" * 90)


main = primary_df[
    primary_df[
        "metric"
    ]
    ==
    "miou"
].copy()


columns_to_print = [

    "evaluation",

    "mean_scheme_1",

    "mean_scheme_2",

    "mean_difference_1_minus_2",

    "hierarchical_bootstrap_CI_low",

    "hierarchical_bootstrap_CI_high",

    "exact_fold_signflip_p"

]


print(
    main[
        columns_to_print
    ].to_string(
        index=False
    )
)


print("\n")
print("=" * 90)
print("GENERALIZATION GAP")
print("=" * 90)


print(
    gap_summary.to_string(
        index=False
    )
)


print("\n")
print("=" * 90)
print("STEP 9 COMPLETE")
print("=" * 90)


print(
    "\nUpload these files:"
)


for name in [

    "step9_primary_B_vs_C_effects.csv",

    "step9_B_vs_C_fold_mean_differences.csv",

    "step9_external_scheme_comparisons.csv",

    "step9_classwise_descriptive_summary.csv",

    "step9_generalization_gap_summary.csv"

]:

    print(
        os.path.join(
            OUT_DIR,
            name
        )
    )