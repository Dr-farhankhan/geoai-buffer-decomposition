import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import json
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import segmentation_models_pytorch as smp


# =============================================================================
# STEP 8
# PRIMARY MODEL TRAINING + INTERNAL / EXTERNAL EVALUATION
# =============================================================================
#
# IMPORTANT:
#
# First run:
#     MODE = "SMOKE"
#
# After successful verification:
#     MODE = "FULL"
#
# The smoke test and final experiment write to DIFFERENT folders.
# =============================================================================


# =============================================================================
# 1. MODE
# =============================================================================

MODE = "FULL"

# After smoke-test verification change ONLY this to:
#
# MODE = "FULL"


# =============================================================================
# 2. PATHS
# =============================================================================

BASE_DIR = PROJECT_DIR


STEP5_MANIFEST = os.path.join(
    BASE_DIR,
    "05_final_splits",
    "step5_primary_split_manifest.csv"
)


WARDHA_STRICT = os.path.join(
    BASE_DIR,
    "06_wardha_benchmark",
    "step6_wardha_strict20km_manifest.csv"
)


WARDHA_FULL = os.path.join(
    BASE_DIR,
    "06_wardha_benchmark",
    "step6_wardha_full_manifest.csv"
)


WARDHA_PROXIMAL = os.path.join(
    BASE_DIR,
    "06_wardha_benchmark",
    "step6_wardha_proximal_manifest.csv"
)


if MODE == "SMOKE":

    OUT_DIR = os.path.join(
        BASE_DIR,
        "08_model_training_SMOKE"
    )

else:

    OUT_DIR = os.path.join(
        BASE_DIR,
        "08_model_training"
    )


os.makedirs(
    OUT_DIR,
    exist_ok=True
)


HISTORY_DIR = os.path.join(
    OUT_DIR,
    "histories"
)


RUN_RESULT_DIR = os.path.join(
    OUT_DIR,
    "run_results"
)


CHECKPOINT_DIR = os.path.join(
    OUT_DIR,
    "checkpoints"
)


os.makedirs(
    HISTORY_DIR,
    exist_ok=True
)


os.makedirs(
    RUN_RESULT_DIR,
    exist_ok=True
)


os.makedirs(
    CHECKPOINT_DIR,
    exist_ok=True
)


# =============================================================================
# 3. LOCKED EXPERIMENTAL PARAMETERS
# =============================================================================

NUM_CLASSES = 5

INPUT_CHANNELS = 6

IGNORE_INDEX = 255


CLASS_NAMES = [

    "Tree_cover",

    "Cropland",

    "Built_up",

    "Open_land",

    "Permanent_water"

]


SCHEMES = [

    "A_random",

    "B_spatial",

    "C_buffered"

]


FULL_SEEDS = [

    42,

    123,

    2026

]


N_EXPERIMENTS = 5


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

FULL_EPOCHS = 40

SMOKE_EPOCHS = 2


LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4


# Batch size 4 is conservative for GPUs with limited VRAM.
#
# If you have >= 12 GB VRAM, you can normally try 8,
# but DO NOT change it after starting the final experiment.
BATCH_SIZE = 2


NUM_WORKERS = 0

# 0 is safest on Windows.
#
# We can increase this later only BEFORE the FULL run if desired.


# Save checkpoints only for the pre-specified seed.
#
# This avoids generating several GB of unnecessary model files.
CHECKPOINT_SEED = 42


# =============================================================================
# 4. SELECT RUN PLAN
# =============================================================================

if MODE == "SMOKE":

    EXPERIMENT_IDS = [1]

    ACTIVE_SCHEMES = [
        "A_random"
    ]

    ACTIVE_SEEDS = [
        42
    ]

    EPOCHS = SMOKE_EPOCHS


elif MODE == "FULL":

    EXPERIMENT_IDS = list(
        range(
            1,
            N_EXPERIMENTS + 1
        )
    )

    ACTIVE_SCHEMES = SCHEMES

    ACTIVE_SEEDS = FULL_SEEDS

    EPOCHS = FULL_EPOCHS


else:

    raise ValueError(
        'MODE must be "SMOKE" or "FULL".'
    )


# =============================================================================
# 5. DEVICE
# =============================================================================

DEVICE = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else

    "cpu"

)


USE_AMP = (

    DEVICE.type
    ==
    "cuda"

)


print("=" * 90)

print("STEP 8 — PRIMARY SEGMENTATION EXPERIMENT")

print("=" * 90)


print(
    "\nMODE:",
    MODE
)


print(
    "DEVICE:",
    DEVICE
)


if DEVICE.type == "cuda":

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


print(
    "PyTorch:",
    torch.__version__
)


print(
    "Epochs:",
    EPOCHS
)


print(
    "Batch size:",
    BATCH_SIZE
)


print(
    "AMP enabled:",
    USE_AMP
)


# =============================================================================
# 6. REPRODUCIBILITY
# =============================================================================

def set_seed(seed):


    random.seed(
        seed
    )


    np.random.seed(
        seed
    )


    torch.manual_seed(
        seed
    )


    if torch.cuda.is_available():

        torch.cuda.manual_seed(
            seed
        )

        torch.cuda.manual_seed_all(
            seed
        )


    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# =============================================================================
# 7. DATASET
# =============================================================================

class PatchDataset(Dataset):


    def __init__(
        self,
        table
    ):


        self.table = (
            table
            .reset_index(
                drop=True
            )
            .copy()
        )


    def __len__(
        self
    ):


        return len(
            self.table
        )


    def __getitem__(
        self,
        index
    ):


        row = self.table.iloc[
            index
        ]


        image = np.load(
            row[
                "image_path"
            ]
        ).astype(
            np.float32
        )


        mask = np.load(
            row[
                "mask_path"
            ]
        ).astype(
            np.int64
        )


        # ---------------------------------------------------------
        # Ignore pixels should not contain meaningful input values
        # during optimization.
        # ---------------------------------------------------------

        ignore = (
            mask
            ==
            IGNORE_INDEX
        )


        if np.any(
            ignore
        ):


            image[
                :,
                ignore
            ] = 0.0


        image = np.ascontiguousarray(
            image
        )


        mask = np.ascontiguousarray(
            mask
        )


        return (

            torch.from_numpy(
                image
            ),

            torch.from_numpy(
                mask
            )

        )


# =============================================================================
# 8. LOAD DATA TABLES
# =============================================================================

for path in [

    STEP5_MANIFEST,

    WARDHA_STRICT,

    WARDHA_FULL,

    WARDHA_PROXIMAL

]:

    if not os.path.exists(
        path
    ):

        raise FileNotFoundError(
            path
        )


nagpur_manifest = pd.read_csv(
    STEP5_MANIFEST
)


wardha_strict = pd.read_csv(
    WARDHA_STRICT
)


wardha_full = pd.read_csv(
    WARDHA_FULL
)


wardha_proximal = pd.read_csv(
    WARDHA_PROXIMAL
)


print(
    "\nWardha strict patches:",
    len(
        wardha_strict
    )
)


print(
    "Wardha full patches:",
    len(
        wardha_full
    )
)


print(
    "Wardha proximal patches:",
    len(
        wardha_proximal
    )
)


# =============================================================================
# 9. DATALOADER
# =============================================================================

def make_loader(
    table,
    batch_size,
    shuffle,
    seed
):


    dataset = PatchDataset(
        table
    )


    generator = torch.Generator()


    generator.manual_seed(
        seed
    )


    return DataLoader(

        dataset,

        batch_size=batch_size,

        shuffle=shuffle,

        num_workers=NUM_WORKERS,

        pin_memory=(
            DEVICE.type
            ==
            "cuda"
        ),

        drop_last=False,

        generator=generator

    )


# =============================================================================
# 10. MODEL
# =============================================================================

def build_model():


    model = smp.Unet(

        encoder_name="resnet34",

        encoder_weights=None,

        in_channels=INPUT_CHANNELS,

        classes=NUM_CLASSES

    )


    return model


# =============================================================================
# 11. TRAIN ONE EPOCH
# =============================================================================

def train_one_epoch(

    model,

    loader,

    optimizer,

    criterion,

    scaler

):


    model.train()


    running_loss = 0.0

    n_batches = 0


    for images, masks in loader:


        images = images.to(

            DEVICE,

            non_blocking=True

        )


        masks = masks.to(

            DEVICE,

            non_blocking=True

        )


        optimizer.zero_grad(
            set_to_none=True
        )


        with torch.amp.autocast(
    device_type=DEVICE.type,
    enabled=USE_AMP
):


            logits = model(
                images
            )


            loss = criterion(

                logits,

                masks

            )


        scaler.scale(
            loss
        ).backward()


        scaler.step(
            optimizer
        )


        scaler.update()


        running_loss += float(
            loss.item()
        )


        n_batches += 1


    return (

        running_loss

        /

        max(
            n_batches,
            1
        )

    )


# =============================================================================
# 12. EVALUATION
# =============================================================================

@torch.no_grad()
def evaluate(

    model,

    loader,

    criterion

):


    model.eval()


    confusion = torch.zeros(

        (
            NUM_CLASSES,
            NUM_CLASSES
        ),

        dtype=torch.int64,

        device=DEVICE

    )


    total_loss = 0.0

    n_batches = 0


    for images, masks in loader:


        images = images.to(

            DEVICE,

            non_blocking=True

        )


        masks = masks.to(

            DEVICE,

            non_blocking=True

        )


        with torch.amp.autocast(
    device_type=DEVICE.type,
    enabled=USE_AMP
):


            logits = model(
                images
            )


            loss = criterion(

                logits,

                masks

            )


        prediction = torch.argmax(

            logits,

            dim=1

        )


        valid = (

            masks
            !=
            IGNORE_INDEX

        )


        target_valid = masks[
            valid
        ]


        prediction_valid = prediction[
            valid
        ]


        encoded = (

            target_valid

            *
            NUM_CLASSES

            +

            prediction_valid

        )


        bincount = torch.bincount(

            encoded,

            minlength=(
                NUM_CLASSES
                *
                NUM_CLASSES
            )

        )


        confusion += bincount.reshape(

            NUM_CLASSES,

            NUM_CLASSES

        )


        total_loss += float(
            loss.item()
        )


        n_batches += 1


    confusion_np = (

        confusion

        .cpu()

        .numpy()

        .astype(
            np.int64
        )

    )


    intersection = np.diag(
        confusion_np
    ).astype(
        np.float64
    )


    target_count = confusion_np.sum(
        axis=1
    ).astype(
        np.float64
    )


    predicted_count = confusion_np.sum(
        axis=0
    ).astype(
        np.float64
    )


    union = (

        target_count

        +

        predicted_count

        -

        intersection

    )


    class_iou = np.divide(

        intersection,

        union,

        out=np.full(
            NUM_CLASSES,
            np.nan,
            dtype=np.float64
        ),

        where=(
            union > 0
        )

    )


    mean_iou = float(

        np.nanmean(
            class_iou
        )

    )


    overall_accuracy = float(

        intersection.sum()

        /

        confusion_np.sum()

    )


    return {

        "loss":

            total_loss

            /

            max(
                n_batches,
                1
            ),

        "miou":

            mean_iou,

        "overall_accuracy":

            overall_accuracy,

        "class_iou":

            class_iou,

        "confusion":

            confusion_np

    }


# =============================================================================
# 13. RESULT WRITER
# =============================================================================

def evaluation_to_row(

    experiment_id,

    scheme,

    seed,

    evaluation_name,

    n_patches,

    metrics

):


    row = {

        "experiment_id":
            experiment_id,

        "scheme":
            scheme,

        "seed":
            seed,

        "evaluation":
            evaluation_name,

        "n_patches":
            n_patches,

        "loss":
            metrics[
                "loss"
            ],

        "miou":
            metrics[
                "miou"
            ],

        "overall_accuracy":
            metrics[
                "overall_accuracy"
            ]

    }


    for class_id, class_name in enumerate(
        CLASS_NAMES
    ):


        row[
            "iou_"
            +
            class_name
        ] = float(

            metrics[
                "class_iou"
            ][
                class_id
            ]

        )


    return row


# =============================================================================
# 14. STATIC EXTERNAL LOADERS
# =============================================================================

# Shuffle is always False during evaluation.

strict_loader = make_loader(

    wardha_strict,

    BATCH_SIZE,

    False,

    9991

)


full_loader = make_loader(

    wardha_full,

    BATCH_SIZE,

    False,

    9992

)


proximal_loader = make_loader(

    wardha_proximal,

    BATCH_SIZE,

    False,

    9993

)


# =============================================================================
# 15. MAIN EXPERIMENT
# =============================================================================

for experiment_id in EXPERIMENT_IDS:


    for scheme in ACTIVE_SCHEMES:


        split = nagpur_manifest[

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

        ].copy()


        train_table = split[

            split[
                "role"
            ]
            ==
            "train"

        ].copy()


        validation_table = split[

            split[
                "role"
            ]
            ==
            "validation"

        ].copy()


        if len(
            train_table
        ) != 593:

            raise ValueError(

                f"Unexpected training size: "
                f"experiment={experiment_id}, "
                f"scheme={scheme}, "
                f"N={len(train_table)}"

            )


        for seed in ACTIVE_SEEDS:


            run_name = (

                f"exp{experiment_id:02d}_"
                f"{scheme}_"
                f"seed{seed}"

            )


            result_path = os.path.join(

                RUN_RESULT_DIR,

                run_name
                +
                "_metrics.csv"

            )


            history_path = os.path.join(

                HISTORY_DIR,

                run_name
                +
                "_history.csv"

            )


            # -----------------------------------------------------
            # Resume support
            # -----------------------------------------------------

            if os.path.exists(
                result_path
            ):


                print(
                    "\nSKIPPING completed run:",
                    run_name
                )


                continue


            print("\n")
            print("=" * 90)

            print(
                "TRAINING:",
                run_name
            )

            print("=" * 90)


            set_seed(
                seed
            )


            train_loader = make_loader(

                train_table,

                BATCH_SIZE,

                True,

                seed

            )


            validation_loader = make_loader(

                validation_table,

                BATCH_SIZE,

                False,

                seed
                +
                100000

            )


            model = build_model().to(
                DEVICE
            )


            criterion = nn.CrossEntropyLoss(

                ignore_index=IGNORE_INDEX

            )


            optimizer = torch.optim.AdamW(

                model.parameters(),

                lr=LEARNING_RATE,

                weight_decay=WEIGHT_DECAY

            )


            scheduler = (

                torch.optim.lr_scheduler.CosineAnnealingLR(

                    optimizer,

                    T_max=EPOCHS,

                    eta_min=1e-5

                )

            )


            scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)


            # =====================================================
            # TRAIN — FIXED EPOCH COUNT
            # =====================================================

            history = []


            for epoch in range(
                1,
                EPOCHS + 1
            ):


                train_loss = train_one_epoch(

                    model,

                    train_loader,

                    optimizer,

                    criterion,

                    scaler

                )


                current_lr = optimizer.param_groups[
                    0
                ][
                    "lr"
                ]


                history.append({

                    "experiment_id":
                        experiment_id,

                    "scheme":
                        scheme,

                    "seed":
                        seed,

                    "epoch":
                        epoch,

                    "train_loss":
                        train_loss,

                    "learning_rate":
                        current_lr

                })


                scheduler.step()


                print(

                    f"{run_name} | "
                    f"epoch {epoch:02d}/{EPOCHS} | "
                    f"loss={train_loss:.5f} | "
                    f"lr={current_lr:.7f}"

                )


            pd.DataFrame(
                history
            ).to_csv(

                history_path,

                index=False

            )


            # =====================================================
            # EVALUATION
            # =====================================================

            evaluation_rows = []


            evaluation_sets = [

                (
                    "Nagpur_internal_validation",

                    validation_loader,

                    len(
                        validation_table
                    )

                ),

                (
                    "Wardha_strict_20km",

                    strict_loader,

                    len(
                        wardha_strict
                    )

                ),

                (
                    "Wardha_full",

                    full_loader,

                    len(
                        wardha_full
                    )

                ),

                (
                    "Wardha_proximal_lt20km",

                    proximal_loader,

                    len(
                        wardha_proximal
                    )

                )

            ]


            confusion_store = {}


            for (

                evaluation_name,

                loader,

                n_patches

            ) in evaluation_sets:


                metrics = evaluate(

                    model,

                    loader,

                    criterion

                )


                evaluation_rows.append(

                    evaluation_to_row(

                        experiment_id,

                        scheme,

                        seed,

                        evaluation_name,

                        n_patches,

                        metrics

                    )

                )


                confusion_store[

                    evaluation_name

                ] = (

                    metrics[
                        "confusion"
                    ]
                    .tolist()

                )


                print(

                    f"  {evaluation_name:30s} | "
                    f"mIoU={metrics['miou']:.4f} | "
                    f"OA={metrics['overall_accuracy']:.4f}"

                )


            # -----------------------------------------------------
            # SAVE RUN RESULTS
            # -----------------------------------------------------

            pd.DataFrame(

                evaluation_rows

            ).to_csv(

                result_path,

                index=False

            )


            confusion_path = os.path.join(

                RUN_RESULT_DIR,

                run_name
                +
                "_confusion.json"

            )


            with open(

                confusion_path,

                "w",

                encoding="utf-8"

            ) as f:


                json.dump(

                    confusion_store,

                    f,

                    indent=2

                )


            # -----------------------------------------------------
            # SAVE PRE-SPECIFIED CHECKPOINT
            # -----------------------------------------------------

            if seed == CHECKPOINT_SEED:


                checkpoint_path = os.path.join(

                    CHECKPOINT_DIR,

                    run_name
                    +
                    "_final.pth"

                )


                torch.save(

                    {

                        "experiment_id":
                            experiment_id,

                        "scheme":
                            scheme,

                        "seed":
                            seed,

                        "epochs":
                            EPOCHS,

                        "model_state_dict":
                            model.state_dict(),

                        "architecture":
                            "U-Net",

                        "encoder":
                            "resnet34",

                        "encoder_weights":
                            None,

                        "input_channels":
                            INPUT_CHANNELS,

                        "classes":
                            CLASS_NAMES

                    },

                    checkpoint_path

                )


            # -----------------------------------------------------
            # CLEAN GPU MEMORY
            # -----------------------------------------------------

            del model

            del optimizer

            del scheduler

            del scaler


            if torch.cuda.is_available():

                torch.cuda.empty_cache()


# =============================================================================
# 16. AGGREGATE ALL COMPLETED RUNS
# =============================================================================

all_result_files = [

    os.path.join(
        RUN_RESULT_DIR,
        name
    )

    for name in os.listdir(
        RUN_RESULT_DIR
    )

    if name.endswith(
        "_metrics.csv"
    )

]


if all_result_files:


    all_results = pd.concat(

        [

            pd.read_csv(
                path
            )

            for path
            in all_result_files

        ],

        ignore_index=True

    )


    all_results = all_results.sort_values(

        [

            "experiment_id",

            "scheme",

            "seed",

            "evaluation"

        ]

    )


    combined_path = os.path.join(

        OUT_DIR,

        "step8_all_run_metrics.csv"

    )


    all_results.to_csv(

        combined_path,

        index=False

    )


    # ---------------------------------------------------------
    # Simple summary
    # ---------------------------------------------------------

    summary = (

        all_results

        .groupby(

            [

                "scheme",

                "evaluation"

            ],

            as_index=False

        )

        .agg(

            n_runs=(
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

            mean_overall_accuracy=(
                "overall_accuracy",
                "mean"
            )

        )

    )


    summary_path = os.path.join(

        OUT_DIR,

        "step8_preliminary_summary.csv"

    )


    summary.to_csv(

        summary_path,

        index=False

    )


    print("\n")
    print("=" * 90)

    print(
        "CURRENT RESULT SUMMARY"
    )

    print("=" * 90)


    print(

        summary.to_string(
            index=False
        )

    )


# =============================================================================
# 17. SAVE LOCKED MODEL CONFIGURATION
# =============================================================================

model_configuration = {

    "mode":
        MODE,

    "architecture":
        "U-Net",

    "encoder":
        "ResNet-34",

    "encoder_weights":
        None,

    "input_channels":
        [
            "B2",
            "B3",
            "B4",
            "B8",
            "B11",
            "B12"
        ],

    "input_scaling":
        "reflectance / 10000 from Step 2",

    "additional_zscore_normalization":
        False,

    "classes":
        CLASS_NAMES,

    "ignore_index":
        IGNORE_INDEX,

    "loss":
        "unweighted cross entropy",

    "optimizer":
        "AdamW",

    "learning_rate":
        LEARNING_RATE,

    "weight_decay":
        WEIGHT_DECAY,

    "scheduler":
        "CosineAnnealingLR",

    "epochs":
        EPOCHS,

    "batch_size":
        BATCH_SIZE,

    "early_stopping":
        False,

    "validation_based_model_selection":
        False,

    "model_seeds":
        ACTIVE_SEEDS,

    "primary_metric":
        "macro mIoU",

    "primary_external_benchmark":
        "Wardha_strict_20km",

    "primary_training_n":
        593

}


with open(

    os.path.join(
        OUT_DIR,
        "step8_model_configuration.json"
    ),

    "w",

    encoding="utf-8"

) as f:


    json.dump(

        model_configuration,

        f,

        indent=2

    )


print("\n")
print("=" * 90)

print(
    f"STEP 8 {MODE} RUN COMPLETE"
)

print("=" * 90)