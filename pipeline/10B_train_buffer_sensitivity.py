import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)

import os
import json
import random
import time
import gc

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import segmentation_models_pytorch as smp


# =============================================================================
# STEP 10B — BUFFER-DISTANCE SENSITIVITY TRAINING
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

STEP6_DIR = os.path.join(
    BASE_DIR,
    "06_wardha_benchmark"
)

STEP10_DIR = os.path.join(
    BASE_DIR,
    "10_buffer_sensitivity"
)

SPLIT_DIR = os.path.join(
    STEP10_DIR,
    "splits"
)


# =============================================================================
# MODE
#
# FIRST RUN:
#     MODE = "SMOKE"
#
# AFTER SMOKE PASSES:
#     MODE = "FULL"
# =============================================================================

MODE = "FULL"


# =============================================================================
# LOCKED MODEL SETTINGS
# =============================================================================

NUM_CLASSES = 5
IN_CHANNELS = 6

IGNORE_INDEX = 255

TRAIN_N = 593

BATCH_SIZE = 2

LR = 1e-3
WEIGHT_DECAY = 1e-4
ETA_MIN = 1e-5

NUM_WORKERS = 0

SEEDS = [
    42,
    123,
    2026
]

BUFFER_DISTANCES_KM = [
    0.0,
    13.4,
    15.7,
    18.6,
    20.0
]

EXPERIMENTS = [
    1,
    2,
    3,
    4,
    5
]

EXPECTED_VAL_COUNTS = {
    1: 317,
    2: 285,
    3: 246,
    4: 289,
    5: 286
}

CLASS_NAMES = [
    "Tree_cover",
    "Cropland",
    "Built_up",
    "Open_land",
    "Permanent_water"
]


# =============================================================================
# MODE-SPECIFIC SETTINGS
# =============================================================================

if MODE == "SMOKE":

    EPOCHS = 2

    RUN_EXPERIMENTS = [
        1
    ]

    RUN_BUFFERS = [
        13.4
    ]

    RUN_SEEDS = [
        42
    ]

    OUT_DIR = os.path.join(
        STEP10_DIR,
        "model_training_SMOKE"
    )

elif MODE == "FULL":

    EPOCHS = 40

    RUN_EXPERIMENTS = EXPERIMENTS

    RUN_BUFFERS = BUFFER_DISTANCES_KM

    # Secondary sensitivity analysis uses the pre-specified seed 42 only.
    # Main inferential results remain based on the three-seed Step 8 experiment.
    RUN_SEEDS = [42]

    OUT_DIR = os.path.join(
        STEP10_DIR,
        "model_training"
    )

else:

    raise ValueError(
        "MODE must be SMOKE or FULL."
    )


os.makedirs(
    OUT_DIR,
    exist_ok=True
)

HISTORY_DIR = os.path.join(
    OUT_DIR,
    "histories"
)

os.makedirs(
    HISTORY_DIR,
    exist_ok=True
)


# =============================================================================
# OUTPUT FILES
# =============================================================================

RESULT_FILE = os.path.join(
    OUT_DIR,
    "step10_all_run_metrics.csv"
)

CONFIG_FILE = os.path.join(
    OUT_DIR,
    "step10_training_configuration.json"
)


# =============================================================================
# DEVICE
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


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# =============================================================================
# BUFFER LABEL
# =============================================================================

def buffer_label(
    buffer_km
):

    return (
        f"{buffer_km:.1f}"
        .replace(
            ".",
            "p"
        )
    )


# =============================================================================
# LOAD WARDHA METADATA
# =============================================================================

WARDHA_META_FILE = os.path.join(
    WARDHA_DIR,
    "wardha_patch_metadata.csv"
)

wardha_meta = pd.read_csv(
    WARDHA_META_FILE
)

if (
    "image_file"
    in wardha_meta.columns
    and
    "img_file"
    not in wardha_meta.columns
):

    wardha_meta = wardha_meta.rename(
        columns={
            "image_file":
                "img_file"
        }
    )


required_wardha_meta = {
    "patch_id",
    "img_file",
    "mask_file"
}

if not required_wardha_meta.issubset(
    wardha_meta.columns
):

    raise RuntimeError(
        "Wardha metadata is missing required columns."
    )


# =============================================================================
# LOAD A WARDHA MANIFEST ROBUSTLY
# =============================================================================

def load_wardha_manifest(
    filename
):

    path = os.path.join(
        STEP6_DIR,
        filename
    )

    frame = pd.read_csv(
        path
    ).copy()

    if (
        "image_file"
        in frame.columns
        and
        "img_file"
        not in frame.columns
    ):

        frame = frame.rename(
            columns={
                "image_file":
                    "img_file"
            }
        )

    if not {
        "img_file",
        "mask_file"
    }.issubset(
        frame.columns
    ):

        if "patch_id" not in frame.columns:

            raise RuntimeError(
                f"{filename} has no patch_id "
                f"and no image/mask filenames."
            )

        frame = frame.drop(
            columns=[
                c
                for c in [
                    "img_file",
                    "mask_file"
                ]
                if c in frame.columns
            ]
        )

        frame = frame.merge(
            wardha_meta[
                [
                    "patch_id",
                    "img_file",
                    "mask_file"
                ]
            ],
            on="patch_id",
            how="left",
            validate="many_to_one"
        )

    if frame[
        [
            "img_file",
            "mask_file"
        ]
    ].isna().any().any():

        raise RuntimeError(
            f"Missing Wardha filenames in {filename}."
        )

    return frame


wardha_strict = load_wardha_manifest(
    "step6_wardha_strict20km_manifest.csv"
)

wardha_full = load_wardha_manifest(
    "step6_wardha_full_manifest.csv"
)

wardha_proximal = load_wardha_manifest(
    "step6_wardha_proximal_manifest.csv"
)


# =============================================================================
# DATASET
#
# IMPORTANT:
# Images were already scaled to reflectance during Step 2.
# DO NOT divide by 10000 again.
#
# Ignored pixels in the input are set to zero.
# =============================================================================

class PatchDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
        patch_dir
    ):

        self.df = (
            dataframe
            .reset_index(
                drop=True
            )
            .copy()
        )

        self.patch_dir = (
            patch_dir
        )


    def __len__(
        self
    ):

        return len(
            self.df
        )


    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[
            index
        ]

        image_path = os.path.join(
            self.patch_dir,
            "images",
            str(
                row[
                    "img_file"
                ]
            )
        )

        mask_path = os.path.join(
            self.patch_dir,
            "masks",
            str(
                row[
                    "mask_file"
                ]
            )
        )

        image = np.load(
            image_path
        ).astype(
            np.float32,
            copy=False
        )

        mask = np.load(
            mask_path
        ).astype(
            np.int64,
            copy=False
        )


        if image.shape != (
            6,
            256,
            256
        ):

            raise RuntimeError(
                f"Unexpected image shape: "
                f"{image.shape}\n"
                f"{image_path}"
            )


        if mask.shape != (
            256,
            256
        ):

            raise RuntimeError(
                f"Unexpected mask shape: "
                f"{mask.shape}\n"
                f"{mask_path}"
            )


        if not np.isfinite(
            image
        ).all():

            raise RuntimeError(
                f"NaN or Inf found in image:\n"
                f"{image_path}"
            )


        valid_labels = set(
            np.unique(
                mask
            ).tolist()
        )

        allowed = {
            0,
            1,
            2,
            3,
            4,
            255
        }

        if not valid_labels.issubset(
            allowed
        ):

            raise RuntimeError(
                f"Unexpected labels "
                f"{valid_labels} in:\n"
                f"{mask_path}"
            )


        # Make writable copy only when needed.
        image = image.copy()

        ignored = (
            mask
            ==
            IGNORE_INDEX
        )

        image[
            :,
            ignored
        ] = 0.0


        return (
            torch.from_numpy(
                image
            ),
            torch.from_numpy(
                mask
            )
        )


# =============================================================================
# SPLIT LOADER
# =============================================================================

def load_split(
    experiment_id,
    buffer_km
):

    label = buffer_label(
        buffer_km
    )

    path = os.path.join(
        SPLIT_DIR,
        f"exp{experiment_id:02d}_buffer_{label}km.csv"
    )

    if not os.path.exists(
        path
    ):

        raise FileNotFoundError(
            path
        )

    split = pd.read_csv(
        path
    )

    train_df = split[
        split[
            "role"
        ]
        ==
        "train"
    ].copy()

    val_df = split[
        split[
            "role"
        ]
        ==
        "validation"
    ].copy()


    if len(
        train_df
    ) != TRAIN_N:

        raise RuntimeError(
            f"Experiment {experiment_id}, "
            f"buffer {buffer_km}: "
            f"training N={len(train_df)}, "
            f"expected {TRAIN_N}."
        )


    expected_val = (
        EXPECTED_VAL_COUNTS[
            experiment_id
        ]
    )

    if len(
        val_df
    ) != expected_val:

        raise RuntimeError(
            f"Experiment {experiment_id}, "
            f"buffer {buffer_km}: "
            f"validation N={len(val_df)}, "
            f"expected {expected_val}."
        )


    overlap = (
        set(
            train_df[
                "patch_id"
            ]
        )
        &
        set(
            val_df[
                "patch_id"
            ]
        )
    )

    if overlap:

        raise RuntimeError(
            f"Train-validation overlap: "
            f"{overlap}"
        )


    return (
        train_df,
        val_df
    )


# =============================================================================
# PREFLIGHT
# =============================================================================

def check_files_exist(
    frame,
    patch_dir,
    label
):

    for column, folder in [
        (
            "img_file",
            "images"
        ),
        (
            "mask_file",
            "masks"
        )
    ]:

        missing = []

        for name in frame[
            column
        ].astype(
            str
        ).unique():

            path = os.path.join(
                patch_dir,
                folder,
                name
            )

            if not os.path.exists(
                path
            ):

                missing.append(
                    path
                )

                if len(
                    missing
                ) >= 5:
                    break

        if missing:

            raise FileNotFoundError(
                f"{label}: missing files:\n"
                +
                "\n".join(
                    missing
                )
            )


def run_preflight():

    print("\n")
    print("=" * 92)
    print("STEP 10B PREFLIGHT")
    print("=" * 92)


    if len(
        wardha_full
    ) != 886:

        raise RuntimeError(
            f"Wardha Full expected 886, "
            f"found {len(wardha_full)}."
        )

    if len(
        wardha_strict
    ) != 459:

        raise RuntimeError(
            f"Wardha Strict expected 459, "
            f"found {len(wardha_strict)}."
        )

    if len(
        wardha_proximal
    ) != 427:

        raise RuntimeError(
            f"Wardha Proximal expected 427, "
            f"found {len(wardha_proximal)}."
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

    full_ids = set(
        wardha_full[
            "patch_id"
        ]
    )


    if strict_ids & proximal_ids:

        raise RuntimeError(
            "Wardha strict/proximal overlap detected."
        )


    if (
        strict_ids
        |
        proximal_ids
    ) != full_ids:

        raise RuntimeError(
            "Wardha strict + proximal "
            "does not reconstruct Full."
        )


    validation_reference = {}


    for experiment_id in EXPERIMENTS:

        for buffer_km in BUFFER_DISTANCES_KM:

            train_df, val_df = load_split(
                experiment_id,
                buffer_km
            )

            current_val = tuple(
                sorted(
                    val_df[
                        "patch_id"
                    ]
                    .astype(
                        int
                    )
                    .tolist()
                )
            )

            if experiment_id not in validation_reference:

                validation_reference[
                    experiment_id
                ] = current_val

            elif (
                validation_reference[
                    experiment_id
                ]
                !=
                current_val
            ):

                raise RuntimeError(
                    f"Validation geometry changed "
                    f"across buffer distances "
                    f"for experiment {experiment_id}."
                )


            actual_min = float(
                train_df[
                    "edge_distance_km"
                ].min()
            )

            if (
                actual_min
                +
                1e-9
                <
                buffer_km
            ):

                raise RuntimeError(
                    f"Buffer violation: "
                    f"exp={experiment_id}, "
                    f"buffer={buffer_km}, "
                    f"actual={actual_min}"
                )


    # Check all Nagpur files using one 0-km split per fold.
    nagpur_union = []

    for experiment_id in EXPERIMENTS:

        train_df, val_df = load_split(
            experiment_id,
            0.0
        )

        nagpur_union.append(
            train_df
        )

        nagpur_union.append(
            val_df
        )


    nagpur_union = (
        pd.concat(
            nagpur_union,
            ignore_index=True
        )
        .drop_duplicates(
            subset=[
                "patch_id"
            ]
        )
    )


    check_files_exist(
        nagpur_union,
        NAGPUR_DIR,
        "Nagpur"
    )

    check_files_exist(
        wardha_full,
        WARDHA_DIR,
        "Wardha"
    )


    # Actual data test.
    sample_train, _ = load_split(
        1,
        13.4
    )

    sample_dataset = PatchDataset(
        sample_train.head(
            1
        ),
        NAGPUR_DIR
    )

    image, mask = sample_dataset[
        0
    ]


    if image.shape != torch.Size(
        [
            6,
            256,
            256
        ]
    ):

        raise RuntimeError(
            "Nagpur sample tensor shape failed."
        )


    print(
        "Nagpur source patches: 1423"
    )

    print(
        "Training N per split: 593"
    )

    print(
        "Sensitivity combinations: 25"
    )

    print(
        "Validation geometry identical "
        "across buffer distances: PASS"
    )

    print(
        "Wardha Full: 886"
    )

    print(
        "Wardha Strict >=20 km: 459"
    )

    print(
        "Wardha Proximal <20 km: 427"
    )

    print(
        "File existence check: PASS"
    )

    print(
        "Array/label check: PASS"
    )

    print(
        "STEP 10B PREFLIGHT: PASS"
    )


# =============================================================================
# DATALOADER
# =============================================================================

def make_loader(
    dataframe,
    patch_dir,
    shuffle,
    seed
):

    generator = torch.Generator()

    generator.manual_seed(
        seed
    )

    return DataLoader(
        PatchDataset(
            dataframe,
            patch_dir
        ),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=(
            DEVICE.type
            ==
            "cuda"
        ),
        drop_last=False,
        generator=generator
        if shuffle
        else None
    )


# =============================================================================
# MODEL
# =============================================================================

def build_model():

    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=IN_CHANNELS,
        classes=NUM_CLASSES
    ).to(
        DEVICE
    )


# =============================================================================
# EVALUATION
# =============================================================================

@torch.no_grad()
def evaluate_model(
    model,
    loader
):

    model.eval()

    confusion = np.zeros(
        (
            NUM_CLASSES,
            NUM_CLASSES
        ),
        dtype=np.int64
    )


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


        predictions = torch.argmax(
            logits,
            dim=1
        )


        target_flat = masks.reshape(
            -1
        )

        pred_flat = predictions.reshape(
            -1
        )


        valid = (
            target_flat
            !=
            IGNORE_INDEX
        )


        target_valid = target_flat[
            valid
        ]

        pred_valid = pred_flat[
            valid
        ]


        encoded = (
            target_valid
            *
            NUM_CLASSES
            +
            pred_valid
        )


        batch_confusion = torch.bincount(
            encoded,
            minlength=(
                NUM_CLASSES
                *
                NUM_CLASSES
            )
        ).reshape(
            NUM_CLASSES,
            NUM_CLASSES
        )


        confusion += (
            batch_confusion
            .cpu()
            .numpy()
        )


    diagonal = np.diag(
        confusion
    ).astype(
        np.float64
    )

    row_sum = confusion.sum(
        axis=1
    ).astype(
        np.float64
    )

    col_sum = confusion.sum(
        axis=0
    ).astype(
        np.float64
    )

    union = (
        row_sum
        +
        col_sum
        -
        diagonal
    )


    ious = np.full(
        NUM_CLASSES,
        np.nan,
        dtype=float
    )


    valid_union = (
        union
        >
        0
    )


    ious[
        valid_union
    ] = (
        diagonal[
            valid_union
        ]
        /
        union[
            valid_union
        ]
    )


    miou = float(
        np.nanmean(
            ious
        )
    )


    total_valid = float(
        confusion.sum()
    )


    overall_accuracy = (
        float(
            diagonal.sum()
            /
            total_valid
        )
        if total_valid > 0
        else np.nan
    )


    result = {
        "miou":
            miou,

        "overall_accuracy":
            overall_accuracy,

        "n_valid_pixels":
            int(
                total_valid
            )
    }


    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):

        result[
            f"iou_{class_name}"
        ] = float(
            ious[
                class_index
            ]
        )


    return (
        result,
        confusion
    )


# =============================================================================
# RESULTS APPEND
# =============================================================================

def append_results(
    records
):

    frame = pd.DataFrame(
        records
    )

    write_header = not os.path.exists(
        RESULT_FILE
    )

    frame.to_csv(
        RESULT_FILE,
        mode="a",
        header=write_header,
        index=False
    )


# =============================================================================
# COMPLETED RUNS
# =============================================================================

def completed_run_ids():

    if not os.path.exists(
        RESULT_FILE
    ):

        return set()


    existing = pd.read_csv(
        RESULT_FILE
    )


    if len(
        existing
    ) == 0:

        return set()


    required_evaluations = {
        "Nagpur_internal_validation",
        "Wardha_strict_20km",
        "Wardha_full",
        "Wardha_proximal_lt20km"
    }


    completed = set()


    for run_id, group in existing.groupby(
        "run_id"
    ):

        evaluations = set(
            group[
                "evaluation"
            ]
        )

        if (
            evaluations
            ==
            required_evaluations
        ):

            completed.add(
                run_id
            )


    return completed


# =============================================================================
# TRAIN ONE MODEL
# =============================================================================

def train_one_model(
    experiment_id,
    buffer_km,
    seed
):

    label = buffer_label(
        buffer_km
    )

    run_id = (
        f"exp{experiment_id:02d}_"
        f"buffer_{label}km_"
        f"seed{seed}"
    )


    print("\n")
    print("=" * 92)
    print(
        f"TRAINING {run_id}"
    )
    print("=" * 92)


    set_seed(
        seed
    )


    train_df, val_df = load_split(
        experiment_id,
        buffer_km
    )


    train_loader = make_loader(
        train_df,
        NAGPUR_DIR,
        shuffle=True,
        seed=seed
    )

    val_loader = make_loader(
        val_df,
        NAGPUR_DIR,
        shuffle=False,
        seed=seed
    )


    strict_loader = make_loader(
        wardha_strict,
        WARDHA_DIR,
        shuffle=False,
        seed=seed
    )

    full_loader = make_loader(
        wardha_full,
        WARDHA_DIR,
        shuffle=False,
        seed=seed
    )

    proximal_loader = make_loader(
        wardha_proximal,
        WARDHA_DIR,
        shuffle=False,
        seed=seed
    )


    model = build_model()


    criterion = nn.CrossEntropyLoss(
        ignore_index=IGNORE_INDEX
    )


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )


    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=ETA_MIN
    )


    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )


    history = []

    start_time = time.time()


    for epoch in range(
        1,
        EPOCHS + 1
    ):

        model.train()

        epoch_loss = 0.0

        n_batches = 0


        current_lr = float(
            optimizer.param_groups[
                0
            ][
                "lr"
            ]
        )


        for images, masks in train_loader:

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


            epoch_loss += float(
                loss.item()
            )

            n_batches += 1


        mean_loss = (
            epoch_loss
            /
            max(
                n_batches,
                1
            )
        )


        history.append(
            {
                "run_id":
                    run_id,

                "experiment_id":
                    experiment_id,

                "buffer_km":
                    buffer_km,

                "seed":
                    seed,

                "epoch":
                    epoch,

                "train_loss":
                    mean_loss,

                "learning_rate":
                    current_lr
            }
        )


        print(
            f"epoch {epoch:02d}/{EPOCHS:02d} "
            f"loss={mean_loss:.6f} "
            f"lr={current_lr:.8f}"
        )


        scheduler.step()


    # Save history before evaluation.
    history_file = os.path.join(
        HISTORY_DIR,
        f"{run_id}_history.csv"
    )


    pd.DataFrame(
        history
    ).to_csv(
        history_file,
        index=False
    )


    # =====================================================================
    # FINAL-EPOCH EVALUATIONS
    # =====================================================================

    evaluation_sets = [
        (
            "Nagpur_internal_validation",
            val_loader,
            len(
                val_df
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


    metric_records = []


    for (
        evaluation_name,
        loader,
        n_patches
    ) in evaluation_sets:

        metrics, confusion = evaluate_model(
            model,
            loader
        )


        record = {
            "run_id":
                run_id,

            "experiment_id":
                experiment_id,

            "buffer_km":
                buffer_km,

            "seed":
                seed,

            "evaluation":
                evaluation_name,

            "n_eval_patches":
                n_patches,

            **metrics
        }


        metric_records.append(
            record
        )


        confusion_file = os.path.join(
            OUT_DIR,
            f"{run_id}_"
            f"{evaluation_name}_"
            f"confusion.npy"
        )


        np.save(
            confusion_file,
            confusion
        )


        print(
            f"{evaluation_name}: "
            f"mIoU={metrics['miou']:.6f} "
            f"OA={metrics['overall_accuracy']:.6f}"
        )


    # Write all four evaluations immediately.
    append_results(
        metric_records
    )


    elapsed_minutes = (
        time.time()
        -
        start_time
    ) / 60.0


    print(
        f"Completed {run_id} "
        f"in {elapsed_minutes:.2f} minutes."
    )


    # Cleanup.
    del model
    del optimizer
    del scheduler
    del scaler

    del train_loader
    del val_loader
    del strict_loader
    del full_loader
    del proximal_loader

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# =============================================================================
# CONFIGURATION
# =============================================================================

configuration = {

    "mode":
        MODE,

    "architecture":
        "U-Net",

    "encoder":
        "ResNet34",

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
        "Already scaled to reflectance in Step 2; no additional scaling",

    "zscore_normalization":
        False,

    "classes":
        CLASS_NAMES,

    "ignore_index":
        IGNORE_INDEX,

    "loss":
        "unweighted CrossEntropyLoss",

    "optimizer":
        "AdamW",

    "learning_rate":
        LR,

    "weight_decay":
        WEIGHT_DECAY,

    "scheduler":
        "CosineAnnealingLR",

    "eta_min":
        ETA_MIN,

    "epochs":
        EPOCHS,

    "batch_size":
        BATCH_SIZE,

    "training_n":
        TRAIN_N,

    "buffer_distances_km":
        RUN_BUFFERS,

    "experiments":
        RUN_EXPERIMENTS,

    "seeds":
        RUN_SEEDS,

    "early_stopping":
        False,

    "validation_based_model_selection":
        False,

    "model_evaluated":
        "final epoch",

    "amp":
        USE_AMP,

    "device":
        str(
            DEVICE
        )
}


with open(
    CONFIG_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        configuration,
        f,
        indent=2
    )


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    print("=" * 92)
    print("STEP 10B — BUFFER SENSITIVITY TRAINING")
    print("=" * 92)

    print(
        f"MODE: {MODE}"
    )

    print(
        f"DEVICE: {DEVICE}"
    )

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            )
        )

    print(
        "PyTorch:",
        torch.__version__
    )

    print(
        f"Epochs: {EPOCHS}"
    )

    print(
        f"Batch size: {BATCH_SIZE}"
    )

    print(
        f"AMP enabled: {USE_AMP}"
    )


    if (
        MODE
        ==
        "FULL"
        and
        DEVICE.type
        !=
        "cuda"
    ):

        raise RuntimeError(
            "FULL mode requires CUDA. "
            "Stop rather than running 75 models on CPU."
        )


    run_preflight()


    completed = completed_run_ids()


    requested_models = (
        len(
            RUN_BUFFERS
        )
        *
        len(
            RUN_EXPERIMENTS
        )
        *
        len(
            RUN_SEEDS
        )
    )


    print("\n")
    print(
        f"Requested model runs: "
        f"{requested_models}"
    )

    print(
        f"Already completed: "
        f"{len(completed)}"
    )


    for buffer_km in RUN_BUFFERS:

        for experiment_id in RUN_EXPERIMENTS:

            for seed in RUN_SEEDS:

                run_id = (
                    f"exp{experiment_id:02d}_"
                    f"buffer_{buffer_label(buffer_km)}km_"
                    f"seed{seed}"
                )


                if run_id in completed:

                    print(
                        f"SKIPPING completed "
                        f"{run_id}"
                    )

                    continue


                train_one_model(
                    experiment_id,
                    buffer_km,
                    seed
                )


    # =============================================================================
    # CURRENT SUMMARY
    # =============================================================================

    if os.path.exists(
        RESULT_FILE
    ):

        results = pd.read_csv(
            RESULT_FILE
        )

        summary = (
            results.groupby(
                [
                    "buffer_km",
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


        summary_file = os.path.join(
            OUT_DIR,
            "step10_current_summary.csv"
        )


        summary.to_csv(
            summary_file,
            index=False
        )


        print("\n")
        print("=" * 92)
        print("CURRENT RESULT SUMMARY")
        print("=" * 92)

        print(
            summary.to_string(
                index=False
            )
        )


    print("\n")
    print("=" * 92)

    if MODE == "SMOKE":

        print(
            "STEP 10B SMOKE RUN COMPLETE"
        )

    else:

        print(
            "STEP 10B FULL RUN COMPLETE"
        )

    print("=" * 92)