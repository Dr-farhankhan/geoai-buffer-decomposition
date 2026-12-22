"""
16_train_extra_seeds_and_matched.py
===================================
New training for the revision. Original results in 08_model_training are
never touched; everything goes to  <root>\\16_extra_training\\

PART 1  Re-train Scheme B and Scheme C for seeds 123 and 2026, this time
        SAVING CHECKPOINTS, so the per-patch analysis can use all 3 seeds.
        Training code, data order and seeding are copied from
        08_train_primary_models.py, so these runs should reproduce the
        stored metrics; the script reports how closely they do.

PART 2  Scheme D = "composition-matched buffered block" (experiment B3).
        Same validation fold as B and C, same 20-km edge-to-edge exclusion
        as C, same N = 593, but the 593 training patches are chosen from the
        C-eligible pool so that their pooled class composition matches the
        Scheme B training set of that fold (greedy swap optimisation, starting
        from C's own training set). Trained for seeds 42, 123, 2026.
        Interpretation:
          D close to B  -> the B-C drop was mainly training composition
          D close to C  -> the B-C drop was mainly spatial dependence

PART 3  Scheme E = "composition-controlled unbuffered block". Same validation
        fold and N as B, NO buffer, but training composition matched to C
        (built-up reduced). Swaps stay within the same distance band, so E keeps
        B's share of training patches inside 20 km. With B, C, E:
          B - E = effect of training composition alone (both unbuffered)
          E - C = effect of the 20-km separation alone (same composition)

OPTIONAL  EXTRA_SEEDS (e.g. 7, 99) for B, C and D, to answer the
          seed-sensitivity concern. Off by default; switch on below.

Usage (same environment as 08_train_primary_models.py):
    cd /d "<PROJECT_DIR>"
    python 16_train_extra_seeds_and_matched.py --smoke      (2-epoch test run)
    python 16_train_extra_seeds_and_matched.py              (full run)
Re-running resumes: finished runs are skipped.
"""

import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)


import os
import sys
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# SETTINGS
# =============================================================================
BASE_DIR = PROJECT_DIR
SMOKE = "--smoke" in sys.argv

RETRAIN_SEEDS = [123, 2026]              # Part 1 (B and C)
MATCHED_SEEDS = [42, 123, 2026]          # Part 2 (D)
COMPOSITION_SEEDS = [42, 123, 2026]      # Part 3 (E)
EXTRA_SEEDS = []                         # e.g. [7, 99] -> B, C and D for these seeds
                                         # (adds 30 models; can be run later)

DCRIT_KM = 20.0
N_TRAIN = 593
NUM_CLASSES = 5
INPUT_CHANNELS = 6
IGNORE_INDEX = 255
CLASS_NAMES = ["Tree_cover", "Cropland", "Built_up", "Open_land", "Permanent_water"]
EPOCHS = 2 if SMOKE else 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 2
NUM_WORKERS = 0
MATCH_TOL = 0.002          # target: every class fraction within +-0.2 percentage points
MATCH_MAX_SWAPS = 400
MATCH_SEED = 20261213

ROOT = Path(BASE_DIR)
OUT = ROOT / ("16_extra_training_SMOKE" if SMOKE else "16_extra_training")
SPLIT_DIR = ROOT / "16_extra_training" / "splits"      # shared by smoke and full
for d in [OUT, OUT / "checkpoints", OUT / "run_results", OUT / "histories", SPLIT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

STEP5 = ROOT / "05_final_splits" / "step5_primary_split_manifest.csv"
W_STRICT = ROOT / "06_wardha_benchmark" / "step6_wardha_strict20km_manifest.csv"
W_FULL = ROOT / "06_wardha_benchmark" / "step6_wardha_full_manifest.csv"
W_PROX = ROOT / "06_wardha_benchmark" / "step6_wardha_proximal_manifest.csv"
NMETA = ROOT / "02_patch_extraction" / "nagpur" / "nagpur_patch_metadata.csv"
NAUD = ROOT / "07_training_preflight" / "step7_nagpur_patch_data_audit.csv"
STEP8_METRICS = ROOT / "08_model_training" / "step8_all_run_metrics.csv"


# =============================================================================
# PART 2a  BUILD COMPOSITION-MATCHED SPLITS (CPU, runs once)
# =============================================================================
def rect_min_edge_km(a, b):
    out = np.empty(len(a))
    for i0 in range(0, len(a), 256):
        A = a[i0:i0 + 256, None, :]
        dx = np.maximum(0, np.maximum(b[None, :, 0] - A[..., 2], A[..., 0] - b[None, :, 2]))
        dy = np.maximum(0, np.maximum(b[None, :, 1] - A[..., 3], A[..., 1] - b[None, :, 3]))
        out[i0:i0 + 256] = np.hypot(dx, dy).min(1) / 1000
    return out


def match_composition(start_ids, pool_ids, counts, target_frac, rng, band=None):
    """Greedy best-swap search: replace one selected patch by one pool patch per
    step, choosing the swap that most reduces the L1 distance between the pooled
    class fractions of the selection and the target fractions."""
    sel = list(start_ids)
    avail = [p for p in pool_ids if p not in set(sel)]
    history = []
    if not avail:                      # pool == current selection: nothing to swap
        S = counts.loc[sel].to_numpy(float).sum(0)
        return sel, S / S.sum(), history
    for it in range(MATCH_MAX_SWAPS):
        S = counts.loc[sel].to_numpy(float)
        A = counts.loc[avail].to_numpy(float)
        tot = S.sum(0)
        cur = ((tot / tot.sum() - target_frac) ** 2).sum()
        history.append(cur)
        if np.abs(tot / tot.sum() - target_frac).max() <= MATCH_TOL:
            break
        new = tot[None, None, :] - S[:, None, :] + A[None, :, :]       # (n_sel, n_av, K)
        frac = new / new.sum(-1, keepdims=True)
        obj = ((frac - target_frac) ** 2).sum(-1)
        if band is not None:   # only swap within the same distance band (keeps distance profile)
            bs = np.array([band[p] for p in sel])
            ba = np.array([band[p] for p in avail])
            obj = np.where(bs[:, None] == ba[None, :], obj, np.inf)
        i, j = np.unravel_index(np.argmin(obj), obj.shape)
        if not np.isfinite(obj[i, j]) or obj[i, j] >= cur - 1e-9:
            break
        sel[i], avail[j] = avail[j], sel[i]
    S = counts.loc[sel].to_numpy(float).sum(0)
    return sel, S / S.sum(), history


def build_matched_splits():
    out_manifest = SPLIT_DIR / "step16_matched_split_manifest.csv"
    if out_manifest.exists():
        print("Matched splits already built:", out_manifest)
        return pd.read_csv(out_manifest)

    print("\nBuilding composition-matched (Scheme D) training sets ...")
    man = pd.read_csv(STEP5)
    meta = pd.read_csv(NMETA)
    aud = pd.read_csv(NAUD)
    counts = aud.set_index("patch_id")[[f"class_{k}_pixels" for k in range(NUM_CLASSES)]]
    img_dir = ROOT / "02_patch_extraction" / "nagpur" / "images"
    msk_dir = ROOT / "02_patch_extraction" / "nagpur" / "masks"
    meta["image_path"] = meta.image_file.map(lambda f: str(img_dir / f))
    meta["mask_path"] = meta.mask_file.map(lambda f: str(msk_dir / f))
    geom = meta.set_index("patch_id")[["left", "bottom", "right", "top"]]
    rng = np.random.default_rng(MATCH_SEED)

    rows, qa = [], []
    for exp in sorted(man.experiment_id.unique()):
        sub = man[man.experiment_id == exp]
        val_ids = sub[(sub.scheme == "B_spatial") & (sub.role == "validation")].patch_id.tolist()
        b_train = sub[(sub.scheme == "B_spatial") & (sub.role == "train")].patch_id.tolist()
        c_train = sub[(sub.scheme == "C_buffered") & (sub.role == "train")].patch_id.tolist()
        cand = [p for p in meta.patch_id if p not in set(val_ids)]
        d = rect_min_edge_km(geom.loc[cand].to_numpy(float), geom.loc[val_ids].to_numpy(float))
        eligible = [p for p, dd in zip(cand, d) if dd >= DCRIT_KM]
        not_elig = set(c_train) - set(eligible)
        if not_elig:
            print(f"  WARNING exp {exp}: {len(not_elig)} C-training patches not in recomputed "
                  f"eligible pool (check distance definition)")
        if len(eligible) <= N_TRAIN:
            print(f"  exp {exp}: eligible pool = {len(eligible)} <= {N_TRAIN}; C already uses "
                  f"every eligible patch, so matching is impossible. Scheme D skipped for this fold.")
            qa.append({"experiment_id": exp, "n_eligible": len(eligible),
                       "status": "skipped: eligible pool equals C training set"})
            continue
        tb = counts.loc[b_train].to_numpy(float).sum(0)
        target = tb / tb.sum()
        tc = counts.loc[c_train].to_numpy(float).sum(0)
        c_frac = tc / tc.sum()
        sel, d_frac, hist = match_composition(c_train, eligible, counts, target, rng)
        sel_d = rect_min_edge_km(geom.loc[sel].to_numpy(float), geom.loc[val_ids].to_numpy(float))
        # best achievable fraction of each class: top-593 eligible patches by that class
        pool_counts = counts.loc[eligible].to_numpy(float)
        best = []
        for k in range(NUM_CLASSES):
            top = pool_counts[np.argsort(-pool_counts[:, k] / pool_counts.sum(1))[:N_TRAIN]].sum(0)
            best.append(top[k] / top.sum())
        rec = {"experiment_id": exp, "status": "matched", "n_eligible": len(eligible),
               "n_selected": len(sel),
               "n_swapped_from_C": len(set(sel) - set(c_train)),
               "min_edge_km_selected": sel_d.min(),
               "L1_C_vs_B": np.abs(c_frac - target).sum(),
               "L1_D_vs_B": np.abs(d_frac - target).sum(),
               "maxabs_D_vs_B": np.abs(d_frac - target).max()}
        for k, c in enumerate(CLASS_NAMES):
            rec[f"B_{c}"], rec[f"C_{c}"], rec[f"D_{c}"] = target[k], c_frac[k], d_frac[k]
            rec[f"max_achievable_{c}"] = best[k]
        limiting = [c for k, c in enumerate(CLASS_NAMES) if best[k] < target[k] - MATCH_TOL]
        qa.append(rec)
        print(f"  exp {exp}: eligible={len(eligible)}  swaps={rec['n_swapped_from_C']}  "
              f"L1 to B: C={rec['L1_C_vs_B']:.4f} -> D={rec['L1_D_vs_B']:.4f}  "
              f"min edge={sel_d.min():.2f} km"
              + (f"  | pool cannot reach B's share of: {', '.join(limiting)}" if limiting else ""))
        for k, c in enumerate(CLASS_NAMES):
            if abs(d_frac[k] - target[k]) > 0.005:
                print(f"        {c:16s} B={target[k]:.4f}  C={c_frac[k]:.4f}  D={d_frac[k]:.4f}  "
                      f"max achievable={best[k]:.4f}")
        vt = meta.set_index("patch_id").loc[val_ids].reset_index()
        tt = meta.set_index("patch_id").loc[sel].reset_index()
        for role, t in [("train", tt), ("validation", vt)]:
            t = t[["patch_id", "image_path", "mask_path", "center_x", "center_y",
                   "left", "bottom", "right", "top"]].copy()
            t.insert(0, "role", role)
            t.insert(0, "scheme", "D_matched")
            t.insert(0, "experiment_id", exp)
            rows.append(t)
    m = pd.concat(rows, ignore_index=True)
    m.to_csv(out_manifest, index=False)
    q = pd.DataFrame(qa)
    q.to_csv(SPLIT_DIR / "step16_matched_split_qa.csv", index=False)
    if "maxabs_D_vs_B" in q and (q.maxabs_D_vs_B > 0.01).any():
        print("  NOTE: in some folds the eligible pool cannot match B's composition closely "
              "(see step16_matched_split_qa.csv). Report the achieved composition.")
    return m


def build_E_splits():
    """Scheme E: UNBUFFERED, like B, but class composition matched to Scheme C.
    Starts from B's training set; swaps use any non-validation patch but only
    within the same distance band (<20 km or >=20 km from the validation fold),
    so E keeps B's exact share of training patches inside 20 km."""
    out_manifest = SPLIT_DIR / "step16_E_split_manifest.csv"
    if out_manifest.exists():
        print("Scheme E splits already built:", out_manifest)
        return pd.read_csv(out_manifest)
    print("\nBuilding Scheme E (unbuffered, composition matched to C) ...")
    man = pd.read_csv(STEP5)
    meta = pd.read_csv(NMETA)
    aud = pd.read_csv(NAUD)
    counts = aud.set_index("patch_id")[[f"class_{k}_pixels" for k in range(NUM_CLASSES)]]
    img_dir = ROOT / "02_patch_extraction" / "nagpur" / "images"
    msk_dir = ROOT / "02_patch_extraction" / "nagpur" / "masks"
    meta["image_path"] = meta.image_file.map(lambda f: str(img_dir / f))
    meta["mask_path"] = meta.mask_file.map(lambda f: str(msk_dir / f))
    geom = meta.set_index("patch_id")[["left", "bottom", "right", "top"]]
    rng = np.random.default_rng(MATCH_SEED + 1)
    rows, qa = [], []
    for exp in sorted(man.experiment_id.unique()):
        sub = man[man.experiment_id == exp]
        val_ids = sub[(sub.scheme == "B_spatial") & (sub.role == "validation")].patch_id.tolist()
        b_train = sub[(sub.scheme == "B_spatial") & (sub.role == "train")].patch_id.tolist()
        c_train = sub[(sub.scheme == "C_buffered") & (sub.role == "train")].patch_id.tolist()
        cand = [p for p in meta.patch_id if p not in set(val_ids)]
        d = rect_min_edge_km(geom.loc[cand].to_numpy(float), geom.loc[val_ids].to_numpy(float))
        band = {p: int(dd >= DCRIT_KM) for p, dd in zip(cand, d)}
        tc = counts.loc[c_train].to_numpy(float).sum(0)
        target = tc / tc.sum()
        tb = counts.loc[b_train].to_numpy(float).sum(0)
        b_frac = tb / tb.sum()
        sel, e_frac, _ = match_composition(b_train, cand, counts, target, rng, band=band)
        near_b = np.mean([band[p] == 0 for p in b_train])
        near_e = np.mean([band[p] == 0 for p in sel])
        sel_d = rect_min_edge_km(geom.loc[sel].to_numpy(float), geom.loc[val_ids].to_numpy(float))
        rec = {"experiment_id": exp, "n_swapped_from_B": len(set(sel) - set(b_train)),
               "L1_B_vs_C": np.abs(b_frac - target).sum(), "L1_E_vs_C": np.abs(e_frac - target).sum(),
               "maxabs_E_vs_C": np.abs(e_frac - target).max(),
               "pct_train_within_20km_B": 100 * near_b, "pct_train_within_20km_E": 100 * near_e,
               "min_edge_km_E": sel_d.min(), "median_edge_km_E": np.median(sel_d)}
        for k, c in enumerate(CLASS_NAMES):
            rec[f"B_{c}"], rec[f"C_{c}"], rec[f"E_{c}"] = b_frac[k], target[k], e_frac[k]
        qa.append(rec)
        print(f"  exp {exp}: swaps={rec['n_swapped_from_B']}  L1 to C: B={rec['L1_B_vs_C']:.4f} -> "
              f"E={rec['L1_E_vs_C']:.4f}  within 20 km: B={100*near_b:.1f}% E={100*near_e:.1f}%  "
              f"built-up B={b_frac[2]:.4f} C={target[2]:.4f} E={e_frac[2]:.4f}")
        vt = meta.set_index("patch_id").loc[val_ids].reset_index()
        tt = meta.set_index("patch_id").loc[sel].reset_index()
        for role, t in [("train", tt), ("validation", vt)]:
            t = t[["patch_id", "image_path", "mask_path", "center_x", "center_y",
                   "left", "bottom", "right", "top"]].copy()
            t.insert(0, "role", role)
            t.insert(0, "scheme", "E_composition")
            t.insert(0, "experiment_id", exp)
            rows.append(t)
    m = pd.concat(rows, ignore_index=True)
    m.to_csv(out_manifest, index=False)
    pd.DataFrame(qa).to_csv(SPLIT_DIR / "step16_E_split_qa.csv", index=False)
    return m


# =============================================================================
# TRAINING (copied from 08_train_primary_models.py, behaviour unchanged)
# =============================================================================
def train_all(plan, manifest):
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    import segmentation_models_pytorch as smp

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    USE_AMP = DEVICE.type == "cuda"
    print(f"\nDEVICE: {DEVICE}   epochs: {EPOCHS}   runs planned: {len(plan)}")

    def set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    class PatchDataset(Dataset):
        def __init__(self, table):
            self.table = table.reset_index(drop=True).copy()

        def __len__(self):
            return len(self.table)

        def __getitem__(self, index):
            row = self.table.iloc[index]
            image = np.load(row["image_path"]).astype(np.float32)
            mask = np.load(row["mask_path"]).astype(np.int64)
            ignore = mask == IGNORE_INDEX
            if np.any(ignore):
                image[:, ignore] = 0.0
            return (torch.from_numpy(np.ascontiguousarray(image)),
                    torch.from_numpy(np.ascontiguousarray(mask)))

    def make_loader(table, batch_size, shuffle, seed):
        g = torch.Generator()
        g.manual_seed(seed)
        return DataLoader(PatchDataset(table), batch_size=batch_size, shuffle=shuffle,
                          num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"),
                          drop_last=False, generator=g)

    def build_model():
        return smp.Unet(encoder_name="resnet34", encoder_weights=None,
                        in_channels=INPUT_CHANNELS, classes=NUM_CLASSES)

    def train_one_epoch(model, loader, optimizer, criterion, scaler):
        model.train()
        running, n = 0.0, 0
        for images, masks in loader:
            images = images.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item())
            n += 1
        return running / max(n, 1)

    @torch.no_grad()
    def evaluate(model, loader, criterion):
        model.eval()
        conf = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=DEVICE)
        total, n = 0.0, 0
        for images, masks in loader:
            images = images.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits = model(images)
                loss = criterion(logits, masks)
            pred = torch.argmax(logits, dim=1)
            valid = masks != IGNORE_INDEX
            enc = masks[valid] * NUM_CLASSES + pred[valid]
            conf += torch.bincount(enc, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
            total += float(loss.item())
            n += 1
        c = conf.cpu().numpy().astype(np.int64)
        inter = np.diag(c).astype(float)
        union = c.sum(1) + c.sum(0) - inter
        ciou = np.divide(inter, union, out=np.full(NUM_CLASSES, np.nan), where=union > 0)
        return {"loss": total / max(n, 1), "miou": float(np.nanmean(ciou)),
                "overall_accuracy": float(inter.sum() / c.sum()), "class_iou": ciou,
                "confusion": c}

    ws, wf, wp = pd.read_csv(W_STRICT), pd.read_csv(W_FULL), pd.read_csv(W_PROX)
    strict_loader = make_loader(ws, BATCH_SIZE, False, 9991)
    full_loader = make_loader(wf, BATCH_SIZE, False, 9992)
    prox_loader = make_loader(wp, BATCH_SIZE, False, 9993)

    for exp, scheme, seed in plan:
        run_name = f"exp{exp:02d}_{scheme}_seed{seed}"
        result_path = OUT / "run_results" / f"{run_name}_metrics.csv"
        if result_path.exists():
            print("SKIP (done):", run_name)
            continue
        split = manifest[(manifest.experiment_id == exp) & (manifest.scheme == scheme)].copy()
        train_table = split[split.role == "train"].copy()
        validation_table = split[split.role == "validation"].copy()
        if len(train_table) != N_TRAIN:
            raise ValueError(f"{run_name}: training size {len(train_table)} != {N_TRAIN}")

        print("\n" + "=" * 80 + f"\nTRAINING: {run_name}\n" + "=" * 80)
        set_seed(seed)
        train_loader = make_loader(train_table, BATCH_SIZE, True, seed)
        validation_loader = make_loader(validation_table, BATCH_SIZE, False, seed + 100000)
        model = build_model().to(DEVICE)
        criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                      weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS,
                                                               eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
        history = []
        for epoch in range(1, EPOCHS + 1):
            tl = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
            lr = optimizer.param_groups[0]["lr"]
            history.append({"experiment_id": exp, "scheme": scheme, "seed": seed,
                            "epoch": epoch, "train_loss": tl, "learning_rate": lr})
            scheduler.step()
            print(f"{run_name} | epoch {epoch:02d}/{EPOCHS} | loss={tl:.5f} | lr={lr:.7f}")
        pd.DataFrame(history).to_csv(OUT / "histories" / f"{run_name}_history.csv", index=False)

        rows, confs = [], {}
        for name, loader, n in [("Nagpur_internal_validation", validation_loader, len(validation_table)),
                                ("Wardha_strict_20km", strict_loader, len(ws)),
                                ("Wardha_full", full_loader, len(wf)),
                                ("Wardha_proximal_lt20km", prox_loader, len(wp))]:
            m = evaluate(model, loader, criterion)
            r = {"experiment_id": exp, "scheme": scheme, "seed": seed, "evaluation": name,
                 "n_patches": n, "loss": m["loss"], "miou": m["miou"],
                 "overall_accuracy": m["overall_accuracy"]}
            for k, c in enumerate(CLASS_NAMES):
                r["iou_" + c] = float(m["class_iou"][k])
            rows.append(r)
            confs[name] = m["confusion"].tolist()
            print(f"  {name:28s} mIoU={m['miou']:.4f}  OA={m['overall_accuracy']:.4f}")
        torch.save({"experiment_id": exp, "scheme": scheme, "seed": seed, "epochs": EPOCHS,
                    "model_state_dict": model.state_dict(), "architecture": "U-Net",
                    "encoder": "resnet34", "encoder_weights": None,
                    "input_channels": INPUT_CHANNELS, "classes": CLASS_NAMES},
                   OUT / "checkpoints" / f"{run_name}_final.pth")
        with open(OUT / "run_results" / f"{run_name}_confusion.json", "w", encoding="utf-8") as f:
            json.dump(confs, f, indent=2)
        pd.DataFrame(rows).to_csv(result_path, index=False)   # written last = run complete
        del model, optimizer, scheduler, scaler
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# SUMMARY + REPRODUCTION CHECK
# =============================================================================
def summarise():
    files = sorted((OUT / "run_results").glob("*_metrics.csv"))
    if not files:
        return
    allr = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    allr.to_csv(OUT / "step16_all_run_metrics.csv", index=False)
    print("\n" + "=" * 80 + "\nSUMMARY (mean mIoU by scheme and evaluation)\n" + "=" * 80)
    print(allr.pivot_table(index="scheme", columns="evaluation", values="miou",
                           aggfunc=["mean", "count"]).round(4).to_string())
    if SMOKE or not STEP8_METRICS.exists():
        return
    ref = pd.read_csv(STEP8_METRICS)
    m = allr.merge(ref[["experiment_id", "scheme", "seed", "evaluation", "miou"]],
                   on=["experiment_id", "scheme", "seed", "evaluation"],
                   suffixes=("_retrained", "_original"))
    if len(m):
        m["abs_diff"] = (m.miou_retrained - m.miou_original).abs()
        m.to_csv(OUT / "step16_reproduction_vs_step8.csv", index=False)
        print(f"\nReproduction of original B/C runs: n={len(m)}, "
              f"mean |diff| = {m.abs_diff.mean():.5f}, max |diff| = {m.abs_diff.max():.5f}")
        if m.abs_diff.max() > 0.005:
            print("NOTE: retrained runs differ from the originals by more than 0.005 mIoU "
                  "(GPU non-determinism). Use ONE consistent set of runs in the paper: either "
                  "all original metrics with these checkpoints for per-patch work only, or "
                  "report the retrained values and say so.")


# =============================================================================
def main():
    manifest_bc = pd.read_csv(STEP5)
    manifest_d = build_matched_splits()
    manifest_e = build_E_splits()
    manifest = pd.concat([manifest_bc, manifest_d, manifest_e], ignore_index=True)

    exps = [1] if SMOKE else [1, 2, 3, 4, 5]
    plan = []
    if SMOKE:
        plan = [(1, "D_matched", 42)]
    else:
        for seed in RETRAIN_SEEDS:
            for exp in exps:
                for scheme in ["B_spatial", "C_buffered"]:
                    plan.append((exp, scheme, seed))
        d_exps = sorted(manifest_d.experiment_id.unique())
        print(f"Scheme D folds: {d_exps}")
        for seed in MATCHED_SEEDS:
            for exp in d_exps:
                plan.append((exp, "D_matched", seed))
        for seed in COMPOSITION_SEEDS:
            for exp in exps:
                plan.append((exp, "E_composition", seed))
        for seed in EXTRA_SEEDS:
            for exp in exps:
                for scheme in ["B_spatial", "C_buffered", "D_matched", "E_composition"]:
                    if scheme == "D_matched" and exp not in d_exps:
                        continue
                    plan.append((exp, scheme, seed))
    train_all(plan, manifest)
    summarise()
    print("\nDone. Outputs in:", OUT)


if __name__ == "__main__":
    main()
