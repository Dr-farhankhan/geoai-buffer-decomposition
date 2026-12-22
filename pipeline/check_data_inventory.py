"""
check_data_inventory.py
-----------------------
Read-only inventory of the GeoAI spatial-validation project folder.
It changes nothing in your folder. It only reads files and writes three
report files into the project folder:

    _inventory_report.txt     human-readable summary + reanalysis checklist
    _inventory_all_files.csv  every file with size, type and detected tags
    _inventory_tables.txt     column names + first rows of every CSV/XLSX

Usage (Windows, Anaconda Prompt or any terminal with Python 3.8+):
    python check_data_inventory.py "<PROJECT_DIR>"

Optional packages make the report richer, but nothing is required:
    numpy (shapes of .npy/.npz), pandas + openpyxl (Excel sheets),
    rasterio (GeoTIFF size/CRS), geopandas or fiona (vector layers).
"""

import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)


import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

DEFAULT_ROOT = PROJECT_DIR

SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", ".venv", "venv",
             "env", "node_modules", ".idea", ".vscode"}

TABLE_EXT = {".csv", ".tsv", ".txt", ".xlsx", ".xls"}
ARRAY_EXT = {".npy", ".npz"}
RASTER_EXT = {".tif", ".tiff", ".img", ".vrt", ".jp2"}
VECTOR_EXT = {".gpkg", ".shp", ".geojson", ".json", ".kml", ".parquet"}
MODEL_EXT = {".pt", ".pth", ".ckpt", ".h5", ".keras", ".pkl", ".joblib", ".onnx"}
CODE_EXT = {".py", ".ipynb", ".r", ".R", ".js", ".m"}
CONFIG_EXT = {".yaml", ".yml", ".json", ".cfg", ".ini", ".toml"}
FIG_EXT = {".png", ".jpg", ".jpeg", ".pdf", ".svg", ".tif"}
DOC_EXT = {".docx", ".doc", ".pdf", ".md"}

CLASS_WORDS = ["tree", "crop", "built", "open", "water"]

# Keywords searched inside code (scripts / notebooks)
CODE_KEYWORDS = {
    "bootstrap": r"bootstrap",
    "sign-flip test": r"sign[_\- ]?flip|permutation",
    "variogram": r"variogram|semivari",
    "k-means folds": r"KMeans|kmeans|k_means",
    "buffer / edge distance": r"buffer|edge[_\- ]?dist|min[_\- ]?dist|distance",
    "U-Net training": r"Unet|UNet|segmentation_models|smp\.",
    "seed handling": r"seed",
    "confusion matrix": r"confusion",
    "per-patch metrics": r"per[_\- ]?patch|patch_id|patch_miou",
    "prediction saving": r"np\.save|imwrite|rasterio\.open\(.+['\"]w|save.*pred",
    "Earth Engine export": r"\bee\.|Export\.image|geemap",
    "WorldCover labels": r"WorldCover|worldcover",
    "Wardha evaluation": r"wardha|Wardha",
    "sensitivity distances": r"13\.4|15\.7|18\.6",
    "checkpoint saving": r"torch\.save|save_checkpoint|state_dict",
}

# What the reanalysis needs -> how to detect it
NEEDS = [
    ("Per-run metrics table (scheme x fold x seed, internal + Wardha mIoU)",
     "A1, A5, A6", "per_run_metrics"),
    ("Per-class IoU per run", "A6 class-level reporting", "per_class_iou"),
    ("Per-patch metrics or confusion matrices (validation patches)",
     "A2 error correlogram, A4", "per_patch"),
    ("Saved predictions (per-patch masks/rasters)",
     "A2 (alternative to per-patch metrics)", "predictions"),
    ("Trained model checkpoints (45 primary models)",
     "A7 new district inference, A2 recompute", "checkpoints"),
    ("Sentinel-2 patch images (Nagpur + Wardha)", "A3, A4, A7", "patch_images"),
    ("Reference label patches (WorldCover)", "A3, A4", "patch_labels"),
    ("Patch footprints / centroids with IDs (vector or CSV)",
     "A2 distances, B2 new partitions", "footprints"),
    ("Fold assignments (patch -> fold)", "A3, A4, B2", "fold_assign"),
    ("Training-patch lists per scheme/fold (which 593 patches)",
     "A3 B-vs-C training comparison, B3", "train_lists"),
    ("Wardha strict/proximal subset lists", "A6, A7", "wardha_subsets"),
    ("Sensitivity-run outputs (13.4/15.7/18.6 km)", "B1", "sensitivity"),
    ("Variogram outputs", "A2 comparison with error correlogram", "variogram"),
    ("Bootstrap code", "A5 documentation", "bootstrap_code"),
    ("Training script", "B1-B3 new runs", "train_code"),
]


def human(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def lower_path(p, root):
    try:
        return str(p.relative_to(root)).lower().replace("\\", "/")
    except ValueError:
        return str(p).lower()


def name_tags(rel):
    """Tags guessed from the file path alone."""
    t = set()
    if re.search(r"wardha", rel):
        t.add("wardha")
    if re.search(r"nagpur", rel):
        t.add("nagpur")
    if re.search(r"(^|[^a-z])(pred|prediction|output_mask|segmap)", rel):
        t.add("prediction")
    if re.search(r"label|mask|worldcover|gt|ground", rel):
        t.add("label")
    if re.search(r"image|img|s2|sentinel|patch", rel):
        t.add("image_or_patch")
    if re.search(r"fold", rel):
        t.add("fold")
    if re.search(r"seed", rel):
        t.add("seed")
    if re.search(r"scheme|random|block|buffer", rel):
        t.add("scheme")
    if re.search(r"confusion|(^|[^a-z])cm([^a-z]|$)", rel):
        t.add("confusion")
    if re.search(r"train", rel):
        t.add("train")
    if re.search(r"(^|[^a-z])val|valid", rel):
        t.add("val")
    if re.search(r"sensitiv|13\.4|15\.7|18\.6|13p4|15p7|18p6|dist_", rel):
        t.add("sensitivity")
    if re.search(r"variogram|semivar", rel):
        t.add("variogram")
    if re.search(r"bootstrap", rel):
        t.add("bootstrap")
    if re.search(r"strict|proximal", rel):
        t.add("wardha_subset")
    if re.search(r"footprint|centroid|grid|polygon", rel):
        t.add("footprint")
    if re.search(r"metric|result|score|miou|iou", rel):
        t.add("metrics")
    return t


def parse_run_id(rel):
    """Try to pull scheme / fold / seed / distance out of a path."""
    out = {}
    m = re.search(r"scheme[_\- ]?([abc])(?![a-z])", rel)
    if m:
        out["scheme"] = m.group(1).upper()
    else:
        if re.search(r"random", rel):
            out["scheme"] = "A?"
        elif re.search(r"buffer|buffered", rel):
            out["scheme"] = "C?"
        elif re.search(r"block", rel):
            out["scheme"] = "B?"
    m = re.search(r"fold[_\- ]?(\d+)", rel)
    if m:
        out["fold"] = m.group(1)
    m = re.search(r"seed[_\- ]?(\d+)", rel)
    if m:
        out["seed"] = m.group(1)
    m = re.search(r"(\d+(?:[.p]\d+)?)\s?km", rel)
    if m:
        out["dist_km"] = m.group(1).replace("p", ".")
    return out


def sniff_csv(path, max_rows=5):
    info = {"columns": [], "head": [], "n_rows": None, "error": None}
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
            sample = f.read(20000)
            f.seek(0)
            delim = ","
            try:
                delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                pass
            reader = csv.reader(f, delimiter=delim)
            n = 0
            for i, row in enumerate(reader):
                if i == 0:
                    info["columns"] = [c.strip() for c in row]
                elif i <= max_rows:
                    info["head"].append(row)
                n = i
                if i > 2_000_000:
                    break
            info["n_rows"] = n
    except Exception as e:  # noqa: BLE001
        info["error"] = repr(e)
    return info


def sniff_excel(path):
    out = []
    try:
        import pandas as pd
        sheets = pd.read_excel(path, sheet_name=None, nrows=5)
        for name, df in sheets.items():
            out.append({"sheet": name, "columns": [str(c) for c in df.columns],
                        "head": df.astype(str).values.tolist()})
    except Exception as e:  # noqa: BLE001
        out.append({"sheet": "?", "columns": [], "head": [],
                    "error": f"could not read ({e!r}); install pandas+openpyxl"})
    return out


def sniff_array(path):
    try:
        import numpy as np
        if path.suffix.lower() == ".npy":
            a = np.load(path, mmap_mode="r", allow_pickle=False)
            return f"shape={a.shape} dtype={a.dtype}"
        with np.load(path, allow_pickle=False) as z:
            return "; ".join(f"{k}:{z[k].shape}" for k in list(z.keys())[:10])
    except Exception as e:  # noqa: BLE001
        return f"(not read: {e.__class__.__name__})"


def sniff_raster(path):
    try:
        import rasterio
        with rasterio.open(path) as r:
            return (f"{r.count} band(s) {r.width}x{r.height} dtype={r.dtypes[0]} "
                    f"crs={r.crs.to_string() if r.crs else None} res={r.res}")
    except ImportError:
        return "(install rasterio for details)"
    except Exception as e:  # noqa: BLE001
        return f"(not read: {e.__class__.__name__})"


def sniff_vector(path):
    try:
        import geopandas as gpd
        try:
            import fiona
            layers = fiona.listlayers(str(path))
        except Exception:  # noqa: BLE001
            layers = [None]
        res = []
        for lyr in layers[:5]:
            g = gpd.read_file(path, layer=lyr, rows=5) if lyr else gpd.read_file(path, rows=5)
            full_n = None
            try:
                import fiona
                with fiona.open(str(path), layer=lyr) as src:
                    full_n = len(src)
            except Exception:  # noqa: BLE001
                pass
            res.append(f"layer={lyr} n={full_n} geom={list(g.geom_type.unique())} "
                       f"crs={g.crs} cols={list(g.columns)}")
        return " | ".join(res)
    except ImportError:
        return "(install geopandas for details)"
    except Exception as e:  # noqa: BLE001
        return f"(not read: {e.__class__.__name__})"


def read_code_text(path):
    try:
        if path.suffix.lower() == ".ipynb":
            nb = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            return "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return ""


def classify_table(cols):
    """Decide what a table probably is from its column names."""
    lc = [c.lower() for c in cols]
    joined = " ".join(lc)
    kinds = set()
    has_miou = any("miou" in c or "mean_iou" in c for c in lc)
    has_iou = has_miou or any("iou" in c for c in lc)
    has_fold = any("fold" in c for c in lc)
    has_seed = any("seed" in c for c in lc)
    has_scheme = any(k in joined for k in ["scheme", "split", "design", "method"])
    has_patch = any("patch" in c or c in {"id", "pid", "tile", "tile_id"} for c in lc)
    if has_iou and (has_fold or has_seed or has_scheme) and not has_patch:
        kinds.add("per_run_metrics")
    if has_iou and has_patch:
        kinds.add("per_patch")
    if sum(any(w in c for c in lc) for w in CLASS_WORDS) >= 3 and has_iou:
        kinds.add("per_class_iou")
    if has_patch and has_fold and not has_iou:
        kinds.add("fold_assign")
    if has_patch and any(k in joined for k in ["x", "lon", "easting", "centroid", "geometry", "wkt"]):
        if any(c in lc for c in ["x", "y", "lon", "lat", "longitude", "latitude",
                                 "easting", "northing", "cx", "cy", "centroid_x",
                                 "centroid_y", "geometry", "wkt"]):
            kinds.add("footprints")
    if has_patch and not has_iou and (any(k in joined for k in ["strict", "proximal", "subset"])
                                      or any("dist" in c for c in lc)):
        kinds.add("wardha_subsets")
    if any(k in joined for k in ["range", "nugget", "sill"]):
        kinds.add("variogram")
    if any(k in joined for k in ["dist_km", "distance_km", "buffer_km", "separation"]) and has_iou:
        kinds.add("sensitivity")
    if any(k in joined for k in ["tp", "fp", "fn"]) and has_patch:
        kinds.add("per_patch")
    return kinds


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ROOT).expanduser()
    if not root.exists():
        print(f"Folder not found: {root}")
        print('Run as:  python check_data_inventory.py "<PROJECT_DIR>"')
        sys.exit(1)

    print(f"Scanning {root} ... (read-only)")
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if fn.startswith("_inventory_"):
                continue
            p = Path(dirpath) / fn
            try:
                size = p.stat().st_size
            except OSError:
                size = -1
            files.append((p, size))
    print(f"Found {len(files)} files. Inspecting ...")

    evidence = defaultdict(list)      # need key -> list of paths/notes
    ext_count = Counter()
    ext_size = Counter()
    dir_summary = defaultdict(Counter)
    table_dump = []
    rows_out = []
    code_hits = defaultdict(list)
    run_ids = defaultdict(set)        # category -> set of (scheme, fold, seed, dist)
    sampled_raster_dirs = Counter()

    for p, size in files:
        ext = p.suffix.lower()
        rel = lower_path(p, root)
        reldir = str(Path(rel).parent)
        ext_count[ext or "(none)"] += 1
        ext_size[ext or "(none)"] += max(size, 0)
        dir_summary[reldir][ext or "(none)"] += 1
        tags = name_tags(rel)
        detail = ""
        rid = parse_run_id(rel)

        # ---------- tables ----------
        if ext in {".csv", ".tsv"} or (ext == ".txt" and size < 50_000_000):
            info = sniff_csv(p)
            if info["columns"] and len(info["columns"]) > 1:
                kinds = classify_table(info["columns"])
                for k in kinds:
                    evidence[k].append(f"{rel}  (cols: {', '.join(info['columns'][:12])}"
                                       f"{' ...' if len(info['columns']) > 12 else ''}; rows={info['n_rows']})")
                lc = rel
                if "train" in lc and any(k in lc for k in ["list", "ids", "split", "patch"]):
                    evidence["train_lists"].append(rel)
                detail = f"table rows={info['n_rows']} cols={len(info['columns'])} kinds={sorted(kinds)}"
                table_dump.append((rel, info["columns"], info["head"], info["n_rows"]))
            elif ext == ".txt" and "train" in rel:
                evidence["train_lists"].append(rel + "  (text list?)")
        elif ext in {".xlsx", ".xls"}:
            sheets = sniff_excel(p)
            for s in sheets:
                kinds = classify_table(s["columns"])
                for k in kinds:
                    evidence[k].append(f"{rel} [sheet {s['sheet']}] (cols: {', '.join(s['columns'][:12])})")
                table_dump.append((f"{rel} [sheet {s['sheet']}]", s["columns"], s["head"], None))
            detail = f"excel sheets={len(sheets)}"

        # ---------- arrays ----------
        elif ext in ARRAY_EXT:
            detail = sniff_array(p)
            if "confusion" in tags or re.search(r"\(5, ?5\)|\(\d+, ?5, ?5\)", detail):
                evidence["per_patch"].append(f"{rel}  ({detail}) confusion-like")
            if "prediction" in tags:
                evidence["predictions"].append(rel)

        # ---------- rasters ----------
        elif ext in RASTER_EXT:
            if sampled_raster_dirs[reldir] < 2:
                detail = sniff_raster(p)
                sampled_raster_dirs[reldir] += 1
            if "prediction" in tags:
                evidence["predictions"].append(rel)
                run_ids["predictions"].add(tuple(sorted(rid.items())))
            elif "label" in tags:
                evidence["patch_labels"].append(rel)
            elif "image_or_patch" in tags or "wardha" in tags or "nagpur" in tags:
                evidence["patch_images"].append(rel)

        # ---------- vectors ----------
        elif ext in {".gpkg", ".shp", ".geojson", ".kml", ".parquet"}:
            detail = sniff_vector(p)
            dl = detail.lower()
            if any(k in rel + dl for k in ["patch", "footprint", "grid", "tile", "centroid"]):
                evidence["footprints"].append(f"{rel}  ({detail[:200]})")
            if "fold" in rel + dl:
                evidence["fold_assign"].append(f"{rel}  ({detail[:200]})")
            if any(k in rel + dl for k in ["strict", "proximal"]):
                evidence["wardha_subsets"].append(rel)

        # ---------- models ----------
        elif ext in MODEL_EXT:
            evidence["checkpoints"].append(f"{rel}  ({human(size)})")
            run_ids["checkpoints"].add(tuple(sorted(rid.items())))
            detail = f"model file {human(size)}"

        # ---------- code ----------
        if ext in {".py", ".ipynb", ".r"}:
            txt = read_code_text(p)
            for label, pat in CODE_KEYWORDS.items():
                n = len(re.findall(pat, txt))
                if n:
                    code_hits[label].append(f"{rel} ({n})")
            if re.search(r"bootstrap", txt, re.I):
                evidence["bootstrap_code"].append(rel)
            if re.search(r"optimizer|AdamW|\.backward\(\)", txt):
                evidence["train_code"].append(rel)
            detail = f"code, {len(txt.splitlines())} lines"

        # ---------- json configs that might hold splits ----------
        if ext == ".json" and size < 50_000_000 and "ipynb" not in rel:
            try:
                obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                keys = list(obj.keys())[:20] if isinstance(obj, dict) else []
                k = " ".join(map(str, keys)).lower()
                if "train" in k or "val" in k:
                    evidence["train_lists"].append(f"{rel}  (keys: {keys})")
                if "fold" in k:
                    evidence["fold_assign"].append(f"{rel}  (keys: {keys})")
                detail = detail or f"json keys={keys}"
            except Exception:  # noqa: BLE001
                pass

        # name-only evidence
        if "sensitivity" in tags:
            evidence["sensitivity"].append(rel)
        if "variogram" in tags:
            evidence["variogram"].append(rel)
        if "wardha_subset" in tags:
            evidence["wardha_subsets"].append(rel)
        if "fold" in tags and "train" in tags and ext not in MODEL_EXT:
            evidence["train_lists"].append(rel)

        rows_out.append({
            "relative_path": rel, "extension": ext, "size_bytes": size,
            "size": human(max(size, 0)), "tags": ";".join(sorted(tags)),
            "scheme": rid.get("scheme", ""), "fold": rid.get("fold", ""),
            "seed": rid.get("seed", ""), "dist_km": rid.get("dist_km", ""),
            "detail": detail,
        })

    # ---------------- write outputs ----------------
    out_csv = root / "_inventory_all_files.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()) if rows_out else ["relative_path"])
        w.writeheader()
        w.writerows(rows_out)

    out_tables = root / "_inventory_tables.txt"
    with open(out_tables, "w", encoding="utf-8") as f:
        for rel, cols, head, n in table_dump:
            f.write("=" * 100 + f"\n{rel}   rows={n}\nCOLUMNS: {cols}\n")
            for r in head:
                f.write(f"   {r}\n")
        f.write("\n")

    L = []
    L.append("GEOAI SPATIAL-VALIDATION PROJECT: DATA INVENTORY")
    L.append(f"Folder : {root}")
    L.append(f"Run at : {datetime.now():%Y-%m-%d %H:%M}")
    L.append(f"Files  : {len(files)}   Total size: {human(sum(max(s,0) for _, s in files))}")
    L.append("")
    L.append("1. FILE TYPES")
    for ext, n in ext_count.most_common():
        L.append(f"   {ext:10s} {n:7d} files  {human(ext_size[ext]):>10s}")
    L.append("")
    L.append("2. FOLDERS (file counts by type)")
    for d in sorted(dir_summary):
        c = dir_summary[d]
        L.append(f"   {d or '.'}:  " + ", ".join(f"{e}={n}" for e, n in c.most_common(8)))
    L.append("")
    L.append("3. REANALYSIS CHECKLIST  (FOUND = likely present; CHECK = verify by hand)")
    for title, used_for, key in NEEDS:
        ev = list(dict.fromkeys(evidence.get(key, [])))
        status = "FOUND" if ev else "NOT FOUND"
        L.append(f"\n   [{status}] {title}")
        L.append(f"            needed for: {used_for}")
        for e in ev[:8]:
            L.append(f"            - {e}")
        if len(ev) > 8:
            L.append(f"            ... and {len(ev) - 8} more")
    L.append("")
    L.append("4. RUN COVERAGE DETECTED FROM FILE NAMES")
    for cat, ids in run_ids.items():
        ids = [dict(t) for t in ids if t]
        schemes = Counter(i.get("scheme", "?") for i in ids)
        folds = sorted({i.get("fold") for i in ids if i.get("fold")})
        seeds = sorted({i.get("seed") for i in ids if i.get("seed")})
        dists = sorted({i.get("dist_km") for i in ids if i.get("dist_km")})
        L.append(f"   {cat}: {len(ids)} distinct run ids; schemes={dict(schemes)}; "
                 f"folds={folds}; seeds={seeds}; distances_km={dists}")
    L.append("   (Expected primary set: schemes A,B,C x folds 1-5 x seeds 42/123/2026 = 45;"
             " sensitivity: 5 distances x 5 folds x seed 42 = 25)")
    L.append("")
    L.append("5. WHAT THE CODE DOES (keyword hits: file (count))")
    for label in CODE_KEYWORDS:
        hits = code_hits.get(label, [])
        L.append(f"   {label:24s}: " + ("; ".join(hits[:6]) if hits else "-"))
    L.append("")
    L.append("Outputs written:")
    L.append(f"   {out_csv.name}  (every file)")
    L.append(f"   {out_tables.name}  (columns + first rows of every table)")

    report = root / "_inventory_report.txt"
    report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nReport saved to: {report}")


if __name__ == "__main__":
    main()
