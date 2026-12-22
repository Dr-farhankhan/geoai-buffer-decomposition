"""
prepare_github_repo.py
======================
Copies the paper's pipeline scripts from your project folder into the
``pipeline/`` folder of this repository, ready to push to GitHub.

What it does
  1. copies every .py script in the ROOT of the project folder
     (numbered scripts 01-18, helpers); data, results, checkpoints,
     manuscripts and archives are NOT copied;
  2. replaces the hard-coded project path in each script:
       r"D:\\...\\brief communication"  ->  PROJECT_DIR
     where PROJECT_DIR is read from the environment variable
     GEOAI_PROJECT_DIR (default: the current folder), and any copy of the
     path inside comments or docstrings -> <PROJECT_DIR>;
  3. checks that every script still compiles;
  4. writes pipeline/INDEX.md (script list with the first docstring line)
     and requirements-pipeline.txt (packages imported by the scripts, with
     the versions installed in the environment you run this from);
  5. refuses .zip/.rar/.7z files and warns about files larger than 50 MB.

Your project folder is only read.

Usage (Anaconda Prompt, in the environment used for training):
    cd <this repository>
    python tools\\prepare_github_repo.py "D:\\Farhan_Research\\brief communication"
"""
import ast
import io
import re
import sys
import shutil
import tokenize
import py_compile
from pathlib import Path
from importlib import metadata

REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "pipeline"
SKIP = re.compile(r"^(prepare_|_inventory|make_colab_bundle)", re.I)
PIP_NAMES = {"sklearn": "scikit-learn", "cv2": "opencv-python", "PIL": "Pillow",
             "segmentation_models_pytorch": "segmentation-models-pytorch",
             "osgeo": "GDAL", "skimage": "scikit-image", "yaml": "PyYAML"}
STDLIB = set(getattr(sys, "stdlib_module_names", ()))
KNOWN = {
    "02": "Extract 256 x 256 Sentinel-2 / ESA WorldCover patches for Nagpur and Wardha",
    "03": "Empirical semivariograms of the predictors and the dependence range (d_crit)",
    "04": "k-means spatial folds and buffer feasibility per fold",
    "05": "Training/validation splits for Schemes A, B and C with a fixed training size",
    "06": "Wardha external holdout and its strict (>= 20 km) and proximal subsets",
    "07": "Data audit and split-integrity checks before training",
    "08": "U-Net (ResNet-34) training for Schemes A-C, 5 folds x 3 seeds",
    "09": "Statistical analysis of the primary runs",
    "10a": "Buffer-distance sensitivity: split construction",
    "10b": "Buffer-distance sensitivity: training",
    "10c": "Buffer-distance sensitivity: analysis",
    "11a": "Figure: primary results",
    "11b": "Figure: spatial dependence of the predictors",
    "12a": "Final tables",
    "13": "Accuracy of internal estimates, representativeness (DI/AOA, energy distance, JSD), equivalence tests",
    "14": "Per-patch confusion matrices and out-of-fold error variogram (seed 42)",
    "15": "mIoU and class IoU by distance to the nearest training patch",
    "16": "Extra seeds for B and C; Schemes D and E (composition matching) and their training",
    "17": "Multi-seed per-patch, distance-band and error-variogram analysis for B, C, D and E",
    "18": "Second spatial partition and 5- and 10-km buffers (splits, training, analysis)",
    "check_data_inventory": "Read-only inventory of the project folder",
}


def describe(name, text):
    stem = Path(name).stem
    key = stem if stem in KNOWN else stem.split("_")[0]
    return KNOWN.get(key) or first_doc_line(text)


HEADER = ('import os as _os\n'
          'PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  '
          '# folder holding the project data (see README)\n')


def path_regex(src):
    s = str(src)
    parts = [re.escape(p) for p in re.split(r"[\\/]+", s) if p]
    lead = r"[\\/]+" if s[:1] in "\\/" else ""
    return re.compile(lead + r"[\\/]+".join(parts), re.I)


def rewrite(text, rx):
    """Replace string literals that are exactly the project path with
    PROJECT_DIR, then any other occurrence of the path with <PROJECT_DIR>."""
    toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    lines = text.splitlines(keepends=True)
    edits = []
    for t in toks:
        if t.type == tokenize.STRING:
            body = re.sub(r'^[rRbBuUfF]*("""|\'\'\'|"|\')', "", t.string)
            body = re.sub(r'("""|\'\'\'|"|\')$', "", body)
            if rx.fullmatch(body.rstrip("\\/")):
                edits.append((t.start, t.end))
    used = bool(edits)
    for (sr, sc), (er, ec) in reversed(edits):       # same-line literals only
        ln = lines[sr - 1]
        lines[sr - 1] = ln[:sc] + "PROJECT_DIR" + ln[ec:]
    text = "".join(lines)
    text = rx.sub("<PROJECT_DIR>", text)
    if used:                                          # insert the header after
        tree = ast.parse(text)                        # docstring/__future__
        after = 0
        for node in tree.body:
            is_doc = (isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant)
                      and isinstance(node.value.value, str))
            is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
            if is_doc or is_future:
                after = node.end_lineno
            else:
                break
        lines = text.splitlines(keepends=True)
        lines.insert(after, ("\n" if after else "") + HEADER + "\n")
        text = "".join(lines)
    return text, used


def first_doc_line(text):
    try:
        doc = ast.get_docstring(ast.parse(text)) or ""
    except SyntaxError:
        return ""
    for ln in doc.splitlines():
        ln = ln.strip()
        if ln and not set(ln) <= set("=-") and not ln.endswith(".py"):
            return ln
    return ""


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1]).resolve()
    if not src.is_dir():
        sys.exit(f"Not a folder: {src}")
    rx = path_regex(src)
    DEST.mkdir(exist_ok=True)

    scripts = sorted(p for p in src.glob("*.py") if not SKIP.search(p.name))
    if not scripts:
        sys.exit("No .py scripts found in the project root.")
    imports, index, problems = set(), [], []
    for p in scripts:
        text = p.read_text(encoding="utf-8", errors="replace")
        new, used = rewrite(text, rx)
        out = DEST / p.name
        out.write_text(new, encoding="utf-8")
        try:
            py_compile.compile(str(out), doraise=True)
        except py_compile.PyCompileError as e:
            problems.append(f"{p.name}: does not compile after rewriting ({e.msg})")
        for node in ast.walk(ast.parse(new)):
            if isinstance(node, ast.Import):
                imports |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                imports.add(node.module.split(".")[0])
        index.append((p.name, describe(p.name, new), used))
        print(f"  copied {p.name:45s} {'path -> PROJECT_DIR' if used else ''}")

    # leftover absolute Windows paths (e.g. another drive) are reported
    for f in DEST.glob("*.py"):
        for i, ln in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"[A-Za-z]:\\\\?[^\s\"']+", ln) and "<PROJECT_DIR>" not in ln:
                problems.append(f"{f.name}:{i}: absolute path left: {ln.strip()[:90]}")

    with open(DEST / "INDEX.md", "w", encoding="utf-8") as fh:
        fh.write("# Pipeline scripts\n\nRun in numerical order (see docs/WORKFLOW.md). "
                 "Set GEOAI_PROJECT_DIR to the folder that holds the data before running.\n\n"
                 "| Script | Purpose |\n|---|---|\n")
        for name, doc, _ in index:
            fh.write(f"| `{name}` | {doc} |\n")

    local = {p.stem for p in scripts}
    req = []
    for mod in sorted(imports - STDLIB - local - {"__future__"}):
        name = PIP_NAMES.get(mod, mod)
        try:
            req.append(f"{name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            req.append(f"{name}    # not installed in this environment: add the version you used")
    (REPO / "requirements-pipeline.txt").write_text("\n".join(req) + "\n", encoding="utf-8")

    big, archives = [], []
    for f in REPO.rglob("*"):
        if ".git" in f.parts or not f.is_file():
            continue
        if f.suffix.lower() in {".zip", ".rar", ".7z", ".tar", ".gz"}:
            archives.append(f)
        elif f.stat().st_size > 50e6:
            big.append(f)

    print(f"\n{len(scripts)} scripts copied to {DEST}")
    print("Wrote pipeline/INDEX.md and requirements-pipeline.txt")
    for a in archives:
        problems.append(f"remove archive (journal does not accept compressed files): {a}")
    for b in big:
        problems.append(f"file larger than 50 MB (keep data on Zenodo, not GitHub): {b}")
    if problems:
        print("\nPlease check:")
        for p in problems:
            print("  -", p)
    else:
        print("No problems found. The repository is ready to push.")


if __name__ == "__main__":
    main()
