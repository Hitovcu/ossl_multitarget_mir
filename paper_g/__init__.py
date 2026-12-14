"""Paper G: Multi-property view-redundancy gating and privileged MIR->NIR transfer."""

from pathlib import Path
import hashlib
import json

PROTOCOL_VERSION = "paper_g_v1.0"

SOURCE_DATA_DIR = Path("/Users/hungpham/2026/Repro/neospectra_soil_ossl_2026-11-30/data/Neospectra")
PROJECT_ROOT = Path("/Users/hungpham/2026/Repro/paper_G_ossl_multitarget_mir_2026-12-06")

NIR_BANDS = [f"scan_nir.{nm}_ref" for nm in range(1350, 2551, 2)]  # 601 bands
MIR_BANDS = [f"scan_mir.{wn}_abs" for wn in range(600, 4001, 2)]  # 1701 bands

SRC_NIR_COLS = [f"src__{c}" for c in NIR_BANDS]
TGT_NIR_COLS = [f"tgt__{c}" for c in NIR_BANDS]

TARGET_SPECS = [
    ("oc", "oc_usda.c729_w.pct", "wt.%", "Organic Carbon (EOC)"),
    ("ntot", "n.tot_usda.a623_w.pct", "wt.%", "Total Nitrogen"),
    ("clay", "clay.tot_usda.a334_w.pct", "wt.%", "Clay (<2 um)"),
    ("silt", "silt.tot_usda.c62_w.pct", "wt.%", "Silt (2-50 um)"),
    ("sand", "sand.tot_usda.c60_w.pct", "wt.%", "Sand (50-2000 um)"),
    ("ph", "ph.h2o_usda.a268_index", "pH", "pH (H2O)"),
    ("cec", "cec_usda.a723_cmolc.kg", "cmolc/kg", "CEC"),
]

TARGET_KEYS = [t[0] for t in TARGET_SPECS]
TARGET_RAW_COLS = [t[1] for t in TARGET_SPECS]
TARGET_UNITS = {t[0]: t[2] for t in TARGET_SPECS}
TARGET_LABELS = {t[0]: t[3] for t in TARGET_SPECS}
Y_COLS = [f"y__{k}" for k in TARGET_KEYS]

OUTER_SEEDS = (17, 29, 43)
LABEL_DRAWS = (101, 102, 103)
LABEL_BUDGETS = (5, 10, 20)
PAIR_BUDGET = 20
L_POOL_BLOCKS = 40

COHORT_SPECS = {
    "C1_KSSL_y": {
        "lab": "KSSL",
        "accessory": "y",
        "src_serial": "22030075",
        "tgt_serial": "22030076",
        "role": "primary",
    },
    "C2_KSSL_n": {
        "lab": "KSSL",
        "accessory": "n",
        "src_serial": "21020075",
        "tgt_serial": "21020076",
        "role": "replication_accessory_scanner",
    },
    "C3_Woodwell_n": {
        "lab": "Woodwell",
        "accessory": "n",
        "src_serial": "21020033",
        "tgt_serial": "21020072",
        "role": "replication_laboratory_scanner",
    },
}

CODE_FILES = (
    "__init__.py",
    "prepare_cohorts.py",
    "views_and_chemometrics.py",
    "neural_and_mir.py",
    "run_paper_g.py",
    "score_paper_g.py",
    "test_paper_g.py",
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_int_seed(*tokens) -> int:
    msg = "::".join(str(t) for t in tokens).encode("utf-8")
    return int.from_bytes(hashlib.sha256(msg).digest()[:4], "big")


def compute_code_hashes(pkg_dir: Path) -> dict:
    pkg = Path(pkg_dir)
    return {name: file_sha256(pkg / name) for name in CODE_FILES}


def write_json(path: Path, payload: dict) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return file_sha256(path)
