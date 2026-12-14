"""Build hashed, leak-free Paper G multi-property NIR + B-only MIR cohorts."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_g import (
    COHORT_SPECS,
    LABEL_DRAWS,
    L_POOL_BLOCKS,
    MIR_BANDS,
    NIR_BANDS,
    OUTER_SEEDS,
    PAIR_BUDGET,
    PROJECT_ROOT,
    PROTOCOL_VERSION,
    SOURCE_DATA_DIR,
    SRC_NIR_COLS,
    TARGET_KEYS,
    TARGET_RAW_COLS,
    TARGET_SPECS,
    TGT_NIR_COLS,
    Y_COLS,
    derive_int_seed,
    file_sha256,
    write_json,
)

KEY = "id.layer_local_c"
PHYSICAL = ["id.kssl.smp_local_txt", "id.kssl.lay_local_txt"]
COUNTRY = "loc.country_src_txt"
LAT, LON = "latitude.point_wgs84_dd", "longitude.point_wgs84_dd"
SERIAL, LAB, ACCESSORY = "scan.scanner.sn_src_int", "scan.lab_src_txt", "scan.accessory_src_txt"
PRESENTATION = "id.presentation_src_txt"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def canonical_coord(val: str, limit: int) -> str:
    try:
        num = Decimal(str(val))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid coordinate: {val!r}") from exc
    require(num.is_finite() and -limit <= num <= limit, f"Coordinate out of range: {val!r}")
    return "0" if num == 0 else format(num.normalize(), "f")


def make_block_id(coord_key: str) -> str:
    return "block_" + hashlib.sha256(coord_key.encode("utf-8")).hexdigest()[:12]


def load_verified_ossl_inputs(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    data_dir = Path(data_dir)
    input_files = {
        "nir": data_dir / "ossl_nir_v1.3.csv.gz",
        "mir": data_dir / "ossl_mir_v1.3.csv.gz",
        "soilsite": data_dir / "ossl_soilsite_v1.3.csv.gz",
        "soillab": data_dir / "ossl_soillab_v1.3.csv.gz",
    }
    raw_hashes = {}
    headers = {}
    for k, p in input_files.items():
        require(p.exists(), f"Missing input file: {p}")
        raw_hashes[p.name] = file_sha256(p)
        with gzip.open(p, "rt", newline="") as fh:
            cols = next(csv.reader(fh))
        require(len(cols) == len(set(cols)), f"Duplicate column in {p.name}")
        headers[k] = cols

    nir_spec = [c for c in headers["nir"] if c.startswith("scan_nir.")]
    mir_spec = [c for c in headers["mir"] if c.startswith("scan_mir.")]
    require(nir_spec == NIR_BANDS, "NIR bands do not match 601-band contract")
    require(mir_spec == MIR_BANDS, "MIR bands do not match 1701-band contract")

    nir_dtype = {c: (float if c in NIR_BANDS else str) for c in headers["nir"]}
    mir_dtype = {c: (float if c in MIR_BANDS else str) for c in headers["mir"]}

    nir = pd.read_csv(input_files["nir"], dtype=nir_dtype, low_memory=False)
    mir = pd.read_csv(input_files["mir"], dtype=mir_dtype, low_memory=False)
    site = pd.read_csv(input_files["soilsite"], dtype=str, low_memory=False)
    lab = pd.read_csv(input_files["soillab"], dtype=str, low_memory=False)

    for name, df in (("nir", nir), ("soilsite", site), ("soillab", lab)):
        require(KEY in df.columns and df[KEY].notna().all() and df[KEY].ne("").all(), f"Invalid key in {name}")
        require(df[KEY].is_unique, f"Duplicate key in {name}")
        require(set(df[KEY]) == set(nir[KEY]), f"Key set mismatch in {name}")

    require(np.isfinite(nir[NIR_BANDS].to_numpy(dtype=float)).all(), "Non-finite NIR spectrum")
    require(np.isfinite(mir[MIR_BANDS].to_numpy(dtype=float)).all(), "Non-finite MIR spectrum")
    require(mir[KEY].notna().all() and mir[KEY].is_unique, "Invalid or duplicate MIR record key")
    require(mir[KEY].str.startswith("AVG::").all(), "MIR record keys must all match AVG::<sample_id>")

    joined = nir.merge(site, on=KEY, validate="one_to_one").merge(
        lab[[KEY] + TARGET_RAW_COLS], on=KEY, validate="one_to_one"
    )
    require(joined[PHYSICAL].notna().all().all() and joined[PHYSICAL].ne("").all().all(), "Blank physical ID")
    joined["soil_id"] = joined[PHYSICAL[0]] + "|" + joined[PHYSICAL[1]]

    # Verify zero intra-soil reference conflicts across all 7 properties
    for short_key, raw_col, _, _ in TARGET_SPECS:
        vals = pd.to_numeric(joined[raw_col], errors="raise")
        require(vals.dropna().map(np.isfinite).all(), f"Non-finite reference in {raw_col}")
        nunq = vals.groupby(joined["soil_id"]).nunique()
        require((nunq <= 1).all(), f"Intra-soil reference conflict detected in {raw_col}")
        joined[f"y__{short_key}"] = vals

    # Link MIR strictly via AVG::<sample_id> -> site Layer average -> soil_id
    site_key_map = site[[KEY, PHYSICAL[0], PHYSICAL[1], PRESENTATION]].copy()
    site_key_map["soil_id"] = site_key_map[PHYSICAL[0]] + "|" + site_key_map[PHYSICAL[1]]
    mir_linked = mir.merge(site_key_map[[KEY, "soil_id", PRESENTATION]], on=KEY, how="left", validate="one_to_one")
    require(mir_linked["soil_id"].notna().all(), "Unmatched MIR AVG::<sample_id> key")
    require((mir_linked[PRESENTATION] == "Layer average").all(), "MIR must join strictly to Layer average site rows")
    require(mir_linked["soil_id"].is_unique, "Duplicate soil_id in linked MIR table")
    mir_linked = mir_linked.rename(columns={KEY: "mir_record_id"}).drop(columns=[PRESENTATION])

    return joined, mir_linked, raw_hashes


def _extract_paired_domain(
    inst_df: pd.DataFrame, lab_name: str, accessory: str, src_serial: str, tgt_serial: str
) -> pd.DataFrame:
    src = inst_df[
        (inst_df[LAB] == lab_name)
        & (inst_df[ACCESSORY] == accessory)
        & (inst_df[SERIAL] == src_serial)
    ].copy()
    tgt = inst_df[
        (inst_df[LAB] == lab_name)
        & (inst_df[ACCESSORY] == accessory)
        & (inst_df[SERIAL] == tgt_serial)
    ].copy()
    require(src["soil_id"].is_unique and tgt["soil_id"].is_unique, "Duplicate soil_id within scanner domain")
    common = sorted(set(src["soil_id"]) & set(tgt["soil_id"]))
    src = src.set_index("soil_id", drop=False).loc[common]
    tgt = tgt.set_index("soil_id", drop=False).loc[common]

    for col in [COUNTRY, LAT, LON] + Y_COLS:
        s_val = src[col].fillna("__NA__")
        t_val = tgt[col].fillna("__NA__")
        require(s_val.equals(t_val), f"Counterpart metadata/target mismatch on {col}")

    out = pd.DataFrame(
        {
            "soil_id": src["soil_id"].values,
            "source_record_id": src[KEY].values,
            "target_record_id": tgt[KEY].values,
            "country": src[COUNTRY].values,
            "lat_raw": src[LAT].values,
            "lon_raw": src[LON].values,
        }
    )
    for y_col in Y_COLS:
        out[y_col] = src[y_col].to_numpy(dtype=float)

    src_x = pd.DataFrame(src[NIR_BANDS].to_numpy(dtype=float), columns=SRC_NIR_COLS)
    tgt_x = pd.DataFrame(tgt[NIR_BANDS].to_numpy(dtype=float), columns=TGT_NIR_COLS)
    return pd.concat([out.reset_index(drop=True), src_x, tgt_x], axis=1)


def build_paper_g_cohorts(data_dir: Path, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    joined, mir_linked, raw_hashes = load_verified_ossl_inputs(data_dir)
    inst = joined[joined[PRESENTATION] == "Instrument average"].copy()
    mir_by_soil = mir_linked.set_index("soil_id", drop=False)
    mir_soil_set = set(mir_by_soil.index)

    used_soils: set[str] = set()
    used_coords: set[str] = set()
    cohort_summaries = {}
    all_written_files = {}

    for cohort_id, spec in COHORT_SPECS.items():
        paired = _extract_paired_domain(
            inst, spec["lab"], spec["accessory"], spec["src_serial"], spec["tgt_serial"]
        )
        # Complete 7-property filter
        complete_mask = paired[Y_COLS].notna().all(axis=1)

        if cohort_id == "C1_KSSL_y":
            non_us = paired[(paired["country"] != "United States") & complete_mask].copy()
            non_us = non_us.sort_values("soil_id").reset_index(drop=True)
            non_us["block_id"] = ["nonus_" + hashlib.sha256(s.encode("utf-8")).hexdigest()[:12] for s in non_us["soil_id"]]
            require(
                len(set(non_us["soil_id"]) & mir_soil_set) == 0,
                "Unexpected MIR presence in C1_NonUS stress test",
            )
            non_us_cols = ["soil_id", "block_id", "country", "source_record_id", "target_record_id"] + Y_COLS + SRC_NIR_COLS + TGT_NIR_COLS
            non_us_path = out_dir / cohort_id / "NonUS_T.csv"
            non_us_path.parent.mkdir(parents=True, exist_ok=True)
            non_us[non_us_cols].to_csv(non_us_path, index=False)
            rel_nonus = str(non_us_path.relative_to(out_dir))
            all_written_files[rel_nonus] = file_sha256(non_us_path)

        us_mask = (
            (paired["country"] == "United States")
            & paired["lat_raw"].notna()
            & paired["lon_raw"].notna()
            & complete_mask
        )
        us = paired[us_mask].copy()
        us["coord_key"] = [
            f"{canonical_coord(la, 90)}|{canonical_coord(lo, 180)}"
            for la, lo in zip(us["lat_raw"], us["lon_raw"])
        ]
        # Enforce strict cross-cohort soil and exact-coordinate disjointness
        us = us[(~us["soil_id"].isin(used_soils)) & (~us["coord_key"].isin(used_coords))].copy()
        us = us.sort_values("soil_id").reset_index(drop=True)
        us["block_id"] = [make_block_id(ck) for ck in us["coord_key"]]
        us["has_mir"] = us["soil_id"].isin(mir_soil_set).astype(int)

        used_soils.update(us["soil_id"])
        used_coords.update(us["coord_key"])

        unique_blocks = sorted(us["block_id"].unique())
        n_blocks = len(unique_blocks)
        n_t_blocks = int(round(0.20 * n_blocks))
        require(
            n_blocks > n_t_blocks + PAIR_BUDGET + L_POOL_BLOCKS + 50,
            f"Insufficient blocks in {cohort_id}: {n_blocks}",
        )

        tex_sum = us["y__clay"] + us["y__silt"] + us["y__sand"]
        cohort_summaries[cohort_id] = {
            "lab": spec["lab"],
            "accessory": spec["accessory"],
            "src_serial": spec["src_serial"],
            "tgt_serial": spec["tgt_serial"],
            "n_soils": int(len(us)),
            "n_blocks": int(n_blocks),
            "n_mir_soils": int(us["has_mir"].sum()),
            "n_t_blocks": int(n_t_blocks),
            "n_p_blocks": int(PAIR_BUDGET),
            "n_l_pool_blocks": int(L_POOL_BLOCKS),
            "n_b_blocks": int(n_blocks - n_t_blocks - PAIR_BUDGET - L_POOL_BLOCKS),
            "texture_sum_min_wt_pct": float(tex_sum.min()),
            "texture_sum_max_wt_pct": float(tex_sum.max()),
            "seeds": {},
        }
        if cohort_id == "C1_KSSL_y":
            cohort_summaries[cohort_id]["n_non_us_soils"] = int(len(non_us))

        for seed in OUTER_SEEDS:
            rng = random.Random(derive_int_seed(PROTOCOL_VERSION, cohort_id, "outer", seed))
            shuffled = list(unique_blocks)
            rng.shuffle(shuffled)

            t_blocks = set(shuffled[:n_t_blocks])
            p_blocks = set(shuffled[n_t_blocks : n_t_blocks + PAIR_BUDGET])
            l_blocks_list = sorted(shuffled[n_t_blocks + PAIR_BUDGET : n_t_blocks + PAIR_BUDGET + L_POOL_BLOCKS])
            l_blocks = set(l_blocks_list)
            b_blocks = set(shuffled[n_t_blocks + PAIR_BUDGET + L_POOL_BLOCKS :])

            require(len(t_blocks & p_blocks) == 0, "Block overlap T & P")
            require(len(t_blocks & l_blocks) == 0, "Block overlap T & L")
            require(len(t_blocks & b_blocks) == 0, "Block overlap T & B")
            require(len(p_blocks & l_blocks) == 0, "Block overlap P & L")
            require(len(p_blocks & b_blocks) == 0, "Block overlap P & B")
            require(len(l_blocks & b_blocks) == 0, "Block overlap L & B")

            seed_dir = out_dir / cohort_id / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)

            # 1. Role B (source NIR + 7 targets) and B_mir (ONLY B soils with matched MIR)
            b_df = us[us["block_id"].isin(b_blocks)].sort_values("soil_id").reset_index(drop=True)
            b_cols = ["soil_id", "block_id", "source_record_id", "has_mir"] + Y_COLS + SRC_NIR_COLS
            b_path = seed_dir / "B.csv"
            b_df[b_cols].to_csv(b_path, index=False)

            b_mir_soils = [s for s in b_df["soil_id"].tolist() if s in mir_soil_set]
            b_mir_df = mir_by_soil.loc[b_mir_soils].copy()
            b_block_map = dict(zip(b_df["soil_id"], b_df["block_id"]))
            b_mir_df["block_id"] = [b_block_map[s] for s in b_mir_df["soil_id"]]
            b_mir_cols = ["soil_id", "block_id", "mir_record_id"] + MIR_BANDS
            b_mir_path = seed_dir / "B_mir.csv"
            b_mir_df[b_mir_cols].to_csv(b_mir_path, index=False)

            # 2. Role P (20 blocks: paired X_src, X_tgt; ZERO Y, ZERO MIR)
            p_df = us[us["block_id"].isin(p_blocks)].sort_values("soil_id").reset_index(drop=True)
            p_cols = ["soil_id", "block_id", "source_record_id", "target_record_id"] + SRC_NIR_COLS + TGT_NIR_COLS
            p_path = seed_dir / "P.csv"
            p_df[p_cols].to_csv(p_path, index=False)

            # 3. Role L (40 blocks: deterministic nested draw ranks 1..40, Y, X_tgt; ZERO X_src, ZERO MIR)
            l_df = us[us["block_id"].isin(l_blocks)].sort_values("soil_id").reset_index(drop=True)
            draw_rank_cols = []
            for draw in LABEL_DRAWS:
                drng = random.Random(derive_int_seed(PROTOCOL_VERSION, cohort_id, "draw", seed, draw))
                ordered_l = list(l_blocks_list)
                drng.shuffle(ordered_l)
                rank_map = {blk: idx + 1 for idx, blk in enumerate(ordered_l)}  # 1..40
                rcol = f"draw_{draw}_block_rank"
                l_df[rcol] = [rank_map[blk] for blk in l_df["block_id"]]
                draw_rank_cols.append(rcol)
            l_cols = ["soil_id", "block_id", "target_record_id"] + draw_rank_cols + Y_COLS + TGT_NIR_COLS
            l_path = seed_dir / "L.csv"
            l_df[l_cols].to_csv(l_path, index=False)

            # 4. Role T (20% held-out blocks: Y, X_src, X_tgt; ZERO MIR)
            t_df = us[us["block_id"].isin(t_blocks)].sort_values("soil_id").reset_index(drop=True)
            t_cols = ["soil_id", "block_id", "source_record_id", "target_record_id"] + Y_COLS + SRC_NIR_COLS + TGT_NIR_COLS
            t_path = seed_dir / "T.csv"
            t_df[t_cols].to_csv(t_path, index=False)

            for p in (b_path, b_mir_path, p_path, l_path, t_path):
                all_written_files[str(p.relative_to(out_dir))] = file_sha256(p)

            cohort_summaries[cohort_id]["seeds"][str(seed)] = {
                "n_b_soils": int(len(b_df)),
                "n_b_mir_soils": int(len(b_mir_df)),
                "n_p_soils": int(len(p_df)),
                "n_l_soils": int(len(l_df)),
                "n_t_soils": int(len(t_df)),
            }

    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "source_data_dir": str(Path(data_dir).resolve()),
        "raw_input_sha256": raw_hashes,
        "cohorts": cohort_summaries,
        "role_file_sha256": all_written_files,
    }
    manifest_sha = write_json(out_dir / "cohort_file_hashes.json", manifest)
    return {"manifest_path": str(out_dir / "cohort_file_hashes.json"), "manifest_sha256": manifest_sha, "cohorts": cohort_summaries}


def verify_cohort_manifest(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    mpath = out_dir / "cohort_file_hashes.json"
    require(mpath.exists(), f"Missing cohort manifest: {mpath}")
    manifest = json.loads(mpath.read_text())
    for rel, exp_sha in manifest["role_file_sha256"].items():
        actual = file_sha256(out_dir / rel)
        if actual != exp_sha:
            raise RuntimeError(f"Cohort file hash mismatch on {rel}: expected {exp_sha}, got {actual}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Paper G multi-property cohorts.")
    parser.add_argument("--data-dir", type=Path, default=SOURCE_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs/cohorts_v1")
    args = parser.parse_args()
    res = build_paper_g_cohorts(args.data_dir, args.out_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
