"""Fit all 18 Paper G model arms on B, B_mir, P, and L ONLY, then write pre_scoring_lock.json.

CRITICAL INVARIANT: T.csv and NonUS_T.csv are NEVER opened or referenced in this module.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_g import (
    COHORT_SPECS,
    LABEL_BUDGETS,
    LABEL_DRAWS,
    MIR_BANDS,
    OUTER_SEEDS,
    PROJECT_ROOT,
    PROTOCOL_VERSION,
    SRC_NIR_COLS,
    TGT_NIR_COLS,
    Y_COLS,
    compute_code_hashes,
    file_sha256,
    write_json,
)
from paper_g.neural_and_mir import (
    MultiViewSoilNet,
    adapt_unsupervised_neural_arm,
    fit_pair_prediction_calibration,
    fit_privileged_mir_teacher_on_B,
    predict_neural_bundle,
    train_source_neural_arm,
    train_wohlers_bt_p20,
)
from paper_g.prepare_cohorts import verify_cohort_manifest
from paper_g.views_and_chemometrics import (
    compute_four_views,
    compute_source_view_redundancy,
    fit_dipls_per_target,
    fit_epo_pls1,
    fit_pds_transform,
    fit_pls1_bestview,
    fit_pls1_per_target,
    fit_pls2_joint,
    fit_shrunk_sbc_multi,
    predict_pls1_bestview,
)


def _bundle_to_serializable(bundle: dict) -> dict:
    """Convert PyTorch modules into ordered NumPy state_dicts for byte-identical serialization."""
    if bundle["kind"] == "stl_cnn":
        return {
            "kind": "stl_cnn",
            "stl_states": [
                {k: v.detach().cpu().numpy() for k, v in m.state_dict().items()}
                for m in bundle["stl_models"]
            ],
            "v_stats": bundle["v_stats"],
            "y_mu": bundle["y_mu"],
            "y_sd": bundle["y_sd"],
            "tau_B": bundle["tau_B"],
            "best_epochs": bundle["best_epochs"],
        }
    net: MultiViewSoilNet = bundle["net"]
    meta = {
        "mode": net.mode,
        "n_outputs": net.n_outputs,
        "latent_dim": net.latent_dim,
        "mir_dim": net.mir_proj.out_features,
    }
    return {
        "kind": "multiview_cnn",
        "net_meta": meta,
        "state_dict": {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
        "v_stats": bundle["v_stats"],
        "y_mu": bundle["y_mu"],
        "y_sd": bundle["y_sd"],
        "tau_B": bundle.get("tau_B", 0.0),
        "best_epoch": bundle.get("best_epoch", 0),
        "align_kind": bundle.get("align_kind", None),
    }


def load_serialized_neural_bundle(ser: dict) -> dict:
    if ser["kind"] == "stl_cnn":
        models = []
        for st in ser["stl_states"]:
            m = MultiViewSoilNet(mode="single_view", n_outputs=1, latent_dim=64)
            m.load_state_dict({k: torch.from_numpy(arr) for k, arr in st.items()})
            m.eval()
            models.append(m)
        return {
            "kind": "stl_cnn",
            "stl_models": models,
            "v_stats": ser["v_stats"],
            "y_mu": ser["y_mu"],
            "y_sd": ser["y_sd"],
            "tau_B": ser["tau_B"],
        }
    meta = ser["net_meta"]
    gate_w = ser["state_dict"].get("gate_w", np.ones((4, 7), dtype=np.float32) / 4.0)
    agg_w = ser["state_dict"].get("agg_w", np.ones(4, dtype=np.float32) / 4.0)
    net = MultiViewSoilNet(
        mode=meta["mode"],
        n_outputs=meta["n_outputs"],
        latent_dim=meta["latent_dim"],
        gate_w_mat=gate_w,
        agg_w_vec=agg_w,
        mir_dim=meta["mir_dim"],
    )
    net.load_state_dict({k: torch.from_numpy(arr) for k, arr in ser["state_dict"].items()})
    net.eval()
    return {
        "kind": "multiview_cnn",
        "net": net,
        "v_stats": ser["v_stats"],
        "y_mu": ser["y_mu"],
        "y_sd": ser["y_sd"],
        "tau_B": ser.get("tau_B", 0.0),
    }


def fit_single_cohort_seed(
    cohort_dir: Path,
    cohort_id: str,
    seed: int,
    out_seed_dir: Path,
    epochs_main: int = 85,
    epochs_adapt: int = 30,
) -> dict:
    """Fit all 18 model arms on a single (cohort_id, seed) strictly from B, B_mir, P, and L."""
    in_dir = Path(cohort_dir) / cohort_id / f"seed_{seed}"
    out_seed_dir = Path(out_seed_dir)
    out_seed_dir.mkdir(parents=True, exist_ok=True)

    # Strictly read ONLY B.csv, B_mir.csv, P.csv, and L.csv (NEVER T.csv or NonUS_T.csv!)
    b_df = pd.read_csv(in_dir / "B.csv", low_memory=False)
    b_mir_df = pd.read_csv(in_dir / "B_mir.csv", low_memory=False)
    p_df = pd.read_csv(in_dir / "P.csv", low_memory=False)
    l_df = pd.read_csv(in_dir / "L.csv", low_memory=False)

    X_B = b_df[SRC_NIR_COLS].to_numpy(dtype=np.float64)
    Y_B = b_df[Y_COLS].to_numpy(dtype=np.float64)
    blks_B = b_df["block_id"].astype(str).tolist()
    soils_B = b_df["soil_id"].astype(str).tolist()
    y_center_B = Y_B.mean(axis=0)

    X_B_mir = b_mir_df[MIR_BANDS].to_numpy(dtype=np.float64)
    soils_B_mir = b_mir_df["soil_id"].astype(str).tolist()

    X_P_src = p_df[SRC_NIR_COLS].to_numpy(dtype=np.float64)
    X_P_tgt = p_df[TGT_NIR_COLS].to_numpy(dtype=np.float64)
    blks_P = p_df["block_id"].astype(str).tolist()

    X_L_tgt = l_df[TGT_NIR_COLS].to_numpy(dtype=np.float64)
    Y_L = l_df[Y_COLS].to_numpy(dtype=np.float64)
    blks_L = l_df["block_id"].astype(str).tolist()

    seed_tok = f"{cohort_id}::s{seed}"
    views_B = compute_four_views(X_B)
    views_P_src = compute_four_views(X_P_src)
    views_P_tgt = compute_four_views(X_P_tgt)
    views_L_tgt = compute_four_views(X_L_tgt)

    # 1. Source-only view redundancy & privileged B-only MIR teacher
    redundancy = compute_source_view_redundancy(views_B, Y_B, blks_B, seed_tok)
    mir_teacher = fit_privileged_mir_teacher_on_B(soils_B, Y_B, blks_B, soils_B_mir, X_B_mir, seed_tok)

    # 2. Classical & transfer chemometric arms
    m01 = fit_pls1_per_target(X_B, Y_B, blks_B, seed_tok)
    m02 = fit_pls2_joint(X_B, Y_B, blks_B, seed_tok)
    m03 = fit_pls1_bestview(views_B, Y_B, blks_B, redundancy["best_view_name_per_target"], seed_tok)
    m10 = fit_dipls_per_target(X_B, Y_B, blks_B, X_P_tgt, seed_tok)
    m13 = fit_epo_pls1(X_B, Y_B, blks_B, X_P_src, X_P_tgt, seed_tok)
    pds_map = fit_pds_transform(X_P_src, X_P_tgt, half_window=5, alpha=1.0)

    # 3. Neural ablations (Regime 0, U, P)
    m04 = train_source_neural_arm(
        "M04_STL_CNN", views_B, Y_B, blks_B, redundancy, None, seed_tok,
        single_task=True, epochs=epochs_main,
    )
    m05 = train_source_neural_arm(
        "M05_MTL_CNN", views_B, Y_B, blks_B, redundancy, None, seed_tok,
        epochs=epochs_main,
    )
    m06 = train_source_neural_arm(
        "M06_NaiveMV_CNN", views_B, Y_B, blks_B, redundancy, None, seed_tok,
        use_naive_mv=True, epochs=epochs_main,
    )
    m07 = train_source_neural_arm(
        "M07_RGMV_CNN", views_B, Y_B, blks_B, redundancy, None, seed_tok,
        use_rg_mv=True, epochs=epochs_main,
    )
    m08 = train_source_neural_arm(
        "M08_RGMV_MIR_CNN", views_B, Y_B, blks_B, redundancy, mir_teacher, seed_tok,
        use_rg_mv=True, use_mir=True, epochs=epochs_main,
    )
    m09 = train_source_neural_arm(
        "M09_RGMV_MIR_Phys_CNN", views_B, Y_B, blks_B, redundancy, mir_teacher, seed_tok,
        use_rg_mv=True, use_mir=True, use_phys_closure=True, epochs=epochs_main,
    )
    m11 = adapt_unsupervised_neural_arm(
        m09, views_B, Y_B, blks_B, views_P_tgt, mir_teacher, "coral", seed_tok, epochs=epochs_adapt
    )
    m12 = adapt_unsupervised_neural_arm(
        m09, views_B, Y_B, blks_B, views_P_tgt, mir_teacher, "rsd", seed_tok, epochs=epochs_adapt
    )
    m15 = train_wohlers_bt_p20(
        views_B, Y_B, blks_B, views_P_src, views_P_tgt, seed_tok, epochs=epochs_main
    )
    m16_cal = fit_pair_prediction_calibration(m09, views_P_src, views_P_tgt, blks_P, y_center_B)

    # 4. Regime L few-label calibration (L in {5, 10, 20} x draws {101, 102, 103})
    m03_pred_L_all = predict_pls1_bestview(views_L_tgt, m03)
    m09_pred_L_all, _ = predict_neural_bundle(views_L_tgt, m09)

    sbc_m17 = {}
    sbc_m18 = {}
    for draw in LABEL_DRAWS:
        ranks = l_df[f"draw_{draw}_block_rank"].to_numpy(dtype=int)
        for budget in LABEL_BUDGETS:
            mask = ranks <= budget
            blks_sub = [blks_L[i] for i in np.where(mask)[0]]
            key = f"d{draw}_L{budget}"
            sbc_m17[key] = fit_shrunk_sbc_multi(m03_pred_L_all[mask], Y_L[mask], blks_sub, y_center_B)
            sbc_m18[key] = fit_shrunk_sbc_multi(m09_pred_L_all[mask], Y_L[mask], blks_sub, y_center_B)

    checkpoint = {
        "protocol_version": PROTOCOL_VERSION,
        "cohort_id": cohort_id,
        "seed": int(seed),
        "y_center_B": y_center_B,
        "tau_B": float(m09["tau_B"]),
        "redundancy": redundancy,
        "mir_teacher_meta": {
            "k_mir": mir_teacher["k_mir"],
            "mir_oof_std_mse": mir_teacher["mir_oof_std_mse"],
            "mir_oof_r2_per_target": mir_teacher["mir_oof_r2_per_target"],
            "n_b_mir_used": mir_teacher["n_b_mir_used"],
        },
        "chemometrics": {
            "M01_PLS1_raw": m01,
            "M02_PLS2_raw": m02,
            "M03_PLS1_bestview": m03,
            "M10_diPLS_U20": m10,
            "M13_EPO_PLS1_P20": m13,
            "M14_PDS_map": pds_map,
        },
        "neural": {
            "M04_STL_CNN": _bundle_to_serializable(m04),
            "M05_MTL_CNN": _bundle_to_serializable(m05),
            "M06_NaiveMV_CNN": _bundle_to_serializable(m06),
            "M07_RGMV_CNN": _bundle_to_serializable(m07),
            "M08_RGMV_MIR_CNN": _bundle_to_serializable(m08),
            "M09_RGMV_MIR_Phys_CNN": _bundle_to_serializable(m09),
            "M11_RGMV_MIR_CORAL_U20": _bundle_to_serializable(m11),
            "M12_RGMV_MIR_RSD_U20": _bundle_to_serializable(m12),
            "M15_Wohlers_BT_P20": _bundle_to_serializable(m15),
        },
        "pair_cal_M16": m16_cal,
        "few_label_M17": sbc_m17,
        "few_label_M18": sbc_m18,
    }

    ckpt_path = out_seed_dir / "fitted_models.pkl"
    ckpt_bytes = pickle.dumps(checkpoint, protocol=4)
    ckpt_path.write_bytes(ckpt_bytes)
    ckpt_sha = file_sha256(ckpt_path)

    meta_summary = {
        "cohort_id": cohort_id,
        "seed": int(seed),
        "checkpoint_sha256": ckpt_sha,
        "tau_B": float(m09["tau_B"]),
        "redundancy": redundancy,
        "mir_teacher_meta": checkpoint["mir_teacher_meta"],
    }
    meta_sha = write_json(out_seed_dir / "fit_diagnostics.json", meta_summary)
    return {"checkpoint_sha256": ckpt_sha, "diagnostics_sha256": meta_sha}


def run_all_fits(
    cohort_dir: Path,
    fit_dir: Path,
    cohorts: tuple[str, ...] = tuple(COHORT_SPECS.keys()),
    seeds: tuple[int, ...] = OUTER_SEEDS,
    epochs_main: int = 85,
    epochs_adapt: int = 30,
    verify_manifest: bool = True,
) -> dict:
    t0 = time.time()
    cohort_dir = Path(cohort_dir)
    fit_dir = Path(fit_dir)
    fit_dir.mkdir(parents=True, exist_ok=True)

    if verify_manifest:
        verify_cohort_manifest(cohort_dir)
    cohort_manifest_sha = file_sha256(cohort_dir / "cohort_file_hashes.json")

    pkg_dir = Path(__file__).resolve().parent
    code_hashes = compute_code_hashes(pkg_dir)
    protocol_path = pkg_dir.parent / "PROTOCOL_v1.0.md"
    protocol_sha = file_sha256(protocol_path) if protocol_path.exists() else "test_fixture"

    # Hash ONLY B, B_mir, P, and L role files (never reading T.csv or NonUS_T.csv)
    fit_role_hashes = {}
    checkpoints = {}
    for cid in cohorts:
        checkpoints[cid] = {}
        for s in seeds:
            in_s = cohort_dir / cid / f"seed_{s}"
            for fn in ("B.csv", "B_mir.csv", "P.csv", "L.csv"):
                rel = f"{cid}/seed_{s}/{fn}"
                fit_role_hashes[rel] = file_sha256(in_s / fn)
            out_s = fit_dir / cid / f"seed_{s}"
            res = fit_single_cohort_seed(
                cohort_dir, cid, s, out_s, epochs_main=epochs_main, epochs_adapt=epochs_adapt
            )
            checkpoints[cid][str(s)] = res

    lock_payload = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_md_sha256": protocol_sha,
        "cohort_manifest_sha256": cohort_manifest_sha,
        "code_sha256": code_hashes,
        "fit_role_input_sha256": fit_role_hashes,
        "checkpoints": checkpoints,
        "t_accessed_during_fit": False,
        "non_b_mir_accessed_during_fit": False,
        "epochs_main": int(epochs_main),
        "epochs_adapt": int(epochs_adapt),
    }
    lock_sha = write_json(fit_dir / "pre_scoring_lock.json", lock_payload)
    return {
        "lock_path": str(fit_dir / "pre_scoring_lock.json"),
        "pre_scoring_lock_sha256": lock_sha,
        "elapsed_seconds": round(time.time() - t0, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit all Paper G models and write pre_scoring_lock.json.")
    parser.add_argument("--cohort-dir", type=Path, default=PROJECT_ROOT / "outputs/cohorts_v1")
    parser.add_argument("--fit-dir", type=Path, default=PROJECT_ROOT / "outputs/fit_v1")
    parser.add_argument("--epochs-main", type=int, default=85)
    parser.add_argument("--epochs-adapt", type=int, default=30)
    args = parser.parse_args()
    out = run_all_fits(args.cohort_dir, args.fit_dir, epochs_main=args.epochs_main, epochs_adapt=args.epochs_adapt)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
