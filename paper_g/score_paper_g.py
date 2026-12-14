"""Verify pre_scoring_lock.json and deterministically score Paper G on held-out T and NonUS_T."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_g import (
    COHORT_SPECS,
    LABEL_BUDGETS,
    LABEL_DRAWS,
    OUTER_SEEDS,
    PROJECT_ROOT,
    PROTOCOL_VERSION,
    SRC_NIR_COLS,
    TARGET_KEYS,
    TARGET_UNITS,
    TGT_NIR_COLS,
    Y_COLS,
    compute_code_hashes,
    derive_int_seed,
    file_sha256,
    write_json,
)
from paper_g.neural_and_mir import (
    CLAY_IDX,
    SAND_IDX,
    SILT_IDX,
    predict_neural_bundle,
    predict_pair_calibrated_bundle,
)
from paper_g.prepare_cohorts import verify_cohort_manifest
from paper_g.run_paper_g import load_serialized_neural_bundle
from paper_g.views_and_chemometrics import (
    apply_pds_transform,
    apply_shrunk_sbc_multi,
    compute_four_views,
    deterministic_block_folds,
    predict_linear_multi,
    predict_pls1_bestview,
)


def verify_pre_scoring_lock(cohort_dir: Path, fit_dir: Path) -> dict:
    cohort_dir = Path(cohort_dir)
    fit_dir = Path(fit_dir)
    lock_path = fit_dir / "pre_scoring_lock.json"
    if not lock_path.exists():
        raise RuntimeError(f"Missing pre_scoring_lock.json at {lock_path}")
    lock = json.loads(lock_path.read_text())

    if lock.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError("Protocol version mismatch in pre_scoring_lock.json")
    if lock.get("t_accessed_during_fit") is not False or lock.get("non_b_mir_accessed_during_fit") is not False:
        raise RuntimeError("Lock flags indicate forbidden T or non-B MIR access")

    verify_cohort_manifest(cohort_dir)
    actual_manifest_sha = file_sha256(cohort_dir / "cohort_file_hashes.json")
    if actual_manifest_sha != lock["cohort_manifest_sha256"]:
        raise RuntimeError("Cohort manifest SHA-256 drifted since fit")

    pkg_dir = Path(__file__).resolve().parent
    actual_code = compute_code_hashes(pkg_dir)
    if actual_code != lock["code_sha256"]:
        raise RuntimeError("Code SHA-256 drifted since pre_scoring_lock.json")

    for rel, exp_sha in lock["fit_role_input_sha256"].items():
        if file_sha256(cohort_dir / rel) != exp_sha:
            raise RuntimeError(f"Fit input file drifted: {rel}")

    for cid, seed_map in lock["checkpoints"].items():
        for s_str, meta in seed_map.items():
            ckpt = fit_dir / cid / f"seed_{s_str}" / "fitted_models.pkl"
            if file_sha256(ckpt) != meta["checkpoint_sha256"]:
                raise RuntimeError(f"Checkpoint SHA-256 tampered on {cid}/seed_{s_str}")

    return lock


def compute_property_metrics(Y_true: np.ndarray, Y_pred: np.ndarray, tau_B: float) -> tuple[list[dict], dict]:
    errs = Y_pred - Y_true  # (N, 7)
    sd_true = np.maximum(Y_true.std(axis=0, ddof=1), 1e-8)
    per_prop = []
    nrmses = []
    r2s = []
    for j, tkey in enumerate(TARGET_KEYS):
        e_j = errs[:, j]
        rmse = float(np.sqrt(np.mean(e_j ** 2)))
        mae = float(np.mean(np.abs(e_j)))
        bias = float(np.mean(e_j))
        sep = float(np.std(e_j, ddof=1))
        sst = float(np.sum((Y_true[:, j] - Y_true[:, j].mean()) ** 2))
        r2 = float(1.0 - np.sum(e_j ** 2) / max(sst, 1e-12))
        nrmse = float(rmse / sd_true[j])
        nrmses.append(nrmse)
        r2s.append(r2)
        per_prop.append(
            {
                "target": tkey,
                "unit": TARGET_UNITS[tkey],
                "rmsep": rmse,
                "mae": mae,
                "bias": bias,
                "sep": sep,
                "r2": r2,
                "nrmse": nrmse,
            }
        )

    tex_hat = Y_pred[:, CLAY_IDX] + Y_pred[:, SILT_IDX] + Y_pred[:, SAND_IDX]
    abs_clos = np.abs(tex_hat - 100.0)
    composite = {
        "macro_nrmse": float(np.mean(nrmses)),
        "macro_r2": float(np.mean(r2s)),
        "closure_mean_abs_error_wt_pct": float(np.mean(abs_clos)),
        "closure_p90_abs_error_wt_pct": float(np.quantile(abs_clos, 0.90)),
        "closure_exceed_tauB_frac": float(np.mean(abs_clos > tau_B)),
    }
    return per_prop, composite


def compute_domain_probe_bal_acc(Z_src: np.ndarray, Z_tgt: np.ndarray, block_ids: list[str], seed_tok: str) -> float:
    """5-fold block-grouped linear probe measuring scanner separability on T ('aligned-but-wrong' diagnostic).

    0.50 = source & target embeddings indistinguishable; 1.00 = completely separable.
    """
    folds = deterministic_block_folds(block_ids, n_splits=5, seed_token=f"domprobe::{seed_tok}")
    y_all_true = []
    y_all_pred = []
    for f in range(5):
        va = folds == f
        tr = ~va
        X_tr = np.vstack([Z_src[tr], Z_tgt[tr]])
        y_tr = np.concatenate([np.zeros(tr.sum(), dtype=int), np.ones(tr.sum(), dtype=int)])
        X_va = np.vstack([Z_src[va], Z_tgt[va]])
        y_va = np.concatenate([np.zeros(va.sum(), dtype=int), np.ones(va.sum(), dtype=int)])

        mu = X_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
        clf = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
        clf.fit((X_tr - mu) / sd, y_tr)
        preds = clf.predict((X_va - mu) / sd)
        y_all_true.append(y_va)
        y_all_pred.append(preds)

    return float(balanced_accuracy_score(np.concatenate(y_all_true), np.concatenate(y_all_pred)))


def paired_block_bootstrap_contrast(
    Y_true: np.ndarray,
    Y_pred_A: np.ndarray,
    Y_pred_B: np.ndarray,
    block_ids: list[str],
    n_boot: int = 2000,
    seed_int: int = 20261206,
) -> dict:
    """Paired coordinate-block bootstrap 95% CI on Delta = Metric(A) - Metric(B) (negative = A better)."""
    uniq_blocks = sorted(set(block_ids))
    blk_to_idx = {b: [] for b in uniq_blocks}
    for i, b in enumerate(block_ids):
        blk_to_idx[b].append(i)
    idx_arrays = [np.array(blk_to_idx[b], dtype=int) for b in uniq_blocks]
    g = len(idx_arrays)

    sd_true = np.maximum(Y_true.std(axis=0, ddof=1), 1e-8)
    sq_A = (Y_pred_A - Y_true) ** 2
    sq_B = (Y_pred_B - Y_true) ** 2

    # Pre-aggregate block SSE and block sample counts for ultra-fast exact paired block bootstrap!
    blk_counts = np.array([len(arr) for arr in idx_arrays], dtype=np.float64)  # (G,)
    blk_sse_A = np.array([sq_A[arr].sum(axis=0) for arr in idx_arrays], dtype=np.float64)  # (G, 7)
    blk_sse_B = np.array([sq_B[arr].sum(axis=0) for arr in idx_arrays], dtype=np.float64)  # (G, 7)

    pt_rmse_A = np.sqrt(sq_A.mean(axis=0))
    pt_rmse_B = np.sqrt(sq_B.mean(axis=0))
    pt_delta_rmse = pt_rmse_A - pt_rmse_B
    pt_delta_macro = float(np.mean(pt_delta_rmse / sd_true))

    rng = np.random.RandomState(seed_int)
    draws = rng.randint(0, g, size=(n_boot, g))
    # Multinomial block weights per bootstrap replicate: shape (n_boot, G)
    weights = np.zeros((n_boot, g), dtype=np.float64)
    for r in range(n_boot):
        weights[r] = np.bincount(draws[r], minlength=g)

    tot_n = (weights @ blk_counts)[:, None]  # (n_boot, 1)
    boot_rmse_A = np.sqrt((weights @ blk_sse_A) / tot_n)  # (n_boot, 7)
    boot_rmse_B = np.sqrt((weights @ blk_sse_B) / tot_n)  # (n_boot, 7)
    boot_delta_rmse = boot_rmse_A - boot_rmse_B
    boot_delta_macro = np.mean(boot_delta_rmse / sd_true[None, :], axis=1)

    lo_rmse = np.quantile(boot_delta_rmse, 0.025, axis=0)
    hi_rmse = np.quantile(boot_delta_rmse, 0.975, axis=0)
    lo_macro, hi_macro = np.quantile(boot_delta_macro, [0.025, 0.975])

    per_target = {}
    for j, tkey in enumerate(TARGET_KEYS):
        per_target[tkey] = {
            "delta_rmsep": float(pt_delta_rmse[j]),
            "ci95_low": float(lo_rmse[j]),
            "ci95_high": float(hi_rmse[j]),
            "rmsep_A": float(pt_rmse_A[j]),
            "rmsep_B": float(pt_rmse_B[j]),
        }
    return {
        "delta_macro_nrmse": pt_delta_macro,
        "macro_ci95_low": float(lo_macro),
        "macro_ci95_high": float(hi_macro),
        "per_target": per_target,
    }


def evaluate_eval_table(ckpt: dict, df_eval: pd.DataFrame, eval_tag: str) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    X_src = df_eval[SRC_NIR_COLS].to_numpy(dtype=np.float64)
    X_tgt = df_eval[TGT_NIR_COLS].to_numpy(dtype=np.float64)
    blks = df_eval["block_id"].astype(str).tolist()

    views_src = compute_four_views(X_src)
    views_tgt = compute_four_views(X_tgt)

    chem = ckpt["chemometrics"]
    preds: dict[str, np.ndarray] = {}
    dom_probes: dict[str, float] = {}

    preds["M01_PLS1_raw"] = predict_linear_multi(X_tgt, chem["M01_PLS1_raw"])
    preds["M02_PLS2_raw"] = predict_linear_multi(X_tgt, chem["M02_PLS2_raw"])
    preds["M03_PLS1_bestview"] = predict_pls1_bestview(views_tgt, chem["M03_PLS1_bestview"])
    preds["M10_diPLS_U20"] = predict_linear_multi(X_tgt, chem["M10_diPLS_U20"])
    preds["M13_EPO_PLS1_P20"] = predict_linear_multi(X_tgt, chem["M13_EPO_PLS1_P20"])
    X_pds = apply_pds_transform(X_tgt, chem["M14_PDS_map"])
    preds["M14_PDS_PLS1_P20"] = predict_linear_multi(X_pds, chem["M01_PLS1_raw"])

    loaded_bundles = {}
    for arm_name, ser in ckpt["neural"].items():
        b = load_serialized_neural_bundle(ser)
        loaded_bundles[arm_name] = b
        y_tgt, z_tgt = predict_neural_bundle(views_tgt, b)
        preds[arm_name] = y_tgt
        if z_tgt is not None:
            _, z_src = predict_neural_bundle(views_src, b)
            dom_probes[arm_name] = compute_domain_probe_bal_acc(
                z_src, z_tgt, blks, f"{ckpt['cohort_id']}::s{ckpt['seed']}::{eval_tag}::{arm_name}"
            )

    preds["M16_RGMV_MIR_PairCal_P20"], _ = predict_pair_calibrated_bundle(
        views_tgt, loaded_bundles["M09_RGMV_MIR_Phys_CNN"], ckpt["pair_cal_M16"]
    )
    dom_probes["M16_RGMV_MIR_PairCal_P20"] = dom_probes["M09_RGMV_MIR_Phys_CNN"]

    base_m03_tgt = preds["M03_PLS1_bestview"]
    base_m09_tgt = preds["M09_RGMV_MIR_Phys_CNN"]
    for key, cal17 in ckpt["few_label_M17"].items():
        preds[f"M17_PLS1_SBC_{key}"] = apply_shrunk_sbc_multi(base_m03_tgt, cal17)
    for key, cal18 in ckpt["few_label_M18"].items():
        preds[f"M18_RGMV_MIR_SBC_{key}"] = apply_shrunk_sbc_multi(base_m09_tgt, cal18)

    return preds, dom_probes


def score_all(
    cohort_dir: Path,
    fit_dir: Path,
    score_dir: Path,
    n_boot: int = 2000,
) -> dict:
    t0 = time.time()
    cohort_dir = Path(cohort_dir)
    fit_dir = Path(fit_dir)
    score_dir = Path(score_dir)
    score_dir.mkdir(parents=True, exist_ok=True)

    lock = verify_pre_scoring_lock(cohort_dir, fit_dir)
    lock_sha = file_sha256(fit_dir / "pre_scoring_lock.json")

    prop_rows = []
    comp_rows = []
    contrast_records = []
    redundancy_records = []
    mir_teacher_records = []
    pred_rows = []

    contrast_pairs = [
        ("H1_RGMV_vs_NaiveMV", "M07_RGMV_CNN", "M06_NaiveMV_CNN"),
        ("H2_MIR_LUPI_vs_NoMIR", "M08_RGMV_MIR_CNN", "M07_RGMV_CNN"),
        ("H3_MTL_vs_STL_CNN", "M05_MTL_CNN", "M04_STL_CNN"),
        ("H4a_ProposedM09_vs_PLS1BestView", "M09_RGMV_MIR_Phys_CNN", "M03_PLS1_bestview"),
        ("H4b_ProposedM09_vs_PLS1Raw", "M09_RGMV_MIR_Phys_CNN", "M01_PLS1_raw"),
        ("H4c_PLS2_vs_PLS1Raw", "M02_PLS2_raw", "M01_PLS1_raw"),
        ("H5a_RSD_vs_CORAL_U20", "M12_RGMV_MIR_RSD_U20", "M11_RGMV_MIR_CORAL_U20"),
        ("H5b_RSD_vs_diPLS_U20", "M12_RGMV_MIR_RSD_U20", "M10_diPLS_U20"),
        ("H6a_PairCal_vs_WohlersBT_P20", "M16_RGMV_MIR_PairCal_P20", "M15_Wohlers_BT_P20"),
        ("H6b_PairCal_vs_PDS_P20", "M16_RGMV_MIR_PairCal_P20", "M14_PDS_PLS1_P20"),
        ("H6c_PairCal_vs_EPO_P20", "M16_RGMV_MIR_PairCal_P20", "M13_EPO_PLS1_P20"),
        ("H6d_L5_d101_Proposed_vs_PLS1SBC", "M18_RGMV_MIR_SBC_d101_L5", "M17_PLS1_SBC_d101_L5"),
        ("H6e_L10_d101_Proposed_vs_PLS1SBC", "M18_RGMV_MIR_SBC_d101_L10", "M17_PLS1_SBC_d101_L10"),
        ("H6f_L20_d101_Proposed_vs_PLS1SBC", "M18_RGMV_MIR_SBC_d101_L20", "M17_PLS1_SBC_d101_L20"),
    ]

    for cid, seed_map in lock["checkpoints"].items():
        for s_str in sorted(seed_map.keys(), key=int):
            seed = int(s_str)
            ckpt = pickle.loads((fit_dir / cid / f"seed_{seed}" / "fitted_models.pkl").read_bytes())
            redundancy_records.append({"cohort_id": cid, "seed": seed, **ckpt["redundancy"]})
            mir_teacher_records.append({"cohort_id": cid, "seed": seed, **ckpt["mir_teacher_meta"]})

            eval_sets = [("US_T", pd.read_csv(cohort_dir / cid / f"seed_{seed}" / "T.csv", low_memory=False))]
            non_us_path = cohort_dir / cid / "NonUS_T.csv"
            if non_us_path.exists():
                eval_sets.append(("NonUS_T", pd.read_csv(non_us_path, low_memory=False)))

            for eval_tag, df_eval in eval_sets:
                Y_true = df_eval[Y_COLS].to_numpy(dtype=np.float64)
                blks = df_eval["block_id"].astype(str).tolist()
                soils = df_eval["soil_id"].astype(str).tolist()
                preds, dom_probes = evaluate_eval_table(ckpt, df_eval, eval_tag)

                for arm_id, Y_pred in sorted(preds.items()):
                    per_p, comp = compute_property_metrics(Y_true, Y_pred, float(ckpt["tau_B"]))
                    for pr in per_p:
                        prop_rows.append(
                            {"cohort_id": cid, "eval_split": eval_tag, "seed": seed, "arm_id": arm_id, **pr}
                        )
                    comp_rows.append(
                        {
                            "cohort_id": cid,
                            "eval_split": eval_tag,
                            "seed": seed,
                            "arm_id": arm_id,
                            "domain_probe_bal_acc": dom_probes.get(arm_id, np.nan),
                            **comp,
                        }
                    )

                # Save full row-level predictions for core arms + d101 L arms so Codex can replay every cell
                keep_arms = [
                    a for a in sorted(preds.keys())
                    if (not a.startswith("M17_") and not a.startswith("M18_")) or "_d101_" in a
                ]
                for arm_id in keep_arms:
                    Yp = preds[arm_id]
                    for i in range(len(soils)):
                        row = {
                            "cohort_id": cid,
                            "eval_split": eval_tag,
                            "seed": seed,
                            "arm_id": arm_id,
                            "soil_id": soils[i],
                            "block_id": blks[i],
                        }
                        for j, tk in enumerate(TARGET_KEYS):
                            row[f"true_{tk}"] = float(Y_true[i, j])
                            row[f"pred_{tk}"] = float(Yp[i, j])
                        pred_rows.append(row)

                for cname, arm_a, arm_b in contrast_pairs:
                    b_seed = derive_int_seed(PROTOCOL_VERSION, "bootstrap", cid, eval_tag, seed, cname) % (2**31 - 1)
                    res_c = paired_block_bootstrap_contrast(
                        Y_true, preds[arm_a], preds[arm_b], blks, n_boot=n_boot, seed_int=b_seed
                    )
                    contrast_records.append(
                        {
                            "cohort_id": cid,
                            "eval_split": eval_tag,
                            "seed": seed,
                            "contrast_id": cname,
                            "arm_A": arm_a,
                            "arm_B": arm_b,
                            **res_c,
                        }
                    )

    prop_df = pd.DataFrame(prop_rows)
    comp_df = pd.DataFrame(comp_rows)
    pred_df = pd.DataFrame(pred_rows)

    p_prop = score_dir / "property_metrics.csv"
    p_comp = score_dir / "composite_and_diagnostics.csv"
    p_pred = score_dir / "predictions.csv.gz"
    p_cont = score_dir / "bootstrap_contrasts.json"
    p_red = score_dir / "source_redundancy_and_mir_diagnostics.json"

    prop_df.to_csv(p_prop, index=False)
    comp_df.to_csv(p_comp, index=False)
    pred_df.to_csv(p_pred, index=False, compression="gzip")
    write_json(p_cont, {"n_bootstrap": int(n_boot), "contrasts": contrast_records})
    write_json(p_red, {"redundancy": redundancy_records, "mir_teacher": mir_teacher_records})

    score_files = {
        p_prop.name: file_sha256(p_prop),
        p_comp.name: file_sha256(p_comp),
        p_pred.name: file_sha256(p_pred),
        p_cont.name: file_sha256(p_cont),
        p_red.name: file_sha256(p_red),
    }
    receipt = {
        "protocol_version": PROTOCOL_VERSION,
        "verified_pre_scoring_lock_sha256": lock_sha,
        "score_file_sha256": score_files,
        "n_property_metric_rows": int(len(prop_df)),
        "n_composite_rows": int(len(comp_df)),
        "n_prediction_rows": int(len(pred_df)),
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    receipt_sha = write_json(score_dir / "scoring_receipt.json", receipt)
    return {"scoring_receipt_sha256": receipt_sha, **receipt}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify lock and score Paper G models.")
    parser.add_argument("--cohort-dir", type=Path, default=PROJECT_ROOT / "outputs/cohorts_v1")
    parser.add_argument("--fit-dir", type=Path, default=PROJECT_ROOT / "outputs/fit_v1")
    parser.add_argument("--score-dir", type=Path, default=PROJECT_ROOT / "outputs/score_v1")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    res = score_all(args.cohort_dir, args.fit_dir, args.score_dir, n_boot=args.n_boot)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
