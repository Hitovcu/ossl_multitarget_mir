"""Execute novel-method-design Stage 1 (identifiability, headroom, error decomposition),
Stage 4 (planted-failure synthetic sanity: recovery + no-harm), and Stage 5 (Holm multiplicity & worst-case harm)
strictly on read-only locked Paper G cohorts and saved predictions (zero locked-artifact modification).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score

ROOT = Path("/Users/hungpham/2026/Repro/paper_G_ossl_multitarget_mir_2026-12-06")
sys.path.insert(0, str(ROOT))

from paper_g import (
    COHORT_SPECS,
    MIR_BANDS,
    OUTER_SEEDS,
    PROTOCOL_VERSION,
    SRC_NIR_COLS,
    TARGET_KEYS,
    TARGET_UNITS,
    TGT_NIR_COLS,
    Y_COLS,
    derive_int_seed,
    file_sha256,
    write_json,
)
from paper_g.neural_and_mir import (
    fit_privileged_mir_teacher_on_B,
    predict_neural_bundle,
    predict_pair_calibrated_bundle,
    fit_pair_prediction_calibration,
    adapt_unsupervised_neural_arm,
    train_source_neural_arm,
    train_wohlers_bt_p20,
)
from paper_g.score_paper_g import verify_pre_scoring_lock
from paper_g.views_and_chemometrics import (
    compute_four_views,
    compute_source_view_redundancy,
    deterministic_block_folds,
)


def compute_stage1_diagnostics(cohort_dir: Path, score_dir: Path) -> dict:
    """Stage 1: Identifiability probe (near-identical NIR pairs vs MIR), headroom, offset share & top-5 SSE share."""
    # 1. Identifiability probe on C1 seed 17 source B (cross-block pairs only!)
    b_df = pd.read_csv(cohort_dir / "C1_KSSL_y/seed_17/B.csv")
    b_mir = pd.read_csv(cohort_dir / "C1_KSSL_y/seed_17/B_mir.csv")
    mir_map = b_mir.set_index("soil_id")[MIR_BANDS]

    common_soils = [s for s in b_df["soil_id"] if s in mir_map.index]
    sub_b = b_df[b_df["soil_id"].isin(common_soils)].reset_index(drop=True)
    X_nir = sub_b[SRC_NIR_COLS].to_numpy(dtype=np.float64)
    X_mir = mir_map.loc[sub_b["soil_id"]].to_numpy(dtype=np.float64)
    Y = sub_b[Y_COLS].to_numpy(dtype=np.float64)
    blks = sub_b["block_id"].astype(str).to_numpy()

    # SNV-normalize NIR and MIR to test shape-based metamers (near-identical NIR spectra with different labels)
    nir_snv = (X_nir - X_nir.mean(axis=1, keepdims=True)) / np.maximum(X_nir.std(axis=1, keepdims=True), 1e-8)
    mir_snv = (X_mir - X_mir.mean(axis=1, keepdims=True)) / np.maximum(X_mir.std(axis=1, keepdims=True), 1e-8)

    d_nir = squareform(pdist(nir_snv, metric="euclidean")) / np.sqrt(nir_snv.shape[1])
    d_mir = squareform(pdist(mir_snv, metric="euclidean")) / np.sqrt(mir_snv.shape[1])

    diff_blk = blks[:, None] != blks[None, :]
    upper = np.triu(np.ones_like(d_nir, dtype=bool), k=1) & diff_blk
    nir_vals = d_nir[upper]
    q01_nir = float(np.quantile(nir_vals, 0.01))
    close_nir_mask = upper & (d_nir <= q01_nir)
    i_idx, j_idx = np.where(close_nir_mask)

    y_sd = Y.std(axis=0, ddof=1)
    identifiability_per_target = {}
    for k, tk in enumerate(TARGET_KEYS):
        abs_dy_close = np.abs(Y[i_idx, k] - Y[j_idx, k]) / y_sd[k]
        # Compare against pairs that are ALSO in the bottom 1% of MIR distance
        q01_mir = float(np.quantile(d_mir[upper], 0.01))
        ii_m, jj_m = np.where(upper & (d_mir <= q01_mir))
        abs_dy_mir_close = np.abs(Y[ii_m, k] - Y[jj_m, k]) / y_sd[k]
        identifiability_per_target[tk] = {
            "nir_top1pct_mean_norm_label_diff": float(np.mean(abs_dy_close)),
            "mir_top1pct_mean_norm_label_diff": float(np.mean(abs_dy_mir_close)),
            "mir_ambiguity_reduction_ratio": float(np.mean(abs_dy_mir_close) / max(np.mean(abs_dy_close), 1e-8)),
        }

    # 2. Headroom & error decomposition per cohort (across seeds 17, 29, 43)
    preds_df = pd.read_csv(score_dir / "predictions.csv.gz")
    cohort_decomp = {}
    for cid in COHORT_SPECS:
        # Target-domain in-domain 5-fold block-CV PLS1 oracle on B+L+P? Wait: strictly without T, compute
        # source in-domain B-OOF PLS1 RMSE and B-OOF MIR RMSE as reference ceilings, plus on T decompose M01_PLS1_raw error!
        b17 = pd.read_csv(cohort_dir / cid / "seed_17/B.csv")
        bm17 = pd.read_csv(cohort_dir / cid / "seed_17/B_mir.csv").set_index("soil_id")
        Xb = b17[SRC_NIR_COLS].to_numpy(dtype=np.float64)
        Yb = b17[Y_COLS].to_numpy(dtype=np.float64)
        folds_b = deterministic_block_folds(b17["block_id"].astype(str).tolist(), n_splits=5, seed_token=f"headroom::{cid}")

        in_dom_nir_rmse = {}
        in_dom_mir_rmse = {}
        mir_soils = [i for i, s in enumerate(b17["soil_id"]) if s in bm17.index]
        Xm = bm17.loc[b17["soil_id"].iloc[mir_soils], MIR_BANDS].to_numpy(dtype=np.float64)
        Ym = Yb[mir_soils]
        folds_m = deterministic_block_folds(b17["block_id"].iloc[mir_soils].astype(str).tolist(), n_splits=5, seed_token=f"headroom_m::{cid}")

        for j, tk in enumerate(TARGET_KEYS):
            oof_n = np.zeros(len(Yb))
            for f in range(5):
                va = folds_b == f
                pls = PLSRegression(n_components=10, scale=False).fit(Xb[~va], Yb[~va, j])
                oof_n[va] = pls.predict(Xb[va]).ravel()
            in_dom_nir_rmse[tk] = float(np.sqrt(np.mean((Yb[:, j] - oof_n) ** 2)))

            oof_m = np.zeros(len(Ym))
            Xm_snv = (Xm - Xm.mean(axis=1, keepdims=True)) / np.maximum(Xm.std(axis=1, keepdims=True), 1e-8)
            for f in range(5):
                va = folds_m == f
                mu = Xm_snv[~va].mean(axis=0, keepdims=True)
                sd = np.maximum(Xm_snv[~va].std(axis=0, keepdims=True), 1e-8)
                pls = PLSRegression(n_components=16, scale=False).fit((Xm_snv[~va] - mu) / sd, Ym[~va, j])
                oof_m[va] = pls.predict((Xm_snv[va] - mu) / sd).ravel()
            in_dom_mir_rmse[tk] = float(np.sqrt(np.mean((Ym[:, j] - oof_m) ** 2)))

        # Error decomposition on held-out US_T seed 17 for M01_PLS1_raw (offset share + top-5 SSE share)
        t17 = pd.read_csv(cohort_dir / cid / "seed_17/T.csv")
        sub_p = preds_df[
            (preds_df["cohort_id"] == cid)
            & (preds_df["eval_split"] == "US_T")
            & (preds_df["seed"] == 17)
            & (preds_df["arm_id"] == "M01_PLS1_raw")
        ].sort_values("soil_id")
        t17_sorted = t17.sort_values("soil_id")
        # Scanner prediction difference on T using M01_PLS1_raw coefs? We also have residual e = pred_tgt - true:
        # bias_share_of_mse = mean(e)^2 / mean(e^2), and top5_sse_share = sum(top5 e^2) / sum(e^2)
        err_decomp = {}
        for tk in TARGET_KEYS:
            e = (sub_p[f"pred_{tk}"].to_numpy() - sub_p[f"true_{tk}"].to_numpy())
            sq = e ** 2
            mse = float(np.mean(sq))
            bias_sq = float(np.mean(e) ** 2)
            top5_share = float(np.sum(np.sort(sq)[-5:]) / max(np.sum(sq), 1e-12))
            err_decomp[tk] = {
                "m01_t_rmsep": float(np.sqrt(mse)),
                "source_indomain_nir_oof_rmse": in_dom_nir_rmse[tk],
                "source_indomain_mir_oof_rmse": in_dom_mir_rmse[tk],
                "mir_headroom_over_m01_rmsep": float(np.sqrt(mse) - in_dom_mir_rmse[tk]),
                "prediction_bias_share_of_mse": float(bias_sq / max(mse, 1e-12)),
                "top5_soil_sse_share": top5_share,
            }
        cohort_decomp[cid] = err_decomp

    return {
        "identifiability_probe_C1_B_s17": {
            "n_b_mir_soils": int(len(sub_b)),
            "n_cross_block_close_nir_pairs_top1pct": int(len(i_idx)),
            "per_target": identifiability_per_target,
        },
        "headroom_and_error_decomposition_s17": cohort_decomp,
    }


def run_stage4_planted_failure_sanity() -> dict:
    """Stage 4 (novel-method-design): Synthetic sanity checks for planted failures + no-harm checks."""
    rng = np.random.RandomState(20261206)
    n_b, n_p, n_t = 240, 24, 80
    n_tot = n_b + n_p + n_t
    blks = [f"syn_blk_{i // 2}" for i in range(n_tot)]  # 2 samples per block

    # Latent chemical factors c1..c4; c1 (OC-like) couples to baseline albedo AND narrow band,
    # c2 & c3 overlap heavily in NIR overtones but are orthogonal in MIR!
    w_nir = np.linspace(-1.0, 1.0, 601)
    w_mir = np.linspace(-1.0, 1.0, 1701)

    C_lat = rng.randn(n_tot, 4)
    nuis_scatter = rng.uniform(0.85, 1.15, size=(n_tot, 1))

    # Overlapping peaks in NIR for c2 and c3 (separated by only 0.03 in [-1, 1])
    peak_c2 = np.exp(-35.0 * (w_nir - 0.10) ** 2)
    peak_c3 = np.exp(-35.0 * (w_nir - 0.13) ** 2)
    peak_c1 = np.exp(-25.0 * (w_nir + 0.35) ** 2)
    peak_c4 = np.sin(4.0 * np.pi * w_nir)

    X_src = (
        0.35
        - 0.035 * C_lat[:, 0:1]  # baseline albedo carries real c1 information!
        + nuis_scatter * (
            0.035 * C_lat[:, 0:1] * peak_c1[None, :]
            + 0.030 * C_lat[:, 1:2] * peak_c2[None, :]
            + 0.030 * C_lat[:, 2:3] * peak_c3[None, :]
            + 0.025 * C_lat[:, 3:4] * peak_c4[None, :]
        )
        + rng.normal(0.0, 0.004, size=(n_tot, 601))
    )
    # Planted scanner shift: additive offset + wavelength-linear tilt
    X_tgt = X_src + 0.045 + 0.020 * w_nir[None, :] + rng.normal(0.0, 0.002, size=(n_tot, 601))

    # Clean orthogonal MIR fundamentals for c1..c4
    X_mir_informative = (
        0.6
        + 0.25 * C_lat[:, 0:1] * np.exp(-60.0 * (w_mir + 0.6) ** 2)[None, :]
        + 0.25 * C_lat[:, 1:2] * np.exp(-60.0 * (w_mir + 0.2) ** 2)[None, :]
        + 0.25 * C_lat[:, 2:3] * np.exp(-60.0 * (w_mir - 0.2) ** 2)[None, :]
        + 0.25 * C_lat[:, 3:4] * np.exp(-60.0 * (w_mir - 0.6) ** 2)[None, :]
        + rng.normal(0.0, 0.008, size=(n_tot, 1701))
    )
    # Pure uninformative noise MIR for Stage 4 no-harm check!
    X_mir_pure_noise = rng.normal(0.6, 0.1, size=(n_tot, 1701))

    # 7 synthetic targets matching Paper G structure (including clay+silt+sand = 100 +- 0.2)
    clay = np.clip(28.0 + 9.0 * C_lat[:, 1], 3.0, 65.0)
    silt = np.clip(36.0 + 9.0 * C_lat[:, 2], 5.0, 65.0)
    sand = 100.0 - clay - silt + rng.normal(0.0, 0.15, size=n_tot)
    oc = np.clip(3.0 + 1.2 * C_lat[:, 0], 0.2, 9.5)
    ntot = np.clip(0.22 + 0.08 * C_lat[:, 0] + 0.01 * rng.randn(n_tot), 0.01, 0.9)
    ph = np.clip(6.1 + 0.7 * C_lat[:, 3], 4.0, 8.8)
    cec = np.clip(16.0 + 3.5 * C_lat[:, 1] + 2.5 * C_lat[:, 0], 2.0, 48.0)
    Y = np.column_stack([oc, ntot, clay, silt, sand, ph, cec])

    idx_B = slice(0, n_b)
    idx_P = slice(n_b, n_b + n_p)
    idx_T = slice(n_b + n_p, n_tot)
    soils_B = [f"s_{i}" for i in range(n_b)]
    blks_B = blks[idx_B]
    blks_P = blks[idx_P]

    views_B = compute_four_views(X_src[idx_B])
    views_Ps = compute_four_views(X_src[idx_P])
    views_Pt = compute_four_views(X_tgt[idx_P])
    views_Ts = compute_four_views(X_src[idx_T])
    views_Tt = compute_four_views(X_tgt[idx_T])

    red = compute_source_view_redundancy(views_B, Y[idx_B], blks_B, "syn")
    mir_info = fit_privileged_mir_teacher_on_B(soils_B, Y[idx_B], blks_B, soils_B, X_mir_informative[idx_B], "syn_info")
    mir_noise = fit_privileged_mir_teacher_on_B(soils_B, Y[idx_B], blks_B, soils_B, X_mir_pure_noise[idx_B], "syn_noise")

    b_no_mir = train_source_neural_arm("syn_M07", views_B, Y[idx_B], blks_B, red, None, "syn", use_rg_mv=True, epochs=50)
    b_info_mir = train_source_neural_arm("syn_M08_info", views_B, Y[idx_B], blks_B, red, mir_info, "syn", use_rg_mv=True, use_mir=True, epochs=50)
    b_noise_mir = train_source_neural_arm("syn_M08_noise", views_B, Y[idx_B], blks_B, red, mir_noise, "syn", use_rg_mv=True, use_mir=True, epochs=50)
    b_phys = train_source_neural_arm("syn_M09_phys", views_B, Y[idx_B], blks_B, red, mir_info, "syn", use_rg_mv=True, use_mir=True, use_phys_closure=True, epochs=50)
    b_bt = train_wohlers_bt_p20(views_B, Y[idx_B], blks_B, views_Ps, views_Pt, "syn", epochs=50)
    cal_m16 = fit_pair_prediction_calibration(b_phys, views_Ps, views_Pt, blks_P, Y[idx_B].mean(axis=0))

    # Planted target label-scale shift on U_shift (std doubled) to test RSD vs CORAL scale preservation
    idx_P_high_var = np.argsort(np.abs(C_lat[:, 0]))[-n_p:]
    views_U_shift = compute_four_views(X_tgt[idx_P_high_var])
    b_coral = adapt_unsupervised_neural_arm(b_phys, views_B, Y[idx_B], blks_B, views_U_shift, mir_info, "coral", "syn", epochs=25)
    b_rsd = adapt_unsupervised_neural_arm(b_phys, views_B, Y[idx_B], blks_B, views_U_shift, mir_info, "rsd", "syn", epochs=25)

    sd_T = Y[idx_T].std(axis=0, ddof=1)

    def _eval(bundle, cal=None):
        if cal is not None:
            yp, zt = predict_pair_calibrated_bundle(views_Tt, bundle, cal)
        else:
            yp, zt = predict_neural_bundle(views_Tt, bundle)
        _, zs = predict_neural_bundle(views_Ts, bundle)
        nrmse = float(np.mean(np.sqrt(np.mean((yp - Y[idx_T]) ** 2, axis=0)) / sd_T))
        clos = float(np.mean(np.abs(yp[:, 2] + yp[:, 3] + yp[:, 4] - 100.0)))
        X_pr = np.vstack([zs, zt])
        y_pr = np.concatenate([np.zeros(len(zs), dtype=int), np.ones(len(zt), dtype=int)])
        clf = LogisticRegression(max_iter=300).fit(X_pr, y_pr)
        dom_acc = float(balanced_accuracy_score(y_pr, clf.predict(X_pr)))
        return {"macro_nrmse": nrmse, "closure_mae_wt_pct": clos, "domain_bal_acc": dom_acc}

    r_nomir = _eval(b_no_mir)
    r_infomir = _eval(b_info_mir)
    r_noisemir = _eval(b_noise_mir)
    r_phys = _eval(b_phys)
    r_bt = _eval(b_bt)
    r_m16 = _eval(b_phys, cal=cal_m16)
    r_coral = _eval(b_coral)
    r_rsd = _eval(b_rsd)

    return {
        "note": "Stage 4 synthetic sanity benchmark ONLY (never pooled with real OSSL observations).",
        "planted_test_1_mir_lupi_recovery_and_no_harm": {
            "no_mir_macro_nrmse": r_nomir["macro_nrmse"],
            "informative_mir_macro_nrmse": r_infomir["macro_nrmse"],
            "noise_mir_macro_nrmse": r_noisemir["macro_nrmse"],
            "informative_mir_improves_over_no_mir": bool(r_infomir["macro_nrmse"] < r_nomir["macro_nrmse"]),
            "noise_mir_degradation_within_5pct_tolerance": bool(r_noisemir["macro_nrmse"] <= 1.05 * r_nomir["macro_nrmse"]),
        },
        "planted_test_2_closure_constraint_reduction": {
            "without_closure_mae_wt_pct": r_infomir["closure_mae_wt_pct"],
            "with_closure_mae_wt_pct": r_phys["closure_mae_wt_pct"],
            "closure_error_reduced": bool(r_phys["closure_mae_wt_pct"] < r_infomir["closure_mae_wt_pct"]),
        },
        "planted_test_3_aligned_but_wrong_bt_vs_paircal": {
            "wohlers_bt_domain_bal_acc": r_bt["domain_bal_acc"],
            "wohlers_bt_macro_nrmse": r_bt["macro_nrmse"],
            "paircal_m16_macro_nrmse": r_m16["macro_nrmse"],
            "paircal_beats_bt": bool(r_m16["macro_nrmse"] < r_bt["macro_nrmse"]),
        },
        "planted_test_4_scale_shift_rsd_vs_coral": {
            "coral_macro_nrmse": r_coral["macro_nrmse"],
            "rsd_macro_nrmse": r_rsd["macro_nrmse"],
            "rsd_beats_or_matches_coral_under_variance_shift": bool(r_rsd["macro_nrmse"] <= r_coral["macro_nrmse"] + 0.01),
        },
    }


def compute_stage5_holm_and_harms(score_dir: Path) -> dict:
    """Compute Holm step-down adjusted p-values (normal-bootstrap SE) and worst-case per-property harm."""
    cont = json.loads((score_dir / "bootstrap_contrasts.json").read_text())["contrasts"]
    out_by_split = {}
    for cid, split in [("C1_KSSL_y", "US_T"), ("C2_KSSL_n", "US_T"), ("C3_Woodwell_n", "US_T"), ("C1_KSSL_y", "NonUS_T")]:
        sub = [c for c in cont if c["cohort_id"] == cid and c["eval_split"] == split and c["seed"] == 17]
        raw_p = []
        rows = []
        for c in sub:
            se = max((c["macro_ci95_high"] - c["macro_ci95_low"]) / (2.0 * 1.959964), 1e-8)
            z = c["delta_macro_nrmse"] / se
            pval = float(2.0 * norm.sf(abs(z)))
            raw_p.append(pval)
            # Worst-case per-property relative % degradation: (rmsep_A - rmsep_B) / rmsep_B * 100
            rel_changes = {
                tk: 100.0 * c["per_target"][tk]["delta_rmsep"] / max(c["per_target"][tk]["rmsep_B"], 1e-8)
                for tk in TARGET_KEYS
            }
            worst_tk = max(rel_changes, key=lambda k: rel_changes[k])
            best_tk = min(rel_changes, key=lambda k: rel_changes[k])
            n_harm_gt_2pct = sum(1 for v in rel_changes.values() if v > 2.0)
            rows.append(
                {
                    "contrast_id": c["contrast_id"],
                    "delta_macro_nrmse": c["delta_macro_nrmse"],
                    "ci95": [c["macro_ci95_low"], c["macro_ci95_high"]],
                    "unadjusted_p": pval,
                    "n_targets_improved": sum(1 for v in rel_changes.values() if v < 0.0),
                    "n_targets_harmed_gt_2pct": n_harm_gt_2pct,
                    "best_target_rel_pct": {"target": best_tk, "rel_pct": round(rel_changes[best_tk], 2)},
                    "worst_target_rel_pct": {"target": worst_tk, "rel_pct": round(rel_changes[worst_tk], 2)},
                }
            )
        # Holm-Bonferroni step-down across all 14 contrasts within each cohort split
        m = len(rows)
        order = np.argsort(raw_p)
        holm_p = [0.0] * m
        running_max = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, raw_p[idx] * (m - rank))
            running_max = max(running_max, adj)
            holm_p[idx] = running_max
        for idx, hp in enumerate(holm_p):
            rows[idx]["holm_adjusted_p"] = round(float(hp), 6)
        out_by_split[f"{cid}__{split}"] = rows
    return out_by_split


def main() -> None:
    cohort_dir = ROOT / "outputs/cohorts_v1"
    fit_dir = ROOT / "outputs/fit_v1"
    score_dir = ROOT / "outputs/score_v1"
    out_dir = ROOT / "outputs/nmd_diagnostics_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Confirm zero drift on locked fit & score artifacts first
    verify_pre_scoring_lock(cohort_dir, fit_dir)

    s1 = compute_stage1_diagnostics(cohort_dir, score_dir)
    s4 = run_stage4_planted_failure_sanity()
    s5 = compute_stage5_holm_and_harms(score_dir)

    p1 = out_dir / "stage1_identifiability_and_headroom.json"
    p4 = out_dir / "stage4_synthetic_sanity.json"
    p5 = out_dir / "stage5_holm_and_harm_summary.json"
    s1_sha = write_json(p1, s1)
    s4_sha = write_json(p4, s4)
    s5_sha = write_json(p5, s5)

    summary = {
        "stage1_sha256": s1_sha,
        "stage4_sha256": s4_sha,
        "stage5_sha256": s5_sha,
        "stage4_checks": s4,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
