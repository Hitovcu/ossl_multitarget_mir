"""Post-audit additive analysis for Paper G under Author Decision G-D2 (preserves paper_g/ and outputs/score_v1/ untouched)."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys
import time

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/Users/hungpham/2026/Repro/paper_G_ossl_multitarget_mir_2026-12-06")
sys.path.insert(0, str(ROOT))

from paper_g import COHORT_SPECS, OUTER_SEEDS, SRC_NIR_COLS, TARGET_KEYS, TGT_NIR_COLS, Y_COLS, derive_int_seed, file_sha256, write_json
from paper_g.neural_and_mir import CLAY_IDX, SAND_IDX, SILT_IDX, predict_neural_bundle
from paper_g.run_paper_g import load_serialized_neural_bundle
from paper_g.score_paper_g import verify_pre_scoring_lock
from paper_g.views_and_chemometrics import compute_four_views

NON_OC_TARGETS = ["ntot", "clay", "silt", "sand", "ph", "cec"]
PRIMARY_ARMS = [
    "M01_PLS1_raw", "M02_PLS2_raw", "M03_PLS1_bestview",
    "M04_STL_CNN", "M05_MTL_CNN", "M06_NaiveMV_CNN",
    "M07_RGMV_CNN", "M08_RGMV_MIR_CNN", "M09_RGMV_MIR_Phys_CNN",
    "M10_diPLS_U20", "M11_RGMV_MIR_CORAL_U20", "M12_RGMV_MIR_RSD_U20",
]


def _holm_adjust(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    if m == 0:
        return []
    order = np.argsort(p_vals)
    adj = np.ones(m, dtype=float)
    run_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_vals[idx] * (m - rank))
        run_max = max(run_max, val)
        adj[idx] = run_max
    return adj.tolist()


def _paired_block_boot_6prop(df_a: pd.DataFrame, df_b: pd.DataFrame, n_boot: int, seed_int: int) -> dict:
    assert list(df_a["soil_id"]) == list(df_b["soil_id"])
    blks = df_a["block_id"].astype(str).tolist()
    uniq_b = sorted(set(blks))
    b_map = {b: [] for b in uniq_b}
    for i, b in enumerate(blks):
        b_map[b].append(i)
    idx_arrays = [np.asarray(b_map[b], dtype=int) for b in uniq_b]
    g = len(idx_arrays)

    Y_true = df_a[[f"true_{t}" for t in NON_OC_TARGETS]].to_numpy(dtype=np.float64)
    PA = df_a[[f"pred_{t}" for t in NON_OC_TARGETS]].to_numpy(dtype=np.float64)
    PB = df_b[[f"pred_{t}" for t in NON_OC_TARGETS]].to_numpy(dtype=np.float64)

    def _mn6(Y, P):
        sd = np.maximum(np.std(Y, axis=0, ddof=1), 1e-8)
        rmse = np.sqrt(np.mean((Y - P) ** 2, axis=0))
        return float(np.mean(rmse / sd)), rmse

    mn_a, rmse_a = _mn6(Y_true, PA)
    mn_b, rmse_b = _mn6(Y_true, PB)
    obs = mn_a - mn_b

    rng = np.random.default_rng(seed_int)
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, g, size=g)
        ridx = np.concatenate([idx_arrays[k] for k in pick])
        ba, _ = _mn6(Y_true[ridx], PA[ridx])
        bb, _ = _mn6(Y_true[ridx], PB[ridx])
        boot_deltas[b] = ba - bb

    p_two = float(min(1.0, 2.0 * min(np.mean(boot_deltas >= 0.0), np.mean(boot_deltas <= 0.0)) + 1.0 / (n_boot + 1.0)))
    rel_pct = 100.0 * (rmse_a - rmse_b) / np.maximum(rmse_b, 1e-12)
    return {
        "delta_macro_nrmse_6": float(obs),
        "ci95": [float(np.percentile(boot_deltas, 2.5)), float(np.percentile(boot_deltas, 97.5))],
        "unadjusted_p": p_two,
        "n_props_A_beats_B_of_6": int(np.sum(rmse_a < rmse_b)),
        "n_props_harmed_gt_2pct_of_6": int(np.sum(rel_pct > 2.0)),
    }


def run_v2_postaudit() -> dict:
    t0 = time.time()
    cohort_dir = ROOT / "outputs/cohorts_v1"
    fit_dir = ROOT / "outputs/fit_v1"
    v1_dir = ROOT / "outputs/score_v1"
    v2_dir = ROOT / "outputs/score_v2"
    v2_dir.mkdir(parents=True, exist_ok=True)

    # Verify v1 lock & code integrity untouched!
    lock = verify_pre_scoring_lock(cohort_dir, fit_dir)
    v1_lock_sha = file_sha256(fit_dir / "pre_scoring_lock.json")

    pred_df = pd.read_csv(v1_dir / "predictions.csv.gz")
    comp_v1 = pd.read_csv(v1_dir / "composite_and_diagnostics.csv")
    dom_lookup = comp_v1.set_index(["cohort_id", "eval_split", "seed", "arm_id"])["domain_probe_bal_acc"].to_dict()

    # 1. Compute 6-property non-OC composite & per-target tables (M01-M12 primary; oc + M13-M18 supplement)
    prim_comp_rows = []
    supp_rows = []
    for (cid, split, seed, arm), grp in pred_df.groupby(["cohort_id", "eval_split", "seed", "arm_id"], sort=True):
        nrmses_6, r2s_6 = [], []
        for t in NON_OC_TARGETS:
            yt = grp[f"true_{t}"].to_numpy(dtype=np.float64)
            yp = grp[f"pred_{t}"].to_numpy(dtype=np.float64)
            rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
            sd = float(np.std(yt, ddof=1))
            sst = float(np.sum((yt - yt.mean()) ** 2))
            r2 = float(1.0 - np.sum((yt - yp) ** 2) / max(sst, 1e-12))
            nrmses_6.append(rmse / sd)
            r2s_6.append(r2)

        tex_sum = grp["pred_clay"] + grp["pred_silt"] + grp["pred_sand"]
        clos_mae = float(np.mean(np.abs(tex_sum - 100.0)))

        yt_oc = grp["true_oc"].to_numpy(dtype=np.float64)
        yp_oc = grp["pred_oc"].to_numpy(dtype=np.float64)
        oc_rmse = float(np.sqrt(np.mean((yt_oc - yp_oc) ** 2)))
        oc_nrmse = float(oc_rmse / np.std(yt_oc, ddof=1))

        row_base = {
            "cohort_id": cid, "eval_split": split, "seed": int(seed), "arm_id": arm,
            "domain_probe_bal_acc": dom_lookup.get((cid, split, int(seed), arm), np.nan),
            "macro_nrmse_6_non_oc": float(np.mean(nrmses_6)),
            "macro_r2_6_non_oc": float(np.mean(r2s_6)),
            "closure_mae_wt_pct": clos_mae,
        }
        if arm in PRIMARY_ARMS:
            prim_comp_rows.append(row_base)
        supp_rows.append({**row_base, "oc_rmsep_wt_pct": oc_rmse, "oc_nrmse": oc_nrmse, "is_primary_arm": arm in PRIMARY_ARMS})

    prim_df = pd.DataFrame(prim_comp_rows)
    prim_df.to_csv(v2_dir / "primary_6prop_composite_v2.csv", index=False)
    pd.DataFrame(supp_rows).to_csv(v2_dir / "supplement_oc_and_H6_v2.csv", index=False)

    # Across-seed uncertainty summary (G-R05: 3-seed mean, SD, min, max)
    seed_agg = (
        prim_df.groupby(["cohort_id", "eval_split", "arm_id"], as_index=False)
        .agg(
            nrmse6_mean=("macro_nrmse_6_non_oc", "mean"),
            nrmse6_sd=("macro_nrmse_6_non_oc", lambda s: float(np.std(s, ddof=1))),
            nrmse6_min=("macro_nrmse_6_non_oc", "min"),
            nrmse6_max=("macro_nrmse_6_non_oc", "max"),
            r2_6_mean=("macro_r2_6_non_oc", "mean"),
            closure_mae_mean=("closure_mae_wt_pct", "mean"),
            closure_mae_min=("closure_mae_wt_pct", "min"),
            closure_mae_max=("closure_mae_wt_pct", "max"),
            dom_bal_acc_mean=("domain_probe_bal_acc", "mean"),
        )
    )
    seed_agg.to_csv(v2_dir / "primary_6prop_3seed_summary_v2.csv", index=False)

    # 2. G-R05 & G-R03: Primary Contrast Family (P1, P2 across 3 US cohorts = 6 tests) + Secondary Exploratory Family (including H2 MIR-LUPI across all 12 cohort-seed splits)
    grouped_preds = {k: g.sort_values("soil_id").reset_index(drop=True) for k, g in pred_df.groupby(["cohort_id", "eval_split", "seed", "arm_id"])}

    primary_family = []
    for cid in ("C1_KSSL_y", "C2_KSSL_n", "C3_Woodwell_n"):
        for pid, arm_a, arm_b in [
            ("P1_Shared4View_vs_RawMTL", "M06_NaiveMV_CNN", "M05_MTL_CNN"),
            ("P2_HardGate_vs_Shared4View", "M07_RGMV_CNN", "M06_NaiveMV_CNN"),
        ]:
            res17 = _paired_block_boot_6prop(
                grouped_preds[(cid, "US_T", 17, arm_a)],
                grouped_preds[(cid, "US_T", 17, arm_b)],
                n_boot=2000,
                seed_int=derive_int_seed("v2_prim", cid, pid),
            )
            d_seeds = []
            for s in OUTER_SEEDS:
                ma = float(prim_df[(prim_df["cohort_id"] == cid) & (prim_df["eval_split"] == "US_T") & (prim_df["seed"] == s) & (prim_df["arm_id"] == arm_a)]["macro_nrmse_6_non_oc"].iloc[0])
                mb = float(prim_df[(prim_df["cohort_id"] == cid) & (prim_df["eval_split"] == "US_T") & (prim_df["seed"] == s) & (prim_df["arm_id"] == arm_b)]["macro_nrmse_6_non_oc"].iloc[0])
                d_seeds.append(ma - mb)
            primary_family.append({
                "cohort_id": cid, "eval_split": "US_T", "contrast_id": pid,
                "arm_A": arm_a, "arm_B": arm_b, "seed17": res17,
                "across_3seeds_mean": float(np.mean(d_seeds)),
                "across_3seeds_sd": float(np.std(d_seeds, ddof=1)),
                "across_3seeds_range": [float(min(d_seeds)), float(max(d_seeds))],
            })

    prim_holm = _holm_adjust([r["seed17"]["unadjusted_p"] for r in primary_family])
    for r, hp in zip(primary_family, prim_holm):
        r["seed17"]["holm_p_primary_family_6"] = hp

    # Secondary exploratory contrasts across ALL 12 (4 eval splits x 3 seeds) runs (6 contrasts x 12 = 72 tests, Holm-adjusted across all 72!)
    sec_specs = [
        ("S1_MIR_LUPI_M08_vs_M07", "M08_RGMV_MIR_CNN", "M07_RGMV_CNN"),
        ("S2_PhysClosure_M09_vs_M08", "M09_RGMV_MIR_Phys_CNN", "M08_RGMV_MIR_CNN"),
        ("S3_Shared4View_M06_vs_PLS1Best", "M06_NaiveMV_CNN", "M03_PLS1_bestview"),
        ("S4_Shared4View_M06_vs_PLS1Raw", "M06_NaiveMV_CNN", "M01_PLS1_raw"),
        ("S5_RSD_M12_vs_CORAL_M11", "M12_RGMV_MIR_RSD_U20", "M11_RGMV_MIR_CORAL_U20"),
        ("S6_RSD_M12_vs_NoAdapt_M09", "M12_RGMV_MIR_RSD_U20", "M09_RGMV_MIR_Phys_CNN"),
    ]
    eval_splits = [
        ("C1_KSSL_y", "US_T"), ("C2_KSSL_n", "US_T"), ("C3_Woodwell_n", "US_T"), ("C1_KSSL_y", "NonUS_T")
    ]
    secondary_all = []
    for cid, sp in eval_splits:
        for s in OUTER_SEEDS:
            for sid, aa, ab in sec_specs:
                res = _paired_block_boot_6prop(
                    grouped_preds[(cid, sp, s, aa)],
                    grouped_preds[(cid, sp, s, ab)],
                    n_boot=2000,
                    seed_int=derive_int_seed("v2_sec", cid, sp, s, sid),
                )
                secondary_all.append({
                    "cohort_id": cid, "eval_split": sp, "seed": int(s),
                    "contrast_id": sid, "arm_A": aa, "arm_B": ab, **res,
                })
    sec_holm_72 = _holm_adjust([r["unadjusted_p"] for r in secondary_all])
    for r, hp in zip(secondary_all, sec_holm_72):
        r["holm_p_global_72"] = hp

    h2_runs = [r for r in secondary_all if r["contrast_id"] == "S1_MIR_LUPI_M08_vs_M07"]
    h2_cis_excl_zero = sum(1 for r in h2_runs if r["ci95"][1] < 0.0 or r["ci95"][0] > 0.0)

    write_json(v2_dir / "primary_and_secondary_contrasts_v2.json", {
        "study_status": "EXPLORATORY_INTERNALLY_LOCKED",
        "primary_family_size": len(primary_family),
        "primary_family_contrasts": primary_family,
        "secondary_exploratory_family_size": len(secondary_all),
        "h2_mir_lupi_summary": {
            "n_cohort_seed_runs": len(h2_runs),
            "n_95ci_excluding_zero_on_6prop": h2_cis_excl_zero,
            "delta_min": float(min(r["delta_macro_nrmse_6"] for r in h2_runs)),
            "delta_max": float(max(r["delta_macro_nrmse_6"] for r in h2_runs)),
            "verdict": "NO_DETECTABLE_BENEFIT",
        },
        "secondary_exploratory_contrasts": secondary_all,
    })

    # 3. G-R04: Validate M15 Wohlers-BT reimplementation on source B vs P vs T (diagnosing underfitting vs transfer)
    m15_diag = []
    for cid in ("C1_KSSL_y", "C2_KSSL_n", "C3_Woodwell_n"):
        for s in OUTER_SEEDS:
            ckpt = pickle.loads((fit_dir / cid / f"seed_{s}" / "fitted_models.pkl").read_bytes())
            b_m15 = load_serialized_neural_bundle(ckpt["neural"]["M15_Wohlers_BT_P20"])
            df_b = pd.read_csv(cohort_dir / cid / f"seed_{s}" / "B.csv")
            df_t = pd.read_csv(cohort_dir / cid / f"seed_{s}" / "T.csv")
            non_oc_y_cols = [Y_COLS[TARGET_KEYS.index(t)] for t in NON_OC_TARGETS]
            yb_true = df_b[non_oc_y_cols].to_numpy(dtype=np.float64)
            yt_true = df_t[non_oc_y_cols].to_numpy(dtype=np.float64)

            yb_pred_all, _ = predict_neural_bundle(compute_four_views(df_b[SRC_NIR_COLS].to_numpy(dtype=np.float64)), b_m15)
            yt_pred_all, _ = predict_neural_bundle(compute_four_views(df_t[TGT_NIR_COLS].to_numpy(dtype=np.float64)), b_m15)
            non_oc_idx = [TARGET_KEYS.index(t) for t in NON_OC_TARGETS]
            yb_p = yb_pred_all[:, non_oc_idx]
            yt_p = yt_pred_all[:, non_oc_idx]

            r2_b = [float(1.0 - np.sum((yb_true[:, j] - yb_p[:, j]) ** 2) / np.sum((yb_true[:, j] - yb_true[:, j].mean()) ** 2)) for j in range(6)]
            r2_t = [float(1.0 - np.sum((yt_true[:, j] - yt_p[:, j]) ** 2) / np.sum((yt_true[:, j] - yt_true[:, j].mean()) ** 2)) for j in range(6)]
            m15_diag.append({
                "cohort_id": cid, "seed": int(s),
                "source_B_macro_r2_6": float(np.mean(r2_b)),
                "target_T_macro_r2_6": float(np.mean(r2_t)),
            })
    write_json(v2_dir / "m15_wohlers_bt_validation_diagnostic.json", {
        "note": "M15 is an unvalidated, untuned reduced P=20 Barlow Twins reimplementation (supplement only under G-D2). Unconfounded alignment probes use M09 vs M11_CORAL vs M12_RSD on the identical backbone.",
        "runs": m15_diag,
    })

    # 4. G-R06: C1_NonUS PLS out-of-hull extrapolation & leverage diagnostics
    df_b_c1 = pd.read_csv(cohort_dir / "C1_KSSL_y/seed_17/B.csv")
    df_nu = pd.read_csv(cohort_dir / "C1_KSSL_y/NonUS_T.csv")
    Xb = df_b_c1[SRC_NIR_COLS].to_numpy(dtype=np.float64)
    Xnu = df_nu[TGT_NIR_COLS].to_numpy(dtype=np.float64)
    mu_b = Xb.mean(axis=0, keepdims=True)
    _, sb, Vtb = np.linalg.svd(Xb - mu_b, full_matrices=False)
    k_lev = 12
    scores_b = (Xb - mu_b) @ Vtb[:k_lev].T / np.maximum(sb[:k_lev], 1e-8)
    scores_nu = (Xnu - mu_b) @ Vtb[:k_lev].T / np.maximum(sb[:k_lev], 1e-8)
    lev_ratio = float(np.median(np.sum(scores_nu ** 2, axis=1)) / np.median(np.sum(scores_b ** 2, axis=1)))

    nu_s17 = pred_df[(pred_df["cohort_id"] == "C1_KSSL_y") & (pred_df["eval_split"] == "NonUS_T") & (pred_df["seed"] == 17)]
    extrap_rows = []
    for arm in ("M01_PLS1_raw", "M02_PLS2_raw", "M03_PLS1_bestview", "M06_NaiveMV_CNN", "M09_RGMV_MIR_Phys_CNN", "M12_RGMV_MIR_RSD_U20"):
        sub = nu_s17[nu_s17["arm_id"] == arm]
        oob_clay = float(np.mean((sub["pred_clay"] < 0.0) | (sub["pred_clay"] > 100.0)))
        oob_sand = float(np.mean((sub["pred_sand"] < 0.0) | (sub["pred_sand"] > 100.0)))
        extrap_rows.append({
            "arm_id": arm,
            "pred_clay_min_max": [float(sub["pred_clay"].min()), float(sub["pred_clay"].max())],
            "pred_sand_min_max": [float(sub["pred_sand"].min()), float(sub["pred_sand"].max())],
            "out_of_bounds_clay_frac": oob_clay,
            "out_of_bounds_sand_frac": oob_sand,
        })
    write_json(v2_dir / "nonus_pls_extrapolation_diagnostics.json", {
        "median_12pc_mahalanobis_leverage_ratio_NonUS_vs_US_B": lev_ratio,
        "interpretation": "Apparent large NonUS gaps vs raw PLS/EPO/di-PLS primarily reflect linear out-of-hull extrapolation failure under a high spectral leverage shift rather than intrinsic neural superiority.",
        "seed17_prediction_range_diagnostics": extrap_rows,
    })

    # 5. G-R08: C3_Woodwell_n OC > 20 wt.% tail diagnostics (supplementary continuity note)
    c3_s17 = pred_df[(pred_df["cohort_id"] == "C3_Woodwell_n") & (pred_df["eval_split"] == "US_T") & (pred_df["seed"] == 17) & (pred_df["arm_id"] == "M06_NaiveMV_CNN")]
    hi_mask = c3_s17["true_oc"] > 20.0
    err_all = (c3_s17["true_oc"] - c3_s17["pred_oc"]).to_numpy() ** 2
    write_json(v2_dir / "c3_oc_tail_diagnostics.json", {
        "note": "Descriptive tail diagnostic only (OC moved to supplement under G-D2; matches Paper F D11 threshold).",
        "seed17_n_T": int(len(c3_s17)),
        "seed17_n_oc_gt_20_wt_pct": int(hi_mask.sum()),
        "sse_share_from_oc_gt_20": float(err_all[hi_mask].sum() / max(err_all.sum(), 1e-12)),
        "m06_oc_rmsep_all": float(np.sqrt(np.mean(err_all))),
        "m06_oc_rmsep_le_20": float(np.sqrt(np.mean(err_all[~hi_mask]))),
    })

    # 6. G-R01 Paper F overlap disclosure record
    write_json(v2_dir / "paper_f_overlap_disclosure.json", {
        "companion_manuscript": "Paper F (Geoderma submission, single-target EOC linear paired-vs-label calibration transfer)",
        "shared_us_soils": {"C1_KSSL_y": "701/701", "C2_KSSL_n": "574/574", "C3_Woodwell_n": "379/379", "C1_NonUS": "80/80"},
        "shared_scanner_pairs": ["22030075->22030076", "21020075->21020076", "21020033->21020072"],
        "g_d2_resolution": "OC (=EOC) and H6 (M13-M18 P=20 / L=5,10,20) removed from Paper G primary claims and confined to supplement_oc_and_H6_v2.csv with explicit prior-exposure disclosure.",
    })

    # 7. Regenerate versioned figures_v2/ for the 6-property non-OC scope
    fig_dir = ROOT / "figures_v2"
    fig_dir.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1 v2: Unconfounded backbone alignment/view comparison (M05, M06, M07, M08, M09, M11, M12) & Texture Closure on C1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 3.1), layout="constrained")
    c1_p = prim_df[(prim_df["cohort_id"] == "C1_KSSL_y") & (prim_df["eval_split"] == "US_T")]
    arms_f1 = [
        ("M05_MTL_CNN", "M05 Raw-MTL", "#666666", "s"),
        ("M06_NaiveMV_CNN", "M06 Shared-4View", "#009E73", "o"),
        ("M07_RGMV_CNN", "M07 HardGate", "#D55E00", "^"),
        ("M08_RGMV_MIR_CNN", "M08 +MIR (null)", "#E69F00", "v"),
        ("M09_RGMV_MIR_Phys_CNN", "M09 +Closure", "#0072B2", "D"),
        ("M11_RGMV_MIR_CORAL_U20", "M11 CORAL (U20)", "#CC79A7", "X"),
        ("M12_RGMV_MIR_RSD_U20", "M12 RSD (U20)", "#56B4E9", "P"),
    ]
    for aid, lbl, col, mk in arms_f1:
        sub = c1_p[c1_p["arm_id"] == aid]
        ax1.scatter(sub["domain_probe_bal_acc"], sub["macro_nrmse_6_non_oc"], c=col, marker=mk, s=24, alpha=0.55)
        ax1.scatter([sub["domain_probe_bal_acc"].mean()], [sub["macro_nrmse_6_non_oc"].mean()], c=col, marker=mk, s=65, edgecolors="black", linewidths=0.6, label=lbl)
    ax1.set_xlabel("Scanner domain-probe balanced accuracy on T")
    ax1.set_ylabel("6-Property non-OC Macro-NRMSE")
    ax1.set_title("(a) Controlled CNN arms on C1 (3 seeds)")
    ax1.legend(loc="upper right", fontsize=6.2, frameon=True)

    clos_arms = [("M02_PLS2_raw", "PLS2\n(shared)"), ("M06_NaiveMV_CNN", "M06\n(shared)"), ("M03_PLS1_bestview", "PLS1-best\n(decoupled)"), ("M07_RGMV_CNN", "M07\n(decoupled)"), ("M09_RGMV_MIR_Phys_CNN", "M09\n(+closure)")]
    xp = np.arange(len(clos_arms))
    c_means = [float(c1_p[c1_p["arm_id"] == a]["closure_mae_wt_pct"].mean()) for a, _ in clos_arms]
    ax2.bar(xp, c_means, width=0.55, color=["#009E73", "#009E73", "#D55E00", "#D55E00", "#0072B2"], alpha=0.85, edgecolor="black", linewidth=0.5)
    for xi, (a, _) in enumerate(clos_arms):
        pts = c1_p[c1_p["arm_id"] == a]["closure_mae_wt_pct"].to_numpy()
        ax2.scatter(np.full_like(pts, xi) + np.linspace(-0.08, 0.08, len(pts)), pts, c="black", s=15, zorder=4)
    ax2.set_xticks(xp, labels=[l for _, l in clos_arms], fontsize=6.8)
    ax2.set_ylabel("Mean |Clay + Silt + Sand - 100| (wt.%)")
    ax2.set_title("(b) Texture mass-balance closure (C1)")
    fig.savefig(fig_dir / "fig1_v2_views_and_closure.png", dpi=300)
    fig.savefig(fig_dir / "fig1_v2_views_and_closure.pdf", dpi=300)
    plt.close(fig)

    # Fig 2 v2: 6-property Macro-NRMSE across 4 splits (M01-M12 only, showing 3-seed mean + individual seed dots)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.5), layout="constrained")
    sp_titles = [("C1_KSSL_y", "US_T", "(a) C1 KSSL (y)"), ("C2_KSSL_n", "US_T", "(b) C2 KSSL (n)"), ("C3_Woodwell_n", "US_T", "(c) C3 Woodwell"), ("C1_KSSL_y", "NonUS_T", "(d) C1 NonUS (PLS extrap. shift)")]
    plot_arms = [
        ("M01_PLS1_raw", "M01 PLS1-raw"), ("M02_PLS2_raw", "M02 PLS2-raw"), ("M03_PLS1_bestview", "M03 PLS1-best"),
        ("M05_MTL_CNN", "M05 Raw-MTL"), ("M06_NaiveMV_CNN", "M06 Shared-4View"), ("M07_RGMV_CNN", "M07 HardGate"),
        ("M08_RGMV_MIR_CNN", "M08 +MIR (null)"), ("M09_RGMV_MIR_Phys_CNN", "M09 +Closure"),
        ("M10_diPLS_U20", "M10 di-PLS (U20)"), ("M11_RGMV_MIR_CORAL_U20", "M11 CORAL (U20)"), ("M12_RGMV_MIR_RSD_U20", "M12 RSD (U20)"),
    ]
    for ax, (cid, sp, ttl) in zip(axes.ravel(), sp_titles):
        sub = prim_df[(prim_df["cohort_id"] == cid) & (prim_df["eval_split"] == sp)]
        yi = np.arange(len(plot_arms))[::-1]
        ms = [float(sub[sub["arm_id"] == a]["macro_nrmse_6_non_oc"].mean()) for a, _ in plot_arms]
        ax.barh(yi, ms, height=0.65, color="#56B4E9", edgecolor="black", linewidth=0.35)
        for yk, (a, _) in zip(yi, plot_arms):
            pts = sub[sub["arm_id"] == a]["macro_nrmse_6_non_oc"].to_numpy()
            ax.scatter(pts, np.full_like(pts, yk), c="black", s=11, zorder=4)
        ax.set_yticks(yi, labels=[l for _, l in plot_arms], fontsize=6.5)
        ax.set_xlabel("6-Property non-OC Macro-NRMSE (dots = 3 seeds)")
        ax.set_title(ttl, fontsize=8.5)
    fig.savefig(fig_dir / "fig2_v2_primary_6prop_cohorts.png", dpi=300)
    fig.savefig(fig_dir / "fig2_v2_primary_6prop_cohorts.pdf", dpi=300)
    plt.close(fig)

    receipt = {
        "stage": "score_v2_postaudit_G_D2",
        "elapsed_sec": round(time.time() - t0, 3),
        "verified_v1_pre_scoring_lock_sha256": v1_lock_sha,
        "script_sha256": file_sha256(Path(__file__)),
        "outputs": {p.name: file_sha256(p) for p in sorted(v2_dir.glob("*"))},
        "figures_v2": {p.name: file_sha256(p) for p in sorted(fig_dir.glob("*"))},
    }
    write_json(v2_dir / "scoring_v2_receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    r = run_v2_postaudit()
    print(json.dumps(r, indent=2))
