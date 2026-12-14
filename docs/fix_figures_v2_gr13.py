from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/Users/hungpham/2026/Repro/paper_G_ossl_multitarget_mir_2026-12-06")
SCORE_V2 = ROOT / "outputs" / "score_v2"
FIG_V2 = ROOT / "figures_v2"


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rebuild_figures_v2() -> dict[str, str]:
    FIG_V2.mkdir(parents=True, exist_ok=True)
    prim_df = pd.read_csv(SCORE_V2 / "primary_6prop_composite_v2.csv")

    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Fig 1 v2 (G-R13 fix): move Panel (a) legend to empty lower-left region so no M07/M08/seed markers are obscured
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
        ax1.scatter(
            [sub["domain_probe_bal_acc"].mean()],
            [sub["macro_nrmse_6_non_oc"].mean()],
            c=col,
            marker=mk,
            s=65,
            edgecolors="black",
            linewidths=0.6,
            label=lbl,
        )
    ax1.set_xlim(0.515, 0.875)
    ax1.set_ylim(0.608, 0.848)
    ax1.set_xlabel("Scanner domain-probe balanced accuracy on T")
    ax1.set_ylabel("6-Property non-OC Macro-NRMSE")
    ax1.set_title("(a) Controlled CNN arms on C1 (3 seeds)")
    ax1.legend(loc="lower left", fontsize=6.0, frameon=True, framealpha=0.92, handletextpad=0.4, borderpad=0.35)

    clos_arms = [
        ("M02_PLS2_raw", "PLS2\n(shared)"),
        ("M06_NaiveMV_CNN", "M06\n(shared)"),
        ("M03_PLS1_bestview", "PLS1-best\n(decoupled)"),
        ("M07_RGMV_CNN", "M07\n(decoupled)"),
        ("M09_RGMV_MIR_Phys_CNN", "M09\n(+closure)"),
    ]
    xp = np.arange(len(clos_arms))
    c_means = [float(c1_p[c1_p["arm_id"] == a]["closure_mae_wt_pct"].mean()) for a, _ in clos_arms]
    ax2.bar(xp, c_means, width=0.55, color=["#009E73", "#009E73", "#D55E00", "#D55E00", "#0072B2"], alpha=0.85, edgecolor="black", linewidth=0.5)
    for xi, (a, _) in enumerate(clos_arms):
        pts = c1_p[c1_p["arm_id"] == a]["closure_mae_wt_pct"].to_numpy()
        ax2.scatter(np.full_like(pts, xi) + np.linspace(-0.08, 0.08, len(pts)), pts, c="black", s=15, zorder=4)
    ax2.set_xticks(xp, labels=[l for _, l in clos_arms], fontsize=6.8)
    ax2.set_ylabel("Mean |Clay + Silt + Sand - 100| (wt.%)")
    ax2.set_title("(b) Texture mass-balance closure (C1)")
    fig.savefig(FIG_V2 / "fig1_v2_views_and_closure.png", dpi=300)
    fig.savefig(FIG_V2 / "fig1_v2_views_and_closure.pdf", dpi=300)
    plt.close(fig)

    # Fig 2 v2 (G-R13 fix): prevent right-edge x-label truncation while keeping exact 2220x1350 aspect
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.5), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.10, h_pad=0.06, hspace=0.04, wspace=0.04)
    sp_titles = [
        ("C1_KSSL_y", "US_T", "(a) C1 KSSL (y)"),
        ("C2_KSSL_n", "US_T", "(b) C2 KSSL (n)"),
        ("C3_Woodwell_n", "US_T", "(c) C3 Woodwell"),
        ("C1_KSSL_y", "NonUS_T", "(d) C1 NonUS (PLS extrap. shift)"),
    ]
    plot_arms = [
        ("M01_PLS1_raw", "M01 PLS1-raw"),
        ("M02_PLS2_raw", "M02 PLS2-raw"),
        ("M03_PLS1_bestview", "M03 PLS1-best"),
        ("M05_MTL_CNN", "M05 Raw-MTL"),
        ("M06_NaiveMV_CNN", "M06 Shared-4View"),
        ("M07_RGMV_CNN", "M07 HardGate"),
        ("M08_RGMV_MIR_CNN", "M08 +MIR (null)"),
        ("M09_RGMV_MIR_Phys_CNN", "M09 +Closure"),
        ("M10_diPLS_U20", "M10 di-PLS (U20)"),
        ("M11_RGMV_MIR_CORAL_U20", "M11 CORAL (U20)"),
        ("M12_RGMV_MIR_RSD_U20", "M12 RSD (U20)"),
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
        ax.set_xlabel("6-Prop non-OC Macro-NRMSE (3 seeds)", fontsize=8.0)
        ax.set_title(ttl, fontsize=8.5)
    fig.savefig(FIG_V2 / "fig2_v2_primary_6prop_cohorts.png", dpi=300)
    fig.savefig(FIG_V2 / "fig2_v2_primary_6prop_cohorts.pdf", dpi=300)
    plt.close(fig)

    return {p.name: file_sha256(p) for p in sorted(FIG_V2.glob("*"))}


if __name__ == "__main__":
    hashes = rebuild_figures_v2()
    print(json.dumps(hashes, indent=2))
