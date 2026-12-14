"""Assemble Supporting Information S1 (.xlsx) and S2 (.docx + .xlsx, Tables S2.1-S2.6) for Paper G (G-R17).

Reads strictly from the seven verified sources listed in manuscript/SUPPORTING_INFORMATION_MAP.md.
Leaves locked paper_g/*.py, outputs/score_v1/, and outputs/score_v2/ untouched.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).resolve().parent.parent
SCORE_V2 = ROOT / "outputs" / "score_v2"
NMD_V1 = ROOT / "outputs" / "nmd_diagnostics_v1"
MS = ROOT / "manuscript"


def _add_df_table(
    doc: Document,
    title: str,
    caption: str,
    df: pd.DataFrame,
    col_fmts: dict[str, str] | None = None,
) -> None:
    doc.add_heading(title, level=2)
    doc.add_paragraph(caption)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    col_names = [str(c) for c in df.columns]
    for j, col in enumerate(col_names):
        cell = t.rows[0].cells[j]
        cell.text = col
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(8.5)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for j, val in enumerate(row):
            fmt = col_fmts.get(col_names[j]) if col_fmts else None
            if isinstance(val, float):
                if fmt:
                    cells[j].text = format(val, fmt)
                else:
                    cells[j].text = f"{val:.4f}" if abs(val) < 100 else f"{val:.2f}"
            else:
                cells[j].text = str(val)
            for p in cells[j].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8.0)


def build_supporting_info() -> dict[str, Path]:
    # --- Supporting Information S1 (.xlsx) ---
    s1_csv = pd.read_csv(SCORE_V2 / "supplement_oc_and_H6_v2.csv")
    s1_readme = pd.DataFrame([
        ("Title", "Supporting Information S1: Supplementary Organic-Carbon Results and Paired-Standard / Few-Label Arms (M13–M18)"),
        ("Target Journal", "European Journal of Soil Science (Wiley)"),
        ("Prior-Exposure Disclosure", "All US soils (C1: 701/701, C2: 574/574, C3: 379/379), non-US stress-test soils (80/80), and scanner pairs (22030075->22030076, 21020075->21020076, 21020033->21020072) also appear in the companion single-target organic-carbon study (Pham & Nguyen, submitted)."),
        ("Scope Separation", "Organic carbon (OC) and all paired-standard (EPO, PDS, M15 Barlow Twins) and few-label (L=5, 10, 20) arms M13–M18 are confined strictly to this supplement so primary manuscript claims cover only the six non-OC properties (total N, clay, silt, sand, pH, CEC) and unlabelled/source-only arms M01–M12."),
        ("Rows in S1_OC_and_M13_M18", str(len(s1_csv))),
    ], columns=["Field", "Description"])

    s1_xlsx = MS / "Paper_G_Supporting_Information_S1.xlsx"
    with pd.ExcelWriter(s1_xlsx, engine="openpyxl") as xw:
        s1_readme.to_excel(xw, sheet_name="Prior_Exposure_and_Scope", index=False)
        s1_csv.to_excel(xw, sheet_name="S1_OC_and_M13_M18", index=False)

    # --- Supporting Information S2 (Tables S2.1 - S2.6) ---
    # Table S2.1: Overlap with companion study
    d21 = json.loads((SCORE_V2 / "paper_f_overlap_disclosure.json").read_text())
    pair_map = {
        "C1_KSSL_y": "22030075 -> 22030076",
        "C2_KSSL_n": "21020075 -> 21020076",
        "C3_Woodwell_n": "21020033 -> 21020072",
        "C1_NonUS": "22030075 -> 22030076 (eval only)",
    }
    df_s21 = pd.DataFrame([
        {
            "Cohort": cid,
            "Shared_Soils_with_Companion": cnt,
            "Shared_Scanner_Pair": pair_map.get(cid, ""),
            "Primary_Inclusion_in_Paper_G": "6 non-OC properties (M01-M12); OC & M13-M18 in S1 only",
        }
        for cid, cnt in d21["shared_us_soils"].items()
    ])

    # Table S2.2: M15 Barlow Twins re-implementation diagnostic
    d22 = json.loads((SCORE_V2 / "m15_wohlers_bt_validation_diagnostic.json").read_text())
    df_s22 = pd.DataFrame(d22["runs"]).rename(columns={
        "cohort_id": "Cohort",
        "seed": "Seed",
        "source_B_macro_r2_6": "Source_B_Macro_R2_6prop",
        "target_T_macro_r2_6": "Target_T_Macro_R2_6prop",
    })

    # Table S2.3: C3 seed-17 OC tail diagnostic
    d23 = json.loads((SCORE_V2 / "c3_oc_tail_diagnostics.json").read_text())
    df_s23 = pd.DataFrame([
        ("Seed-17 C3 test set size (n_T)", d23["seed17_n_T"]),
        ("Soils with OC > 20 wt.%", d23["seed17_n_oc_gt_20_wt_pct"]),
        ("M06 OC RMSEP (all soils, wt.%)", round(float(d23["m06_oc_rmsep_all"]), 4)),
        ("M06 OC RMSEP (soils <= 20 wt.%, wt.%)", round(float(d23["m06_oc_rmsep_le_20"]), 4)),
        ("Share of M06 OC SSE from OC > 20 wt.%", round(float(d23["sse_share_from_oc_gt_20"]), 4)),
    ], columns=["Diagnostic_Metric", "Value"])

    # Table S2.4: Non-US PLS extrapolation diagnostic
    d24 = json.loads((SCORE_V2 / "nonus_pls_extrapolation_diagnostics.json").read_text())
    rows_s24 = []
    for r in d24["seed17_prediction_range_diagnostics"]:
        rows_s24.append({
            "Arm": r["arm_id"],
            "Clay_OOB_Frac": round(float(r["out_of_bounds_clay_frac"]), 4),
            "Clay_Min_wt_pct": round(float(r["pred_clay_min_max"][0]), 2),
            "Clay_Max_wt_pct": round(float(r["pred_clay_min_max"][1]), 2),
            "Sand_OOB_Frac": round(float(r["out_of_bounds_sand_frac"]), 4),
            "Sand_Min_wt_pct": round(float(r["pred_sand_min_max"][0]), 2),
            "Sand_Max_wt_pct": round(float(r["pred_sand_min_max"][1]), 2),
        })
    df_s24 = pd.DataFrame(rows_s24)

    # Table S2.5: MIR vs NIR OOF headroom within B
    d25 = json.loads((NMD_V1 / "stage1_identifiability_and_headroom.json").read_text())
    rows_s25 = []
    for cid, props in d25["headroom_and_error_decomposition_s17"].items():
        for prop, vals in props.items():
            rows_s25.append({
                "Cohort": cid,
                "Property": prop,
                "Source_B_NIR_OOF_RMSE": round(float(vals["source_indomain_nir_oof_rmse"]), 4),
                "Source_B_MIR_OOF_RMSE": round(float(vals["source_indomain_mir_oof_rmse"]), 4),
                "M01_Target_T_RMSEP": round(float(vals["m01_t_rmsep"]), 4),
                "MIR_Headroom_over_M01": round(float(vals["mir_headroom_over_m01_rmsep"]), 4),
                "Bias_Share_of_MSE": round(float(vals["prediction_bias_share_of_mse"]), 4),
            })
    df_s25 = pd.DataFrame(rows_s25)

    # Table S2.6: All 72 exploratory contrasts with 20,000-replicate Holm p
    d26 = json.loads((SCORE_V2 / "secondary_holm_20k_v2.json").read_text())
    assert d26["min_possible_unadjusted_p"] == 0.00005, f"Unexpected floor: {d26['min_possible_unadjusted_p']}"
    assert d26["min_possible_holm_p_72"] == 0.0036, f"Unexpected Holm floor: {d26['min_possible_holm_p_72']}"
    rows_s26 = []
    for r in d26["secondary_exploratory_contrasts_20k"]:
        rows_s26.append({
            "Cohort": r["cohort_id"],
            "Split": r["eval_split"],
            "Seed": r["seed"],
            "Contrast": r["contrast_id"],
            "Arm_A": r["arm_A"],
            "Arm_B": r["arm_B"],
            "Delta_MacroNRMSE_6": round(float(r["delta_macro_nrmse_6"]), 4),
            "CI95_Lo": round(float(r["ci95"][0]), 4),
            "CI95_Hi": round(float(r["ci95"][1]), 4),
            "Unadjusted_p_20k": round(float(r["unadjusted_p"]), 6),
            "Holm_p_72_20k": round(float(r["holm_p_global_72"]), 6),
        })
    df_s26 = pd.DataFrame(rows_s26)

    # Write S2 Excel workbook
    s2_xlsx = MS / "Paper_G_Supporting_Information_S2.xlsx"
    with pd.ExcelWriter(s2_xlsx, engine="openpyxl") as xw:
        df_s21.to_excel(xw, sheet_name="Table_S2_1_Overlap", index=False)
        df_s22.to_excel(xw, sheet_name="Table_S2_2_M15_Diag", index=False)
        df_s23.to_excel(xw, sheet_name="Table_S2_3_OC_Tail", index=False)
        df_s24.to_excel(xw, sheet_name="Table_S2_4_NonUS_Extrap", index=False)
        df_s25.to_excel(xw, sheet_name="Table_S2_5_MIR_Headroom", index=False)
        df_s26.to_excel(xw, sheet_name="Table_S2_6_72_Contrasts", index=False)

    # Write S2 Word document
    doc = Document()
    doc.add_heading("Supporting Information S2: Diagnostic Tables (Tables S2.1–S2.6)", level=1)
    doc.add_paragraph(
        "Companion diagnostic tables for the European Journal of Soil Science manuscript: "
        "'Joint multi-view learning, not per-property view selection or privileged mid-infrared supervision, "
        "improves multi-property handheld NIR soil models across scanners: an exploratory analysis'."
    )
    _add_df_table(doc, "Table S2.1. Soil and scanner-pair overlap with the companion organic-carbon study.",
                  "All US soils, non-US stress-test soils, and scanner pairs are shared with the companion study; organic carbon and arms M13–M18 are confined to Supporting Information S1.", df_s21)
    _add_df_table(doc, "Table S2.2. M15 Barlow Twins reduced re-implementation diagnostic.",
                  "Source (B) and target (T) six-property macro-R² across cohorts and seeds for the untuned reduced P=20 re-implementation (supplement only; not a test of the published method).", df_s22)
    _add_df_table(doc, "Table S2.3. C3 seed-17 organic-carbon tail diagnostic (OC > 20 wt.%).",
                  "One organic-rich soil (>20 wt.% OC) accounts for 64.0% of the supplementary M06 OC squared error in C3 seed 17.", df_s23)
    _add_df_table(doc, "Table S2.4. Non-US linear extrapolation diagnostics (seed 17).",
                  f"Median 12-PC Mahalanobis leverage ratio (Non-US vs US source B) = {d24['median_12pc_mahalanobis_leverage_ratio_NonUS_vs_US_B']:.2f}x. Out-of-bounds (OOB) fractions report predictions outside [0, 100] wt.%.", df_s24)
    _add_df_table(doc, "Table S2.5. Source-domain (B) MIR vs NIR out-of-fold RMSE and target error decomposition (seed 17).",
                  "Laboratory MIR provides lower source-domain OOF RMSE than handheld NIR (especially for clay, silt, and sand), yet privileged MIR supervision (M08 vs M07) yields no detectable target-scanner benefit.", df_s25)
    _add_df_table(
        doc,
        "Table S2.6. All 72 secondary exploratory contrasts with 20,000-replicate block-bootstrap Holm-adjusted p-values.",
        f"Theoretical floors with B = {d26['n_boot']} replicates: unadjusted = {d26['min_possible_unadjusted_p']:.6f}, 72-test Holm = {d26['min_possible_holm_p_72']:.6f}. Significant cells: {d26['n_holm_lt_005']}/72 at Holm p < 0.05 ({d26['n_holm_lt_001']}/72 at p < 0.01).",
        df_s26,
        col_fmts={"Unadjusted_p_20k": ".6f", "Holm_p_72_20k": ".6f"},
    )

    s2_docx = MS / "Paper_G_Supporting_Information_S2.docx"
    doc.save(s2_docx)
    return {"s1_xlsx": s1_xlsx, "s2_xlsx": s2_xlsx, "s2_docx": s2_docx}


if __name__ == "__main__":
    out = build_supporting_info()
    for k, p in out.items():
        print(f"[OK] {k}: {p} ({p.stat().st_size} bytes)")
