"""Resolve Paper G finding G-R09: recompute 72 secondary exploratory Holm contrasts at 20,000 bootstrap reps.

Leaves locked `paper_g/*.py`, `outputs/score_v1/`, and existing `outputs/score_v2/` files untouched.
Writes `outputs/score_v2/secondary_holm_20k_v2.json` (bitwise-reproducible, 6-decimal rounded).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs"))

from paper_g.prepare_cohorts import OUTER_SEEDS, derive_int_seed
from paper_g.score_paper_g import verify_pre_scoring_lock
from run_paper_g_v2_postaudit import _holm_adjust, _paired_block_boot_6prop


def run_gr09_20k(out_path: Path, n_boot: int = 20000) -> dict:
    verify_pre_scoring_lock(ROOT / "outputs/cohorts_v1", ROOT / "outputs/fit_v1")
    pred_df = pd.read_csv(ROOT / "outputs/score_v1/predictions.csv.gz")
    grouped_preds = {
        k: g.sort_values("soil_id").reset_index(drop=True)
        for k, g in pred_df.groupby(["cohort_id", "eval_split", "seed", "arm_id"], sort=True)
    }

    sec_specs = [
        ("S1_MIR_LUPI_M08_vs_M07", "M08_RGMV_MIR_CNN", "M07_RGMV_CNN"),
        ("S2_PhysClosure_M09_vs_M08", "M09_RGMV_MIR_Phys_CNN", "M08_RGMV_MIR_CNN"),
        ("S3_Shared4View_M06_vs_PLS1Best", "M06_NaiveMV_CNN", "M03_PLS1_bestview"),
        ("S4_Shared4View_M06_vs_PLS1Raw", "M06_NaiveMV_CNN", "M01_PLS1_raw"),
        ("S5_RSD_M12_vs_CORAL_M11", "M12_RGMV_MIR_RSD_U20", "M11_RGMV_MIR_CORAL_U20"),
        ("S6_RSD_M12_vs_NoAdapt_M09", "M12_RGMV_MIR_RSD_U20", "M09_RGMV_MIR_Phys_CNN"),
    ]
    eval_splits = [
        ("C1_KSSL_y", "US_T"),
        ("C2_KSSL_n", "US_T"),
        ("C3_Woodwell_n", "US_T"),
        ("C1_KSSL_y", "NonUS_T"),
    ]

    secondary_all = []
    for cid, sp in eval_splits:
        for s in OUTER_SEEDS:
            for sid, aa, ab in sec_specs:
                res = _paired_block_boot_6prop(
                    grouped_preds[(cid, sp, s, aa)],
                    grouped_preds[(cid, sp, s, ab)],
                    n_boot=n_boot,
                    seed_int=derive_int_seed("v2_sec", cid, sp, s, sid),
                )
                row = {
                    "cohort_id": cid,
                    "eval_split": sp,
                    "seed": int(s),
                    "contrast_id": sid,
                    "arm_A": aa,
                    "arm_B": ab,
                }
                for rk, rv in res.items():
                    if isinstance(rv, float):
                        row[rk] = round(rv, 6)
                    elif isinstance(rv, list):
                        row[rk] = [round(float(x), 6) if isinstance(x, (int, float)) else x for x in rv]
                    else:
                        row[rk] = rv
                secondary_all.append(row)

    sec_holm_72 = _holm_adjust([r["unadjusted_p"] for r in secondary_all])
    for r, hp in zip(secondary_all, sec_holm_72):
        r["holm_p_global_72"] = round(float(hp), 6)

    min_raw = min(r["unadjusted_p"] for r in secondary_all)
    min_holm = min(r["holm_p_global_72"] for r in secondary_all)
    n_sig_05 = sum(1 for r in secondary_all if r["holm_p_global_72"] < 0.05)
    n_sig_01 = sum(1 for r in secondary_all if r["holm_p_global_72"] < 0.01)
    n_at_floor = sum(1 for r in secondary_all if abs(r["unadjusted_p"] - min_raw) < 1e-9)

    by_contrast = {}
    for sid, _, _ in sec_specs:
        sub = [r for r in secondary_all if r["contrast_id"] == sid]
        by_contrast[sid] = {
            "n_runs": len(sub),
            "n_holm_lt_005": sum(1 for r in sub if r["holm_p_global_72"] < 0.05),
            "n_holm_lt_001": sum(1 for r in sub if r["holm_p_global_72"] < 0.01),
            "min_holm_p": round(min(r["holm_p_global_72"] for r in sub), 6),
            "max_holm_p": round(max(r["holm_p_global_72"] for r in sub), 6),
        }

    payload = {
        "finding_resolved": "G-R09",
        "n_boot": int(n_boot),
        "family_size": len(secondary_all),
        "min_possible_unadjusted_p": round(1.0 / (n_boot + 1), 6),
        "min_possible_holm_p_72": round(72.0 / (n_boot + 1), 6),
        "observed_min_unadjusted_p": min_raw,
        "observed_min_holm_p": min_holm,
        "n_holm_lt_005": n_sig_05,
        "n_holm_lt_001": n_sig_01,
        "n_at_unadjusted_floor": n_at_floor,
        "summary_by_contrast": by_contrast,
        "secondary_exploratory_contrasts_20k": secondary_all,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(ROOT / "outputs/score_v2/secondary_holm_20k_v2.json"))
    ap.add_argument("--n-boot", type=int, default=20000)
    args = ap.parse_args()
    out_p = Path(args.out)
    res = run_gr09_20k(out_p, n_boot=args.n_boot)
    sha = hashlib.sha256(out_p.read_bytes()).hexdigest()
    print(f"[OK] {out_p} sha10={sha[:10]} | min_holm={res['observed_min_holm_p']} | sig<0.05={res['n_holm_lt_005']}/72 | sig<0.01={res['n_holm_lt_001']}/72")
    for k, v in res["summary_by_contrast"].items():
        print(f"  {k}: <0.05={v['n_holm_lt_005']}/12, <0.01={v['n_holm_lt_001']}/12, min_holm={v['min_holm_p']}")


if __name__ == "__main__":
    main()
