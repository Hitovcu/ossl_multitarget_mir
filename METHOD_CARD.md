# Method Card — Exploratory 6-Property Multi-View Handheld Soil NIR & Texture Closure Audit (`Paper G`, v2.0 post-audit under `G-D2`, 2026-12-07)

Updated under Author Decision **`G-D2`** (`DECISIONS.md`) and Claude Audits `R01`/`R02` (`reviews/`). Preserves `outputs/fit_v1/pre_scoring_lock.json` (`7c278dd6`) and `outputs/score_v1/` untouched; all post-audit primary metrics reference `outputs/score_v2/`.

---

## 1. Companion-Paper Disclosure, Study Status, and Problem (`G-R01`, `G-R02`)
- **Explicit Companion-Paper Overlap Disclosure (`G-R01`):**
  - Paper G reuses `100%` of the US physical soils (`C1_KSSL_y`: `701/701`, `C2_KSSL_n`: `574/574`, `C3_Woodwell_n`: `379/379`), non-US soils (`80/80`), and scanner pairs (`22030075→76`, `21020075→76`, `21020033→72`) studied in companion **Paper F** (*Geoderma* submission on single-target `EOC` = `oc_usda.c729_w.pct` paired-vs-label linear transfer).
  - Per **`G-D2`**, **`oc` and all `H6` paired-vs-label arms (`M13`–`M18`, `P = 20` and `L ∈ {5, 10, 20}`) are removed from Paper G's primary claims** and archived strictly as supplementary continuity tables (`outputs/score_v2/supplement_oc_and_H6_v2.csv`).
- **Exploratory Study Status (`G-R02`):** Because `PROTOCOL_v1.0.md`, code, and fitting executed in one session (`2026-12-06` `09:28–10:15`) without prior external plan review and with prior author exposure to these OSSL soils from Paper F, all results are **exploratory (internally locked prior to `T` scoring)** rather than confirmatory.
- **Primary Targets (`6` Non-`OC` Properties):** `ntot` (`wt.%`), `clay` (`wt.%`), `silt` (`wt.%`), `sand` (`wt.%`), `ph` (`pH`), and `cec` (`cmolc/kg`), summarized by `Macro-NRMSE_6` (`ddof=1` sample SD) and mineral texture closure `|clay_hat + silt_hat + sand_hat − 100|` (`wt.%`) across primary arms `M01`–`M12`.

---

## 2. Primary Contrast Family (`6` Tests Total) & Multiplicity Reconciliation (`G-R05`)
To prevent multiplicity inflation across the `72` exploratory secondary comparisons (`6` secondary contrasts × `4` splits × `3` seeds in `primary_and_secondary_contrasts_v2.json`), **only two architectural contrasts across the three US cohorts on primary seed `17` (`6` tests total, Holm-adjusted across all `6`)** form the primary inferential family, accompanied by `3`-seed `mean ± SD [min, max]`:

| Cohort | Primary Contrast (`Arm A − Arm B`) | Seed `17` $\Delta\text{Macro-NRMSE}_6$ & `95%` Block CI | Holm $p$ (`6` tests) | Props Improved / Harmed`>2%` | `3`-Seed `Mean ± SD [Min, Max]` |
|---|---|---:|---:|---:|---:|
| `C1_KSSL_y` | `P1: M06_NaiveMV − M05_MTL_CNN` | `-0.1511` `[-0.2212, -0.0813]` | `0.0030` | `6/6` win, `0` harm | `-0.1222 ± 0.0256` `[-0.1511, -0.1026]` |
| `C1_KSSL_y` | `P2: M07_HardGate − M06_NaiveMV` | `+0.0415` `[+0.0130, +0.0755]` | `0.0180` | `1/6` win, `5` harm | `+0.0667 ± 0.0274` `[+0.0415, +0.0959]` |
| `C2_KSSL_n` | `P1: M06_NaiveMV − M05_MTL_CNN` | `-0.1205` `[-0.1939, -0.0443]` | `0.0075` | `6/6` win, `0` harm | `-0.1342 ± 0.0172` `[-0.1536, -0.1205]` |
| `C2_KSSL_n` | `P2: M07_HardGate − M06_NaiveMV` | `+0.0565` `[+0.0101, +0.1060]` | `0.0285` | `2/6` win, `4` harm | `+0.0318 ± 0.0220` `[+0.0146, +0.0565]` |
| `C3_Woodwell_n` | `P1: M06_NaiveMV − M05_MTL_CNN` | `-0.1398` `[-0.2273, +0.1301]` | `0.7210` | `6/6` win, `0` harm | `-0.0687 ± 0.1624` `[-0.1835, +0.1171]` |
| `C3_Woodwell_n` | `P2: M07_HardGate − M06_NaiveMV` | `+0.0501` `[-0.1866, +0.1243]` | `0.7210` | `1/6` win, `5` harm | `-0.0135 ± 0.1305` `[-0.1636, +0.0731]` |

---

## 3. Audit Diagnostics & Corrected Scientific Verdicts (`G-R03`, `G-R04`, `G-R06`, `G-R08`)
- **`G-R03` — Privileged `B`-Only MIR (`M08` vs `M07`) Shows NO Detectable Benefit (`KILL / NULL`):**
  - Across all `12` `(4 splits × 3 seeds)` evaluations, `0/12` 7-property CIs exclude `0` and `0/12` 6-property CIs survive secondary Holm correction (`ΔMacro-NRMSE_6` ranges from `-0.0525` to `+0.0561`). Combined with Stage 4's `+10.1%` noise-MIR degradation (`bb34b360`), privileged `B`-only MIR latent alignment provides **no detectable empirical benefit** in this architecture.
- **`G-R04` — `M15` Reduced Barlow Twins Audit & Unconfounded Alignment Check (`m15_wohlers_bt_validation_diagnostic.json`):**
  - Evaluating `M15` on **source `B`** reveals `source_B_macro_r2_6 = 0.098–0.166` on `C3_Woodwell_n` (vs `0.459–0.606` on `C1`/`C2`), proving its near-zero `C3` target $R^2$ (`-0.015` to `+0.034`) stems from **source-domain underfitting of an unvalidated, untuned `P = 20` reimplementation**, not pure alignment collapse. `M15` is relegated to supplement under `G-D2`; unconfounded domain alignment is evaluated strictly across `M09` vs `M11_CORAL` vs `M12_RSD` (identical multi-view backbone).
- **`G-R06` — `C1_NonUS` Gaps Reflect Linear `PLS` Out-of-Hull Extrapolation (`nonus_pls_extrapolation_diagnostics.json`):**
  - `C1_NonUS` exhibits a **`12.47×` median 12-PC Mahalanobis leverage jump** relative to US `B`, causing raw `PLS1` (`M01`) and `PLS2` (`M02`) to extrapolate unphysical negative clay (`-13.5 wt.%`) and `>100 wt.%` sand (`129.4 wt.%`). Bounded/normalized models avoid unphysical extrapolation rather than demonstrating intrinsic cross-continental generalization.
- **`G-R08` — `C3_Woodwell_n` Supplementary `OC > 20 wt.%` Tail (`c3_oc_tail_diagnostics.json`):**
  - A single `OC > 20 wt.%` soil in `C3` seed `17` `T` accounts for `64.0%` of supplementary `M06` `OC` SSE (`RMSEP = 3.64 wt.%` all vs `2.20 wt.%` for `OC <= 20 wt.%`).

---

## 4. Revised Stage 6 Decisions (`Adopt` / `Kill`)
- **ADOPT (Exploratory):** **Shared 4-view spectral fusion (`M06_NaiveMV_CNN`)** over single-view `MTL-CNN` (`P1` Holm $p = 0.0030` on `C1`, `0.0075` on `C2`) and over decoupled per-property view gating (`P2` Holm $p = 0.0180` on `C1`, `0.0285` on `C2`), preserving mineral texture closure (`1.50 wt.%` vs `6.70–7.62 wt.%` under `M07`/`M03`).
- **KILL / REPORT AS NULL:** (1) **Hard-thresholded (`r >= 0.80`) decoupled per-property view gating (`M07`)** (degrades both `C1`/`C2` 6-property error and compositional closure); and (2) **Privileged `B`-only MIR latent alignment (`M08`)** (**no detectable benefit** across `12` cohort-seed runs).
