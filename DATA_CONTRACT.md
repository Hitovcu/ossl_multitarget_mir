# Paper G — Data Contract (`DATA_CONTRACT.md`, v1.0)

## 1. Read-Only Raw Inputs (`OSSL v1.3` NeoSpectra Export)
All inputs are read-only files in `/Users/hungpham/2026/Repro/neospectra_soil_ossl_2026-11-30/data/Neospectra/`:
1. `ossl_nir_v1.3.csv.gz`: `10,201` rows (`8,095` `Instrument average` + `2,106` `Layer average`), `601` reflectance bands `scan_nir.1350_ref` … `scan_nir.2550_ref` (`2 nm` grid, finite `float64`).
2. `ossl_mir_v1.3.csv.gz`: `1,976` rows, `1,701` absorbance bands `scan_mir.600_abs` … `scan_mir.4000_abs` (`2 cm⁻¹` grid, finite `float64`), keyed by `id.layer_local_c` (`AVG::<sample_id>`).
3. `ossl_soilsite_v1.3.csv.gz`: `10,201` rows; physical soil key `soil_id = id.kssl.smp_local_txt + "|" + id.kssl.lay_local_txt`, country `loc.country_src_txt`, presentation `id.presentation_src_txt`, and point coordinates `latitude.point_wgs84_dd`, `longitude.point_wgs84_dd`.
4. `ossl_soillab_v1.3.csv.gz`: `10,201` rows; chemical and physical reference assays.

## 2. Verified Join & Modality-Linkage Rules
1. **Exact record join:** `nir`, `soilsite`, and `soillab` join `1:1` on `id.layer_local_c` (`10,201` unique non-empty keys).
2. **Physical soil key (`soil_id`):** `id.kssl.smp_local_txt|id.kssl.lay_local_txt`. Only `id.presentation_src_txt == "Instrument average"` rows are used for scanner-specific NIR domains; `Layer average` rows are never mixed into NIR scanner roles.
3. **Matched MIR join (`AVG::<sample_id>`):** Every row in `ossl_mir_v1.3.csv.gz` joins `1:1` on `id.layer_local_c` to its corresponding `Layer average` site record in `ossl_soilsite_v1.3.csv.gz`, yielding a verified `1:1` mapping to `1,976` unique US `soil_id` records. MIR spectra are attached **solely to `B_mir.csv`** for soils assigned to role `B`.
4. **Canonical coordinate block (`block_id`):** Exact `Decimal`-normalized `latitude.point_wgs84_dd|longitude.point_wgs84_dd`, hashed deterministically (`block_<12-hex>`). County centroids are never substituted for missing point coordinates.

## 3. Target Properties (`7` Simultaneous Outputs, Zero Intra-Soil Conflicts)
Every target column is verified to have **zero conflicting numeric values within any `soil_id`** across the entire OSSL export and **zero missing values** across all eligible soils in `C1`, `C2`, `C3`, and `C1_NonUS`:

| Short ID | OSSL v1.3 Column | Physical Quantity | Unit | Physical / Spectroscopic Coupling in NIR (`1350–2550 nm`) vs MIR (`600–4000 cm⁻¹`) |
|---|---|---|---|---|
| `oc` | `oc_usda.c729_w.pct` | Estimated organic carbon | `wt.%` | Direct `C–H` (`~2310, 2350 nm`) overtones/combinations + strong dark-albedo baseline coupling; fundamental `C–H`/`C=O`/`C=C` in MIR (`2850–2930, 1600–1720 cm⁻¹`). |
| `ntot` | `n.tot_usda.a623_w.pct` | Total nitrogen | `wt.%` | Weak `N–H` overtones (`~1510, 2050, 2180 nm`) strongly covarying with organic matter & albedo; amide/amine fundamentals in MIR. |
| `clay` | `clay.tot_usda.a334_w.pct` | Clay fraction (`<2 µm`) | `wt.%` | Direct phyllosilicate structural `O–H` & `Al–OH` combination bands (`~1415, 1910, 2206 nm`) + particle-size scatter; strong `Si–O` & `Al–OH` fundamentals in MIR (`3620–3695, 1000–1100 cm⁻¹`). |
| `silt` | `silt.tot_usda.c62_w.pct` | Silt fraction (`2–50 µm`) | `wt.%` | Indirect / weak chromophore in NIR (inferred via quartz/silicate background, scatter slope, and closure); quartz `Si–O` bands in MIR (`~780–800, 1080 cm⁻¹`). |
| `sand` | `sand.tot_usda.c60_w.pct` | Sand fraction (`50–2000 µm`) | `wt.%` | Indirect in NIR (coarse-particle optical pathlength/scatter + inverse closure against clay/silt); quartz Reststrahlen/overtone bands (`1800–2000, 1080 cm⁻¹`) in MIR. |
| `ph` | `ph.h2o_usda.a268_index` | Soil pH in `1:1` water | `pH units` | Non-chromophoric ("secondary") property in NIR — inferred indirectly via carbonate (`~2335 nm`), clay mineralogy, and organic buffering; carbonate (`~1430, 875 cm⁻¹`) & functional groups in MIR. |
| `cec` | `cec_usda.a723_cmolc.kg` | Cation exchange capacity | `cmolc/kg` | Coupled to 2:1 smectite interlayer water (`~1910 nm`), `Al–OH` (`~2206 nm`), and organic carboxylates; resolved sharply in MIR. |

**Physical closure note:** `clay + silt + sand` represents the mineral fine-earth particle-size composition (`~100 wt.%`), exhibiting small analytical assay rounding/pretreatment deviations (`[99.95, 101.31] wt.%` on `C1`, `[99.95, 100.05] wt.%` on `C2`, `[96.96, 100.05] wt.%` on `C3`). Closure is therefore modelled with a training-calibrated deadzone $\tau_B$ rather than hard clipping.

## 4. Mutually Site-Disjoint Multi-Scanner Cohorts
To guarantee zero cross-cohort leakage across primary discovery and replications, cohorts enforce mutual disjointness on both `soil_id` and `coord_key`:

| Cohort ID | Role in Paper G | Lab & Accessory | Scanner Pair (`src → tgt`) | US Soils (`N`) | Coordinate Blocks (`G`) | Matched `MIR` Soils (`%`) |
|---|---|---|---|---:|---:|---:|
| `C1_KSSL_y` | **Primary cohort** | `KSSL` (`accessory = y`) | `22030075 → 22030076` | `701` | `496` | `691` (`98.57%`) |
| `C2_KSSL_n` | **Replication 1** (accessory + scanner change; site-disjoint from `C1`) | `KSSL` (`accessory = n`) | `21020075 → 21020076` | `574` | `347` | `558` (`97.21%`) |
| `C3_Woodwell_n` | **Replication 2** (second lab + scanner change; site-disjoint from `C1 ∪ C2`) | `Woodwell` (`accessory = n`) | `21020033 → 21020072` | `379` | `348` | `373` (`98.42%`) |
| `C1_NonUS` | **Secondary stress test** (population + assay provenance shift; Ghana/Nigeria/Kenya) | `KSSL` (`accessory = y`) | `22030075 → 22030076` | `80` | `80` (`soil_id` blocks; `0` US overlap) | **`0` (`0.00%`)** |

## 5. Role Partition & Allowed Information Matrix (Per Outer Seed `s ∈ {17, 29, 43}`)
Within each US cohort (`C1`, `C2`, `C3`), coordinate blocks are deterministically shuffled under SHA-256 seed derivation (`seed_s`) and partitioned without splitting any block:
- **`T` (Held-out Target Evaluation):** `20%` of coordinate blocks (`99` blocks on `C1`, `69` on `C2`, `70` on `C3`). Stored in `T.csv` (`X_src`, `X_tgt`, `Y`). **Never read during `run_paper_g.py`.**
- **`P` (Transfer / Unsupervised Pool):** `20` coordinate blocks (`P.csv`: `X_src`, `X_tgt`; **zero `Y` columns, zero `MIR` columns**).
  - *Regime `U` (`U = 20`):* Unsupervised target-adaptation methods (`M10_diPLS_U20`, `M11_CORAL_U20`, `M12_RSD_U20`) read **only `X_tgt`** from `P.csv` (ignoring `X_src`).
  - *Regime `P` (`P = 20`):* Paired-standard methods (`M13_EPO`, `M14_PDS`, `M15_Wohlers_BT`, `M16_PairAlign`) read paired `(X_src, X_tgt)` from `P.csv`.
- **`L` (Few-Label Target Pool):** `40` coordinate blocks (`L.csv`: `X_tgt`, `Y`; **zero `X_src`, zero `MIR`**). For each draw `d ∈ {101, 102, 103}`, nested prefix subsets of `L ∈ {5, 10, 20}` coordinate blocks ($L_5 \subset L_{10} \subset L_{20}$) are selected deterministically.
- **`B` (Source Training Pool):** All remaining coordinate blocks (`337` blocks on `C1`, `218` on `C2`, `218` on `C3`).
  - `B.csv`: `X_src` (`601` NIR bands) + `Y` (`7` properties).
  - `B_mir.csv`: Matched `1,701`-band MIR absorbance **for `B` soils only** (`has_mir == 1`).
