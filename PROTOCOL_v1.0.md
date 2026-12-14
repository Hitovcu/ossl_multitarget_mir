# Paper G — Locked Experimental & Analytical Protocol (`PROTOCOL_v1.0.md`)

- **Version:** `1.0` (locked prior to any model fit or `T` access)
- **Date:** `6 December 2026`
- **Framing:** Estimation & mechanistic diagnostic study (inherited **D6** framing: report point differences and 2,000-replicate paired coordinate-block bootstrap 95% confidence intervals in original physical units; no uncalibrated equivalence or superiority p-value hacking).

---

## 1. Measurement Forward-Model & Identifiability Framework
We model handheld NIR reflectance spectra $\mathbf{x}_d \in \mathbb{R}^{601}$ (`1350–2550 nm`) on instrument domain $d \in \{\text{src}, \text{tgt}\}$ and laboratory MIR absorbance $\mathbf{z} \in \mathbb{R}^{1701}$ (`600–4000 cm⁻¹`, available as privileged information on source `B` only) as:
$$\mathbf{x}_d = F_{\text{NIR}}(\mathbf{c}, \mathbf{u}, \boldsymbol{\theta}_d) + \boldsymbol{\epsilon}_d, \qquad \mathbf{z} = F_{\text{MIR}}(\mathbf{c}, \mathbf{u}_{\text{MIR}}) + \boldsymbol{\eta}$$
where $\mathbf{c} \in \mathbb{R}^7$ is the target soil-property vector (`oc`, `ntot`, `clay`, `silt`, `sand`, `ph`, `cec`), $\mathbf{u}$ represents unmeasured physical confounders (albedo, particle-size optical pathlength, moisture/mineral matrix), and $\boldsymbol{\theta}_d$ captures scanner-specific radiometric/wavelength response.

**Core mechanistic predictions tested by this protocol:**
1. **View-redundancy asymmetry (SQ1 — Tosh et al., 2021):** Preprocessing views $\mathcal{V}_0(\mathbf{x}) = \mathbf{x}$ (`raw`), $\mathcal{V}_1(\mathbf{x}) = \text{SNV}(\mathbf{x})$, $\mathcal{V}_2(\mathbf{x}) = D_1\mathbf{x}$ (Savitzky–Golay 1st derivative, window `11`, polyorder `2`), and $\mathcal{V}_3(\mathbf{x}) = W_{\text{Haar}}(\mathbf{x})$ (3-level Haar detail + coarse coefficients) discard different baseline and scale components. Forcing uniform multi-view representation invariance across $\{\mathcal{V}_0, \mathcal{V}_1, \mathcal{V}_2, \mathcal{V}_3\}$ will degrade properties whose NIR identifiability relies partly on baseline albedo or scatter slope unless gated by source-domain view redundancy.
2. **Privileged MIR regularization (`LUPI`, SQ2):** Fundamental vibrations in $\mathbf{z}$ (`600–4000 cm⁻¹`) separate functional groups (`C–H`, `C=O`, `N–H`, `Si–O`, `Al–OH`, `CO3²⁻`) that overlap in combination/overtone NIR. Aligning a multi-view NIR encoder's latent representation to a frozen `B`-only MIR latent space on source training soils should improve chemical feature extraction (`oc`, `ntot`, `clay`, `cec`, `ph`) on unseen target-scanner NIR spectra **without requiring MIR at deployment**.
3. **Domain alignment vs scale distortion & "aligned-but-wrong" (SQ3 — Zhao et al., 2019; Chen et al., 2021):** Unconditional covariance alignment (`CORAL`) or nuisance-subspace projection (`EPO`) can collapse between-scanner embedding differences (driving a domain classifier toward `0.50` balanced accuracy) while distorting regression scale or projecting out analyte-informative directions. Scale-preserving subspace alignment (`RSD`), `di-PLS`, or residual-gated paired calibration must be evaluated against per-property `RMSEP` and `SBC`.

---

## 2. Spectral Views & Source-Only Redundancy Gate (`B`-OOF Only)
All view transforms are per-spectrum deterministic functions (requiring zero cross-sample statistics):
- `V0 (raw)`: $\mathbf{x} \in \mathbb{R}^{601}$.
- `V1 (snv)`: $(\mathbf{x} - \mu(\mathbf{x})) / \max(\sigma(\mathbf{x}), 10^{-8})$.
- `V2 (sg_d1)`: Savitzky–Golay 1st derivative (`window_length = 11`, `polyorder = 2`, `delta = 2.0 nm`).
- `V3 (haar_wavelet)`: 3-level discrete Haar multiscale decomposition (`cA3, cD3, cD2, cD1` concatenated to length `602`, standardized per band using **source `B` training mean/SD only**).

**Source-only View-Redundancy Gate ($w_{v,j}$):**
On source `B` only, run deterministic 5-fold coordinate-block CV with `RidgeCV` (`alphas = np.logspace(-3, 4, 16)`) per view $v \in \{0,1,2,3\}$ and standardized property $j \in \{1..7\}$, yielding out-of-fold $R^2_{\text{OOF}}(v, j)$. Define the per-view, per-property redundancy ratio:
$$r_{v,j} = \frac{\max(0,\; R^2_{\text{OOF}}(v, j))}{\max_{v' \in \{0..3\}} \max(10^{-3},\; R^2_{\text{OOF}}(v', j))}, \qquad w_{v,j} = \frac{\mathbb{I}(r_{v,j} \ge 0.80)\, r_{v,j}^2}{\sum_{v'=0}^{3} \mathbb{I}(r_{v',j} \ge 0.80)\, r_{v',j}^2}$$
and the view-level aggregate consistency gate $\bar{w}_v = \frac{1}{7}\sum_{j=1}^7 w_{v,j}$. All $R^2_{\text{OOF}}(v,j)$ and $w_{v,j}$ are computed strictly inside `B` and saved in the fit artifacts.

---

## 3. Privileged `B`-Only MIR Teacher (`LUPI`)
On `B` soils with `has_mir == 1` (`~98%` of `B`):
1. Standardize `1,701` MIR absorbance bands using `B_mir` mean/SD only (`SNV` + band z-score on `B_mir`).
2. Fit a multi-output `PLSRegression(n_components=k_mir)` (`k_mir ∈ {8, 12, 16, 20, 24}` selected by 5-fold block-CV on `B_mir` minimizing mean standardized MSE across the `7` properties) plus a `RidgeCV` teacher head.
3. Extract the frozen `B`-only MIR latent target $\mathbf{h}_{\text{MIR}, i} \in \mathbb{R}^{d_{\text{mir}}}$ ($d_{\text{mir}} = k_{\text{mir}}$, unit-variance scaled on `B_mir`) and teacher soft predictions $\hat{\mathbf{y}}_{\text{MIR}, i}^{\text{OOF}}$ for `B` soils only.
4. During `NIR` student training (`M08`, `M09`, `M11`, `M12`, `M16`, `M18`), a linear projector $P_{\text{NIR}\to\text{MIR}}: \mathbb{R}^{d_z} \to \mathbb{R}^{d_{\text{mir}}}$ minimizes cosine + smooth-L1 latent distillation loss $\mathcal{L}_{\text{MIR}}$ **only on `B` samples with `has_mir == 1`**. At inference, $P_{\text{NIR}\to\text{MIR}}$ and all MIR weights are discarded.

---

## 4. Neural Backbone & Reproducible Training Contract
To ensure fair controlled ablations on `200–500` source soils without overfitting:
- **View Branch Encoder $E_v$:** Each view $v$ (`z`-scored strictly using `B` training mean/SD) passes through a compact 1D-Spectral-Stem (`Conv1d(1 -> 16, k=9, s=3) -> GELU -> Conv1d(16 -> 32, k=7, s=3) -> GELU -> AdaptiveAvgPool1d(16) -> Linear(512 -> 64) -> LayerNorm -> GELU`), yielding $\mathbf{z}_v \in \mathbb{R}^{64}$.
- **Multi-View Fusion & Heads:**
  - `M05_MTL_CNN`: Uses `V0 (raw)` branch $\mathbf{z}_0 \in \mathbb{R}^{64} \to \text{Linear}(64 \to 7)$ predicting `B`-z-scored properties $\tilde{\mathbf{y}} = (\mathbf{y} - \boldsymbol{\mu}_{y,B}) / \boldsymbol{\sigma}_{y,B}$.
  - `M04_STL_CNN`: Fits `7` completely independent `V0` networks (`Linear(64 -> 1)` each) to directly measure multi-task negative/positive transfer (`M05` vs `M04`).
  - `M06_NaiveMV_CNN`: Averages $\{\mathbf{z}_0, \mathbf{z}_1, \mathbf{z}_2, \mathbf{z}_3\}$ with uniform weights (`1/4`) and penalizes uniform pairwise cosine + variance-floor VICReg consistency $\mathcal{L}_{\text{cons}} = \frac{1}{3}\sum_{v=1}^3 (1 - \cos(\mathbf{z}_0, \mathbf{z}_v)) + \mathcal{L}_{\text{var}}(\mathbf{z}_v)$ with $\lambda_{\text{cons}} = 0.25$.
  - `M07_RGMV_CNN`: Uses **per-property redundancy-gated representations** $\mathbf{h}_j = \sum_{v=0}^3 w_{v,j} \mathbf{z}_v$ for property-specific linear heads $g_j(\mathbf{h}_j)$, and gates view-consistency loss by $\tilde{w}_v = \min_{j} r_{v,j}^2$ so consistency is **only enforced to the extent a view preserves information across all targets**!
  - `M08_RGMV_MIR_CNN`: `M07` + privileged `B`-only MIR latent alignment $\lambda_{\text{MIR}} \mathcal{L}_{\text{MIR}}$ ($\lambda_{\text{MIR}} = 0.30$) on the shared fused trunk $\bar{\mathbf{z}} = \sum_{v=0}^3 \bar{w}_v \mathbf{z}_v$.
  - `M09_RGMV_MIR_Phys_CNN`: `M08` + physical texture simplex-closure penalty $\lambda_{\text{phys}} \max(0, |\hat{y}_{\text{clay}} + \hat{y}_{\text{silt}} + \hat{y}_{\text{sand}} - 100| - \tau_B)^2$ ($\lambda_{\text{phys}} = 0.02$, where $\tau_B = Q_{0.90, B}(|y_{\text{clay}} + y_{\text{silt}} + y_{\text{sand}} - 100|)$).
- **Optimization:** Deterministic PyTorch (`AdamW`, `lr = 1.5e-3`, `weight_decay = 1e-3`, `batch_size = 64`, max `90` epochs, `15%` coordinate-block validation split inside `B` for best-epoch checkpointing; zero `P`/`L`/`T` visibility).

---

## 5. Complete 18-Arm Model Matrix & Declared Information Regimes

| Arm ID | Regime & Target Data Used | Method Description & Role in Study |
|---|---|---|
| `M01_PLS1_raw` | `0` (`B` NIR only) | Separate block-CV `PLSRegression` (`n_comp ∈ {2..20}`) per property on `V0 (raw)`. Classical single-task baseline. |
| `M02_PLS2_raw` | `0` (`B` NIR only) | Joint 7-output `PLSRegression` (`n_comp ∈ {2..20}`) on `V0 (raw)`. Linear multi-output baseline. |
| `M03_PLS1_bestview` | `0` (`B` NIR only) | Separate `PLS1` per property using the top `B`-OOF view $v^*(j) \in \{V_0, V_1, V_2, V_3\}$. Strong per-target preprocessing baseline. |
| `M04_STL_CNN` | `0` (`B` NIR only) | `7` independent single-task 1D-CNNs on `V0 (raw)`. Isolates multi-task negative transfer vs `M05`. |
| `M05_MTL_CNN` | `0` (`B` NIR only) | Shared-trunk 7-output 1D-CNN on `V0 (raw)` ($\mathcal{L}_{\text{reg}}$ only). |
| `M06_NaiveMV_CNN` | `0` (`B` NIR only) | Ungated 4-view (`raw`, `SNV`, `SG-D1`, `Wavelet`) 1D-CNN with uniform consistency ($\lambda_{\text{cons}}=0.25$). Tests view-invariance harm. |
| `M07_RGMV_CNN` | `0` (`B` NIR only) | **Redundancy-Gated Multi-View 1D-CNN** ($w_{v,j}$ from `B`-OOF). Tests Tosh-inspired gating (`M07` vs `M06` & `M05`). |
| `M08_RGMV_MIR_CNN` | `0` (`B` NIR + **`B` MIR**) | `M07` + **Privileged `B`-only MIR latent distillation (`LUPI`)**. Tests cross-modal physics gain (`M08` vs `M07`). |
| `M09_RGMV_MIR_Phys_CNN` | `0` (`B` NIR + **`B` MIR**) | `M08` + **Soft texture closure penalty** ($\tau_B$ deadzone). Full zero-target proposed model. |
| `M10_diPLS_U20` | `U` (`U = 20` unlabelled `X_tgt`) | **Domain-Invariant PLS** (Nikzad-Langerodi et al., 2018) per property ($\gamma \in \{10^{-2}..10^3\}$). Classical unsupervised DA baseline. |
| `M11_RGMV_MIR_CORAL_U20` | `U` (`U = 20` unlabelled `X_tgt`) | `M09` fine-tuned (`30` epochs) with unconditional Deep `CORAL` covariance alignment on `U = 20`. Tests scale-distortion risk. |
| `M12_RGMV_MIR_RSD_U20` | `U` (`U = 20` unlabelled `X_tgt`) | `M09` fine-tuned (`30` epochs) with scale-preserving **Representation Subspace Distance (`RSD`, Chen et al., 2021)** on `U = 20`. |
| `M13_EPO_PLS1_P20` | `P` (`P = 20` paired `X_src, X_tgt`) | **External Parameter Orthogonalisation + PLS1** (Roger et al., 2003; $k \in \{1..6\}$ selected by `B` OOF preservation + pair reduction). |
| `M14_PDS_PLS1_P20` | `P` (`P = 20` paired `X_src, X_tgt`) | **Piecewise Direct Standardisation + PLS1** (Wang et al., 1991; half-window `w = 5`, Ridge $\alpha = 1.0$). |
| `M15_Wohlers_BT_P20` | `P` (`P = 20` paired `X_src, X_tgt`) | **Device-Paired Barlow Twins + 7-Output Head** (Wohlers et al., 2026 competitor: `P = 20` scanner pairs + `B` regression). |
| `M16_RGMV_MIR_PairCal_P20` | `P` (`P = 20` paired `X_src, X_tgt`) | Frozen `M09` + **Ridge-shrunk prediction-space affine calibration** $\hat{y}_{\text{cal},j} = \hat{y}_{\text{tgt},j} + b_j + \beta_j(\hat{y}_{\text{tgt},j} - \bar{y})$ fitted on `P = 20` pseudo-targets $\hat{\mathbf{y}}_{M09}(\mathbf{X}_{P,\text{src}})$. |
| `M17_PLS1_SBC_L` | `L` (`L ∈ {5, 10, 20}` × `3` draws) | `M03_PLS1_bestview` + per-property **shrunk Slope/Bias Update** on `L` target-labelled blocks (`L ∈ {5, 10, 20}`). Mandatory chemometric few-label bar. |
| `M18_RGMV_MIR_SBC_L` | `L` (`L ∈ {5, 10, 20}` × `3` draws) | Frozen `M09` + per-property **shrunk latent/prediction residual update** on the identical `L ∈ {5, 10, 20}` target-labelled blocks. |

---

## 6. Prespecified Evaluation Metrics & Mechanistic Diagnostics (`score_paper_g.py` Only)
1. **Per-property predictive accuracy (in original physical units on `T` and `C1_NonUS`):**
   - `RMSEP`, `MAE`, `Bias` ($\text{mean}(\hat{y} - y)$), `SEP` (bias-corrected SD of error), and $R^2$.
   - Standardized Multi-Property Normalized RMSE (`NRMSE` $= \text{RMSEP}_j / \text{SD}_{T,j}$) averaged across all `7` properties (`Macro-NRMSE`) as the composite multi-output summary, always accompanied by all `7` unpooled per-property tables.
2. **Uncertainty quantification:**
   - `2,000`-replicate paired coordinate-block bootstrap 95% confidence intervals (`seed = 20261206`) on $\Delta\text{RMSEP}_j$ and $\Delta\text{Macro-NRMSE}$ for six prespecified primary contrasts on `C1_KSSL_y` (and replicated on `C2_KSSL_n` and `C3_Woodwell_n`):
     - **H1 (View-Redundancy Gate vs Ungated Multi-View):** `M07_RGMV_CNN - M06_NaiveMV_CNN`
     - **H2 (Privileged `B`-Only MIR Distillation Gain):** `M08_RGMV_MIR_CNN - M07_RGMV_CNN` (tested on US `T` AND on `C1_NonUS` where `0` MIR exists!)
     - **H3 (Multi-Task vs Single-Task Transfer):** `M05_MTL_CNN - M04_STL_CNN` (per-property negative transfer check)
     - **H4 (Zero-Target Proposed vs Classical Chemometrics):** `M09_RGMV_MIR_Phys_CNN - M03_PLS1_bestview` and `M09 - M01_PLS1_raw`
     - **H5 (Unsupervised Scale-Preserving `RSD` vs `CORAL` & `di-PLS`):** `M12_RGMV_MIR_RSD_U20 - M11_RGMV_MIR_CORAL_U20` and `M12 - M10_diPLS_U20`
     - **H6 (Paired & Few-Label Competitors):** `M16_RGMV_MIR_PairCal_P20 - M15_Wohlers_BT_P20`, `M16 - M14_PDS_PLS1_P20`, and `M18_RGMV_MIR_SBC_L - M17_PLS1_SBC_L` across `L ∈ {5, 10, 20}`.
3. **"Aligned-but-Wrong" Embedding Diagnostic:**
   - For every representation-learning arm (`M05`–`M09`, `M11`, `M12`, `M15`), compute 5-fold coordinate-block-grouped logistic-probe balanced accuracy distinguishing `X_src` vs `X_tgt` embeddings on `T` (`Domain_BalAcc`, where `0.50` = scanner-invariant, `1.00` = completely separable) alongside `Macro-NRMSE` and per-property `RMSEP`.
4. **Physical Compositional Closure Diagnostic:**
   - Mean absolute closure discrepancy $\text{Mean}(|\hat{y}_{\text{clay}} + \hat{y}_{\text{silt}} + \hat{y}_{\text{sand}} - 100|)$ (`wt.%`) and violation rate exceeding $\tau_B$ across all `18` arms.
