"""Privileged B-only MIR teacher, Redundancy-Gated Multi-View CNNs, CORAL/RSD, and Wohlers-BT."""

from __future__ import annotations

import copy
from pathlib import Path
import random
import sys
import numpy as np
from sklearn.cross_decomposition import PLSRegression
import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_g import PROTOCOL_VERSION, TARGET_KEYS, derive_int_seed
from paper_g.views_and_chemometrics import (
    VIEW_NAMES,
    apply_shrunk_sbc_multi,
    deterministic_block_folds,
    fit_shrunk_sbc_multi,
)

CLAY_IDX = TARGET_KEYS.index("clay")
SILT_IDX = TARGET_KEYS.index("silt")
SAND_IDX = TARGET_KEYS.index("sand")


def set_deterministic_torch(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def fit_privileged_mir_teacher_on_B(
    soil_ids_B: list[str],
    Y_B: np.ndarray,
    block_ids_B: list[str],
    soil_ids_B_mir: list[str],
    X_B_mir: np.ndarray,
    seed_token: str,
) -> dict:
    """Fit privileged MIR latent teacher strictly on B soils that have matched MIR.

    Returns latent matrix H_mir aligned to B rows (shape N_B x k_mir), boolean mask has_mir,
    and teacher metadata. Zero non-B MIR rows are ever accessed.
    """
    mir_index_map = {s: idx for idx, s in enumerate(soil_ids_B_mir)}
    present_idx_B = [i for i, s in enumerate(soil_ids_B) if s in mir_index_map]
    present_idx_mir = [mir_index_map[soil_ids_B[i]] for i in present_idx_B]

    X_m = np.asarray(X_B_mir[present_idx_mir], dtype=np.float64)
    Y_m = np.asarray(Y_B[present_idx_B], dtype=np.float64)
    blks_m = [block_ids_B[i] for i in present_idx_B]

    # Per-spectrum SNV + B_mir band z-score
    row_mu = X_m.mean(axis=1, keepdims=True)
    row_sd = np.maximum(X_m.std(axis=1, keepdims=True), 1e-8)
    X_snv = (X_m - row_mu) / row_sd
    col_mu = X_snv.mean(axis=0, keepdims=True)
    col_sd = np.maximum(X_snv.std(axis=0, keepdims=True), 1e-8)
    X_std = (X_snv - col_mu) / col_sd

    y_mu = Y_m.mean(axis=0, keepdims=True)
    y_sd = np.maximum(Y_m.std(axis=0, keepdims=True), 1e-8)
    Y_std = (Y_m - y_mu) / y_sd

    folds = deterministic_block_folds(blks_m, n_splits=5, seed_token=f"mir_teacher::{seed_token}")
    comp_grid = (8, 12, 16, 20, 24)
    best_k = 16
    best_mse = float("inf")
    oof_r2_per_target = None

    for k in comp_grid:
        oof = np.zeros_like(Y_std)
        for f in range(5):
            va = folds == f
            tr = ~va
            pls = PLSRegression(n_components=k, scale=False)
            pls.fit(X_std[tr], Y_std[tr])
            oof[va] = pls.predict(X_std[va])
        mse = float(np.mean((Y_std - oof) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_k = k
            oof_r2_per_target = [
                float(1.0 - np.sum((Y_std[:, j] - oof[:, j]) ** 2) / max(np.sum((Y_std[:, j] - Y_std[:, j].mean()) ** 2), 1e-12))
                for j in range(Y_std.shape[1])
            ]

    pls_full = PLSRegression(n_components=best_k, scale=False)
    pls_full.fit(X_std, Y_std)
    scores = pls_full.x_scores_.astype(np.float64)  # (N_mir, best_k)
    s_mu = scores.mean(axis=0, keepdims=True)
    s_sd = np.maximum(scores.std(axis=0, keepdims=True), 1e-8)
    scores_norm = (scores - s_mu) / s_sd

    H_mir_B = np.zeros((len(soil_ids_B), best_k), dtype=np.float32)
    has_mir_mask = np.zeros(len(soil_ids_B), dtype=np.float32)
    for loc_i, b_i in enumerate(present_idx_B):
        H_mir_B[b_i] = scores_norm[loc_i].astype(np.float32)
        has_mir_mask[b_i] = 1.0

    return {
        "H_mir_B": H_mir_B,
        "has_mir_mask": has_mir_mask,
        "k_mir": int(best_k),
        "mir_oof_std_mse": float(best_mse),
        "mir_oof_r2_per_target": dict(zip(TARGET_KEYS, oof_r2_per_target)),
        "n_b_mir_used": int(len(present_idx_B)),
    }


class SpectralViewStem(nn.Module):
    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, stride=3, padding=4),
            nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=7, stride=3, padding=3),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(16),
        )
        self.proj = nn.Sequential(
            nn.Linear(32 * 16, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.unsqueeze(1)).flatten(1)
        return self.proj(h)


class MultiViewSoilNet(nn.Module):
    """Unified backbone supporting STL/MTL single-view, Naive Multi-View, Redundancy-Gated MV, and MIR LUPI."""

    def __init__(
        self,
        mode: str,
        n_outputs: int = 7,
        latent_dim: int = 64,
        gate_w_mat: np.ndarray | None = None,
        agg_w_vec: np.ndarray | None = None,
        mir_dim: int = 16,
    ):
        super().__init__()
        self.mode = mode
        self.n_outputs = n_outputs
        self.latent_dim = latent_dim

        if mode in ("single_view", "wohlers_bt"):
            self.stems = nn.ModuleList([SpectralViewStem(latent_dim)])
        else:
            self.stems = nn.ModuleList([SpectralViewStem(latent_dim) for _ in range(len(VIEW_NAMES))])

        if mode == "rg_mv":
            assert gate_w_mat is not None and agg_w_vec is not None
            self.register_buffer("gate_w", torch.tensor(gate_w_mat, dtype=torch.float32))  # (4, 7)
            self.register_buffer("agg_w", torch.tensor(agg_w_vec, dtype=torch.float32))  # (4,)
            self.heads = nn.ModuleList([nn.Linear(latent_dim, 1) for _ in range(n_outputs)])
        else:
            self.head = nn.Linear(latent_dim, n_outputs)

        if mode == "wohlers_bt":
            self.bt_proj = nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.BatchNorm1d(latent_dim, affine=False),
            )
        self.mir_proj = nn.Linear(latent_dim, mir_dim)

    def encode_views(self, x_views: list[torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor]:
        if self.mode in ("single_view", "wohlers_bt"):
            z0 = self.stems[0](x_views[0])
            return [z0], z0
        zs = [stem(xv) for stem, xv in zip(self.stems, x_views)]
        if self.mode == "naive_mv":
            z_shared = torch.stack(zs, dim=0).mean(dim=0)
            return zs, z_shared
        # rg_mv
        z_stack = torch.stack(zs, dim=1)  # (N, 4, D)
        z_shared = torch.einsum("nvd,v->nd", z_stack, self.agg_w)
        return zs, z_shared

    def forward(self, x_views: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        zs, z_shared = self.encode_views(x_views)
        if self.mode == "rg_mv":
            z_stack = torch.stack(zs, dim=1)  # (N, 4, D)
            preds = []
            for j in range(self.n_outputs):
                h_j = torch.einsum("nvd,v->nd", z_stack, self.gate_w[:, j])
                preds.append(self.heads[j](h_j))
            y_pred_std = torch.cat(preds, dim=1)
        else:
            y_pred_std = self.head(z_shared)
        return y_pred_std, zs, z_shared


def _standardize_views_fit(views_B: dict[str, np.ndarray]) -> tuple[list[np.ndarray], dict]:
    stats = {}
    out = []
    for v in VIEW_NAMES:
        mu = views_B[v].mean(axis=0, keepdims=True)
        sd = np.maximum(views_B[v].std(axis=0, keepdims=True), 1e-6)
        stats[v] = (mu.astype(np.float32), sd.astype(np.float32))
        out.append(((views_B[v] - mu) / sd).astype(np.float32))
    return out, stats


def _standardize_views_apply(views_X: dict[str, np.ndarray], stats: dict) -> list[torch.Tensor]:
    out = []
    for v in VIEW_NAMES:
        mu, sd = stats[v]
        arr = ((views_X[v].astype(np.float32) - mu) / sd).astype(np.float32)
        out.append(torch.from_numpy(arr))
    return out


def _vicreg_var_floor(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return torch.mean(F.relu(1.0 - std))


def _coral_loss(z_s: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    d = z_s.shape[1]
    ms = z_s.mean(dim=0)
    mt = z_t.mean(dim=0)
    cs = ((z_s - ms).T @ (z_s - ms)) / max(z_s.shape[0] - 1, 1)
    ct = ((z_t - mt).T @ (z_t - mt)) / max(z_t.shape[0] - 1, 1)
    return torch.mean((ms - mt) ** 2) + torch.sum((cs - ct) ** 2) / (4.0 * d * d)


def _rsd_loss(z_s: torch.Tensor, z_t: torch.Tensor, k_sub: int = 8) -> torch.Tensor:
    """Representation Subspace Distance (Chen et al., 2021, ICML) — scale-preserving subspace alignment."""
    k = min(k_sub, z_s.shape[0] - 1, z_t.shape[0] - 1, z_s.shape[1])
    if k < 2:
        return torch.tensor(0.0, dtype=z_s.dtype)
    # Orthonormal feature subspaces without penalizing feature norm scale
    _, _, vhs = torch.linalg.svd(z_s - z_s.mean(dim=0, keepdim=True), full_matrices=False)
    _, _, vht = torch.linalg.svd(z_t - z_t.mean(dim=0, keepdim=True), full_matrices=False)
    Us = vhs[:k].T  # (D, k)
    Ut = vht[:k].T  # (D, k)
    u_pa, s_pa, vt_pa = torch.linalg.svd(Us.T @ Ut, full_matrices=False)
    s_clamp = torch.clamp(s_pa, -1.0 + 1e-6, 1.0 - 1e-6)
    sin_theta = torch.sqrt(torch.clamp(1.0 - s_clamp ** 2, min=1e-8))
    base_mismatch = torch.norm(torch.abs(u_pa) - torch.abs(vt_pa.T), p="fro")
    return torch.mean(sin_theta) + 0.1 * base_mismatch / k


def _barlow_twins_loss(z1: torch.Tensor, z2: torch.Tensor, off_diag_weight: float = 0.01) -> torch.Tensor:
    n, d = z1.shape
    if n < 4:
        return 1.0 - F.cosine_similarity(z1, z2, dim=1).mean()
    z1_n = (z1 - z1.mean(dim=0, keepdim=True)) / (z1.std(dim=0, unbiased=False, keepdim=True) + 1e-5)
    z2_n = (z2 - z2.mean(dim=0, keepdim=True)) / (z2.std(dim=0, unbiased=False, keepdim=True) + 1e-5)
    c = (z1_n.T @ z2_n) / n
    diag = torch.diagonal(c)
    on_diag = torch.mean((diag - 1.0) ** 2)
    off_mask = ~torch.eye(d, dtype=torch.bool, device=c.device)
    off_diag = torch.mean(c[off_mask] ** 2)
    return on_diag + off_diag_weight * off_diag


def train_source_neural_arm(
    arm_id: str,
    views_B: dict[str, np.ndarray],
    Y_B: np.ndarray,
    block_ids_B: list[str],
    redundancy_info: dict,
    mir_teacher: dict | None,
    seed_token: str,
    use_naive_mv: bool = False,
    use_rg_mv: bool = False,
    use_mir: bool = False,
    use_phys_closure: bool = False,
    single_task: bool = False,
    epochs: int = 85,
    batch_size: int = 64,
    lr: float = 1.5e-3,
) -> dict:
    """Train deterministic B-only neural arm with 5-fold block validation split (fold 0 = val)."""
    seed_int = derive_int_seed(PROTOCOL_VERSION, "neural_arm", arm_id, seed_token)
    set_deterministic_torch(seed_int)

    folds = deterministic_block_folds(block_ids_B, n_splits=6, seed_token=f"valsplit::{seed_token}")
    va_mask = folds == 0
    tr_mask = ~va_mask

    # Fit view and target scalers strictly on tr_mask inside B!
    tr_views_dict = {v: views_B[v][tr_mask] for v in VIEW_NAMES}
    _, v_stats = _standardize_views_fit(tr_views_dict)
    x_all = _standardize_views_apply(views_B, v_stats)

    y_mu = Y_B[tr_mask].mean(axis=0, keepdims=True).astype(np.float32)
    y_sd = np.maximum(Y_B[tr_mask].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    Y_std_all = torch.from_numpy(((Y_B.astype(np.float32) - y_mu) / y_sd).astype(np.float32))
    y_mu_t = torch.from_numpy(y_mu)
    y_sd_t = torch.from_numpy(y_sd)

    tex_sum_tr = Y_B[tr_mask, CLAY_IDX] + Y_B[tr_mask, SILT_IDX] + Y_B[tr_mask, SAND_IDX]
    tau_B = float(np.quantile(np.abs(tex_sum_tr - 100.0), 0.90))

    tr_idx = np.where(tr_mask)[0]
    va_idx = np.where(va_mask)[0]

    if single_task:
        stl_models = []
        best_epochs = []
        for j in range(Y_B.shape[1]):
            set_deterministic_torch(derive_int_seed(seed_int, "stl_target", j))
            net = MultiViewSoilNet(mode="single_view", n_outputs=1, latent_dim=64)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
            best_state = copy.deepcopy(net.state_dict())
            best_va = float("inf")
            best_ep = 0
            for ep in range(epochs):
                net.train()
                perm = tr_idx.copy()
                rng = np.random.RandomState(derive_int_seed(seed_int, j, ep))
                rng.shuffle(perm)
                for start in range(0, len(perm), batch_size):
                    b_i = perm[start : start + batch_size]
                    opt.zero_grad()
                    pred_j, _, _ = net([x_all[0][b_i]])
                    loss = F.mse_loss(pred_j[:, 0], Y_std_all[b_i, j])
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    va_p, _, _ = net([x_all[0][va_idx]])
                    va_l = float(F.mse_loss(va_p[:, 0], Y_std_all[va_idx, j]).item())
                if va_l < best_va:
                    best_va = va_l
                    best_state = copy.deepcopy(net.state_dict())
                    best_ep = ep + 1
            net.load_state_dict(best_state)
            net.eval()
            stl_models.append(net)
            best_epochs.append(best_ep)
        return {
            "kind": "stl_cnn",
            "stl_models": stl_models,
            "v_stats": v_stats,
            "y_mu": y_mu,
            "y_sd": y_sd,
            "tau_B": tau_B,
            "best_epochs": best_epochs,
        }

    gate_w = np.asarray(redundancy_info["gate_weight_matrix"], dtype=np.float32)
    agg_w = np.asarray(redundancy_info["aggregate_view_weights"], dtype=np.float32)
    cons_w = torch.tensor(redundancy_info["consistency_gate_weights"], dtype=torch.float32)
    mir_dim = int(mir_teacher["k_mir"]) if (use_mir and mir_teacher is not None) else 16

    mode = "rg_mv" if use_rg_mv else ("naive_mv" if use_naive_mv else "single_view")
    net = MultiViewSoilNet(mode=mode, n_outputs=7, latent_dim=64, gate_w_mat=gate_w, agg_w_vec=agg_w, mir_dim=mir_dim)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)

    H_mir_t = torch.from_numpy(mir_teacher["H_mir_B"]) if (use_mir and mir_teacher is not None) else None
    mir_mask_t = torch.from_numpy(mir_teacher["has_mir_mask"]) if (use_mir and mir_teacher is not None) else None

    best_state = copy.deepcopy(net.state_dict())
    best_va = float("inf")
    best_ep = 0

    for ep in range(epochs):
        net.train()
        perm = tr_idx.copy()
        rng = np.random.RandomState(derive_int_seed(seed_int, "ep", ep))
        rng.shuffle(perm)
        for start in range(0, len(perm), batch_size):
            b_i = perm[start : start + batch_size]
            opt.zero_grad()
            xb = [xv[b_i] for xv in x_all]
            pred_std, zs, z_shared = net(xb)
            loss = F.mse_loss(pred_std, Y_std_all[b_i])

            if use_naive_mv:
                cons_terms = [1.0 - F.cosine_similarity(zs[0], zs[v], dim=1).mean() + 0.1 * _vicreg_var_floor(zs[v]) for v in range(1, 4)]
                loss = loss + 0.25 * sum(cons_terms) / 3.0
            elif use_rg_mv:
                cons_terms = [
                    cons_w[v] * (1.0 - F.cosine_similarity(zs[0], zs[v], dim=1).mean()) + 0.05 * _vicreg_var_floor(zs[v])
                    for v in range(1, 4)
                ]
                loss = loss + 0.15 * sum(cons_terms) / 3.0

            if use_mir and H_mir_t is not None and mir_mask_t is not None:
                m_w = mir_mask_t[b_i]
                if float(m_w.sum().item()) > 0.5:
                    z_to_mir = net.mir_proj(z_shared)
                    h_tgt = H_mir_t[b_i]
                    cos_d = 1.0 - F.cosine_similarity(z_to_mir, h_tgt, dim=1)
                    l1_d = F.smooth_l1_loss(z_to_mir, h_tgt, reduction="none").mean(dim=1)
                    mir_loss = torch.sum(m_w * (0.5 * cos_d + 0.5 * l1_d)) / torch.clamp(m_w.sum(), min=1.0)
                    loss = loss + 0.30 * mir_loss

            if use_phys_closure:
                y_phys = pred_std * y_sd_t + y_mu_t
                tex_hat = y_phys[:, CLAY_IDX] + y_phys[:, SILT_IDX] + y_phys[:, SAND_IDX]
                viol = F.relu(torch.abs(tex_hat - 100.0) - tau_B)
                loss = loss + 0.02 * torch.mean((viol / 5.0) ** 2)

            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            xva = [xv[va_idx] for xv in x_all]
            va_pred, _, _ = net(xva)
            va_loss = float(F.mse_loss(va_pred, Y_std_all[va_idx]).item())
        if va_loss < best_va:
            best_va = va_loss
            best_state = copy.deepcopy(net.state_dict())
            best_ep = ep + 1

    net.load_state_dict(best_state)
    net.eval()
    return {
        "kind": "multiview_cnn",
        "net": net,
        "v_stats": v_stats,
        "y_mu": y_mu,
        "y_sd": y_sd,
        "tau_B": tau_B,
        "best_epoch": int(best_ep),
        "best_val_std_mse": float(best_va),
    }


def adapt_unsupervised_neural_arm(
    base_bundle: dict,
    views_B: dict[str, np.ndarray],
    Y_B: np.ndarray,
    block_ids_B: list[str],
    views_U: dict[str, np.ndarray],
    mir_teacher: dict,
    align_kind: str,
    seed_token: str,
    epochs: int = 30,
) -> dict:
    """Adapt M09 on U = 20 unlabelled target blocks using either CORAL or scale-preserving RSD."""
    seed_int = derive_int_seed(PROTOCOL_VERSION, "adapt_u20", align_kind, seed_token)
    set_deterministic_torch(seed_int)

    net = copy.deepcopy(base_bundle["net"])
    v_stats = base_bundle["v_stats"]
    y_mu = base_bundle["y_mu"]
    y_sd = base_bundle["y_sd"]
    tau_B = base_bundle["tau_B"]

    x_B = _standardize_views_apply(views_B, v_stats)
    x_U = _standardize_views_apply(views_U, v_stats)
    Y_std_B = torch.from_numpy(((Y_B.astype(np.float32) - y_mu) / y_sd).astype(np.float32))
    y_mu_t = torch.from_numpy(y_mu)
    y_sd_t = torch.from_numpy(y_sd)
    H_mir_t = torch.from_numpy(mir_teacher["H_mir_B"])
    mir_mask_t = torch.from_numpy(mir_teacher["has_mir_mask"])

    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-3)
    n_b = len(Y_B)

    for ep in range(epochs):
        net.train()
        perm = np.arange(n_b)
        rng = np.random.RandomState(derive_int_seed(seed_int, ep))
        rng.shuffle(perm)
        for start in range(0, n_b, 64):
            b_i = perm[start : start + 64]
            if len(b_i) < 12:
                continue
            opt.zero_grad()
            pred_b, _, z_b = net([xv[b_i] for xv in x_B])
            _, _, z_u = net(x_U)
            loss = F.mse_loss(pred_b, Y_std_B[b_i])

            m_w = mir_mask_t[b_i]
            if float(m_w.sum().item()) > 0.5:
                z_to_mir = net.mir_proj(z_b)
                cos_d = 1.0 - F.cosine_similarity(z_to_mir, H_mir_t[b_i], dim=1)
                loss = loss + 0.20 * torch.sum(m_w * cos_d) / torch.clamp(m_w.sum(), min=1.0)

            y_phys = pred_b * y_sd_t + y_mu_t
            viol = F.relu(torch.abs(y_phys[:, CLAY_IDX] + y_phys[:, SILT_IDX] + y_phys[:, SAND_IDX] - 100.0) - tau_B)
            loss = loss + 0.02 * torch.mean((viol / 5.0) ** 2)

            if align_kind == "coral":
                loss = loss + 0.35 * _coral_loss(z_b, z_u)
            elif align_kind == "rsd":
                loss = loss + 0.20 * _rsd_loss(z_b, z_u, k_sub=8)
            else:
                raise ValueError(f"Unknown align_kind: {align_kind}")

            loss.backward()
            opt.step()

    net.eval()
    return {
        "kind": "multiview_cnn",
        "net": net,
        "v_stats": v_stats,
        "y_mu": y_mu,
        "y_sd": y_sd,
        "tau_B": tau_B,
        "align_kind": align_kind,
    }


def train_wohlers_bt_p20(
    views_B: dict[str, np.ndarray],
    Y_B: np.ndarray,
    block_ids_B: list[str],
    views_P_src: dict[str, np.ndarray],
    views_P_tgt: dict[str, np.ndarray],
    seed_token: str,
    epochs: int = 85,
) -> dict:
    """Device-paired Barlow Twins + 7-output regression head (Wohlers et al., 2026 competitor)."""
    seed_int = derive_int_seed(PROTOCOL_VERSION, "wohlers_bt_p20", seed_token)
    set_deterministic_torch(seed_int)

    folds = deterministic_block_folds(block_ids_B, n_splits=6, seed_token=f"valsplit::{seed_token}")
    va_mask = folds == 0
    tr_mask = ~va_mask

    _, v_stats = _standardize_views_fit({v: views_B[v][tr_mask] for v in VIEW_NAMES})
    x_B = _standardize_views_apply(views_B, v_stats)
    x_Ps = _standardize_views_apply(views_P_src, v_stats)
    x_Pt = _standardize_views_apply(views_P_tgt, v_stats)

    y_mu = Y_B[tr_mask].mean(axis=0, keepdims=True).astype(np.float32)
    y_sd = np.maximum(Y_B[tr_mask].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    Y_std_B = torch.from_numpy(((Y_B.astype(np.float32) - y_mu) / y_sd).astype(np.float32))

    net = MultiViewSoilNet(mode="wohlers_bt", n_outputs=7, latent_dim=64)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-3)

    tr_idx = np.where(tr_mask)[0]
    va_idx = np.where(va_mask)[0]
    best_state = copy.deepcopy(net.state_dict())
    best_va = float("inf")

    for ep in range(epochs):
        net.train()
        perm = tr_idx.copy()
        rng = np.random.RandomState(derive_int_seed(seed_int, ep))
        rng.shuffle(perm)
        for start in range(0, len(perm), 64):
            b_i = perm[start : start + 64]
            opt.zero_grad()
            pred_b, _, _ = net([x_B[0][b_i]])
            _, _, z_ps = net([x_Ps[0]])
            _, _, z_pt = net([x_Pt[0]])
            bt_loss = _barlow_twins_loss(net.bt_proj(z_ps), net.bt_proj(z_pt), off_diag_weight=0.01)
            loss = F.mse_loss(pred_b, Y_std_B[b_i]) + 0.15 * bt_loss
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            va_p, _, _ = net([x_B[0][va_idx]])
            va_l = float(F.mse_loss(va_p, Y_std_B[va_idx]).item())
        if va_l < best_va:
            best_va = va_l
            best_state = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    net.eval()
    return {
        "kind": "multiview_cnn",
        "net": net,
        "v_stats": v_stats,
        "y_mu": y_mu,
        "y_sd": y_sd,
    }


def predict_neural_bundle(views_X: dict[str, np.ndarray], bundle: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """Return predictions in original physical units (N, 7) and shared latent embeddings (N, 64)."""
    x_t = _standardize_views_apply(views_X, bundle["v_stats"])
    y_mu = bundle["y_mu"]
    y_sd = bundle["y_sd"]

    if bundle["kind"] == "stl_cnn":
        preds = []
        with torch.no_grad():
            for net in bundle["stl_models"]:
                net.eval()
                p_j, _, _ = net([x_t[0]])
                preds.append(p_j.numpy())
        pred_std = np.concatenate(preds, axis=1)
        return (pred_std * y_sd + y_mu).astype(np.float64), None

    net = bundle["net"]
    net.eval()
    with torch.no_grad():
        pred_std, _, z_shared = net(x_t)
    y_phys = (pred_std.numpy() * y_sd + y_mu).astype(np.float64)
    return y_phys, z_shared.numpy().astype(np.float64)


def fit_pair_prediction_calibration(
    base_bundle: dict,
    views_P_src: dict[str, np.ndarray],
    views_P_tgt: dict[str, np.ndarray],
    block_ids_P: list[str],
    y_center_B: np.ndarray,
) -> dict:
    """Fit M16 Ridge-shrunk prediction-space calibration mapping M09(X_P,tgt) -> M09(X_P,src)."""
    y_ps, _ = predict_neural_bundle(views_P_src, base_bundle)
    y_pt, _ = predict_neural_bundle(views_P_tgt, base_bundle)
    return fit_shrunk_sbc_multi(y_pt, y_ps, block_ids_P, y_center_B)


def predict_pair_calibrated_bundle(views_X: dict[str, np.ndarray], base_bundle: dict, cal: dict) -> tuple[np.ndarray, np.ndarray | None]:
    raw_pred, z = predict_neural_bundle(views_X, base_bundle)
    return apply_shrunk_sbc_multi(raw_pred, cal), z
