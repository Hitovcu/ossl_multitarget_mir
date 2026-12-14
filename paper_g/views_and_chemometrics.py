"""Deterministic spectral views, source-only redundancy gate, and chemometric models."""

from __future__ import annotations

from pathlib import Path
import random
import sys
import numpy as np
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge, RidgeCV

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_g import PROTOCOL_VERSION, TARGET_KEYS, derive_int_seed

VIEW_NAMES = ("V0_raw", "V1_snv", "V2_sg_d1", "V3_haar")
PLS_COMP_GRID = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20)
DIPLS_GAMMA_GRID = (0.0, 0.1, 1.0, 10.0, 100.0, 500.0)


def haar_multiscale_3level(X: np.ndarray) -> np.ndarray:
    """Deterministic 3-level orthogonal Haar decomposition without external wavelets dependency."""
    cur = np.asarray(X, dtype=np.float64)
    details = []
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for _ in range(3):
        if cur.shape[1] % 2 == 1:
            cur = np.concatenate([cur, cur[:, -1:]], axis=1)
        even = cur[:, 0::2]
        odd = cur[:, 1::2]
        approx = (even + odd) * inv_sqrt2
        detail = (even - odd) * inv_sqrt2
        details.append(detail)
        cur = approx
    # Concatenate coarse approximation + details from coarse to fine: 76 + 76 + 151 + 301 = 604
    return np.concatenate([cur, details[2], details[1], details[0]], axis=1)


def compute_four_views(X: np.ndarray) -> dict[str, np.ndarray]:
    """Per-spectrum deterministic view dictionary requiring zero cross-sample statistics."""
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=1, keepdims=True)
    sd = np.maximum(X.std(axis=1, keepdims=True), 1e-8)
    snv = (X - mu) / sd
    sg_d1 = savgol_filter(X, window_length=11, polyorder=2, deriv=1, delta=2.0, axis=1)
    haar = haar_multiscale_3level(X)
    return {
        "V0_raw": X,
        "V1_snv": snv,
        "V2_sg_d1": sg_d1,
        "V3_haar": haar,
    }


def deterministic_block_folds(block_ids: list[str], n_splits: int = 5, seed_token: str = "cv") -> np.ndarray:
    """Assign each coordinate block to exactly one fold while balancing sample counts."""
    uniq = sorted(set(block_ids))
    rng = random.Random(derive_int_seed(PROTOCOL_VERSION, "block_folds", seed_token, n_splits))
    rng.shuffle(uniq)
    counts = {}
    for b in block_ids:
        counts[b] = counts.get(b, 0) + 1
    # Sort shuffled blocks descending by size (ties broken by shuffled position) for greedy balance
    ordered = sorted(range(len(uniq)), key=lambda idx: -counts[uniq[idx]])
    fold_totals = [0] * n_splits
    block_to_fold = {}
    for idx in ordered:
        b = uniq[idx]
        best_f = min(range(n_splits), key=lambda f: (fold_totals[f], f))
        block_to_fold[b] = best_f
        fold_totals[best_f] += counts[b]
    return np.array([block_to_fold[b] for b in block_ids], dtype=int)


def compute_source_view_redundancy(
    views_B: dict[str, np.ndarray],
    Y_B: np.ndarray,
    block_ids_B: list[str],
    seed_token: str,
) -> dict:
    """Compute B-only 5-fold block-OOF R2 and Tosh-inspired view-redundancy gate weights."""
    folds = deterministic_block_folds(block_ids_B, n_splits=5, seed_token=f"redundancy::{seed_token}")
    n_samples, n_targets = Y_B.shape
    y_mu = Y_B.mean(axis=0, keepdims=True)
    y_sd = np.maximum(Y_B.std(axis=0, keepdims=True), 1e-8)
    Y_std = (Y_B - y_mu) / y_sd

    alphas = np.logspace(-3, 4, 16)
    oof_r2 = np.zeros((len(VIEW_NAMES), n_targets), dtype=np.float64)

    for v_idx, v_name in enumerate(VIEW_NAMES):
        Xv = views_B[v_name]
        oof_pred = np.zeros_like(Y_std)
        for f in range(5):
            val_m = folds == f
            tr_m = ~val_m
            x_mu = Xv[tr_m].mean(axis=0, keepdims=True)
            x_sd = np.maximum(Xv[tr_m].std(axis=0, keepdims=True), 1e-8)
            X_tr = (Xv[tr_m] - x_mu) / x_sd
            X_va = (Xv[val_m] - x_mu) / x_sd
            reg = RidgeCV(alphas=alphas)
            reg.fit(X_tr, Y_std[tr_m])
            oof_pred[val_m] = reg.predict(X_va)
        for j in range(n_targets):
            sse = float(np.sum((Y_std[:, j] - oof_pred[:, j]) ** 2))
            sst = float(np.sum((Y_std[:, j] - Y_std[:, j].mean()) ** 2))
            oof_r2[v_idx, j] = 1.0 - sse / max(sst, 1e-12)

    # Redundancy ratios r_{v,j} and gated weights w_{v,j}
    max_r2 = np.maximum(np.max(oof_r2, axis=0, keepdims=True), 1e-3)
    r_mat = np.maximum(0.0, oof_r2) / max_r2  # shape (4, 7)
    admissible = (r_mat >= 0.80).astype(np.float64)
    raw_w = admissible * (r_mat ** 2)
    denom = np.maximum(raw_w.sum(axis=0, keepdims=True), 1e-12)
    w_mat = raw_w / denom  # shape (4, 7), columns sum to 1.0

    w_bar = w_mat.mean(axis=1)  # shape (4,)
    w_cons_tilde = np.min(r_mat ** 2, axis=1)  # shape (4,)
    best_view_idx = np.argmax(oof_r2, axis=0).tolist()
    best_view_names = [VIEW_NAMES[i] for i in best_view_idx]

    return {
        "view_names": list(VIEW_NAMES),
        "target_keys": list(TARGET_KEYS),
        "oof_r2_matrix": oof_r2.tolist(),
        "redundancy_ratio_matrix": r_mat.tolist(),
        "gate_weight_matrix": w_mat.tolist(),
        "aggregate_view_weights": w_bar.tolist(),
        "consistency_gate_weights": w_cons_tilde.tolist(),
        "best_view_idx_per_target": best_view_idx,
        "best_view_name_per_target": best_view_names,
    }


def _fit_single_pls1_cv(X: np.ndarray, y: np.ndarray, folds: np.ndarray, comp_grid=PLS_COMP_GRID) -> dict:
    best_k = comp_grid[0]
    best_mse = float("inf")
    for k in comp_grid:
        if k >= min(X.shape[0] - int(np.max(np.bincount(folds))), X.shape[1]):
            continue
        oof = np.zeros_like(y, dtype=np.float64)
        for f in range(int(folds.max()) + 1):
            va = folds == f
            tr = ~va
            pls = PLSRegression(n_components=k, scale=False)
            pls.fit(X[tr], y[tr])
            oof[va] = pls.predict(X[va]).ravel()
        mse = float(np.mean((y - oof) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_k = k
    pls_full = PLSRegression(n_components=best_k, scale=False)
    pls_full.fit(X, y)
    coef = pls_full.coef_.ravel().astype(np.float64)
    intercept = float(pls_full._y_mean.ravel()[0] - np.dot(pls_full._x_mean.ravel(), coef))
    return {"n_components": int(best_k), "cv_mse": best_mse, "coef": coef, "intercept": intercept}


def fit_pls1_per_target(X_B: np.ndarray, Y_B: np.ndarray, block_ids_B: list[str], seed_token: str) -> dict:
    folds = deterministic_block_folds(block_ids_B, n_splits=5, seed_token=f"pls1::{seed_token}")
    models = []
    coefs = []
    intercepts = []
    for j in range(Y_B.shape[1]):
        m = _fit_single_pls1_cv(X_B, Y_B[:, j], folds)
        models.append({"target": TARGET_KEYS[j], "n_components": m["n_components"], "cv_mse": m["cv_mse"]})
        coefs.append(m["coef"])
        intercepts.append(m["intercept"])
    return {
        "coef_matrix": np.stack(coefs, axis=1),  # (P, 7)
        "intercept_vec": np.array(intercepts, dtype=np.float64),  # (7,)
        "meta": models,
    }


def predict_linear_multi(X: np.ndarray, model: dict) -> np.ndarray:
    return X @ model["coef_matrix"] + model["intercept_vec"][None, :]


def fit_pls2_joint(X_B: np.ndarray, Y_B: np.ndarray, block_ids_B: list[str], seed_token: str) -> dict:
    folds = deterministic_block_folds(block_ids_B, n_splits=5, seed_token=f"pls2::{seed_token}")
    y_mu = Y_B.mean(axis=0, keepdims=True)
    y_sd = np.maximum(Y_B.std(axis=0, keepdims=True), 1e-8)
    Y_std = (Y_B - y_mu) / y_sd

    best_k = PLS_COMP_GRID[0]
    best_mse = float("inf")
    for k in PLS_COMP_GRID:
        oof = np.zeros_like(Y_std)
        for f in range(5):
            va = folds == f
            tr = ~va
            pls = PLSRegression(n_components=k, scale=False)
            pls.fit(X_B[tr], Y_std[tr])
            oof[va] = pls.predict(X_B[va])
        mse = float(np.mean((Y_std - oof) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_k = k

    pls_full = PLSRegression(n_components=best_k, scale=False)
    pls_full.fit(X_B, Y_std)
    # sklearn PLSRegression: Y_std_hat = (X - x_mean) @ coef_T + y_std_mean (coef_ has shape (n_targets, n_features) in sklearn>=1.3)
    raw_coef = pls_full.coef_
    if raw_coef.shape == (Y_B.shape[1], X_B.shape[1]):
        B_std = raw_coef.T
    else:
        B_std = raw_coef
    coef_mat = B_std * y_sd  # (P, 7)
    y_hat_mean = y_mu.ravel() + pls_full._y_mean.ravel() * y_sd.ravel()
    intercept_vec = y_hat_mean - (pls_full._x_mean.ravel() @ coef_mat)
    return {
        "coef_matrix": coef_mat.astype(np.float64),
        "intercept_vec": intercept_vec.astype(np.float64),
        "meta": {"n_components": int(best_k), "cv_std_mse": best_mse},
    }


def fit_pls1_bestview(
    views_B: dict[str, np.ndarray],
    Y_B: np.ndarray,
    block_ids_B: list[str],
    best_view_names: list[str],
    seed_token: str,
) -> dict:
    folds = deterministic_block_folds(block_ids_B, n_splits=5, seed_token=f"pls1_bv::{seed_token}")
    per_target = []
    for j, vname in enumerate(best_view_names):
        Xv = views_B[vname]
        # For V3_haar or scale-heterogeneous views, standardize per band inside CV and full fit
        if vname == "V3_haar":
            best_k = PLS_COMP_GRID[0]
            best_mse = float("inf")
            for k in PLS_COMP_GRID:
                oof = np.zeros(len(Y_B), dtype=np.float64)
                for f in range(5):
                    va = folds == f
                    tr = ~va
                    mu = Xv[tr].mean(axis=0, keepdims=True)
                    sd = np.maximum(Xv[tr].std(axis=0, keepdims=True), 1e-8)
                    pls = PLSRegression(n_components=k, scale=False)
                    pls.fit((Xv[tr] - mu) / sd, Y_B[tr, j])
                    oof[va] = pls.predict((Xv[va] - mu) / sd).ravel()
                mse = float(np.mean((Y_B[:, j] - oof) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_k = k
            mu = Xv.mean(axis=0)
            sd = np.maximum(Xv.std(axis=0), 1e-8)
            pls_full = PLSRegression(n_components=best_k, scale=False)
            pls_full.fit((Xv - mu) / sd, Y_B[:, j])
            c_scaled = pls_full.coef_.ravel().astype(np.float64)
            coef = c_scaled / sd
            intercept = float(pls_full._y_mean.ravel()[0] - np.dot(mu, coef) - np.dot(pls_full._x_mean.ravel(), c_scaled))
            m = {"n_components": int(best_k), "cv_mse": best_mse, "coef": coef, "intercept": intercept}
        else:
            m = _fit_single_pls1_cv(Xv, Y_B[:, j], folds)
        per_target.append(
            {
                "target": TARGET_KEYS[j],
                "view_name": vname,
                "n_components": m["n_components"],
                "cv_mse": m["cv_mse"],
                "coef": m["coef"],
                "intercept": m["intercept"],
            }
        )
    return {"per_target": per_target}


def predict_pls1_bestview(views_X: dict[str, np.ndarray], model: dict) -> np.ndarray:
    cols = []
    for entry in model["per_target"]:
        Xv = views_X[entry["view_name"]]
        cols.append(Xv @ entry["coef"] + entry["intercept"])
    return np.stack(cols, axis=1)


def _solve_dipls_weight(Xs: np.ndarray, ys: np.ndarray, Xu: np.ndarray, delta_mu: np.ndarray, gamma: float) -> np.ndarray:
    """Exact subspace eigh + Woodbury solver for (I + (gamma/scale)*K_disc) w = Xs^T ys / (ys^T ys)."""
    rhs = (Xs.T @ ys) / max(float(ys @ ys), 1e-12)
    if gamma <= 0.0:
        return rhs
    n_s, p = Xs.shape
    n_u = Xu.shape[0]
    if n_s + n_u + 1 < p:
        # Exact thin-QR reduction to active subspace span(Xs^T, Xu^T, delta_mu)
        A_s = Xs.T / np.sqrt(max(n_s - 1, 1))
        A_u = Xu.T / np.sqrt(max(n_u - 1, 1))
        M = np.hstack([A_s, A_u, delta_mu[:, None]])  # (p, m)
        Q, R = np.linalg.qr(M, mode="reduced")  # Q: (p, r), R: (r, m)
        r_s = R[:, :n_s]
        r_u = R[:, n_s : n_s + n_u]
        r_d = R[:, -1]
        small_diff = r_s @ r_s.T - r_u @ r_u.T
        small_diff = 0.5 * (small_diff + small_diff.T)
        eigvals, eigvecs = np.linalg.eigh(small_diff)
        k_small = (eigvecs * np.abs(eigvals)) @ eigvecs.T + np.outer(r_d, r_d)
        scale = max(float(np.trace(k_small)) / p, 1e-10)
        c_reg = gamma / scale
        # Since K_disc = Q k_small Q^T and Q^T Q = I_r:
        # (I_p + c Q k_small Q^T)^{-1} rhs = rhs - Q (I_r - (I_r + c k_small)^{-1}) Q^T rhs
        q_rhs = Q.T @ rhs
        solved_sub = np.linalg.solve(np.eye(k_small.shape[0]) + c_reg * k_small, q_rhs)
        return rhs - Q @ (q_rhs - solved_sub)

    cov_S = (Xs.T @ Xs) / max(n_s - 1, 1)
    cov_U = (Xu.T @ Xu) / max(n_u - 1, 1)
    diff_cov = 0.5 * ((cov_S - cov_U) + (cov_S - cov_U).T)
    eigvals, eigvecs = np.linalg.eigh(diff_cov)
    psd_cov = (eigvecs * np.abs(eigvals)) @ eigvecs.T
    k_disc = psd_cov + np.outer(delta_mu, delta_mu)
    scale = max(float(np.trace(k_disc)) / p, 1e-10)
    reg_mat = np.eye(p, dtype=np.float64) + (gamma / scale) * k_disc
    return np.linalg.solve(reg_mat, rhs)


def fit_dipls_path(
    X_S: np.ndarray, y_S: np.ndarray, X_U: np.ndarray, comp_list: tuple[int, ...], gamma: float
) -> dict[int, tuple[np.ndarray, float, float]]:
    """Compute exact NIPALS di-PLS solutions for all prefix component counts in a single pass."""
    X_S = np.asarray(X_S, dtype=np.float64)
    y_S = np.asarray(y_S, dtype=np.float64).ravel()
    X_U = np.asarray(X_U, dtype=np.float64)

    max_k = max(comp_list)
    mu_S0 = X_S.mean(axis=0)
    mu_U0 = X_U.mean(axis=0)
    y_mean = float(y_S.mean())

    Xs = X_S - mu_S0
    Xu = X_U - mu_U0
    ys = y_S - y_mean
    delta_mu = (mu_S0 - mu_U0).copy()
    p = Xs.shape[1]

    W = np.zeros((p, max_k), dtype=np.float64)
    P_load = np.zeros((p, max_k), dtype=np.float64)
    q_vec = np.zeros(max_k, dtype=np.float64)
    disc_vals = []
    out: dict[int, tuple[np.ndarray, float, float]] = {}
    comp_set = set(comp_list)

    for a in range(max_k):
        w = _solve_dipls_weight(Xs, ys, Xu, delta_mu, gamma)
        w_norm = float(np.linalg.norm(w))
        if w_norm < 1e-12:
            break
        w = w / w_norm

        t_s = Xs @ w
        t_u = Xu @ w
        denom_s = max(float(t_s @ t_s), 1e-12)
        denom_u = max(float(t_u @ t_u), 1e-12)

        p_s = (Xs.T @ t_s) / denom_s
        p_u = (Xu.T @ t_u) / denom_u
        q_a = float(ys @ t_s) / denom_s

        if gamma > 0.0:
            X_pool = np.vstack([Xs, Xu])
            t_pool = X_pool @ w
            p_comb = (X_pool.T @ t_pool) / max(float(t_pool @ t_pool), 1e-12)
        else:
            p_comb = p_s

        t_s_orig = (X_S - mu_S0) @ w
        t_u_orig = (X_U - mu_S0) @ w
        disc_vals.append(
            float(t_u_orig.mean() ** 2 + abs(np.var(t_s_orig, ddof=1) - np.var(t_u_orig, ddof=1)))
        )

        W[:, a] = w
        P_load[:, a] = p_comb
        q_vec[a] = q_a

        Xs = Xs - np.outer(t_s, p_s)
        Xu = Xu - np.outer(t_u, p_u)
        delta_mu = delta_mu - float(delta_mu @ w) * p_comb
        ys = ys - t_s * q_a

        k_cur = a + 1
        if k_cur in comp_set:
            Wk = W[:, :k_cur]
            Pk = P_load[:, :k_cur]
            qk = q_vec[:k_cur]
            ptw = Pk.T @ Wk
            r_mat = np.linalg.solve(ptw.T + 1e-12 * np.eye(k_cur), Wk.T).T
            coef = r_mat @ qk
            intercept = float(y_mean - np.dot(mu_S0, coef))
            out[k_cur] = (coef, intercept, float(np.mean(disc_vals)))

    for k_req in comp_list:
        if k_req not in out:
            last_k = max(out.keys())
            out[k_req] = out[last_k]
    return out


def fit_dipls_single(
    X_S: np.ndarray, y_S: np.ndarray, X_U: np.ndarray, n_components: int, gamma: float
) -> tuple[np.ndarray, float, float]:
    """Exact Domain-Invariant NIPALS PLS1 (Nikzad-Langerodi et al., 2018, Anal. Chem.)."""
    return fit_dipls_path(X_S, y_S, X_U, (n_components,), gamma)[n_components]


def fit_dipls_per_target(
    X_B: np.ndarray,
    Y_B: np.ndarray,
    block_ids_B: list[str],
    X_U: np.ndarray,
    seed_token: str,
) -> dict:
    """Select (n_components, gamma) per target using B 5-fold block-CV + Morozov discrepancy rule on U."""
    folds = deterministic_block_folds(block_ids_B, n_splits=5, seed_token=f"dipls::{seed_token}")
    comp_candidates = (4, 6, 8, 10, 12, 16)
    coefs, intercepts, meta = [], [], []

    for j in range(Y_B.shape[1]):
        y = Y_B[:, j]
        grid_records = []
        for gamma in DIPLS_GAMMA_GRID:
            oof_by_k = {k: np.zeros_like(y) for k in comp_candidates}
            for f in range(5):
                va = folds == f
                tr = ~va
                path_f = fit_dipls_path(X_B[tr], y[tr], X_U, comp_candidates, gamma)
                for k in comp_candidates:
                    c_f, b_f, _ = path_f[k]
                    oof_by_k[k][va] = X_B[va] @ c_f + b_f
            full_path = fit_dipls_path(X_B, y, X_U, comp_candidates, gamma)
            for k in comp_candidates:
                cv_mse = float(np.mean((y - oof_by_k[k]) ** 2))
                _, _, disc = full_path[k]
                grid_records.append((cv_mse, disc, k, gamma, full_path[k]))

        min_mse = min(r[0] for r in grid_records)
        eligible = [r for r in grid_records if r[0] <= 1.05 * min_mse]
        best = min(eligible, key=lambda r: (r[1], r[0]))
        best_c, best_b, best_disc = best[4]
        coefs.append(best_c)
        intercepts.append(best_b)
        meta.append(
            {
                "target": TARGET_KEYS[j],
                "n_components": int(best[2]),
                "gamma": float(best[3]),
                "cv_mse": float(best[0]),
                "score_discrepancy": float(best_disc),
            }
        )

    return {
        "coef_matrix": np.stack(coefs, axis=1),
        "intercept_vec": np.array(intercepts, dtype=np.float64),
        "meta": meta,
    }


def fit_epo_pls1(
    X_B: np.ndarray,
    Y_B: np.ndarray,
    block_ids_B: list[str],
    X_P_src: np.ndarray,
    X_P_tgt: np.ndarray,
    seed_token: str,
) -> dict:
    """External Parameter Orthogonalisation (Roger et al., 2003) + PLS1 per target."""
    D = X_P_tgt - X_P_src
    _, _, vt = np.linalg.svd(D, full_matrices=False)
    folds = deterministic_block_folds(block_ids_B, n_splits=5, seed_token=f"epo::{seed_token}")

    per_target = []
    for j in range(Y_B.shape[1]):
        y = Y_B[:, j]
        best_cfg = None
        best_score = float("inf")
        for k_epo in (1, 2, 3, 4):
            Vk = vt[:k_epo].T  # (P, k_epo)
            Q = np.eye(X_B.shape[1]) - Vk @ Vk.T
            X_B_proj = X_B @ Q
            m = _fit_single_pls1_cv(X_B_proj, y, folds, comp_grid=(4, 6, 8, 10, 12, 16))
            # Combined source OOF MSE + residual paired prediction discrepancy on P
            pred_p_src = (X_P_src @ Q) @ m["coef"] + m["intercept"]
            pred_p_tgt = (X_P_tgt @ Q) @ m["coef"] + m["intercept"]
            pair_mse = float(np.mean((pred_p_tgt - pred_p_src) ** 2))
            obj = m["cv_mse"] + pair_mse
            if obj < best_score:
                best_score = obj
                best_cfg = (k_epo, Q @ m["coef"], m["intercept"], m["n_components"], m["cv_mse"], pair_mse)
        per_target.append(
            {
                "target": TARGET_KEYS[j],
                "k_epo": int(best_cfg[0]),
                "n_components": int(best_cfg[3]),
                "cv_mse": float(best_cfg[4]),
                "pair_pred_mse": float(best_cfg[5]),
                "coef": best_cfg[1],
                "intercept": float(best_cfg[2]),
            }
        )
    return {
        "coef_matrix": np.stack([e["coef"] for e in per_target], axis=1),
        "intercept_vec": np.array([e["intercept"] for e in per_target], dtype=np.float64),
        "meta": [{k: v for k, v in e.items() if k != "coef"} for e in per_target],
    }


def fit_pds_transform(X_P_src: np.ndarray, X_P_tgt: np.ndarray, half_window: int = 5, alpha: float = 1.0) -> dict:
    """Piecewise Direct Standardisation (Wang et al., 1991) mapping X_tgt -> virtual X_src."""
    n_bands = X_P_src.shape[1]
    F_mat = np.zeros((n_bands, n_bands), dtype=np.float64)
    b_vec = np.zeros(n_bands, dtype=np.float64)
    for b in range(n_bands):
        lo = max(0, b - half_window)
        hi = min(n_bands, b + half_window + 1)
        reg = Ridge(alpha=alpha)
        reg.fit(X_P_tgt[:, lo:hi], X_P_src[:, b])
        F_mat[lo:hi, b] = reg.coef_
        b_vec[b] = float(reg.intercept_)
    return {"F_mat": F_mat, "b_vec": b_vec, "half_window": half_window, "alpha": alpha}


def apply_pds_transform(X_tgt: np.ndarray, pds: dict) -> np.ndarray:
    return X_tgt @ pds["F_mat"] + pds["b_vec"][None, :]


def fit_shrunk_sbc_multi(
    Y_pred_L: np.ndarray,
    Y_true_L: np.ndarray,
    block_ids_L: list[str],
    y_center_B: np.ndarray,
) -> dict:
    """Per-target LOO-block-selected Ridge-shrunk slope + bias update on few-label target blocks L.

    Model: y_cal = y_pred + bias + delta * (y_pred - y_center_B), where delta = 0 corresponds
    to pure offset correction (bias update) and finite lambda_delta shrinks delta toward 0.
    """
    uniq_blocks = sorted(set(block_ids_L))
    blk_arr = np.array(block_ids_L)
    lam_grid = (1.0, 5.0, 25.0, 100.0, float("inf"))  # inf == pure offset update (delta = 0)

    biases = np.zeros(Y_true_L.shape[1], dtype=np.float64)
    deltas = np.zeros(Y_true_L.shape[1], dtype=np.float64)
    chosen_lams = []

    def _solve_one(yp: np.ndarray, yt: np.ndarray, yc: float, lam: float) -> tuple[float, float]:
        r = yt - yp
        if not np.isfinite(lam):
            return float(np.mean(r)), 0.0
        z = yp - yc
        # Minimize sum (r_i - b - d * z_i)^2 + lam * d^2
        z_c = z - np.mean(z)
        denom = float(np.dot(z_c, z_c)) + lam
        d = float(np.dot(z_c, r - np.mean(r))) / max(denom, 1e-12)
        b = float(np.mean(r) - d * np.mean(z))
        return b, d

    for j in range(Y_true_L.shape[1]):
        yp = Y_pred_L[:, j]
        yt = Y_true_L[:, j]
        yc = float(y_center_B[j])
        best_lam = float("inf")
        best_loo = float("inf")
        for lam in lam_grid:
            sq_errs = []
            for blk in uniq_blocks:
                va = blk_arr == blk
                tr = ~va
                b_hat, d_hat = _solve_one(yp[tr], yt[tr], yc, lam)
                pred_va = yp[va] + b_hat + d_hat * (yp[va] - yc)
                sq_errs.append(np.sum((yt[va] - pred_va) ** 2))
            loo_mse = float(np.sum(sq_errs)) / len(yt)
            if loo_mse < best_loo:
                best_loo = loo_mse
                best_lam = lam
        b_full, d_full = _solve_one(yp, yt, yc, best_lam)
        biases[j] = b_full
        deltas[j] = d_full
        chosen_lams.append("offset_only" if not np.isfinite(best_lam) else float(best_lam))

    return {
        "biases": biases,
        "deltas": deltas,
        "y_center_B": np.asarray(y_center_B, dtype=np.float64),
        "chosen_lambda_per_target": chosen_lams,
    }


def apply_shrunk_sbc_multi(Y_pred: np.ndarray, sbc: dict) -> np.ndarray:
    return Y_pred + sbc["biases"][None, :] + (Y_pred - sbc["y_center_B"][None, :]) * sbc["deltas"][None, :]
