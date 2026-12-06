"""Classical blind single-image denoising engine.

Combines classical spatial-domain filters (Adaptive Valid-Only Median,
Multi-Scale Patch-Wise Non-Local Gaussian-Weighted Means, 3-Level Gaussian
Pyramid Fusion, and Clipped-Gaussian Bias Inversion) driven by blind
single-image noise analysis (Liu et al. weak-textured patch covariance
eigenvalue estimation and robust spatial noise-field regression).

All operations are deterministic, per-image, offline, and purely classical
(no machine learning, deep learning, pretrained models, or BM3D).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import uniform_filter
from scipy.special import erf
from scipy.stats import gamma as gamma_dist


def _compute_liu_tau(patch_size: int, confidence: float = 0.99) -> float:
    """Exact Gamma-approximation texture threshold factor (Liu et al., TIP 2013)."""
    p = patch_size
    n = p * p
    dh = np.zeros((p * (p - 1), n), dtype=np.float64)
    dv = np.zeros(((p - 1) * p, n), dtype=np.float64)
    row = 0
    for r in range(p):
        for c in range(p - 1):
            dh[row, r * p + c] = -1.0
            dh[row, r * p + c + 1] = 1.0
            row += 1
    row = 0
    for r in range(p - 1):
        for c in range(p):
            dv[row, r * p + c] = -1.0
            dv[row, (r + 1) * p + c] = 1.0
            row += 1
    gram = dh.T @ dh + dv.T @ dv
    mu_tr = float(np.trace(gram))
    var_tr = float(2.0 * np.trace(gram @ gram))
    return float(
        gamma_dist.ppf(confidence, a=(mu_tr * mu_tr) / var_tr, scale=var_tr / mu_tr)
    )


_TAU_CACHE: dict[int, float] = {
    3: _compute_liu_tau(3),
    5: _compute_liu_tau(5),
}


def estimate_sigma_liu(
    img: np.ndarray,
    patch_size: int = 5,
    mask_valid: np.ndarray | None = None,
    debias_mp: bool = True,
) -> float:
    """Weak-textured patch minimum-eigenvalue Gaussian noise estimator."""
    f = img.astype(np.float64)
    p = patch_size
    if mask_valid is None:
        mask_valid = (img > 0) & (img < 255)
    if f.shape[0] < p or f.shape[1] < p:
        return 0.0

    patches = sliding_window_view(f, (p, p))
    vpatches = sliding_window_view(mask_valid, (p, p))
    all_valid = np.all(vpatches, axis=(2, 3))
    x_mat = patches[all_valid].reshape(-1, p * p)

    if len(x_mat) < 500 and p > 3:
        return estimate_sigma_liu(img, patch_size=3, mask_valid=mask_valid, debias_mp=debias_mp)
    if len(x_mat) < 40:
        return 0.0

    p_view = x_mat.reshape(-1, p, p)
    gx = p_view[:, :, 1:] - p_view[:, :, :-1]
    gy = p_view[:, 1:, :] - p_view[:, :-1, :]
    tr = np.sum(gx * gx, axis=(1, 2)) + np.sum(gy * gy, axis=(1, 2))

    tau_factor = _TAU_CACHE[p]
    idx = np.arange(len(x_mat))
    dim = p * p
    min_samples = (
        max(12 * dim, int(0.08 * len(x_mat)))
        if debias_mp
        else max(60, int(0.05 * len(x_mat)))
    )
    sig2 = 0.0

    for _ in range(4):
        xc = x_mat[idx]
        xc = xc - np.mean(xc, axis=0, keepdims=True)
        cov = (xc.T @ xc) / max(len(xc) - 1, 1)
        sig2 = max(float(np.linalg.eigvalsh(cov)[0]), 0.0)
        new_idx = np.where(tr <= sig2 * tau_factor)[0]
        if len(new_idx) < min_samples:
            break
        idx = new_idx

    if debias_mp:
        n_fin = len(idx)
        mp_corr = 1.0 / max((1.0 - np.sqrt((dim * 0.25) / max(n_fin, dim))) ** 2, 0.5)
        mp_corr = min(mp_corr, 1.25)
        sig2 *= mp_corr

    return float(np.sqrt(max(sig2, 0.0)))


def _fit_irls(design: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Asymmetric Huber IRLS regression (penalizing positive texture-bias outliers)."""
    w_cur = np.ones_like(y)
    coef = np.zeros(design.shape[1], dtype=np.float64)
    for _ in range(5):
        sw = np.sqrt(w_cur)
        coef, _, _, _ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
        res = y - (design @ coef)
        mad_r = max(1.4826 * float(np.median(np.abs(res))), 0.4)
        scale = np.where(res > 0, 1.2 * mad_r, 1.8 * mad_r)
        w_cur = np.minimum(1.0, scale / (np.abs(res) + 1e-6))

    pred = design @ coef
    w_mean = float(np.sum(w_cur * y) / max(float(np.sum(w_cur)), 1e-9))
    ss_res = float(np.sum(w_cur * (y - pred) ** 2))
    ss_tot = float(np.sum(w_cur * (y - w_mean) ** 2)) + 1e-9
    r2 = 1.0 - ss_res / ss_tot
    return coef, r2


def estimate_sigma_field(
    img: np.ndarray,
    mask_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, str, dict[str, float]]:
    """Estimate either a constant or smooth spatially-varying Gaussian noise map."""
    h, w = img.shape
    if mask_valid is None:
        mask_valid = (img > 0) & (img < 255)

    # Global estimate
    s5 = estimate_sigma_liu(img, patch_size=5, mask_valid=mask_valid, debias_mp=True)
    s3 = estimate_sigma_liu(img, patch_size=3, mask_valid=mask_valid, debias_mp=True)
    s_glob = (0.5 * (s5 + s3) if min(h, w) <= 128 else max(s5, 0.92 * s3)) * 1.04
    s_glob = max(s_glob, 0.5)

    # Overlapping-tile local noise estimates to test for spatial variation
    tile = 48 if min(h, w) >= 256 else 32
    step = tile // 2
    if h < tile or w < tile:
        return np.full((h, w), s_glob, dtype=np.float64), "uniform", {"sigma": round(s_glob, 2)}

    xs_list: list[float] = []
    ys_list: list[float] = []
    ss_list: list[float] = []
    for y0 in range(0, h - tile + 1, step):
        for x0 in range(0, w - tile + 1, step):
            sub = img[y0 : y0 + tile, x0 : x0 + tile]
            sub_v = mask_valid[y0 : y0 + tile, x0 : x0 + tile]
            if float(np.mean(sub_v)) < 0.5:
                continue
            s_tile = estimate_sigma_liu(sub, patch_size=3, mask_valid=sub_v, debias_mp=True)
            if s_tile > 0.0:
                xs_list.append((x0 + tile * 0.5) / w)
                ys_list.append((y0 + tile * 0.5) / h)
                ss_list.append(s_tile)

    if len(ss_list) < 9:
        return np.full((h, w), s_glob, dtype=np.float64), "uniform", {"sigma": round(s_glob, 2)}

    xs = np.array(xs_list, dtype=np.float64)
    ys = np.array(ys_list, dtype=np.float64)
    ss = np.array(ss_list, dtype=np.float64)

    a_plane = np.column_stack([np.ones_like(xs), xs, ys])
    coef_p, r2_p = _fit_irls(a_plane, ss)
    grad_mag = float(np.hypot(coef_p[1], coef_p[2]))

    yy, xx = np.mgrid[0:h, 0:w]
    xn = (xx + 0.5) / w
    yn = (yy + 0.5) / h

    # Also test quadratic surface in case of radial/curved spatial noise variation
    if len(ss_list) >= 16:
        a_quad = np.column_stack([np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys])
        coef_q, r2_q = _fit_irls(a_quad, ss)
        smap_q = (
            coef_q[0]
            + coef_q[1] * xn
            + coef_q[2] * yn
            + coef_q[3] * (xn * xn)
            + coef_q[4] * (xn * yn)
            + coef_q[5] * (yn * yn)
        ) * 1.04
        smap_q = np.clip(smap_q, 0.5, 80.0)
        q_range = float(smap_q.max() - smap_q.min())
        if r2_q > r2_p + 0.15 and r2_q > 0.78 and q_range > 7.5:
            return smap_q, "spatial_quad", {
                "sigma_min": round(float(smap_q.min()), 2),
                "sigma_max": round(float(smap_q.max()), 2),
                "r2": round(r2_q, 3),
            }

    if r2_p > 0.58 and grad_mag > 7.0:
        smap_p = (coef_p[0] + coef_p[1] * xn + coef_p[2] * yn) * 1.04
        smap_p = np.clip(smap_p, 0.5, 80.0)
        return smap_p, "spatial_planar", {
            "sigma_min": round(float(smap_p.min()), 2),
            "sigma_max": round(float(smap_p.max()), 2),
            "r2": round(r2_p, 3),
        }

    return np.full((h, w), s_glob, dtype=np.float64), "uniform", {"sigma": round(s_glob, 2)}


def _detect_impulses_initial(img: np.ndarray, sigma_ref: float | np.ndarray) -> float:
    """Estimate true isolated salt-and-pepper impulse fraction using local noise level."""
    cand = (img == 0) | (img == 255)
    if not np.any(cand):
        return 0.0
    f = img.astype(np.float64)
    valid = ~cand
    pad_f = np.pad(f, 1, mode="reflect")
    pad_v = np.pad(valid, 1, mode="reflect")
    win_f = sliding_window_view(pad_f, (3, 3))
    win_v = sliding_window_view(pad_v, (3, 3))

    is_map = isinstance(sigma_ref, np.ndarray)
    ys, xs = np.where(cand)
    count = 0
    for y, x in zip(ys, xs):
        sig_loc = float(sigma_ref[y, x]) if is_map else float(sigma_ref)
        thresh = max(24.0, 3.2 * min(sig_loc, 40.0))
        vals = win_f[y, x][win_v[y, x]]
        if vals.size == 0:
            if np.any(win_f[y, x] != f[y, x]):
                count += 1
        else:
            med = float(np.median(vals))
            if img[y, x] == 255:
                n255 = int(np.sum(win_f[y, x] == 255)) - 1
                if n255 >= 2 and float(np.max(vals)) >= 242.0:
                    continue
                if (255.0 - med) > thresh:
                    count += 1
            else:
                n0 = int(np.sum(win_f[y, x] == 0)) - 1
                if n0 >= 2 and float(np.min(vals)) <= 13.0:
                    continue
                if med > thresh:
                    count += 1
    return count / float(img.size)


def detect_impulses_pure_sp(img: np.ndarray) -> np.ndarray:
    """Detect exact salt-and-pepper impulses while sparing natural flat 0/255 regions."""
    f = img.astype(np.float64)
    cand = (img == 0) | (img == 255)
    valid = ~cand
    pad_f = np.pad(f, 1, mode="reflect")
    pad_v = np.pad(valid, 1, mode="reflect")
    win_f = sliding_window_view(pad_f, (3, 3))
    win_v = sliding_window_view(pad_v, (3, 3))
    imp = np.zeros_like(cand)
    ys, xs = np.where(cand)
    for y, x in zip(ys, xs):
        vals = win_f[y, x][win_v[y, x]]
        if vals.size == 0:
            if np.any(win_f[y, x] != f[y, x]):
                imp[y, x] = True
        else:
            if img[y, x] == 255:
                n255 = int(np.sum(win_f[y, x] == 255)) - 1
                if n255 >= 2 and float(np.max(vals)) >= 242.0:
                    continue
                if float(np.max(vals)) < 252.0 or float(np.median(vals)) < 245.0:
                    imp[y, x] = True
            else:
                n0 = int(np.sum(win_f[y, x] == 0)) - 1
                if n0 >= 2 and float(np.min(vals)) <= 13.0:
                    continue
                if float(np.min(vals)) > 3.0 or float(np.median(vals)) > 10.0:
                    imp[y, x] = True
    return imp


def detect_and_fill_impulses_mixed(
    img: np.ndarray, sigma_map: np.ndarray, thresh_k: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """Detect and median-initialize impulses in mixed Gaussian + S&P noise."""
    f = img.astype(np.float64)
    cand = (img == 0) | (img == 255)
    valid = ~cand
    pad_f = np.pad(f, 1, mode="reflect")
    pad_v = np.pad(valid, 1, mode="reflect")
    win_f = sliding_window_view(pad_f, (3, 3))
    win_v = sliding_window_view(pad_v, (3, 3))

    imp = np.zeros_like(cand)
    out = f.copy()
    ys, xs = np.where(cand)
    for y, x in zip(ys, xs):
        vals = win_f[y, x][win_v[y, x]]
        thresh = max(20.0, thresh_k * float(sigma_map[y, x]))
        if vals.size == 0:
            if np.any(win_f[y, x] != f[y, x]):
                imp[y, x] = True
        else:
            med = float(np.median(vals))
            if img[y, x] == 255 and (255.0 - med) > thresh:
                imp[y, x] = True
                out[y, x] = med
            elif img[y, x] == 0 and med > thresh:
                imp[y, x] = True
                out[y, x] = med

    # Fallback adaptive 5x5 / 7x7 valid median for all-extreme 3x3 clusters
    rem = np.where(imp & ((out == 0) | (out == 255)))
    for rad in (2, 3):
        if rem[0].size == 0:
            break
        k = 2 * rad + 1
        pad_fr = np.pad(f, rad, mode="reflect")
        pad_vr = np.pad(valid, rad, mode="reflect")
        win_fr = sliding_window_view(pad_fr, (k, k))
        win_vr = sliding_window_view(pad_vr, (k, k))
        next_y, next_x = [], []
        for y, x in zip(rem[0], rem[1]):
            vals = win_fr[y, x][win_vr[y, x]]
            if vals.size > 0:
                out[y, x] = float(np.median(vals))
            else:
                next_y.append(y)
                next_x.append(x)
        rem = (np.array(next_y, dtype=np.intp), np.array(next_x, dtype=np.intp))
    return out, imp


def _fill_valid_median(img: np.ndarray, imp: np.ndarray) -> np.ndarray:
    """Adaptive-window valid-only median initialization for impulse pixels."""
    f = img.astype(np.float64).copy()
    valid = ~imp
    for rad in (1, 2, 3, 4):
        rem = np.where(~valid)
        if rem[0].size == 0:
            break
        k = 2 * rad + 1
        pad_f = np.pad(f, rad, mode="reflect")
        pad_v = np.pad(valid, rad, mode="reflect")
        win_f = sliding_window_view(pad_f, (k, k))
        win_v = sliding_window_view(pad_v, (k, k))
        for y, x in zip(rem[0], rem[1]):
            vals = win_f[y, x][win_v[y, x]]
            if vals.size > 0:
                f[y, x] = float(np.median(vals))
                valid[y, x] = True
    return f


def _nlm_inpaint_pass(
    f_orig: np.ndarray,
    pilot: np.ndarray,
    imp: np.ndarray,
    patch_rad: int = 1,
    search_rad: int = 10,
    h_param: float = 4.0,
    pilot_w: float = 0.5,
    dc_beta: float = 0.20,
    sp_pen: float = 0.02,
    top_k: int = 16,
) -> np.ndarray:
    """Mask-aware DC-compensated Non-Local Patch-Weighted Mean at impulse pixels only."""
    valid = (~imp).astype(np.float64)
    p, s = patch_rad, search_rad
    yy, xx = np.mgrid[-p : p + 1, -p : p + 1]
    g_patch = np.exp(-(xx * xx + yy * yy) / (2.0 * (p * 0.9) ** 2))
    g_patch[p, p] = 0.0
    g_patch /= np.sum(g_patch)

    pad_src = np.pad(pilot, p + s, mode="reflect")
    pad_val = np.pad(valid, p + s, mode="reflect")
    pad_f = np.pad(f_orig, p + s, mode="reflect")

    ys, xs = np.where(imp)
    if ys.size == 0:
        return f_orig.copy()

    oy, ox = np.mgrid[-p : p + 1, -p : p + 1]
    oy = oy.ravel()
    ox = ox.ravel()
    gw = g_patch.ravel()[None, :]

    ty = ys + p + s
    tx = xs + p + s
    tgt_vals = pad_src[ty[:, None] + oy[None, :], tx[:, None] + ox[None, :]]
    tgt_msk = pad_val[ty[:, None] + oy[None, :], tx[:, None] + ox[None, :]]
    tgt_w = np.where(tgt_msk > 0.5, 1.0, pilot_w) * gw

    offsets = [
        (dy, dx)
        for dy in range(-s, s + 1)
        for dx in range(-s, s + 1)
        if not (dy == 0 and dx == 0)
    ]
    dists = np.full((ys.size, len(offsets)), np.inf, dtype=np.float64)
    cvals = np.zeros((ys.size, len(offsets)), dtype=np.float64)

    for idx_o, (dy, dx) in enumerate(offsets):
        cy = ty + dy
        cx = tx + dx
        center_valid = pad_val[cy, cx] > 0.5
        if not np.any(center_valid):
            continue
        cand_vals = pad_src[cy[:, None] + oy[None, :], cx[:, None] + ox[None, :]]
        cand_msk = pad_val[cy[:, None] + oy[None, :], cx[:, None] + ox[None, :]]
        w_pair = tgt_w * np.where(cand_msk > 0.5, 1.0, pilot_w)
        w_sum = np.sum(w_pair, axis=1, keepdims=True)
        w_norm = w_pair / np.maximum(w_sum, 1e-8)

        mu_t = np.sum(w_norm * tgt_vals, axis=1, keepdims=True)
        mu_c = np.sum(w_norm * cand_vals, axis=1, keepdims=True)
        dc_diff = (mu_t - mu_c)[:, 0]

        diff_struct = (tgt_vals - mu_t) - (cand_vals - mu_c)
        d2 = np.sum(w_norm * (diff_struct * diff_struct), axis=1) + dc_beta * (
            dc_diff * dc_diff
        )
        pred_c = pad_f[cy, cx] + dc_diff

        d2 = d2 + sp_pen * (dy * dy + dx * dx)
        ok = center_valid & (w_sum[:, 0] > 0.15)
        dists[ok, idx_o] = d2[ok]
        cvals[ok, idx_o] = np.clip(pred_c[ok], 0.0, 255.0)

    if top_k < dists.shape[1]:
        kth = np.partition(dists, top_k, axis=1)[:, top_k : top_k + 1]
        dists = np.where(dists <= kth, dists, np.inf)

    d_min = np.min(dists, axis=1, keepdims=True)
    d_min = np.where(np.isfinite(d_min), d_min, 0.0)
    h2 = (h_param * h_param) + 0.40 * np.minimum(d_min, 400.0)
    diff_d = np.where(np.isfinite(dists), np.maximum(dists - d_min, 0.0), 1e12)
    wts = np.exp(-diff_d / h2)
    wts[~np.isfinite(dists)] = 0.0
    w_tot = np.sum(wts, axis=1)
    pred = np.sum(wts * cvals, axis=1) / np.maximum(w_tot, 1e-12)

    out = f_orig.copy()
    good = w_tot > 1e-8
    out[ys[good], xs[good]] = pred[good]
    out[ys[~good], xs[~good]] = pilot[ys[~good], xs[~good]]
    return out


def restore_salt_pepper(img: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Surgical impulse restoration leaving all uncorrupted pixels untouched."""
    imp = detect_impulses_pure_sp(img)
    imp_frac = float(np.mean(imp))
    if not np.any(imp):
        return img.astype(np.float64), {"impulse_fraction": 0.0}

    f = img.astype(np.float64)
    pilot = _fill_valid_median(img, imp)

    # Adapt initial scale when impulse density is very high (> 18%)
    if imp_frac > 0.18:
        o2 = _nlm_inpaint_pass(
            f, pilot, imp, patch_rad=2, search_rad=10, h_param=5.0, pilot_w=0.20, dc_beta=0.18, sp_pen=0.02, top_k=18
        )
        o1 = _nlm_inpaint_pass(
            f, o2, imp, patch_rad=1, search_rad=10, h_param=3.8, pilot_w=0.70, dc_beta=0.20, sp_pen=0.02, top_k=16
        )
        vfrac = uniform_filter((~imp).astype(np.float64), size=3, mode="reflect")
        w1 = np.clip((vfrac - 0.30) / 0.50, 0.25, 0.70)
        out = (1.0 - w1) * o2 + w1 * o1
        pass_desc = "p2->p1_adaptive"
    else:
        o1a = _nlm_inpaint_pass(
            f, pilot, imp, patch_rad=1, search_rad=10, h_param=4.2, pilot_w=0.15, dc_beta=0.20, sp_pen=0.02, top_k=18
        )
        o1b = _nlm_inpaint_pass(
            f, o1a, imp, patch_rad=1, search_rad=10, h_param=3.5, pilot_w=0.70, dc_beta=0.20, sp_pen=0.02, top_k=16
        )
        o2 = _nlm_inpaint_pass(
            f, o1b, imp, patch_rad=2, search_rad=10, h_param=4.8, pilot_w=0.70, dc_beta=0.15, sp_pen=0.02, top_k=18
        )
        out = 0.70 * o1b + 0.30 * o2
        pass_desc = "p1->p1+p2"

    return out, {
        "impulse_fraction": round(imp_frac, 4),
        "scheme": pass_desc,
        "search_rad": 10,
        "top_k": 16,
    }


def _clipped_gaussian_mean(mu: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Analytical E[clip(mu + N(0, sig^2), 0, 255)]."""
    s = np.maximum(sig, 1e-4)
    a = (0.0 - mu) / s
    b = (255.0 - mu) / s
    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)
    inv_sqrt_2 = 1.0 / np.sqrt(2.0)
    phi_a = np.exp(-0.5 * a * a) * inv_sqrt_2pi
    phi_b = np.exp(-0.5 * b * b) * inv_sqrt_2pi
    cdf_a = 0.5 * (1.0 + erf(a * inv_sqrt_2))
    cdf_b = 0.5 * (1.0 + erf(b * inv_sqrt_2))
    return 255.0 * (1.0 - cdf_b) + mu * (cdf_b - cdf_a) + s * (phi_a - phi_b)


def _invert_clipped_gaussian(y_hat: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Newton inversion of [0, 255] Gaussian clipping bias near intensity boundaries."""
    mu = np.clip(y_hat.astype(np.float64), 0.0, 255.0)
    s = np.maximum(sig.astype(np.float64), 1e-4)
    mask = (mu < 3.0 * s) | (mu > 255.0 - 3.0 * s)
    if not np.any(mask):
        return mu

    m = mu[mask].copy()
    ym = mu[mask].copy()
    sm = s[mask]
    inv_sqrt_2 = 1.0 / np.sqrt(2.0)
    for _ in range(5):
        g = _clipped_gaussian_mean(m, sm)
        a = (0.0 - m) / sm
        b = (255.0 - m) / sm
        dg = np.maximum(0.5 * (erf(b * inv_sqrt_2) - erf(a * inv_sqrt_2)), 0.08)
        m = np.clip(m - (g - ym) / dg, 0.0, 255.0)

    out = mu.copy()
    out[mask] = m
    return out


def _sv_patchwise_nlm(
    noisy: np.ndarray,
    sigma_map: np.ndarray,
    pilot: np.ndarray | None = None,
    patch_rad: int = 2,
    search_rad: int = 12,
    h_mult: float = 0.45,
    subtract_noise: bool = True,
    agg_patch: bool = True,
    inv_var: bool = True,
    self_scale: float = 1.0,
    valid_w: np.ndarray | None = None,
    dc_beta: float | None = None,
) -> np.ndarray:
    """Vectorized Spatially-Varying Patch-Wise Non-Local Means (Buades-Coll-Morel)."""
    f = noisy.astype(np.float32)
    h, w = f.shape
    sig = sigma_map.astype(np.float32)
    sig2 = np.maximum(sig * sig, 0.25)
    guide = pilot.astype(np.float32) if pilot is not None else f
    k = 2 * patch_rad + 1

    def pblur(arr: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(arr, -1, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT_101)

    if dc_beta is not None:
        mu_g = pblur(guide)
        pad_mug = cv2.copyMakeBorder(
            mu_g, search_rad, search_rad, search_rad, search_rad, cv2.BORDER_REFLECT_101
        )
    else:
        mu_g = None
        pad_mug = None

    pad_f = cv2.copyMakeBorder(
        f, search_rad, search_rad, search_rad, search_rad, cv2.BORDER_REFLECT_101
    )
    pad_g = cv2.copyMakeBorder(
        guide, search_rad, search_rad, search_rad, search_rad, cv2.BORDER_REFLECT_101
    )
    pad_s2 = cv2.copyMakeBorder(
        sig2, search_rad, search_rad, search_rad, search_rad, cv2.BORDER_REFLECT_101
    )
    if valid_w is not None:
        vw = valid_w.astype(np.float32)
        pad_vw = cv2.copyMakeBorder(
            vw, search_rad, search_rad, search_rad, search_rad, cv2.BORDER_REFLECT_101
        )
    else:
        vw = None
        pad_vw = None

    num = np.zeros((h, w), dtype=np.float32)
    den = np.zeros((h, w), dtype=np.float32)
    w_max = np.zeros((h, w), dtype=np.float32)
    h2_map = (h_mult * h_mult) * sig2

    for dy in range(-search_rad, search_rad + 1):
        y0 = search_rad + dy
        for dx in range(-search_rad, search_rad + 1):
            if dy == 0 and dx == 0:
                continue
            x0 = search_rad + dx
            g_shift = pad_g[y0 : y0 + h, x0 : x0 + w]
            f_shift = pad_f[y0 : y0 + h, x0 : x0 + w]
            s2_shift = pad_s2[y0 : y0 + h, x0 : x0 + w]

            if dc_beta is not None and mu_g is not None and pad_mug is not None:
                mug_s = pad_mug[y0 : y0 + h, x0 : x0 + w]
                dc = mu_g - mug_s
                diff2 = ((guide - mu_g) - (g_shift - mug_s)) ** 2
                val_shift = f_shift + dc
            else:
                dc = None
                diff2 = (guide - g_shift) ** 2
                val_shift = f_shift

            if vw is not None and pad_vw is not None and pilot is None:
                vw_s = pad_vw[y0 : y0 + h, x0 : x0 + w]
                wpair = vw * vw_s
                d2 = pblur(diff2 * wpair) / np.maximum(pblur(wpair), 1e-4)
            else:
                d2 = pblur(diff2)

            if dc_beta is not None and dc is not None:
                d2 = d2 + dc_beta * (dc * dc)

            if subtract_noise and pilot is None:
                d2 = np.maximum(d2 - (sig2 + s2_shift), 0.0)

            w_cur = np.exp(-d2 / h2_map)
            w_max = np.maximum(w_max, w_cur)
            w_agg = pblur(w_cur) if agg_patch else w_cur

            if inv_var:
                w_eff = w_agg * np.clip(sig2 / s2_shift, 0.25, 4.0)
            else:
                w_eff = w_agg

            if vw is not None and pad_vw is not None:
                w_eff = w_eff * pad_vw[y0 : y0 + h, x0 : x0 + w]

            num += w_eff * val_shift
            den += w_eff

    w_self = np.maximum(w_max, 1e-4) * self_scale
    w_self_agg = pblur(w_self) if agg_patch else w_self
    if vw is not None:
        w_self_agg = w_self_agg * vw
    num += w_self_agg * f
    den += w_self_agg
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), f)


def _multiscale_patch_nlm(
    f: np.ndarray,
    sigma_map: np.ndarray,
    search_rad: int = 12,
    h_mult: float = 0.45,
    valid_w: np.ndarray | None = None,
) -> np.ndarray:
    """Per-pixel sigma-adaptive blend of 3x3, 5x5, 7x7, and 9x9 patch-wise NLM."""
    s = sigma_map.astype(np.float32)
    s_min = float(np.min(s))
    s_max = float(np.max(s))

    w1 = np.clip((12.0 - s) / 7.0, 0.0, 1.0)
    w4 = np.clip((s - 20.0) / 10.0, 0.0, 1.0)
    w3 = np.clip((s - 13.0) / 8.0, 0.0, 1.0) * (1.0 - w4)
    w2 = np.maximum(1.0 - w1 - w3 - w4, 0.0)

    acc = np.zeros_like(f, dtype=np.float32)
    wsum = np.zeros_like(f, dtype=np.float32)

    if s_min < 12.0:
        u1 = _sv_patchwise_nlm(f, s, patch_rad=1, search_rad=search_rad, h_mult=h_mult * 1.15, valid_w=valid_w)
        acc += w1 * u1
        wsum += w1
    if float(np.max(w2)) > 1e-4:
        u2 = _sv_patchwise_nlm(f, s, patch_rad=2, search_rad=search_rad, h_mult=h_mult, valid_w=valid_w)
        acc += w2 * u2
        wsum += w2
    if s_max > 13.0:
        u3 = _sv_patchwise_nlm(f, s, patch_rad=3, search_rad=search_rad, h_mult=h_mult, valid_w=valid_w)
        acc += w3 * u3
        wsum += w3
    if s_max > 20.0:
        u4 = _sv_patchwise_nlm(f, s, patch_rad=4, search_rad=search_rad, h_mult=h_mult * 0.96, valid_w=valid_w)
        acc += w4 * u4
        wsum += w4

    return acc / np.maximum(wsum, 1e-6)


def restore_gaussian_pyramid(
    img_float: np.ndarray,
    sigma_map: np.ndarray,
    valid_w: np.ndarray | None = None,
    debias_clip: bool = True,
) -> np.ndarray:
    """3-Level Gaussian-Pyramid Spatially-Varying NLM + Flat-Region Pilot Refinement."""
    f = img_float.astype(np.float32)
    h, w = f.shape
    s = sigma_map.astype(np.float32)
    sr = 12
    h_mult = 0.45

    # Level 0 (Full resolution)
    u_full = _multiscale_patch_nlm(f, s, search_rad=sr, h_mult=h_mult, valid_w=valid_w)

    # Level 1 (Half resolution) & Level 2 (Quarter resolution) if large enough
    if min(h, w) >= 64:
        w2, h2 = max(16, w // 2), max(16, h // 2)
        if valid_w is not None:
            vw = valid_w.astype(np.float32)
            vw_h = cv2.resize(vw, (w2, h2), interpolation=cv2.INTER_AREA)
            f_half = np.where(
                vw_h > 1e-3,
                cv2.resize(f * vw, (w2, h2), interpolation=cv2.INTER_AREA) / np.maximum(vw_h, 1e-3),
                cv2.resize(f, (w2, h2), interpolation=cv2.INTER_AREA),
            )
        else:
            f_half = cv2.resize(f, (w2, h2), interpolation=cv2.INTER_AREA)

        s_half = cv2.resize(s, (w2, h2), interpolation=cv2.INTER_AREA) * 0.5
        u_half = _multiscale_patch_nlm(f_half, s_half, search_rad=max(8, sr - 2), h_mult=h_mult)

        if min(h2, w2) >= 32:
            w4, h4 = max(16, w2 // 2), max(16, h2 // 2)
            f_qtr = cv2.resize(f_half, (w4, h4), interpolation=cv2.INTER_AREA)
            s_qtr = cv2.resize(s_half, (w4, h4), interpolation=cv2.INTER_AREA) * 0.5
            u_qtr = _sv_patchwise_nlm(f_qtr, s_qtr, patch_rad=1, search_rad=7, h_mult=h_mult * 1.15)
            u_qtr_up = cv2.resize(u_qtr, (w2, h2), interpolation=cv2.INTER_CUBIC)
            low_h = cv2.GaussianBlur(u_half, (0, 0), 2.25, borderType=cv2.BORDER_REFLECT_101)
            low_q = cv2.GaussianBlur(u_qtr_up, (0, 0), 2.25, borderType=cv2.BORDER_REFLECT_101)
            u_half = u_half + (low_q - low_h)

        u_half_up = cv2.resize(u_half, (w, h), interpolation=cv2.INTER_CUBIC)
        low_full = cv2.GaussianBlur(u_full, (0, 0), 2.2, borderType=cv2.BORDER_REFLECT_101)
        low_half = cv2.GaussianBlur(u_half_up, (0, 0), 2.2, borderType=cv2.BORDER_REFLECT_101)
        pyr_w = np.clip((s - 4.0) / 8.0, 0.0, 1.0)
        u_pyr = u_full + pyr_w * (low_half - low_full)
    else:
        u_pyr = u_full

    # Flat-region pilot-guided DC-compensated NLM refinement (eliminates residual blotches on walls/sky)
    u2 = _sv_patchwise_nlm(
        f,
        s,
        pilot=u_pyr,
        patch_rad=3,
        search_rad=sr + 2,
        h_mult=0.35,
        subtract_noise=False,
        valid_w=valid_w,
        dc_beta=0.35,
    )
    local_mean = cv2.GaussianBlur(u_pyr, (9, 9), 2.0, borderType=cv2.BORDER_REFLECT_101)
    local_var = cv2.GaussianBlur((u_pyr - local_mean) ** 2, (9, 9), 2.0, borderType=cv2.BORDER_REFLECT_101)
    sig2 = s * s
    alpha = (local_var * local_var) / (local_var * local_var + (0.04 * sig2) ** 2 + 1e-4)
    out = (alpha * u_pyr + (1.0 - alpha) * u2).astype(np.float64)

    if debias_clip:
        out = _invert_clipped_gaussian(out, sigma_map)
    return out


def denoise_image_with_info(noisy: np.ndarray) -> tuple[np.ndarray, str, dict[str, Any]]:
    """Blindly analyze and denoise one grayscale uint8 image, returning metadata."""
    img = np.asarray(noisy)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {img.shape}")
    if img.dtype != np.uint8:
        img = np.rint(np.clip(img, 0, 255)).astype(np.uint8)

    valid = (img > 0) & (img < 255)
    s5_raw = estimate_sigma_liu(img, patch_size=5, mask_valid=valid, debias_mp=False)
    s3_raw = estimate_sigma_liu(img, patch_size=3, mask_valid=valid, debias_mp=False)
    sig_raw_min = min(s5_raw, s3_raw) if (s5_raw > 0 and s3_raw > 0) else max(s5_raw, s3_raw)

    # Regime 1: Pure Salt-and-Pepper (negligible additive Gaussian noise)
    if sig_raw_min < 3.0:
        imp_frac_sp = _detect_impulses_initial(img, sig_raw_min)
        if imp_frac_sp >= 0.005:
            restored, sp_params = restore_salt_pepper(img)
            sp_params["sigma_raw_min"] = round(sig_raw_min, 2)
            return (
                np.rint(np.clip(restored, 0, 255)).astype(np.uint8),
                "adaptive_median_plus_mask_dc_nlm_inpaint",
                sp_params,
            )
        if sig_raw_min < 1.2:
            return (
                img.copy(),
                "identity_clean_detected",
                {"sigma_raw_min": round(sig_raw_min, 2)},
            )

    # Estimate uniform or spatially-varying Gaussian noise map
    sigma_map, field_type, field_params = estimate_sigma_field(img, mask_valid=valid)

    # Use local sigma_map so high-sigma boundaries of spatial_gaussian never false-trigger impulses
    imp_frac_local = _detect_impulses_initial(img, sigma_map)
    has_impulses = imp_frac_local >= 0.006

    # Regime 2: Mixed Gaussian + Salt-and-Pepper
    if has_impulses:
        repaired, imp_mask = detect_and_fill_impulses_mixed(img, sigma_map, thresh_k=2.0)
        valid_w = np.where(imp_mask, 0.0, 1.0).astype(np.float32)
        restored = restore_gaussian_pyramid(
            repaired, sigma_map, valid_w=valid_w, debias_clip=False
        )
        params: dict[str, Any] = {
            **field_params,
            "field_type": field_type,
            "impulse_fraction": round(float(np.mean(imp_mask)), 4),
            "h_mult": 0.45,
            "pyramid_levels": 3,
        }
        return (
            np.rint(np.clip(restored, 0, 255)).astype(np.uint8),
            "selective_median_plus_masked_pyramid_sv_nlm",
            params,
        )

    # Regime 3 & 4: Uniform or Spatially-Varying Gaussian
    restored = restore_gaussian_pyramid(
        img.astype(np.float64), sigma_map, valid_w=None, debias_clip=True
    )
    method_name = (
        "pyramid_sv_nlm_spatial_gaussian"
        if field_type != "uniform"
        else "pyramid_multiscale_nlm_gaussian"
    )
    params = {
        **field_params,
        "field_type": field_type,
        "h_mult": 0.45,
        "pyramid_levels": 3,
        "clip_debias": True,
    }
    return np.rint(np.clip(restored, 0, 255)).astype(np.uint8), method_name, params
