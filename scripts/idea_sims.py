"""Pure-NumPy numerical simulations of the core mechanisms and failure modes under study.

Covers four areas before any neural training code is written:
1. Memory and binding math: additive residual vs HRR / TPR crosstalk (L / d_h) vs delta-rule overwrite.
2. Negation and subversion geometry: subtractive attention (DiffTransformer / SAFER) vs untied two-head
   attention, plus tanh-gate gradient starvation at initialization.
3. Task structure: 5-atom Walsh-Hadamard spectra, Krohn-Rhodes (R0..S5) derived-series / depth ladder,
   and Kripke strong-Kleene three-valued fixed points vs synchronous classical oscillation.
4. Capacity and failure boundaries: random-init geometric metric floors and fixed-budget slot fragmentation.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1A. Superposition binding capacity: Additive vs HRR vs TPR
# ---------------------------------------------------------------------------

def make_unitary_roles(rng: np.random.Generator, count: int, d: int) -> np.ndarray:
    """Sample real vectors with unit-modulus discrete Fourier spectrum (HRR unitary roles)."""
    raw = rng.standard_normal((count, d))
    spec = np.fft.rfft(raw, axis=-1)
    mag = np.maximum(np.abs(spec), 1e-12)
    unit_spec = spec / mag
    roles = np.fft.irfft(unit_spec, n=d, axis=-1)
    # Normalize numerical drift so ||r||_2 == 1 exactly.
    norms = np.linalg.norm(roles, axis=-1, keepdims=True)
    return roles / np.maximum(norms, 1e-12)


def hrr_bind(role: np.ndarray, filler: np.ndarray) -> np.ndarray:
    """Circular convolution binding: F^{-1}(F(role) * F(filler))."""
    d = role.shape[-1]
    return np.fft.irfft(np.fft.rfft(role, axis=-1) * np.fft.rfft(filler, axis=-1), n=d, axis=-1)


def hrr_unbind(role: np.ndarray, memory: np.ndarray) -> np.ndarray:
    """Circular correlation unbinding: F^{-1}(conj(F(role)) * F(memory))."""
    d = role.shape[-1]
    return np.fft.irfft(np.conj(np.fft.rfft(role, axis=-1)) * np.fft.rfft(memory, axis=-1), n=d, axis=-1)


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def hiratani_theory_top1(d: int, L: int, vocab_size: int) -> float:
    """Gaussian crosstalk approximation for top-1 HRR recovery of L pairs in d dims over vocab_size atoms."""
    if L <= 1:
        return 1.0
    # Signal dot ~ N(1, (L-1)/d); each of (vocab_size-1) distractor dots ~ N(0, L/d).
    sig_std = math.sqrt((L - 1) / d)
    dist_std = math.sqrt(L / d)
    # Gauss-Hermite-like dense grid integration over target score z.
    z = np.linspace(1.0 - 6.0 * sig_std, 1.0 + 6.0 * sig_std, 241)
    dz = z[1] - z[0]
    pdf = np.exp(-0.5 * ((z - 1.0) / sig_std) ** 2) / (sig_std * math.sqrt(2.0 * math.pi))
    cdf = _normal_cdf(z / dist_std)
    prob = float(np.sum(pdf * (cdf ** (vocab_size - 1))) * dz)
    return max(0.0, min(1.0, prob))


def simulate_binding_capacity(
    d_list: list[int] | None = None,
    L_list: list[int] | None = None,
    vocab_size: int = 20,
    trials: int = 80,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare Additive residual, HRR, TPR (same d_h), and TPR (matched state size) across (d_h, L)."""
    if d_list is None:
        d_list = [16, 32, 64, 128, 256]
    if L_list is None:
        L_list = [1, 2, 4, 6, 8, 12, 16, 24, 32]

    rng = np.random.default_rng(seed)
    results: dict[str, Any] = {
        "d_list": d_list,
        "L_list": L_list,
        "vocab_size": vocab_size,
        "trials": trials,
        "curves": {},
        "sample_profiles": {},
    }

    for d in d_list:
        vocab = rng.standard_normal((vocab_size, d))
        vocab /= np.linalg.norm(vocab, axis=-1, keepdims=True)

        d_tpr_matched = max(4, int(round(math.sqrt(d))))
        vocab_sq = rng.standard_normal((vocab_size, d_tpr_matched))
        vocab_sq /= np.linalg.norm(vocab_sq, axis=-1, keepdims=True)

        acc_add, acc_hrr, acc_tpr, acc_tpr_sq, acc_theory = [], [], [], [], []
        snr_hrr, snr_tpr = [], []

        for L in L_list:
            hits_add = hits_hrr = hits_tpr = hits_tpr_sq = 0
            sig_hrr_list, noise_hrr_list = [], []
            sig_tpr_list, noise_tpr_list = [], []

            for _ in range(trials):
                roles_u = make_unitary_roles(rng, L, d)
                roles_g = rng.standard_normal((L, d))
                roles_g /= np.linalg.norm(roles_g, axis=-1, keepdims=True)
                roles_sq = rng.standard_normal((L, d_tpr_matched))
                roles_sq /= np.linalg.norm(roles_sq, axis=-1, keepdims=True)

                idx = rng.integers(0, vocab_size, size=L)
                fillers = vocab[idx]
                fillers_sq = vocab_sq[idx]
                target = int(idx[0])

                # 1. Plain additive residual: M = sum(r_i + f_i) -> loses role-filler pairing.
                m_add = np.sum(roles_g + fillers, axis=0)
                scores_add = vocab @ m_add
                hits_add += int(np.argmax(scores_add) == target)

                # 2. HRR: circular convolution superposition in R^d.
                m_hrr = np.sum(hrr_bind(roles_u, fillers), axis=0)
                rec_hrr = hrr_unbind(roles_u[0], m_hrr)
                scores_hrr = vocab @ rec_hrr
                hits_hrr += int(np.argmax(scores_hrr) == target)
                sig_hrr_list.append(float(scores_hrr[target]))
                other_mask = np.arange(vocab_size) != target
                noise_hrr_list.append(float(np.std(scores_hrr[other_mask])))

                # 3. TPR (same head dim d -> state matrix in R^{d x d}).
                m_tpr = roles_g.T @ fillers
                rec_tpr = roles_g[0] @ m_tpr
                scores_tpr = vocab @ rec_tpr
                hits_tpr += int(np.argmax(scores_tpr) == target)
                sig_tpr_list.append(float(scores_tpr[target]))
                noise_tpr_list.append(float(np.std(scores_tpr[other_mask])))

                # 4. TPR (matched state memory d_sq^2 ~ d).
                m_sq = roles_sq.T @ fillers_sq
                rec_sq = roles_sq[0] @ m_sq
                scores_sq = vocab_sq @ rec_sq
                hits_tpr_sq += int(np.argmax(scores_sq) == target)

            acc_add.append(hits_add / trials)
            acc_hrr.append(hits_hrr / trials)
            acc_tpr.append(hits_tpr / trials)
            acc_tpr_sq.append(hits_tpr_sq / trials)
            acc_theory.append(hiratani_theory_top1(d, L, vocab_size))
            snr_hrr.append(float(np.mean(sig_hrr_list) / max(np.mean(noise_hrr_list), 1e-6)))
            snr_tpr.append(float(np.mean(sig_tpr_list) / max(np.mean(noise_tpr_list), 1e-6)))

        results["curves"][str(d)] = {
            "d": d,
            "d_tpr_matched": d_tpr_matched,
            "additive": acc_add,
            "hrr": acc_hrr,
            "tpr_same_d": acc_tpr,
            "tpr_matched_state": acc_tpr_sq,
            "hiratani_theory": acc_theory,
            "snr_hrr": snr_hrr,
            "snr_tpr": snr_tpr,
        }

    # Save one detailed retrieval profile at d=64, L=8 for inspection.
    d_demo, L_demo = 64, 8
    vocab = rng.standard_normal((vocab_size, d_demo))
    vocab /= np.linalg.norm(vocab, axis=-1, keepdims=True)
    roles_u = make_unitary_roles(rng, L_demo, d_demo)
    roles_g = rng.standard_normal((L_demo, d_demo))
    roles_g /= np.linalg.norm(roles_g, axis=-1, keepdims=True)
    idx = np.arange(L_demo)  # distinct fillers 0..7 so target=0, bound distractors=1..7, unbound=8..19
    fillers = vocab[idx]
    m_hrr = np.sum(hrr_bind(roles_u, fillers), axis=0)
    m_add = np.sum(roles_g + fillers, axis=0)
    m_tpr = roles_g.T @ fillers
    results["sample_profiles"] = {
        "d": d_demo,
        "L": L_demo,
        "target_idx": 0,
        "bound_indices": list(range(L_demo)),
        "scores_hrr": [float(x) for x in (vocab @ hrr_unbind(roles_u[0], m_hrr))],
        "scores_add": [float(x) for x in (vocab @ m_add)],
        "scores_tpr": [float(x) for x in (vocab @ (roles_g[0] @ m_tpr))],
    }
    return results


# ---------------------------------------------------------------------------
# 1B. Belief revision / selective overwrite: Additive vs PRISM tanh vs Decay vs Delta rule
# ---------------------------------------------------------------------------

def _cos(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0


def simulate_belief_revision(
    d: int = 64,
    L_bg: int = 6,
    trials: int = 80,
    seed: int = 1,
) -> dict[str, Any]:
    """Compare update rules when revising role_1 from v_old to v_new alongside L_bg background roles."""
    rng = np.random.default_rng(seed)
    g_grid = [round(x, 2) for x in np.linspace(-1.0, 1.0, 21)]
    lam_grid = [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]
    beta_grid = [round(x, 2) for x in np.linspace(0.0, 2.0, 21)]

    def eval_rule_grid(mode: str, param_grid: list[float]) -> dict[str, list[float]]:
        cos_new_out, cos_old_out, cos_bg_out = [], [], []
        for param in param_grid:
            cn, co, cb = [], [], []
            for _ in range(trials):
                keys = rng.standard_normal((L_bg + 1, d))
                keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
                v_old = rng.standard_normal(d)
                v_old /= np.linalg.norm(v_old)
                # Make v_new orthogonal to v_old to measure pure overwrite vs ghost retention.
                v_new = rng.standard_normal(d)
                v_new -= np.dot(v_new, v_old) * v_old
                v_new /= np.linalg.norm(v_new)
                v_bg = rng.standard_normal((L_bg, d))
                v_bg /= np.linalg.norm(v_bg, axis=-1, keepdims=True)

                # Initial associative state S = k_0 v_old^T + sum_{j>=1} k_j v_bg_j^T
                S = np.outer(keys[0], v_old) + keys[1:].T @ v_bg

                if mode == "prism_tanh":
                    S_new = S + param * np.outer(keys[0], v_new)
                elif mode == "global_decay":
                    S_new = (1.0 - param) * S + np.outer(keys[0], v_new)
                elif mode == "delta_rule":
                    retrieved_old = keys[0] @ S
                    S_new = S + param * np.outer(keys[0], v_new - retrieved_old)
                else:
                    raise ValueError(mode)

                q0 = keys[0] @ S_new
                cn.append(_cos(q0, v_new))
                co.append(_cos(q0, v_old))
                bg_scores = [_cos(keys[j + 1] @ S_new, v_bg[j]) for j in range(L_bg)]
                cb.append(float(np.mean(bg_scores)))

            cos_new_out.append(float(np.mean(cn)))
            cos_old_out.append(float(np.mean(co)))
            cos_bg_out.append(float(np.mean(cb)))
        return {"cos_new": cos_new_out, "cos_old": cos_old_out, "cos_bg": cos_bg_out}

    prism = eval_rule_grid("prism_tanh", g_grid)
    decay = eval_rule_grid("global_decay", lam_grid)
    delta = eval_rule_grid("delta_rule", beta_grid)

    # Summary snapshot at canonical operating points.
    i_add = g_grid.index(1.0)
    i_neg = g_grid.index(-1.0)
    i_dec = lam_grid.index(0.5)
    i_del = beta_grid.index(1.0)
    summary = [
        {"name": "Additive (g=+1)", "cos_new": prism["cos_new"][i_add], "cos_old": prism["cos_old"][i_add], "cos_bg": prism["cos_bg"][i_add]},
        {"name": "PRISM tanh (g=-1)", "cos_new": prism["cos_new"][i_neg], "cos_old": prism["cos_old"][i_neg], "cos_bg": prism["cos_bg"][i_neg]},
        {"name": "Global decay (lam=0.5)", "cos_new": decay["cos_new"][i_dec], "cos_old": decay["cos_old"][i_dec], "cos_bg": decay["cos_bg"][i_dec]},
        {"name": "Delta rule (beta=1.0)", "cos_new": delta["cos_new"][i_del], "cos_old": delta["cos_old"][i_del], "cos_bg": delta["cos_bg"][i_del]},
    ]
    return {
        "d": d,
        "L_bg": L_bg,
        "g_grid": g_grid,
        "lam_grid": lam_grid,
        "beta_grid": beta_grid,
        "prism_tanh": prism,
        "global_decay": decay,
        "delta_rule": delta,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# 2A & 2B. Negation / subversion attention equivalence & tanh gradient starvation
# ---------------------------------------------------------------------------

def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def simulate_subtractive_attention(
    d: int = 64,
    d_h: int = 32,
    seq_len: int = 10,
    seed: int = 2,
) -> dict[str, Any]:
    """Compare Standard, DiffTransformer, SAFER, and Untied 2-Head attention numerically."""
    rng = np.random.default_rng(seed)

    # Construct query, keys, and values where tokens 2..seq_len-1 share common-mode distractor noise.
    common = rng.standard_normal(d_h)
    common /= np.linalg.norm(common)
    sig_dir = rng.standard_normal(d_h)
    sig_dir -= np.dot(sig_dir, common) * common
    sig_dir /= np.linalg.norm(sig_dir)
    neg_dir = rng.standard_normal(d_h)
    neg_dir -= np.dot(neg_dir, common) * common + np.dot(neg_dir, sig_dir) * sig_dir
    neg_dir /= np.linalg.norm(neg_dir)

    q = sig_dir + 0.9 * common
    k_pos = np.zeros((seq_len, d_h))
    k_neg = np.zeros((seq_len, d_h))

    # Token 0: target match; Token 1: explicit mismatch / contradiction; Tokens 2..: distractors.
    k_pos[0] = 2.6 * sig_dir + 1.0 * common
    k_pos[1] = 0.2 * sig_dir + 1.4 * common + 0.6 * neg_dir
    k_neg[0] = 0.1 * sig_dir + 1.0 * common
    k_neg[1] = 2.2 * sig_dir + 1.4 * common + 1.8 * neg_dir
    for t in range(2, seq_len):
        noise = 0.25 * rng.standard_normal(d_h)
        k_pos[t] = 1.35 * common + noise
        k_neg[t] = 1.35 * common + noise

    scale = math.sqrt(d_h)
    alpha = _softmax((k_pos @ q) / scale)
    beta = _softmax((k_neg @ q) / scale)

    # Values and linear maps to verify exact algebraic embedding of SAFER inside 2 untied heads.
    V = rng.standard_normal((seq_len, d_h))
    W_O = rng.standard_normal((d, d_h)) / math.sqrt(d_h)
    S_map = rng.standard_normal((d_h, d_h)) / math.sqrt(d_h)

    y_safer = W_O @ ((alpha @ V) - (beta @ (V @ S_map.T)))
    W_O1 = W_O
    W_O2 = -(W_O @ S_map)
    y_untied_2head = (W_O1 @ (alpha @ V)) + (W_O2 @ (beta @ V))
    safer_vs_2head_max_err = float(np.max(np.abs(y_safer - y_untied_2head)))

    # Sweep DiffTransformer lambda to measure target-vs-distractor weight ratio.
    lam_grid = [round(x, 2) for x in np.linspace(0.0, 1.2, 25)]
    diff_weights_by_lam = []
    distractor_mass_l1 = []
    target_weight = []
    mismatch_weight = []
    for lam in lam_grid:
        w = alpha - lam * beta
        diff_weights_by_lam.append([float(v) for v in w])
        target_weight.append(float(w[0]))
        mismatch_weight.append(float(w[1]))
        distractor_mass_l1.append(float(np.sum(np.abs(w[2:]))))

    return {
        "labels": ["Target (match)", "Mismatch / Neg"] + [f"Distractor {i}" for i in range(1, seq_len - 1)],
        "alpha": [float(v) for v in alpha],
        "beta": [float(v) for v in beta],
        "lam_grid": lam_grid,
        "diff_weights_by_lam": diff_weights_by_lam,
        "target_weight": target_weight,
        "mismatch_weight": mismatch_weight,
        "distractor_mass_l1": distractor_mass_l1,
        "safer_vs_2head_max_err": safer_vs_2head_max_err,
        "neg_fraction_in_standard_W_O": float(np.mean((W_O @ (alpha @ V)) < 0.0)),
    }


def simulate_gate_gradients(
    d_slot: int = 32,
    trials: int = 60,
    seed: int = 3,
) -> dict[str, Any]:
    """Measure step-0 gradient norm reaching attention outputs under tanh vs sigmoid vs standard residual."""
    rng = np.random.default_rng(seed)
    init_scales = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35]
    bias_grid = [round(x, 2) for x in np.linspace(-1.5, 2.0, 15)]

    # Across init_scales at b=0 (standard default init):
    tanh_ratio_vs_scale, sig_ratio_vs_scale = [], []
    tanh_gate_hist_002: list[float] = []
    for sigma in init_scales:
        tr, sr = [], []
        for _ in range(trials):
            H = rng.standard_normal((16, d_slot))
            W_g = rng.normal(0.0, sigma, size=(d_slot, d_slot))
            dL_dOut = rng.standard_normal((16, d_slot))
            base_norm = float(np.linalg.norm(dL_dOut))

            g_tanh = np.tanh(H @ W_g)
            g_sig = 1.0 / (1.0 + np.exp(-(H @ W_g)))
            tr.append(float(np.linalg.norm(dL_dOut * g_tanh) / base_norm))
            sr.append(float(np.linalg.norm(dL_dOut * g_sig) / base_norm))
            if abs(sigma - 0.02) < 1e-9 and len(tanh_gate_hist_002) < 2000:
                tanh_gate_hist_002.extend(float(x) for x in g_tanh.ravel()[:256])

        tanh_ratio_vs_scale.append(float(np.mean(tr)))
        sig_ratio_vs_scale.append(float(np.mean(sr)))

    # Across bias b at fixed sigma=0.02:
    tanh_ratio_vs_bias, sig_ratio_vs_bias = [], []
    for b in bias_grid:
        tr, sr = [], []
        for _ in range(trials):
            H = rng.standard_normal((16, d_slot))
            W_g = rng.normal(0.0, 0.02, size=(d_slot, d_slot))
            dL_dOut = rng.standard_normal((16, d_slot))
            base_norm = float(np.linalg.norm(dL_dOut))
            g_tanh = np.tanh(H @ W_g + b)
            g_sig = 1.0 / (1.0 + np.exp(-(H @ W_g + b)))
            tr.append(float(np.linalg.norm(dL_dOut * g_tanh) / base_norm))
            sr.append(float(np.linalg.norm(dL_dOut * g_sig) / base_norm))
        tanh_ratio_vs_bias.append(float(np.mean(tr)))
        sig_ratio_vs_bias.append(float(np.mean(sr)))

    # Symmetric sign split of random linear projection vs biological 4:1 claim.
    linear_proj = rng.standard_normal((4096,))
    pos_frac = float(np.mean(linear_proj > 0))
    neg_frac = float(np.mean(linear_proj < 0))

    return {
        "d_slot": d_slot,
        "init_scales": init_scales,
        "tanh_ratio_vs_scale": tanh_ratio_vs_scale,
        "sigmoid_ratio_vs_scale": sig_ratio_vs_scale,
        "bias_grid": bias_grid,
        "tanh_ratio_vs_bias": tanh_ratio_vs_bias,
        "sigmoid_ratio_vs_bias": sig_ratio_vs_bias,
        "tanh_gate_samples_sigma002": tanh_gate_hist_002[:1000],
        "linear_pos_frac": pos_frac,
        "linear_neg_frac": neg_frac,
    }


# ---------------------------------------------------------------------------
# 3A. 5-Atom Boolean Walsh-Hadamard Spectra
# ---------------------------------------------------------------------------

def fwht(vec: np.ndarray) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform on length-2^n vector (Parseval: sum f_hat^2 == mean f^2)."""
    a = np.array(vec, dtype=np.float64, copy=True)
    n = a.shape[-1]
    h = 1
    while h < n:
        a = a.reshape(-1, n // (2 * h), 2, h)
        x = a[..., 0, :].copy()
        y = a[..., 1, :].copy()
        a[..., 0, :] = x + y
        a[..., 1, :] = x - y
        a = a.reshape(vec.shape)
        h *= 2
    return a / n


def _subset_name(mask: int, names: str = "pqrst") -> str:
    if mask == 0:
        return "∅"
    return "".join(names[i] for i in range(len(names)) if (mask >> i) & 1)


def compute_walsh_spectra() -> dict[str, Any]:
    """Compute exact 5-atom (32-point) Walsh-Hadamard spectra for canonical Boolean formulas."""
    # Valuations indexed 0..31: bit i of x is atom i in (p, q, r, s, t).
    xs = np.arange(32)
    p = ((xs >> 0) & 1).astype(bool)
    q = ((xs >> 1) & 1).astype(bool)
    r = ((xs >> 2) & 1).astype(bool)
    s = ((xs >> 3) & 1).astype(bool)
    t = ((xs >> 4) & 1).astype(bool)

    formulas: list[tuple[str, str, np.ndarray]] = [
        ("Single literal: p", "p", p),
        ("Conjunction: p ∧ q", "p & q", p & q),
        ("Implication: p → q", "(~p) | q", (~p) | q),
        ("Negated implication: ¬(p → q)", "p & (~q)", p & (~q)),
        ("3-atom AND: p ∧ q ∧ r", "p & q & r", p & q & r),
        ("3-atom parity: p ⊕ q ⊕ r", "p ^ q ^ r", p ^ q ^ r),
        ("5-atom parity: p ⊕ q ⊕ r ⊕ s ⊕ t", "p ^ q ^ r ^ s ^ t", p ^ q ^ r ^ s ^ t),
        ("Majority-5", "sum >= 3", (p.astype(int) + q + r + s + t) >= 3),
        ("Nested depth-2: (p → q) ∧ (¬q ∨ r)", "((~p)|q) & ((~q)|r)", ((~p) | q) & ((~q) | r)),
        ("Mixed depth-3: ((p → q) ∧ (r → s)) ⊕ t", "(((~p)|q) & ((~r)|s)) ^ t", (((~p) | q) & ((~r) | s)) ^ t),
    ]

    subset_labels = [_subset_name(m) for m in range(32)]
    subset_degrees = [int(bin(m).count("1")) for m in range(32)]

    out_formulas = []
    for title, expr, truth in formulas:
        # Map True -> +1, False -> -1 so balanced functions have DC coefficient 0.
        pm = np.where(truth, 1.0, -1.0)
        coeffs = fwht(pm)
        energies = coeffs ** 2
        by_deg = [float(np.sum(energies[np.array(subset_degrees) == deg])) for deg in range(6)]
        non_dc_energy = float(np.sum(energies[1:]))
        centroid = (
            float(np.sum(np.array(subset_degrees[1:]) * energies[1:]) / non_dc_energy)
            if non_dc_energy > 1e-12
            else 0.0
        )
        p_norm = energies[energies > 1e-12]
        entropy = float(-np.sum(p_norm * np.log2(p_norm)))
        out_formulas.append(
            {
                "title": title,
                "expr": expr,
                "true_frac": float(np.mean(truth)),
                "dc_coeff": float(coeffs[0]),
                "coeffs": [float(c) for c in coeffs],
                "energy_by_degree": by_deg,
                "degree_centroid": centroid,
                "spectral_entropy_bits": entropy,
                "nonzero_chars": int(np.sum(np.abs(coeffs) > 1e-9)),
            }
        )

    return {
        "subset_labels": subset_labels,
        "subset_degrees": subset_degrees,
        "formulas": out_formulas,
    }


# ---------------------------------------------------------------------------
# 3B. Krohn-Rhodes / Barrington Complexity Ladder (R0, Z2, Z5, F20, A5, S5)
# ---------------------------------------------------------------------------

def _compose(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """Function composition (a o b)(x) = a(b(x))."""
    return tuple(a[b[i]] for i in range(len(a)))


def _inverse(a: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(a)
    for i, v in enumerate(a):
        inv[v] = i
    return tuple(inv)


def _generate_closure(generators: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    seen = set(generators)
    queue = list(generators)
    while queue:
        cur = queue.pop()
        for g in list(seen):
            for prod in (_compose(cur, g), _compose(g, cur)):
                if prod not in seen:
                    seen.add(prod)
                    queue.append(prod)
    return sorted(seen)


def _commutator_subgroup(elements: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """Compute [G, G] = < g h g^{-1} h^{-1} : g, h in G > for a permutation group."""
    comms = set()
    invs = {g: _inverse(g) for g in elements}
    for g in elements:
        gi = invs[g]
        for h in elements:
            hi = invs[h]
            comms.add(_compose(_compose(g, h), _compose(gi, hi)))
    return _generate_closure(list(comms))


def compute_krohn_rhodes_ladder(seed: int = 4) -> dict[str, Any]:
    """Build exact groups on 5 letters, compute derived series, and compare sequential vs parallel depth."""
    e = (0, 1, 2, 3, 4)
    swap01 = (1, 0, 2, 3, 4)
    rot5 = (1, 2, 3, 4, 0)
    mul2 = (0, 2, 4, 1, 3)  # x -> 2x mod 5 (generator of Z_5*)
    cyc3 = (1, 2, 0, 3, 4)
    cyc5_alt = (0, 1, 3, 4, 2)

    groups_spec: list[tuple[str, str, str, list[tuple[int, ...]], bool]] = [
        ("R0 (Boolean ∧)", "AC⁰", "Aperiodic monoid", [(0, 1, 2, 3, 4), (0, 0, 0, 0, 0)], False),
        ("Z₂ (Parity)", "TC⁰", "Abelian solvable", [e, swap01], True),
        ("Z₅ (Mod-5 shift)", "TC⁰", "Abelian solvable", [e, rot5], True),
        ("F₂₀ (Affine mod 5)", "TC⁰", "Non-abelian solvable", [e, rot5, mul2], True),
        ("A₅ (Alternating)", "NC¹-complete", "Simple non-solvable", [e, cyc3, rot5, cyc5_alt], True),
        ("S₅ (Symmetric)", "NC¹-complete", "Non-solvable", [e, swap01, rot5], True),
    ]

    rng = np.random.default_rng(seed)
    k_values = [2, 4, 8, 16, 32, 64]
    ladder = []
    for name, circuit_class, alg_type, gens, is_group in groups_spec:
        elems = _generate_closure(gens)
        if is_group:
            derived = [len(elems)]
            cur = elems
            for _ in range(3):
                cur = _commutator_subgroup(cur)
                derived.append(len(cur))
            solvable = derived[-1] == 1
        else:
            derived = [len(elems), 1, 1, 1]
            solvable = True

        # Theoretical parallel circuit depth for word length k:
        # Constant depth in TC^0 for R0..F20 vs O(log2 k) for NC^1-complete A5/S5.
        base_d = 1 if name.startswith("R0") else (2 if "Abelian" in alg_type else 3)
        parallel_depths = [base_d if solvable else int(math.ceil(math.log2(k)) + 1) for k in k_values]

        # Sample a random word of length 16 and track state element 0's trajectory.
        word_idx = rng.integers(0, len(elems), size=16)
        acc = e
        traj_img0 = [acc[0]]
        for wi in word_idx:
            acc = _compose(elems[int(wi)], acc)
            traj_img0.append(acc[0])

        ladder.append(
            {
                "name": name,
                "circuit_class": circuit_class,
                "algebra_type": alg_type,
                "order": len(elems),
                "derived_series": derived,
                "solvable": solvable,
                "k_values": k_values,
                "parallel_depths": parallel_depths,
                "sequential_steps": k_values,
                "sample_trajectory_0": traj_img0,
            }
        )

    return {"k_values": k_values, "ladder": ladder}


# ---------------------------------------------------------------------------
# 3C. Kripke Strong-Kleene 3-Valued Fixed Points vs Classical Synchronous Oscillation
# ---------------------------------------------------------------------------

# Truth encoding: F = -1, bottom (undefined) = 0, T = +1
def _k_not(a: int) -> int:
    return -a


def _k_and(a: int, b: int) -> int:
    return min(a, b)


def _k_or(a: int, b: int) -> int:
    return max(a, b)


def _sym(v: int) -> str:
    return {1: "T", 0: "⊥", -1: "F"}[v]


def compute_kripke_systems(steps: int = 8) -> dict[str, Any]:
    """Compare synchronous classical updates from all-F with Kripke monotone iteration from all-⊥."""
    systems = [
        {
            "id": "determined",
            "title": "Determined chain",
            "equations": ["x = T", "y = ¬x", "z = x ∧ ¬y"],
            "vars": ["x", "y", "z"],
            "step_fn": lambda s: (1, _k_not(s[0]), _k_and(s[0], _k_not(s[1]))),
            "expected_regime": "determined (1 classical FP, all grounded)",
        },
        {
            "id": "mutual_negation",
            "title": "Mutual negation (oscillation counterexample)",
            "equations": ["x = ¬y", "y = ¬x"],
            "vars": ["x", "y"],
            "step_fn": lambda s: (_k_not(s[1]), _k_not(s[0])),
            "expected_regime": "underdetermined (2 classical FPs, yet classical sync oscillates!)",
        },
        {
            "id": "truth_teller",
            "title": "Grounded + Truth-teller",
            "equations": ["x = T", "y = y", "z = x ∧ y"],
            "vars": ["x", "y", "z"],
            "step_fn": lambda s: (1, s[1], _k_and(s[0], s[1])),
            "expected_regime": "partially grounded (x=T grounded; y,z=⊥ underdetermined)",
        },
        {
            "id": "unique_ungrounded",
            "title": "Unique ungrounded fixed point",
            "equations": ["x = x ∧ y", "y = x ∨ ¬y"],
            "vars": ["x", "y"],
            "step_fn": lambda s: (_k_and(s[0], s[1]), _k_or(s[0], _k_not(s[1]))),
            "expected_regime": "unique_ungrounded (1 classical FP (T,T), Kripke stays (⊥,⊥))",
        },
        {
            "id": "paradoxical",
            "title": "Paradoxical 3-cycle (Liar)",
            "equations": ["x = ¬z", "y = x", "z = y"],
            "vars": ["x", "y", "z"],
            "step_fn": lambda s: (_k_not(s[2]), s[0], s[1]),
            "expected_regime": "paradoxical (0 classical FPs, Kripke fixes at (⊥,⊥,⊥))",
        },
    ]

    out = []
    for sys_cfg in systems:
        n = len(sys_cfg["vars"])
        fn = sys_cfg["step_fn"]

        # Exhaustive classical fixed points over {F, T}^n.
        classical_fps = []
        for assignment in itertools.product((-1, 1), repeat=n):
            if fn(assignment) == assignment:
                classical_fps.append([_sym(v) for v in assignment])

        # Synchronous classical trajectory starting from all-F.
        cur_c = tuple(-1 for _ in range(n))
        trace_c = [[_sym(v) for v in cur_c]]
        for _ in range(steps):
            cur_c = fn(cur_c)
            trace_c.append([_sym(v) for v in cur_c])

        # Kripke Kleene monotone trajectory starting from all-bottom.
        cur_k = tuple(0 for _ in range(n))
        trace_k = [[_sym(v) for v in cur_k]]
        kripke_converge_step = 0
        for t in range(1, steps + 1):
            nxt = fn(cur_k)
            if nxt != cur_k:
                kripke_converge_step = t
            cur_k = nxt
            trace_k.append([_sym(v) for v in cur_k])

        classical_oscillates = trace_c[-1] != trace_c[-2]
        out.append(
            {
                "id": sys_cfg["id"],
                "title": sys_cfg["title"],
                "equations": sys_cfg["equations"],
                "vars": sys_cfg["vars"],
                "expected_regime": sys_cfg["expected_regime"],
                "classical_fixed_points": classical_fps,
                "classical_fp_count": len(classical_fps),
                "classical_oscillates_from_all_F": classical_oscillates,
                "trace_classical": trace_c,
                "trace_kripke": trace_k,
                "kripke_fixed_point": trace_k[-1],
                "kripke_converge_step": kripke_converge_step,
            }
        )

    return {"steps": steps, "systems": out}


# ---------------------------------------------------------------------------
# 4A. Random-Init Metric Floors (Untrained vs Structured/Trained)
# ---------------------------------------------------------------------------

def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _cosine_vec(u: np.ndarray, v: np.ndarray) -> float:
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.dot(u, v) / denom) if denom > 1e-12 else 0.0


def _participation_ratio(acts: np.ndarray) -> float:
    centered = acts - np.mean(acts, axis=0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    eigs = s ** 2
    denom = float(np.sum(eigs ** 2))
    return float((np.sum(eigs) ** 2) / denom) if denom > 1e-12 else 0.0


def simulate_random_init_floors(
    d_list: list[int] | None = None,
    n_seeds: int = 10,
    seed: int = 5,
) -> dict[str, Any]:
    """Reproduce the random-init Walsh spectral cosine trap vs matched-minus-mismatched calibration."""
    if d_list is None:
        d_list = [16, 32, 64, 128, 256]

    rng = np.random.default_rng(seed)
    xs = np.arange(32)
    X_bits = np.stack([((xs >> i) & 1) * 2.0 - 1.0 for i in range(5)], axis=-1)  # (32, 5)

    # 8 distinct 5-atom target Boolean formulas for matched vs mismatched comparisons.
    p, q, r, s, t = [((xs >> i) & 1).astype(bool) for i in range(5)]
    targets = [
        np.where(p & q, 1.0, -1.0),
        np.where((~p) | q, 1.0, -1.0),
        np.where(p ^ q ^ r, 1.0, -1.0),
        np.where((p & q) | (r & s), 1.0, -1.0),
        np.where(((~p) | q) & ((~q) | r), 1.0, -1.0),
        np.where((p.astype(int) + q + r + s + t) >= 3, 1.0, -1.0),
        np.where(p ^ q ^ r ^ s ^ t, 1.0, -1.0),
        np.where((p & (~r)) | (s & t), 1.0, -1.0),
    ]
    n_f = len(targets)

    untrained_raw_all, untrained_raw_nodc, untrained_delta = [], [], []
    trained_raw_all, trained_raw_nodc, trained_delta = [], [], []
    untrained_pr_ratio, structured_pr_ratio = [], []

    for d in d_list:
        # Compute spectral energy profiles |f_hat(S)|^2 for each (seed, formula).
        # Untrained: random MLP evaluated on [X_bits, formula_id_emb] -> no learned formula semantics.
        u_specs = np.zeros((n_seeds, n_f, 32))
        t_specs = np.zeros((n_seeds, n_f, 32))
        u_prs, s_prs = [], []

        f_embs = rng.standard_normal((n_f, 4)) * 0.5
        for sd in range(n_seeds):
            W1 = rng.standard_normal((9, d)) / math.sqrt(9)
            b1 = rng.standard_normal(d) * 0.25
            W2 = rng.standard_normal((d, 1)) / math.sqrt(d)
            for fi in range(n_f):
                inp = np.concatenate([X_bits, np.broadcast_to(f_embs[fi], (32, 4))], axis=-1)
                h = _gelu(inp @ W1 + b1)
                logits_u = (h @ W2).ravel()
                u_specs[sd, fi] = fwht(logits_u) ** 2
                if fi == 0:
                    u_prs.append(_participation_ratio(h) / d)

                # Simulated trained logits: true target + seed-specific residual noise.
                logits_t = 2.0 * targets[fi] + 0.5 * logits_u + 0.25 * rng.standard_normal(32)
                t_specs[sd, fi] = fwht(logits_t) ** 2

            # Structured low-rank activation (rank-4 manifold + small noise) for PR comparison.
            lat = rng.standard_normal((32, 4))
            proj = rng.standard_normal((4, d)) / math.sqrt(4)
            s_prs.append(_participation_ratio(lat @ proj + 0.05 * rng.standard_normal((32, d))) / d)

        def pair_stats(specs: np.ndarray) -> tuple[float, float, float]:
            raw_all, raw_nodc, matched_nodc, mismatched_nodc = [], [], [], []
            for s1 in range(n_seeds):
                for s2 in range(s1 + 1, n_seeds):
                    for f1 in range(n_f):
                        raw_all.append(_cosine_vec(specs[s1, f1], specs[s2, f1]))
                        c_m = _cosine_vec(specs[s1, f1, 1:], specs[s2, f1, 1:])
                        raw_nodc.append(c_m)
                        matched_nodc.append(c_m)
                        f2 = (f1 + 1) % n_f
                        mismatched_nodc.append(_cosine_vec(specs[s1, f1, 1:], specs[s2, f2, 1:]))
            return (
                float(np.mean(raw_all)),
                float(np.mean(raw_nodc)),
                float(np.mean(matched_nodc) - np.mean(mismatched_nodc)),
            )

        ua, un, ud = pair_stats(u_specs)
        ta, tn, td = pair_stats(t_specs)
        untrained_raw_all.append(ua)
        untrained_raw_nodc.append(un)
        untrained_delta.append(ud)
        trained_raw_all.append(ta)
        trained_raw_nodc.append(tn)
        trained_delta.append(td)
        untrained_pr_ratio.append(float(np.mean(u_prs)))
        structured_pr_ratio.append(float(np.mean(s_prs)))

    return {
        "d_list": d_list,
        "untrained_raw_all": untrained_raw_all,
        "untrained_raw_nodc": untrained_raw_nodc,
        "untrained_matched_minus_mismatched": untrained_delta,
        "trained_raw_all": trained_raw_all,
        "trained_raw_nodc": trained_raw_nodc,
        "trained_matched_minus_mismatched": trained_delta,
        "untrained_pr_ratio": untrained_pr_ratio,
        "structured_pr_ratio": structured_pr_ratio,
    }


# ---------------------------------------------------------------------------
# 4B. Slot Fragmentation & Parameter Overhead at Fixed d_total = 128
# ---------------------------------------------------------------------------

def simulate_slot_fragmentation(
    d_total: int = 128,
    k_list: list[int] | None = None,
    L_list: list[int] | None = None,
    vocab_size: int = 20,
    trials: int = 60,
    seed: int = 6,
) -> dict[str, Any]:
    """Compare full-stream HRR vs hard-sliced slots at fixed d_total=128 + exact Option A param overhead."""
    if k_list is None:
        k_list = [1, 2, 4, 8, 16]
    if L_list is None:
        L_list = [2, 4, 8, 12, 16, 24]

    rng = np.random.default_rng(seed)

    def hrr_acc(d_s: int, L_eff: int) -> float:
        vocab = rng.standard_normal((vocab_size, d_s))
        vocab /= np.linalg.norm(vocab, axis=-1, keepdims=True)
        hits = 0
        for _ in range(trials):
            roles = make_unitary_roles(rng, L_eff, d_s)
            idx = rng.integers(0, vocab_size, size=L_eff)
            m = np.sum(hrr_bind(roles, vocab[idx]), axis=0)
            rec = hrr_unbind(roles[0], m)
            hits += int(np.argmax(vocab @ rec) == int(idx[0]))
        return hits / trials

    by_k: dict[str, Any] = {}
    for k in k_list:
        d_s = d_total // k
        # Worst-case unrouted (all L items collide in one slot) vs Oracle balanced routing (ceil(L/k) per slot).
        acc_single_slot = [hrr_acc(d_s, L) for L in L_list]
        acc_oracle_split = [hrr_acc(d_s, max(1, math.ceil(L / k))) for L in L_list]

        # Exact per-layer parameter accounting for GPT-2 vs PRISM Option A (plan lines 79-97 & 103).
        # Standard transformer layer: Q,K,V,O = 4 d^2; FFN (4d) = 8 d^2 -> 12 d^2.
        gpt2_attn = 4 * d_total * d_total
        gpt2_ffn = 8 * d_total * d_total
        # Option A: Q_i (k * d_s^2), K_{i<-j} (k^2 * d_s^2), V_{i<-j} (k^2 * d_s^2), gate W_g^{i<-j} (k^2 * d_s^2),
        # plus independent per-slot FFNs (k * 8 * d_s^2 = 8 * d_total * d_s).
        optA_q = k * (d_s * d_s)
        optA_kv_pairs = 2 * (k * k) * (d_s * d_s)  # = 2 * d_total^2 (constant, but k^2 attention maps!)
        optA_gates = (k * k) * (d_s * d_s)         # = d_total^2 purely in gate projections
        optA_ffn = k * 8 * (d_s * d_s)             # = 8 * d_total * d_s (shrinks as 1/k!)
        optA_total = optA_q + optA_kv_pairs + optA_gates + optA_ffn
        routing_share = float((optA_kv_pairs + optA_gates) / optA_total)

        by_k[str(k)] = {
            "k": k,
            "d_s": d_s,
            "attention_maps_per_layer": k * k,
            "acc_single_slot": acc_single_slot,
            "acc_oracle_split": acc_oracle_split,
            "gpt2_layer_params": gpt2_attn + gpt2_ffn,
            "optA_layer_params": optA_total,
            "optA_ffn_params": optA_ffn,
            "optA_routing_and_gate_params": optA_kv_pairs + optA_gates,
            "optA_routing_share": routing_share,
        }

    return {"d_total": d_total, "k_list": k_list, "L_list": L_list, "by_k": by_k}


def run_all_simulations(seed: int = 0) -> dict[str, Any]:
    """Run all four simulation modules and return one JSON-serializable dictionary."""
    return {
        "binding_capacity": simulate_binding_capacity(seed=seed),
        "belief_revision": simulate_belief_revision(seed=seed + 1),
        "subtractive_attention": simulate_subtractive_attention(seed=seed + 2),
        "gate_gradients": simulate_gate_gradients(seed=seed + 3),
        "walsh_spectra": compute_walsh_spectra(),
        "krohn_rhodes": compute_krohn_rhodes_ladder(seed=seed + 4),
        "kripke": compute_kripke_systems(steps=8),
        "random_init_floors": simulate_random_init_floors(seed=seed + 5),
        "slot_fragmentation": simulate_slot_fragmentation(seed=seed + 6),
    }


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    data = run_all_simulations()
    dt = time.perf_counter() - t0
    print(f"Completed all 9 simulations in {dt:.2f}s")
    print(f"SAFER vs untied 2-head max algebraic error: {data['subtractive_attention']['safer_vs_2head_max_err']:.2e}")
    print(f"HRR d=64 L=8 top-1 acc: {data['binding_capacity']['curves']['64']['hrr'][4]:.3f}")
    print(f"Untrained vs trained Walsh delta (d=64): "
          f"{data['random_init_floors']['untrained_matched_minus_mismatched'][2]:+.3f} vs "
          f"{data['random_init_floors']['trained_matched_minus_mismatched'][2]:+.3f}")
