"""Value of a source under fixed and competitive renewal prices.

A *source* is a group in which B acquires (moves) a small mass of A's customers; its use
changes the mean values of its contacts, the *recipients*. For a marginal mass at source j:

    F value   d Pi^F / d a_j    renewal profit at fixed prices (sales the source creates)
    N value   d Pi^N / d a_j    renewal profit when both firms reprice

Strategic identity (envelope theorem). At a Nash baseline B's own price is optimal and
d pi_B / d p_A = Q_B, so the two values differ only through the rival's price response:

    N value - F value = Q_B * d p_A / d a_j.

Recipient and source weights. Writing g_i for the change in group i's mean value,
N - F = sum_i psi_i g_i with recipient weight psi_i = Q_B * d p_A / d w_i, and the source
weight is K_j = sum_i Bop_ij psi_i. At a symmetric baseline with equal costs,

    psi_i = (f_i / f_*) * [ (b_i - E b) / (4 f_* sigma^2) - 1/6 ] * mu_i,

where f_i = phi((y0 - b_i)/sigma)/sigma is group i's density at the price cutoff,
f_* = sum mu_i f_i and E b is the mean of b among consumers at the cutoff. A recipient raises a
source's competitive value when it sits at the price margin and already leans toward B (the
rival softens), and lowers it through the common part (the rival cuts its price).

The same two-term structure holds exactly at any baseline, with baseline-specific
coefficients (premium_decomposition): a source's competitive premium depends on its contacts
only through how many of them sit at the price margin (reach) and how much those marginal
contacts already favor B (lean).
"""
from __future__ import annotations

import numpy as np

from .model import Market, Phi, phi


def recipient_weights(mkt: Market) -> np.ndarray:
    """psi_i = Q_B * d p_A / d w_i at the baseline (exact, any baseline)."""
    b = mkt.baseline["b"]
    s, grad = mkt.nash_gradients(b)
    # p_A = c_A + mA; B's profit responds to p_A with slope Q_B
    return s.QB * grad["mA"]


def recipient_weights_symmetric(mkt: Market) -> np.ndarray:
    """Closed form of psi at a symmetric baseline with equal costs."""
    b, y0 = mkt.baseline["b"], mkt.baseline["y0"]
    f = phi((y0 - b) / mkt.sigma) / mkt.sigma
    fs = float(mkt.mu @ f)
    Eb = float((mkt.mu * f) @ b) / fs
    return mkt.mu * f / fs * ((b - Eb) / (4 * fs * mkt.sigma ** 2) - 1.0 / 6.0)


def premium_decomposition(mkt: Market, delta: float = 1.0) -> dict:
    """Exact two-statistic form of the strategic component at ANY Nash baseline.

    With z_i = (y0 - b_i)/sigma and f_i = phi(z_i)/sigma, implicit differentiation of the
    first-order condition gives psi_i = Q_B mu_i f_i (p + r z_i) for two scalars p, r that depend
    only on the baseline. Hence for every source j

        N_j - F_j = coef_lean * lean_j + coef_reach * reach_j

    with lean and reach from margin_lean_and_reach(). At a symmetric baseline
    coef_lean = delta / (4 f_* sigma^2) and coef_reach = -delta / 6."""
    b, y = mkt.baseline["b"], mkt.baseline["y0"]
    sig, mu = mkt.sigma, mkt.mu
    z = (y - b) / sig
    fi = phi(z) / sig
    f = float(mu @ fi)
    F = float(mu @ Phi(z))
    S1 = float(mu @ (z * fi))
    g_y = 3.0 - (1 - 2 * F) * S1 / (sig * f ** 2)
    e0 = 2.0 / (f * g_y)
    e1 = -(1 - 2 * F) / (sig * f ** 2 * g_y)
    p = (f * e0 - 1) / f + F * S1 * e0 / (sig * f ** 2)
    r = e1 - F * (1 - S1 * e1) / (sig * f ** 2)
    QB = 1 - F
    psi = QB * mu * fi * (p + r * z)
    wgt = mu * fi / f
    Ez = float(wgt @ z)
    coef_lean = -delta * QB * f * r / sig
    coef_reach = delta * QB * f * (p + r * Ez)
    lean, reach, _ = margin_lean_and_reach(mkt)
    K = delta * mkt.Bop.T @ recipient_weights(mkt)
    return dict(coef_lean=coef_lean, coef_reach=coef_reach, psi=psi,
                psi_residual=float(np.max(np.abs(psi - recipient_weights(mkt)))),
                residual=float(np.max(np.abs(K - coef_lean * lean - coef_reach * reach))))


def is_symmetric(mkt: Market, tol: float = 1e-10) -> bool:
    """Mirror symmetry: reversing the groups maps v to -v and leaves h and mu unchanged."""
    return (abs(mkt.dc) < tol and np.allclose(mkt.v, -mkt.v[::-1], atol=tol)
            and np.allclose(mkt.mu, mkt.mu[::-1], atol=tol)
            and np.allclose(mkt.h, mkt.h[::-1, ::-1], atol=tol))


def margin_lean_and_reach(mkt: Market):
    """Two summaries of whom a source reaches at the price margin.

    reach_j = sum_i Bop_ij mu_i f_i / f_*                (marginal recipients reached)
    lean_j  = sum_i Bop_ij mu_i f_i (b_i - E b) / f_*    (how much they already favor B)

    At a symmetric baseline the source weight is exactly
    K_j = lean_j / (4 f_* sigma^2) - reach_j / 6."""
    b, y0 = mkt.baseline["b"], mkt.baseline["y0"]
    f = phi((y0 - b) / mkt.sigma) / mkt.sigma
    fs = float(mkt.mu @ f)
    Eb = float((mkt.mu * f) @ b) / fs
    wgt = mkt.mu * f / fs
    reach = mkt.Bop.T @ wgt
    lean = mkt.Bop.T @ (wgt * (b - Eb))
    return lean, reach, fs


def centralities(mkt: Market):
    """Network-only rankings of sources: contact mass reached and eigenvector centrality
    of the mass-weighted contact matrix (sources are columns)."""
    reach = mkt.h.T @ mkt.mu                      # sum_i mu_i h_ij
    W = (mkt.h * mkt.mu[:, None]).T               # W[j, i] = mu_i h_ij: source j -> recipient i
    vals, vecs = np.linalg.eig(W)
    k = int(np.argmax(vals.real))
    ev = np.abs(vecs[:, k].real)
    return dict(degree=reach, eigenvector=ev / ev.max() if ev.max() > 0 else ev)


def source_values(mkt: Market, delta: float = 1.0) -> dict:
    """Marginal value of acquiring mass at each group, per unit of mass.

    Returns F and N values (discounted by delta), their difference, the identity residual
    |(N - F) - delta * Q_B * dp_A/da| and, at symmetric baselines, the closed-form check."""
    a0 = np.zeros(mkt.G)
    Fv = delta * mkt.profit_gradient_a(a0, "F")
    Nv = delta * mkt.profit_gradient_a(a0, "N")
    psi = recipient_weights(mkt)
    K = delta * mkt.Bop.T @ psi
    out = dict(F=Fv, N=Nv, NF=Nv - Fv, K=K,
               identity_residual=float(np.max(np.abs((Nv - Fv) - K))),
               symmetric=is_symmetric(mkt))
    if out["symmetric"]:
        Ksym = delta * mkt.Bop.T @ recipient_weights_symmetric(mkt)
        out["closed_form_residual"] = float(np.max(np.abs(K - Ksym)))
    return out
