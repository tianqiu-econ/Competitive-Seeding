"""Optimal acquisition campaigns of a given mass.

B can pay A's customers to switch for one period. In group i, A's customers have standardized
resistance rho/sigma = alpha_i - xi/sigma with alpha_i = (y0 - b_i)/sigma, and the cheapest way
to acquire mass a_i is to take the least resistant ones: everyone with resistance up to a
cutoff r_i, where a_i = mu_i [Phi(alpha_i) - Phi(alpha_i - r_i/sigma)]. The cost is

    C_i(a_i) = mu_i sigma [alpha_i s_i - phi(alpha_i - r_i/sigma) + phi(alpha_i)],  s_i = a_i/mu_i,

with marginal cost C_i'(a_i) = r_i (the resistance of the last customer acquired).

A campaign of mass m solves

    max_a  delta * [Pi^r(b + Bop a) - Pi^r(b)] - sum_i C_i(a_i)
    s.t.   sum_i a_i = m,  0 <= a_i <= mu_i (1 - q_i),

for rule r in {F, N}. At an optimum (KKT) every active group has the same marginal net value
delta * dPi/da_i - r_i = nu, and inactive groups have delta * dPi/da_i <= nu (their marginal
cost is zero). The solver uses several starting points and reports the KKT residual.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize

from .model import Market, Phi, phi, ndtri


def cutoff(mkt: Market, a):
    alpha = mkt.baseline["alpha"]
    s = np.clip(np.asarray(a) / mkt.mu, 0.0, None)
    lo = np.clip(Phi(alpha) - s, 1e-300, 1.0)
    return mkt.sigma * (alpha - ndtri(lo))


def cost(mkt: Market, a):
    alpha = mkt.baseline["alpha"]
    s = np.asarray(a) / mkt.mu
    r = cutoff(mkt, a)
    per = mkt.sigma * (alpha * s - phi(alpha - r / mkt.sigma) + phi(alpha))
    return float(mkt.mu @ per)


def min_cost_campaign(mkt: Market, m: float):
    """Common resistance cutoff everywhere: the cheapest campaign of mass m."""
    alpha, mu = mkt.baseline["alpha"], mkt.mu
    mass = lambda r: float(mu @ (Phi(alpha) - Phi(alpha - r / mkt.sigma))) - m  # noqa: E731
    r = brentq(mass, 0.0, 50.0 * mkt.sigma, xtol=1e-15)
    return mu * (Phi(alpha) - Phi(alpha - r / mkt.sigma))


def campaign_value(mkt: Market, a, rule: str, delta: float):
    return delta * (mkt.profit(mkt.state(a), rule) - mkt.profit(mkt.baseline["b"], rule)) \
        - cost(mkt, a)


def kkt_residual(mkt: Market, a, rule: str, delta: float, active_tol: float = 1e-9):
    g = delta * mkt.profit_gradient_a(a, rule) - cutoff(mkt, a)
    cap = mkt.baseline["capacity"]
    inner = (a > active_tol) & (a < cap - active_tol)
    if not inner.any():
        return 0.0, g
    nu = float(np.mean(g[inner]))
    res = np.max(np.abs(g[inner] - nu))
    zero = a <= active_tol
    full = a >= cap - active_tol
    if zero.any():
        res = max(res, float(np.max(np.maximum(g[zero] - nu, 0.0))))
    if full.any():
        res = max(res, float(np.max(np.maximum(nu - g[full], 0.0))))
    return float(res), g


def optimal_campaign(mkt: Market, m: float, rule: str, delta: float = 1.0,
                     starts=None, seed: int = 0):
    """Best campaign of mass m under renewal rule 'F' or 'N'. Returns a dict with the
    allocation a (mass per group), value, KKT residual and mean source position index."""
    cap = mkt.baseline["capacity"]
    if m >= cap.sum():
        raise ValueError("campaign mass exceeds A's customer base")
    G = mkt.G
    rng = np.random.default_rng(seed)
    cands = [min_cost_campaign(mkt, m), np.minimum(cap, m / G)]
    cands += [rng.dirichlet(np.ones(G)) * m for _ in range(3)]
    if starts is not None:
        cands += [np.asarray(s, float) for s in starts]
    cons = [dict(type="eq", fun=lambda a: a.sum() - m, jac=lambda a: np.ones(G))]
    bounds = [(0.0, c) for c in cap]
    obj = lambda a: -campaign_value(mkt, a, rule, delta)  # noqa: E731
    jac = lambda a: cutoff(mkt, a) - delta * mkt.profit_gradient_a(a, rule)  # noqa: E731
    best = None
    for a0 in cands:
        a0 = np.clip(a0, 0, cap)
        a0 = a0 * m / a0.sum()
        res = minimize(obj, a0, jac=jac, method="SLSQP", bounds=bounds, constraints=cons,
                       options=dict(ftol=1e-15, maxiter=1000))
        if best is None or res.fun < best.fun - 1e-14:
            best = res
    a = np.clip(best.x, 0, cap)
    a *= m / a.sum()
    kkt, _ = kkt_residual(mkt, a, rule, delta)
    return dict(a=a, value=-best.fun, kkt=kkt, cost=cost(mkt, a), rule=rule)


def first_order_shift(mkt: Market, m: float, K):
    """First-order prediction of how price competition moves a campaign (cost-weighted
    composition response): a_N - a_F is proportional to r0 * (K - Kbar), where K is the
    strategic source weight (N - F), r0_j = 1/C_j'' at the minimum-cost campaign measures how
    cheaply acquisition in group j expands, and Kbar is the r0-weighted mean of K."""
    alpha, mu, sig = mkt.baseline["alpha"], mkt.mu, mkt.sigma
    mass = lambda r: float(mu @ (Phi(alpha) - Phi(alpha - r / sig))) - m  # noqa: E731
    rbar = brentq(mass, 0.0, 50.0 * sig, xtol=1e-15)
    r0 = mu * phi(alpha - rbar / sig) / sig
    K = np.asarray(K, float)
    Kbar = float(r0 @ K) / float(r0.sum())
    return r0 * (K - Kbar)
