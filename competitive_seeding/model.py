"""A duopoly with probabilistic choice and local network effects on a finite set of groups.

Two firms, A and B, sell to consumer groups i = 1..G with masses mu_i. A consumer in group i
buys B when

    w_i + xi >= y,       xi ~ N(0, sigma^2),

where y = p_B - p_A is the price difference and w_i is the group's mean relative value of B.
The mean relative value is a primitive part v_i plus network value from contacts:

    w = v + beta * [N_B(q) - N_A(q)],
    N_B(q) = omega * H q + lam * H (q * H q),      N_A(q) = N_B(1 - q),
    (H f)_i = sum_j h_ij mu_j f_j,

where q_i is the share of group i that has used B and h_ij >= 0 is the contact weight of
recipient i on source j. Because the quadratic terms cancel in the difference, a change in the
inherited state moves mean values linearly:

    w(q) - w(q_bar) = Bop @ a,      a_j = mu_j * (q_j - q_bar_j)  (mass moved to B in group j),
    Bop = beta * (2 omega h + lam h diag(d) + lam h diag(mu) h),      d = h @ mu.

Prices are set in a static Nash equilibrium given w. With F(y) = sum_i mu_i Phi((y - w_i)/sigma)
(A's share) and f = F', the first-order conditions are

    y = dc + (1 - 2F)/f,     p_A - c_A = F/f,     p_B - c_B = (1 - F)/f,

and the equilibrium is unique when max(w) - min(w) < 2 sigma.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

SQRT2PI = np.sqrt(2.0 * np.pi)


def phi(z):
    return np.exp(-0.5 * np.asarray(z) ** 2) / SQRT2PI


def Phi(z):
    return ndtr(z)


@dataclass
class NashState:
    """Price equilibrium at a vector of mean relative values."""
    y: float          # p_B - p_A
    F: float          # A's share
    f: float          # density of relative value at y
    mA: float         # A's margin
    mB: float         # B's margin

    @property
    def QB(self) -> float:
        return 1.0 - self.F

    @property
    def profit_B(self) -> float:
        return self.mB * (1.0 - self.F)

    @property
    def profit_A(self) -> float:
        return self.mA * self.F


@dataclass
class Market:
    """Groups, contacts and parameters.

    v      primitive relative value of B in each group (for Hotelling groups at x_i with
           transport cost t, v_i = t (x_i - 1/2))
    mu     group masses, summing to one
    h      contact matrix, h[i, j] = weight of source j for recipient i
    """
    v: np.ndarray
    mu: np.ndarray
    h: np.ndarray
    sigma: float = 1.0
    beta: float = 1.0
    omega: float = 0.5
    lam: float = 0.0
    dc: float = 0.0                       # c_B - c_A
    tol: float = 1e-14
    baseline: dict = field(init=False, repr=False)

    def __post_init__(self):
        self.v = np.asarray(self.v, float)
        self.mu = np.asarray(self.mu, float)
        self.h = np.asarray(self.h, float)
        G = len(self.v)
        if self.mu.shape != (G,) or self.h.shape != (G, G):
            raise ValueError("v, mu and h must have shapes (G,), (G,) and (G, G)")
        if abs(self.mu.sum() - 1.0) > 1e-10 or np.any(self.mu <= 0):
            raise ValueError("masses must be positive and sum to one")
        if np.any(self.h < 0):
            raise ValueError("contact weights must be nonnegative")
        self.d = self.h @ self.mu
        self.Bop = self.beta * (2 * self.omega * self.h + self.lam * self.h * self.d[None, :]
                                + self.lam * self.h @ (self.mu[:, None] * self.h))
        self.baseline = self._baseline()

    # ------------------------------------------------------------------ demand and prices
    @property
    def G(self) -> int:
        return len(self.v)

    def mixture(self, w, y):
        z = (y - np.asarray(w)) / self.sigma
        return float(self.mu @ Phi(z)), float(self.mu @ phi(z)) / self.sigma

    def nash(self, w) -> NashState:
        w = np.asarray(w, float)
        if np.ptp(w) >= 2 * self.sigma:
            raise ValueError("oscillation of mean values >= 2 sigma: uniqueness not guaranteed")

        def foc(y):
            F, f = self.mixture(w, y)
            return y - self.dc - (1 - 2 * F) / f

        lo, hi = w.min() - 8 * self.sigma, w.max() + 8 * self.sigma
        y = brentq(foc, lo, hi, xtol=self.tol, rtol=4 * np.finfo(float).eps, maxiter=400)
        F, f = self.mixture(w, y)
        return NashState(y=y, F=F, f=f, mA=F / f, mB=(1 - F) / f)

    def nash_gradients(self, w):
        """Derivatives of the Nash outcome with respect to each group's mean value w_i.

        Returns the state and a dict of gradients (arrays of length G) for y, p_A - c_A,
        p_B - c_B and B's profit, obtained by implicit differentiation of the first-order
        condition. Exact up to the root-finding tolerance."""
        w = np.asarray(w, float)
        s = self.nash(w)
        z = (s.y - w) / self.sigma
        pz = phi(z)
        F_w = -self.mu * pz / self.sigma
        f_w = self.mu * z * pz / self.sigma ** 2
        F_y = s.f
        f_y = -float(self.mu @ (z * pz)) / self.sigma ** 2
        g_y = 3.0 + (1 - 2 * s.F) * f_y / s.f ** 2
        g_w = 2 * F_w / s.f + (1 - 2 * s.F) * f_w / s.f ** 2
        dy = -g_w / g_y
        dF = F_y * dy + F_w
        df = f_y * dy + f_w
        dmA = dF / s.f - s.F * df / s.f ** 2
        dmB = -dF / s.f - (1 - s.F) * df / s.f ** 2
        dPiB = -2 * (1 - s.F) * dF / s.f - (1 - s.F) ** 2 * df / s.f ** 2
        return s, dict(y=dy, mA=dmA, mB=dmB, profit_B=dPiB)

    # ------------------------------------------------------------------ baseline
    def _netdiff(self, q):
        Hf = lambda f: self.h @ (self.mu * f)  # noqa: E731
        return self.beta * (self.omega * Hf(2 * q - 1)
                            + self.lam * Hf(Hf(q) + self.d * q - self.d))

    def _baseline(self):
        q = Phi((self.v - self.dc) / self.sigma)
        for _ in range(5000):
            b = self.v + self._netdiff(q)
            s = self.nash(b)
            qn = Phi((b - s.y) / self.sigma)
            if np.max(np.abs(qn - q)) < 1e-15:
                q = qn
                break
            q = 0.5 * q + 0.5 * qn
        else:
            raise RuntimeError("baseline fixed point did not converge")
        b = self.v + self._netdiff(q)
        s = self.nash(b)
        return dict(b=b, q=q, nash=s, y0=s.y, alpha=(s.y - b) / self.sigma,
                    capacity=self.mu * (1 - q))

    # ------------------------------------------------------------------ renewal profits
    def state(self, a):
        """Mean relative values after B moves mass a_j of group j to B."""
        return self.baseline["b"] + self.Bop @ np.asarray(a, float)

    def profit(self, w, rule):
        """B's renewal operating profit. rule 'N': both firms reprice (Nash).
        rule 'F': both keep baseline prices."""
        if rule == "N":
            return self.nash(w).profit_B
        if rule == "F":
            y0, mB0 = self.baseline["y0"], self.baseline["nash"].mB
            return mB0 * (1 - self.mixture(w, y0)[0])
        raise ValueError("rule must be 'N' or 'F'")

    def profit_gradient_w(self, w, rule):
        """Gradient of B's renewal profit with respect to mean values w."""
        if rule == "N":
            return self.nash_gradients(w)[1]["profit_B"]
        y0, mB0 = self.baseline["y0"], self.baseline["nash"].mB
        return mB0 * self.mu * phi((y0 - np.asarray(w)) / self.sigma) / self.sigma

    def profit_gradient_a(self, a, rule):
        return self.Bop.T @ self.profit_gradient_w(self.state(a), rule)


def hotelling_groups(G: int, t: float = 1.0):
    """G equal groups at x_i = (i + 1/2)/G on [0, 1], A at 0 and B at 1: v_i = t (x_i - 1/2)."""
    x = (np.arange(G) + 0.5) / G
    return x, t * (x - 0.5), np.full(G, 1.0 / G)
