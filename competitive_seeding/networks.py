"""Contact matrices between groups. Every generator returns h with h[i, j] >= 0 the weight of
source j for recipient i; normalize() rescales to a given mean contact mass sum_ij mu_i h_ij mu_j.
"""
from __future__ import annotations

import numpy as np


def normalize(h, mu, mean_degree=1.25):
    h = np.asarray(h, float)
    tot = float(mu @ h @ mu)
    if tot <= 0:
        raise ValueError("empty network")
    return h * mean_degree / tot


def complete(G):
    return np.ones((G, G))


def star(G, hub):
    h = np.zeros((G, G))
    h[hub, :] = 1
    h[:, hub] = 1
    h[hub, hub] = 0
    return h


def cycle(order):
    G = len(order)
    h = np.zeros((G, G))
    for k in range(G):
        i, j = order[k], order[(k + 1) % G]
        h[i, j] = h[j, i] = 1
    return h


def low_rank_kernel(x, dstar=1.25, k=5.0):
    """h(x, z) = d* - k (x - 1/2)(z - 1/2): every location has the same contact mass d*;
    k > 0 contacts cross preferences, k < 0 contacts follow them (needs d* >= |k|/4)."""
    u = np.asarray(x) - 0.5
    return dstar - k * np.outer(u, u)


def random_graph(x, rng, kind="random", density=0.5, scale=0.25, weighted=True):
    """Random symmetric contact matrix between groups located at x in [0, 1].

    kind = 'random'      link probability `density` for every pair (Erdos-Renyi)
           'homophily'   probability decays with distance: exp(-|x_i - x_j| / scale)
           'cross'       probability rises with distance: exp(-(1 - |x_i - x_j|) / scale)
    Links get uniform(0.5, 1.5) weights when weighted. Within-group contacts are drawn with
    the same rule at distance zero."""
    x = np.asarray(x)
    D = np.abs(x[:, None] - x[None, :])
    if kind == "random":
        P = np.full_like(D, density)
    elif kind == "homophily":
        P = np.exp(-D / scale)
    elif kind == "cross":
        P = np.exp(-(1.0 - D) / scale)
    else:
        raise ValueError(kind)
    G = len(x)
    U = rng.random((G, G))
    A = np.triu(U < P).astype(float)
    if weighted:
        A *= np.triu(rng.uniform(0.5, 1.5, (G, G)))
    A = np.triu(A) + np.triu(A, 1).T
    return A
