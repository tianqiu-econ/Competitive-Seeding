import numpy as np
import pytest

import competitive_seeding as cs
from competitive_seeding import networks as nw


def asym_market(lam=0.3, dc=0.05, seed=3):
    rng = np.random.default_rng(seed)
    x, v, mu = cs.hotelling_groups(7)
    mu = rng.dirichlet(np.ones(7) * 5)
    h = nw.normalize(nw.random_graph(x, rng, "random", density=.6), mu, 1.0)
    return cs.Market(v * 1.1, mu, h, sigma=1.0, beta=1.0, omega=.5, lam=lam, dc=dc)


def sym_market(h_fn, G=6):
    x, v, mu = cs.hotelling_groups(G)
    return cs.Market(v, mu, nw.normalize(h_fn(x), mu, 1.25))


def test_operator_is_exact_change_in_mean_values():
    m = asym_market()
    q0 = m.baseline["q"]
    a = np.linspace(.001, .004, m.G) * m.mu
    lhs = (m.v + m._netdiff(q0 + a / m.mu)) - (m.v + m._netdiff(q0))
    assert np.allclose(lhs, m.Bop @ a, atol=1e-14)


def test_nash_gradients_match_finite_differences():
    m = asym_market()
    w = m.baseline["b"]
    _, g = m.nash_gradients(w)
    eps = 1e-6
    for i in range(m.G):
        e = np.zeros(m.G); e[i] = eps
        up, dn = m.nash(w + e), m.nash(w - e)
        assert g["y"][i] == pytest.approx((up.y - dn.y) / (2 * eps), abs=1e-7)
        assert g["mA"][i] == pytest.approx((up.mA - dn.mA) / (2 * eps), abs=1e-7)
        assert g["profit_B"][i] == pytest.approx((up.profit_B - dn.profit_B) / (2 * eps), abs=1e-7)


def test_strategic_identity_at_asymmetric_baseline():
    m = asym_market()
    assert abs(m.baseline["y0"]) > 1e-3          # genuinely asymmetric
    sv = cs.source_values(m, delta=.9)
    assert sv["identity_residual"] < 1e-12
    # and against brute-force differences of the two profit functions
    eps = 1e-6
    for j in range(m.G):
        e = np.zeros(m.G); e[j] = eps
        dN = (m.profit(m.state(e), "N") - m.profit(m.state(-e), "N")) / (2 * eps)
        dF = (m.profit(m.state(e), "F") - m.profit(m.state(-e), "F")) / (2 * eps)
        assert .9 * (dN - dF) == pytest.approx(sv["NF"][j], abs=1e-7)


def test_closed_form_weights_at_symmetric_baseline():
    m = sym_market(lambda x: nw.low_rank_kernel(x, 1.25, 4.0))
    sv = cs.source_values(m, delta=.9)
    assert sv["symmetric"] and sv["closed_form_residual"] < 1e-12


def test_two_statistic_decomposition_is_exact_anywhere():
    m = asym_market()
    dec = cs.premium_decomposition(m, delta=.9)
    assert dec["psi_residual"] < 1e-12 and dec["residual"] < 1e-12
    s = sym_market(lambda x: nw.low_rank_kernel(x, 1.25, -3.0))
    d = cs.premium_decomposition(s, delta=1.0)
    _, _, fs = cs.margin_lean_and_reach(s)
    assert d["coef_lean"] == pytest.approx(1 / (4 * fs), rel=1e-10)
    assert d["coef_reach"] == pytest.approx(-1 / 6, rel=1e-10)


def test_complete_network_premium_is_common():
    m = sym_market(lambda x: nw.complete(len(x)))
    sv = cs.source_values(m, delta=.9)
    assert np.allclose(sv["NF"], -.9 * 2 * 1.0 * .5 * 1.25 / 6, atol=1e-12)


@pytest.mark.parametrize("k", [-5.0, -2.0, 2.0, 5.0])
def test_direction_in_low_rank_family(k):
    x, v, mu = cs.hotelling_groups(10)
    m = cs.Market(v, mu, nw.low_rank_kernel(x, 1.25, k))
    oF = cs.optimal_campaign(m, .05, "F", .9)
    oN = cs.optimal_campaign(m, .05, "N", .9, starts=[oF["a"]])
    shift = x @ (oN["a"] - oF["a"]) / .05
    assert np.sign(shift) == -np.sign(k)       # cross: toward A; homophily: toward B
    assert oF["kkt"] < 1e-6 and oN["kkt"] < 1e-6
    assert oN["cost"] > oF["cost"]              # competition buys a costlier composition


def test_campaign_feasibility_and_optimality():
    m = asym_market()
    for rule in "FN":
        o = cs.optimal_campaign(m, .03, rule, .9)
        assert o["a"].sum() == pytest.approx(.03, abs=1e-12)
        assert np.all(o["a"] >= -1e-15) and np.all(o["a"] <= m.baseline["capacity"] + 1e-15)
        a0 = cs.min_cost_campaign(m, .03)
        assert o["value"] >= cs.campaign_value(m, a0, rule, .9) - 1e-12


def test_uniqueness_guard():
    x, v, mu = cs.hotelling_groups(4)
    with pytest.raises(ValueError):
        cs.Market(v * 10, mu, np.zeros((4, 4)))
