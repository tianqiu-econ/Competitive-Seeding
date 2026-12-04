"""Simulation test: does network position rank sources once the rival reprices?

For many random contact networks between G Hotelling groups, the program computes each
source's marginal value at fixed prices (F) and under price competition (N), and B's optimal
campaign of mass m under each rule. It records

1. ranking: Spearman correlation of the N value with the source's contact mass (degree) and
   eigenvector centrality, and how often N and F pick a different best source;
2. mechanism: the strategic component N - F is exactly a combination of two summaries of the
   source's contacts at the price margin, how much they already favor B (lean) and how many
   there are (reach). The program checks the identity and records the signs of the two
   coefficients at every (generally asymmetric) baseline;
3. direction: the shift in the mean location of acquisition from F to N, by network type,
   and whether its sign matches the first-order (cost-weighted) prediction.
   Theory (in a low-rank family of networks) predicts acquisition moves toward A's end when
   contacts cross preferences and toward B's end when contacts are homophilous.

Usage: python examples/simulation_test.py [--networks 200] [--groups 10] [--seed 1] [--out results]
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import competitive_seeding as cs  # noqa: E402
from competitive_seeding import networks as nw  # noqa: E402

KINDS = ("cross", "random", "homophily")


def one_network(x, v, mu, h, m, delta, params):
    mkt = cs.Market(v, mu, h, **params)
    sv = cs.source_values(mkt, delta)
    cen = cs.centralities(mkt)
    lean, reach, _ = cs.margin_lean_and_reach(mkt)
    dec = cs.premium_decomposition(mkt, delta)
    oF = cs.optimal_campaign(mkt, m, "F", delta)
    oN = cs.optimal_campaign(mkt, m, "N", delta, starts=[oF["a"]])
    xF, xN = float(x @ oF["a"]) / m, float(x @ oN["a"]) / m
    pred = float(x @ cs.first_order_shift(mkt, m, sv["NF"]))
    rho = lambda a, b: float(spearmanr(a, b).statistic) if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan  # noqa: E731
    return mkt, sv, dict(
        y0=mkt.baseline["y0"], identity_residual=sv["identity_residual"],
        rho_N_degree=rho(sv["N"], cen["degree"]), rho_N_eigen=rho(sv["N"], cen["eigenvector"]),
        rho_N_F=rho(sv["N"], sv["F"]), rho_NF_degree=rho(sv["NF"], cen["degree"]),
        top_differs=int(np.argmax(sv["N"]) != np.argmax(sv["F"])),
        top_N_is_top_degree=int(np.argmax(sv["N"]) == np.argmax(cen["degree"])),
        decomposition_residual=dec["residual"], coef_lean=dec["coef_lean"],
        coef_reach=dec["coef_reach"],
        rho_NF_lean=rho(sv["NF"], lean),
        mean_loc_F=xF, mean_loc_N=xN, shift=xN - xF, predicted_shift=pred,
        kkt=max(oF["kkt"], oN["kkt"])), dict(lean=lean, reach=reach, NF=sv["NF"],
                                             degree=cen["degree"], N=sv["N"], F=sv["F"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--networks", type=int, default=200, help="networks per type")
    ap.add_argument("--groups", type=int, default=10)
    ap.add_argument("--mass", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=0.9)
    ap.add_argument("--degree", type=float, default=1.25)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    x, v, mu = cs.hotelling_groups(args.groups)
    params = dict(sigma=1.0, beta=1.0, omega=0.5, lam=0.0)
    rows, points, skipped = [], [], 0
    t0 = time.time()
    for kind in KINDS:
        n = 0
        while n < args.networks:
            h = nw.random_graph(x, rng, kind=kind, density=0.4, scale=0.25)
            if h.sum() == 0:
                continue
            h = nw.normalize(h, mu, args.degree)
            try:
                _, _, row, pts = one_network(x, v, mu, h, args.mass, args.delta, params)
            except ValueError:          # equilibrium uniqueness condition fails
                skipped += 1
                continue
            row.update(kind=kind, id=n)
            rows.append(row)
            for j in range(args.groups):
                points.append(dict(kind=kind, id=n, group=j, x=float(x[j]),
                                   **{k: float(val[j]) for k, val in pts.items()}))
            n += 1
    # low-rank benchmark family, where the direction is a theorem
    bench = []
    for k in (-5.0, -3.0, -1.0, 1.0, 3.0, 5.0):
        h = nw.low_rank_kernel(x, dstar=args.degree, k=k)
        _, _, row, _ = one_network(x, v, mu, h, args.mass, args.delta, params)
        bench.append(dict(k=k, shift=row["shift"],
                          identity_residual=row["identity_residual"], kkt=row["kkt"]))

    keys = list(rows[0].keys())
    with open(out / "networks.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    with open(out / "sources.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(points[0].keys()))
        wr.writeheader()
        wr.writerows(points)

    summary = dict(settings=vars(args), seconds=round(time.time() - t0, 1),
                   skipped_nonunique=skipped, benchmark_low_rank=bench, by_kind={})
    for kind in KINDS:
        R = [r for r in rows if r["kind"] == kind]
        g = lambda k: np.array([r[k] for r in R], float)  # noqa: E731
        expected = {"cross": -1, "homophily": 1}.get(kind)
        summary["by_kind"][kind] = dict(
            networks=len(R),
            median_rho_N_degree=float(np.nanmedian(g("rho_N_degree"))),
            median_rho_N_eigen=float(np.nanmedian(g("rho_N_eigen"))),
            median_rho_N_F=float(np.nanmedian(g("rho_N_F"))),
            median_rho_NF_degree=float(np.nanmedian(g("rho_NF_degree"))),
            share_top_source_differs=float(g("top_differs").mean()),
            share_top_N_is_highest_degree=float(g("top_N_is_top_degree").mean()),
            median_rho_NF_lean=float(np.nanmedian(g("rho_NF_lean"))),
            max_decomposition_residual=float(g("decomposition_residual").max()),
            share_lean_coef_positive=float((g("coef_lean") > 0).mean()),
            share_reach_coef_negative=float((g("coef_reach") < 0).mean()),
            mean_shift=float(g("shift").mean()),
            share_shift_toward_A=float((g("shift") < 0).mean()),
            share_shift_sign_matches_first_order=float(
                (np.sign(g("shift")) == np.sign(g("predicted_shift"))).mean()),
            share_shift_as_predicted=(None if expected is None
                                      else float((np.sign(g("shift")) == expected).mean())),
            max_identity_residual=float(g("identity_residual").max()),
            max_kkt=float(g("kkt").max()))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
