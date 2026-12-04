"""Which group should B pay to acquire, at fixed prices and when A reprices?"""
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import competitive_seeding as cs  # noqa: E402
from competitive_seeding import networks as nw  # noqa: E402

# Six Hotelling groups between A (x = 0) and B (x = 1); a cycle that alternates between the two sides
x, v, mu = cs.hotelling_groups(6)
h = nw.normalize(nw.cycle([0, 3, 1, 4, 2, 5]), mu, mean_degree=1.25)
mkt = cs.Market(v, mu, h, sigma=1.0, beta=1.0, omega=0.5)

sv = cs.source_values(mkt, delta=0.9)
print("group location      ", np.round(x, 2))
print("value at fixed prices", np.round(sv["F"], 4))
print("value with repricing ", np.round(sv["N"], 4))
print("strategic premium    ", np.round(sv["NF"], 4),
      f"(identity residual {sv['identity_residual']:.1e})")

dec = cs.premium_decomposition(mkt, delta=0.9)
print(f"premium = {dec['coef_lean']:.3f} * lean {dec['coef_reach']:+.3f} * reach"
      f"  (residual {dec['residual']:.1e})")

for rule in ("F", "N"):
    o = cs.optimal_campaign(mkt, m=0.05, rule=rule, delta=0.9)
    print(f"best campaign under {rule}: shares {np.round(o['a'] / 0.05, 3)}, "
          f"mean location {x @ o['a'] / 0.05:.3f}, KKT residual {o['kkt']:.1e}")
