# competitive-seeding

**Which customers should a firm pay to acquire when its rival will reprice?**

When a product's value depends on whether one's contacts use it, a customer a firm wins also
changes what her contacts are willing to pay. At fixed prices, a customer is worth the sales
her contacts add. When the rival responds in prices, she is also worth what she does to the
rival's price. Network position alone does not capture that second part.

This package computes both values for any contact network between consumer groups in a
duopoly with probabilistic (probit) choice. It also solves for the best acquisition campaign
under each pricing rule, and runs a simulation test on random networks.

## What it computes

**1. Strategic identity.** For a marginal acquisition in group $j$, the value under Nash
repricing ($N$) and at fixed prices ($F$) differ only through the rival's price response:

$$N_j - F_j = Q_B \cdot \frac{\partial p_A}{\partial a_j}.$$

This is the envelope argument behind Fudenberg and Tirole's strategic effect, applied to a change in the whole
distribution of valuations. `source_values()` returns $F$, $N$ and the identity residual.

**2. Reach and lean.** At any Nash baseline, symmetric or not, the strategic premium of a
source depends on its contacts through exactly two statistics:

$$N_j - F_j = c_{\text{lean}}\,\text{lean}_j + c_{\text{reach}}\,\text{reach}_j,$$

- $\text{reach}_j$ is how many of the source's contacts sit at the price margin;
- $\text{lean}_j$ is how much those marginal contacts already favor the firm.

Raising the value of consumers who already lean toward the firm thins the margin, and the
rival softens. Raising everyone's value invites the rival to cut its price. At a symmetric
baseline $c_{\text{lean}} = \delta/(4 f_* \sigma^2)$ and $c_{\text{reach}} = -\delta/6$; in
general `premium_decomposition()` computes both in closed form.

**3. Optimal campaigns.** `optimal_campaign()` chooses how much to acquire in each group for a
given total mass. Customers are taken in order of least resistance, and the problem is solved
with analytic gradients, multiple starting points and a KKT check. `first_order_shift()` gives
the first-order prediction of how competition moves the campaign: acquisition shifts toward
sources with a high premium, weighted by how cheaply acquisition there can expand.

## Install and quickstart

```bash
pip install numpy scipy matplotlib pytest
python examples/quickstart.py
```

```text
group location       [0.08 0.25 0.42 0.58 0.75 0.92]
value at fixed prices [0.561  0.5714 0.5551 0.5551 0.5714 0.561 ]
value with repricing  [0.4754 0.438  0.5681 0.172  0.3239 0.2726]
strategic premium     [-0.0856 -0.1334  0.0131 -0.3831 -0.2475 -0.2884]
premium = 0.580 * lean -0.150 * reach  (residual 8.3e-17)
best campaign under F: shares [0.157 0.178 0.149 0.175 0.18  0.162], mean location 0.504
best campaign under N: shares [0.304 0.265 0.431 0.    0.    0.   ], mean location 0.271
```

Groups at 0.42 and 0.58 are equally valuable at fixed prices. Once the rival reprices, the
first is the best source and the second the worst.

```python
import competitive_seeding as cs
from competitive_seeding import networks as nw

x, v, mu = cs.hotelling_groups(10)                  # groups between A (x=0) and B (x=1)
h = nw.normalize(my_contact_matrix, mu, 1.25)        # h[i, j]: weight of source j for recipient i
mkt = cs.Market(v, mu, h, sigma=1, beta=1, omega=0.5, lam=0.0)
cs.source_values(mkt, delta=0.9)                     # F, N, N - F, identity residual
cs.premium_decomposition(mkt, delta=0.9)             # lean and reach coefficients
cs.optimal_campaign(mkt, m=0.05, rule="N", delta=0.9)
```

## Simulation test

`examples/simulation_test.py` draws 200 random networks of each type between 10 groups:
- **cross**: contacts more likely between distant groups;
- **random**: Erdős–Rényi;
- **homophily**: contacts more likely between nearby groups.

For each network it computes source values and the optimal campaigns of mass 0.05 under both
rules. `examples/make_figure.py` draws the figure. The full run takes about 45 seconds.

```bash
python examples/simulation_test.py --networks 200 --out results
python examples/make_figure.py results
```

![simulation test](results/simulation_test.png)

| | Cross | Random | Homophily |
|---|---:|---:|---:|
| Median Spearman correlation, premium $N-F$ and contacts reached | −0.64 | −0.62 | −0.36 |
| Median Spearman correlation, $N$ value and contacts reached | 0.88 | 0.83 | 0.49 |
| Best source under $N$ differs from best under $F$ | 53% | 44% | 71% |
| Best source under $N$ is the one with most contacts | 46% | 57% | 31% |
| Identity and two-statistic decomposition, max residual | < 1e-15 | < 1e-15 | < 1e-15 |
| $c_{\text{lean}} > 0$ and $c_{\text{reach}} < 0$ | 100% | 100% | 100% |
| Competition moves acquisition toward A's end | 94% | 43% | 0% |
| Sign of the move matches the first-order prediction | 91% | 84% | 100% |

What the test shows:

- **Reaching more contacts lowers the premium.** It invites a price cut, so in every network type the premium falls with
  reach. Ranking sources by degree or eigenvector centrality picks the competitively best
  source in under 60% of networks.
- **The direction reverses with the network.** When contacts cross preferences, competition moves
  acquisition deep into the rival's territory; under homophily it moves acquisition toward the
  firm's own side.
  - In the low-rank family $h(x,z) = d_* - k(x-\tfrac12)(z-\tfrac12)$ this is a theorem
    for small campaigns, and the test reproduces it for $k = \pm1, \pm3, \pm5$.
  - In random cross-preference networks it holds in 94% of draws.
- 37 draws were discarded because the price equilibrium's uniqueness condition
  ($\max w - \min w < 2\sigma$) failed.

The signs of $c_{\text{lean}}$ and $c_{\text{reach}}$ are proven at symmetric baselines; at
asymmetric baselines they are checked numerically, not proven.

## Checks

```bash
python -m pytest -q tests
```

The tests check:
- the network operator against the exact change in mean values;
- implicit Nash derivatives against finite differences;
- the strategic identity at an asymmetric baseline with unequal costs and embedded exposure;
- the closed-form weights at symmetric baselines;
- the exact two-statistic decomposition;
- the common premium in the complete network, $-\delta\,2\beta\omega\bar d/6$;
- the direction in the low-rank family;
- campaign feasibility and optimality;
- the uniqueness guard.

## Model

Groups $i$ with masses $\mu_i$ and primitive relative values $v_i$. A consumer buys B when
$w_i + \xi \ge p_B - p_A$, with $\xi \sim N(0, \sigma^2)$.

Network values are
$N_B(q) = \omega Hq + \lambda H(q \circ Hq)$ and $N_A(q) = N_B(1-q)$, with
$(Hf)_i = \sum_j h_{ij}\mu_j f_j$. A campaign that moves mass $a$ to B therefore changes mean
values by exactly $\mathcal{B}a$, where
$\mathcal{B} = \beta(2\omega h + \lambda h\,\mathrm{diag}(d) + \lambda h\,\mathrm{diag}(\mu)\,h)$.

Prices are set in a static Nash equilibrium, which is unique when the oscillation of $w$ is
below $2\sigma$. Rule F keeps baseline prices; rule N reprices. Details are in the module docstrings.

## Source

The model and results 1–3 come from:

> Tian Qiu, *Buying Differentiation: Customer Acquisition under Local Network Effects*,
> working paper, 2026.

The paper proves them for a continuum of locations. This package implements the
finite-group version, extends result 2 to asymmetric baselines and adds the random-network test.

## License

MIT
