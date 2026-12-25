# Portfolio risk finding — correlation, not expected loss, is the danger

**Workstream 3.** Monte Carlo simulation of portfolio losses from the hold-out PDs: **5,000 borrowers**, total EAD **$49.4M**, mean PD 6.43%, LGD 0.65, 20,000 draws per scenario. Expected loss (analytic) = $2.044M.

Two default models: independent Bernoulli (`rho=0`) and the one-factor Gaussian copula (`rho>0`). A recession is a negative shift on the shared systematic factor.

## Tail risk by correlation (baseline), $M

| rho | Expected loss | Unexpected loss | VaR 95% | VaR 99% | ES 99% |
|---|---|---|---|---|---|
| 0.00 | 2.044 | 0.112 | 2.231 | 2.309 | 2.347 |
| 0.05 | 2.052 | 0.702 | 3.342 | 4.111 | 4.597 |
| 0.10 | 2.055 | 1.008 | 3.964 | 5.265 | 6.087 |
| 0.20 | 2.062 | 1.480 | 4.938 | 7.240 | 8.778 |

**Expected loss is essentially flat across `rho` (~$2.044M), but the tail explodes.** Going from independent to `rho=0.20`, 99% VaR rises from $2.309M to $7.240M (3.1x) and unexpected loss from $0.112M to $1.480M. This is the core lesson of portfolio credit risk: pricing to expected loss while ignoring default correlation badly understates the capital a book needs.

## Recession scenarios (99% VaR, $M)

| rho | baseline | mild recession | severe recession |
|---|---|---|---|
| 0.00 | 2.309 | 2.309 | 2.309 |
| 0.05 | 4.111 | 4.750 | 5.436 |
| 0.10 | 5.265 | 6.361 | 7.607 |
| 0.20 | 7.240 | 9.251 | 11.637 |

A systematic downturn and correlation compound: the worst tail is a correlated book in a recession, not either alone.

Note the `rho=0` row is flat across recessions. That is correct by construction, not a bug: with zero correlation the systematic factor has zero weight (`A_i = Z_i`), so a macro shock has no channel to reach an independent book. The recession only bites through correlation — which is itself the point.

## Monte Carlo convergence (baseline, rho=0.10, 5 seeds)

| n_sims | EL mean $M | EL sd $M | VaR99 mean $M | VaR99 sd $M |
|---|---|---|---|---|
| 500 | 2.043 | 0.0316 | 5.178 | 0.1669 |
| 1,000 | 2.054 | 0.0289 | 5.312 | 0.1997 |
| 2,000 | 2.043 | 0.0339 | 5.232 | 0.1213 |
| 5,000 | 2.043 | 0.0252 | 5.223 | 0.0687 |
| 10,000 | 2.046 | 0.0119 | 5.224 | 0.0481 |
| 20,000 | 2.048 | 0.0096 | 5.217 | 0.0650 |

The across-seed standard deviation shrinks as draws increase, with 99% VaR converging more slowly than expected loss (a tail quantile is noisier than a mean) — the reason the headline scenarios use 20,000 draws.

## Honest scope

- `rho`, the recession shifts, LGD and the EAD distribution are **assumptions**, not estimated from data; the dataset carries no asset-correlation or exposure information. Read these as a sensitivity study, not a calibrated capital model.
- The copula is the standard single-factor Gaussian one; it has known thin-tail limitations (a t-copula would give fatter tails).
- PDs come from the hold-out model and are treated as fixed inputs; PD estimation uncertainty is addressed separately in workstream 4.

See `images/portfolio_loss_distribution.png`. _Regenerate: `python experiments/run_portfolio_simulation.py`._
