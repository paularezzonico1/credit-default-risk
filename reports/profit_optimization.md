# Decision finding — a profit rule beats the hand-picked threshold

**Workstream 2.** The original pipeline approved a loan when predicted PD < 0.20, a hand-picked cut-off. Here the rule is economic: approve when expected profit is positive, i.e. **PD < r / (r + LGD)** for interest margin r and loss given default LGD. Below, realized outcomes are scored against actual defaults on the 30,000-row hold-out set (base default rate 6.68%).

LGD = 0.65, EAD = $10,000 (illustrative, not vendor figures).

## thin margin (r=8%) — analytic PD\* = 0.110

| Policy | Threshold | Approval | Approved default rate | Realized profit / app | Realized loss / app |
|---|---|---|---|---|---|
| Heuristic 0.20 | 0.20 | 91.54% | 3.63% | $489.72 | $216.02 |
| Profit-optimal | 0.10 | 83.70% | 2.52% | $515.54 | $137.15 |
| Constrained (approved DR ≤ 5%) | 0.10 | 83.70% | 2.52% | $515.54 | $137.15 |

## base (r=15%) — analytic PD\* = 0.187

| Policy | Threshold | Approval | Approved default rate | Realized profit / app | Realized loss / app |
|---|---|---|---|---|---|
| Heuristic 0.20 | 0.20 | 91.54% | 3.63% | $1,107.23 | $216.02 |
| Profit-optimal | 0.15 | 89.15% | 3.16% | $1,112.13 | $182.87 |
| Constrained (approved DR ≤ 5%) | 0.15 | 89.15% | 3.16% | $1,112.13 | $182.87 |

## high margin (r=25%) — analytic PD\* = 0.278

| Policy | Threshold | Approval | Approved default rate | Realized profit / app | Realized loss / app |
|---|---|---|---|---|---|
| Heuristic 0.20 | 0.20 | 91.54% | 3.63% | $1,989.40 | $216.02 |
| Profit-optimal | 0.26 | 93.30% | 3.99% | $1,997.70 | $241.80 |
| Constrained (approved DR ≤ 5%) | 0.26 | 93.30% | 3.99% | $1,997.70 | $241.80 |

## Reading it

- The **profit-optimal** threshold tracks the analytic `r/(r+LGD)` closely, confirming the model's probabilities are usable for decisions (consistent with the calibration finding).
- A **thinner margin pushes the threshold down** (be pickier: each default costs more relative to the interest a good loan earns); a **fatter margin pushes it up** (approve more).
- Under the base margin the old 0.20 heuristic lands near the profit-optimal point, so it was a reasonable guess — but it is margin-specific and has no risk constraint. The **constrained** row shows the highest-profit threshold that keeps the approved book's default rate at or below 5%.
- These are **expected/realized economics on a static test set**, not a forward P&L; opportunity cost of declining good borrowers is tracked but a real book also prices risk and reprices over time.

See `images/profit_sensitivity.png`. _Regenerate: `python experiments/run_profit_optimization.py`._
