"""Monte Carlo portfolio credit-risk simulation (workstream 3).

Builds a borrower portfolio from the hold-out set's predicted PDs with heterogeneous
exposures, then compares independent-Bernoulli vs one-factor Gaussian-copula loss
distributions across correlation and recession scenarios, reporting expected loss,
unexpected loss, 95%/99% VaR and Expected Shortfall. Also checks Monte Carlo
convergence across simulation sizes and seeds.

Run (after `python train_model.py`):
    python experiments/run_portfolio_simulation.py
"""

from __future__ import annotations

import os
import sys

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from creditrisk.config import ExperimentConfig  # noqa: E402
from creditrisk.pipeline import load_raw, make_splits  # noqa: E402
from creditrisk.simulation import (  # noqa: E402
    convergence_table,
    risk_metrics,
    simulate_portfolio_losses,
    value_at_risk,
)
from train_model import fit_production_pipeline  # noqa: E402

_FALLBACK_PARAMS = {"learning_rate": 0.1, "max_depth": 4, "n_estimators": 100}
PORTFOLIO_SIZE = 5_000
N_SIMS = 20_000
MEAN_EAD = 10_000.0
LGD = 0.65
RHOS = [0.0, 0.05, 0.10, 0.20]       # 0.0 == independent Bernoulli
RECESSIONS = {"baseline": 0.0, "mild recession": -0.5, "severe recession": -1.0}
PORTFOLIO_SEED = 7


def _build_portfolio(config: ExperimentConfig):
    """Predicted PDs for a sampled portfolio, with heterogeneous exposures."""
    df = load_raw(config.data_path)
    splits = make_splits(df, config)
    meta_path = config.models_dir / "metadata.joblib"
    params = (joblib.load(meta_path).get("xgb_params", _FALLBACK_PARAMS)
              if meta_path.exists() else _FALLBACK_PARAMS)
    pipe = fit_production_pipeline(splits.X_train, splits.y_train, params, config)
    pd_all = pipe.predict_proba(splits.X_test)[:, 1]

    rng = np.random.default_rng(PORTFOLIO_SEED)
    idx = rng.choice(len(pd_all), size=min(PORTFOLIO_SIZE, len(pd_all)), replace=False)
    pd_pf = pd_all[idx]
    # Heterogeneous EAD: lognormal around MEAN_EAD (exposure concentration matters for
    # tail risk, so a flat EAD would understate it).
    ead = rng.lognormal(mean=np.log(MEAN_EAD) - 0.125, sigma=0.5, size=len(pd_pf))
    return pd_pf, ead


def plot_loss_distributions(pd_pf, ead, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(1)
    indep = simulate_portfolio_losses(pd_pf, ead, LGD, 0.0, N_SIMS, rng)
    corr = simulate_portfolio_losses(pd_pf, ead, LGD, 0.20, N_SIMS,
                                     np.random.default_rng(1))
    scale = 1e6  # plot in $M
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.hist(indep / scale, bins=80, density=True, alpha=0.6, color="#2e86ab",
            label="Independent (rho=0)")
    ax.hist(corr / scale, bins=80, density=True, alpha=0.55, color="#d1495b",
            label="Gaussian copula (rho=0.20)")
    for losses, c in [(indep, "#2e86ab"), (corr, "#d1495b")]:
        ax.axvline(value_at_risk(losses, 0.99) / scale, ls="--", color=c, lw=1.6)
    ax.set_xlabel("Portfolio loss ($M)"); ax.set_ylabel("Density")
    ax.set_title("Portfolio loss distribution: correlation fattens the tail\n"
                 "(dashed = 99% VaR)", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved loss-distribution chart to {out_path}")


def run(config: ExperimentConfig | None = None) -> dict:
    config = config or ExperimentConfig()
    config.ensure_dirs()
    pd_pf, ead = _build_portfolio(config)
    total_ead = ead.sum()
    analytic_el = float((pd_pf * LGD * ead).sum())
    print(f"Portfolio: {len(pd_pf):,} borrowers, total EAD ${total_ead/1e6:.1f}M, "
          f"mean PD {pd_pf.mean():.2%}. Analytic EL = ${analytic_el/1e6:.3f}M.\n")

    results = {}
    print(f"{'scenario':<18}{'rho':>5}{'EL $M':>9}{'UL $M':>9}"
          f"{'VaR95 $M':>10}{'VaR99 $M':>10}{'ES99 $M':>10}")
    print("-" * 71)
    for rname, shift in RECESSIONS.items():
        for rho in RHOS:
            losses = simulate_portfolio_losses(
                pd_pf, ead, LGD, rho, N_SIMS, np.random.default_rng(42),
                systematic_shift=shift)
            m = risk_metrics(losses)
            results[(rname, rho)] = m
            print(f"{rname:<18}{rho:>5.2f}{m.expected_loss/1e6:>9.3f}"
                  f"{m.unexpected_loss/1e6:>9.3f}{m.var_95/1e6:>10.3f}"
                  f"{m.var_99/1e6:>10.3f}{m.es_99/1e6:>10.3f}")
        print()

    # Convergence evidence.
    print("Monte Carlo convergence (baseline, rho=0.10; across 5 seeds):")
    conv = convergence_table(pd_pf, ead, LGD, 0.10,
                             [500, 1000, 2000, 5000, 10000, 20000], [1, 2, 3, 4, 5])
    print(f"{'n_sims':>8}{'EL $M':>10}{'EL sd':>9}{'VaR99 $M':>11}{'VaR99 sd':>11}")
    for r in conv:
        print(f"{r['n_sims']:>8}{r['EL_mean']/1e6:>10.3f}{r['EL_std_across_seeds']/1e6:>9.4f}"
              f"{r['VaR99_mean']/1e6:>11.3f}{r['VaR99_std_across_seeds']/1e6:>11.4f}")

    plot_loss_distributions(pd_pf, ead,
                            os.path.join(config.images_dir, "portfolio_loss_distribution.png"))
    _write_report(config, results, conv, pd_pf, ead, analytic_el)
    return {"results": results}


def _write_report(config, results, conv, pd_pf, ead, analytic_el) -> None:
    def m_(rname, rho):
        return results[(rname, rho)]

    lines = [
        "# Portfolio risk finding — correlation, not expected loss, is the danger",
        "",
        "**Workstream 3.** Monte Carlo simulation of portfolio losses from the "
        f"hold-out PDs: **{len(pd_pf):,} borrowers**, total EAD "
        f"**${ead.sum()/1e6:.1f}M**, mean PD {pd_pf.mean():.2%}, LGD {LGD}, "
        f"{N_SIMS:,} draws per scenario. Expected loss (analytic) = "
        f"${analytic_el/1e6:.3f}M.",
        "",
        "Two default models: independent Bernoulli (`rho=0`) and the one-factor "
        "Gaussian copula (`rho>0`). A recession is a negative shift on the shared "
        "systematic factor.",
        "",
        "## Tail risk by correlation (baseline), $M",
        "",
        "| rho | Expected loss | Unexpected loss | VaR 95% | VaR 99% | ES 99% |",
        "|---|---|---|---|---|---|",
    ]
    for rho in RHOS:
        m = m_("baseline", rho)
        lines.append(f"| {rho:.2f} | {m.expected_loss/1e6:.3f} | "
                     f"{m.unexpected_loss/1e6:.3f} | {m.var_95/1e6:.3f} | "
                     f"{m.var_99/1e6:.3f} | {m.es_99/1e6:.3f} |")
    b0, b2 = m_("baseline", 0.0), m_("baseline", 0.20)
    lines += [
        "",
        f"**Expected loss is essentially flat across `rho` (~${b0.expected_loss/1e6:.3f}M), "
        "but the tail explodes.** Going from independent to `rho=0.20`, 99% VaR rises "
        f"from ${b0.var_99/1e6:.3f}M to ${b2.var_99/1e6:.3f}M "
        f"({b2.var_99/b0.var_99:.1f}x) and unexpected loss from "
        f"${b0.unexpected_loss/1e6:.3f}M to ${b2.unexpected_loss/1e6:.3f}M. This is the "
        "core lesson of portfolio credit risk: pricing to expected loss while ignoring "
        "default correlation badly understates the capital a book needs.",
        "",
        "## Recession scenarios (99% VaR, $M)",
        "",
        "| rho | baseline | mild recession | severe recession |",
        "|---|---|---|---|",
    ]
    for rho in RHOS:
        lines.append(
            f"| {rho:.2f} | {m_('baseline', rho).var_99/1e6:.3f} | "
            f"{m_('mild recession', rho).var_99/1e6:.3f} | "
            f"{m_('severe recession', rho).var_99/1e6:.3f} |")
    lines += [
        "",
        "A systematic downturn and correlation compound: the worst tail is a correlated "
        "book in a recession, not either alone.",
        "",
        "Note the `rho=0` row is flat across recessions. That is correct by "
        "construction, not a bug: with zero correlation the systematic factor has zero "
        "weight (`A_i = Z_i`), so a macro shock has no channel to reach an independent "
        "book. The recession only bites through correlation \u2014 which is itself the "
        "point.",
        "",
        "## Monte Carlo convergence (baseline, rho=0.10, 5 seeds)",
        "",
        "| n_sims | EL mean $M | EL sd $M | VaR99 mean $M | VaR99 sd $M |",
        "|---|---|---|---|---|",
    ]
    for r in conv:
        lines.append(f"| {r['n_sims']:,} | {r['EL_mean']/1e6:.3f} | "
                     f"{r['EL_std_across_seeds']/1e6:.4f} | {r['VaR99_mean']/1e6:.3f} | "
                     f"{r['VaR99_std_across_seeds']/1e6:.4f} |")
    lines += [
        "",
        "The across-seed standard deviation shrinks as draws increase, with 99% VaR "
        "converging more slowly than expected loss (a tail quantile is noisier than a "
        "mean) \u2014 the reason the headline scenarios use 20,000 draws.",
        "",
        "## Honest scope",
        "",
        "- `rho`, the recession shifts, LGD and the EAD distribution are **assumptions**, "
        "not estimated from data; the dataset carries no asset-correlation or exposure "
        "information. Read these as a sensitivity study, not a calibrated capital model.",
        "- The copula is the standard single-factor Gaussian one; it has known thin-tail "
        "limitations (a t-copula would give fatter tails).",
        "- PDs come from the hold-out model and are treated as fixed inputs; PD "
        "estimation uncertainty is addressed separately in workstream 4.",
        "",
        "See `images/portfolio_loss_distribution.png`. _Regenerate: "
        "`python experiments/run_portfolio_simulation.py`._",
    ]
    out = config.reports_dir / "portfolio_simulation.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    run()
