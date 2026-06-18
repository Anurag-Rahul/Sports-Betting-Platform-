# Sports Betting Market Maker

A walk-forward sports betting market-making simulator built on Premier League match data (2019-20 to 2023-24).

This project focuses on:
- fair-odds estimation (Elo + Poisson)
- two-sided quoting (back/lay)
- inventory-aware pricing
- hard position limits
- cost-aware backtesting (commission + adverse-selection penalty)

## What Is In Scope

This is a research simulator, not a live trading system.

It is useful for demonstrating quant skills:
- probabilistic modeling
- market-making mechanics
- backtest design and stress testing
- reproducible reporting

## Repository Layout

```
.
├── data_loader.py
├── prediction_model.py
├── market_maker.py
├── backtester.py
├── visualizer.py
├── run_demo.py
├── market_maker_demo.ipynb
├── dashboard.html
├── data/
│   └── premier_league_matches.csv
└── results/  # generated
```

## Quick Start

```bash
pip install -r requirements.txt
python run_demo.py --no-plots
```

Outputs are saved to:
- `results/backtest_results.csv`
- `results/backtest_summary.json`
- `results/cumulative_pnl.png`
- `results/pnl_distribution.png`
- `results/rolling_metrics.png`
- `results/monthly_performance.png`

Run a full sanity validation (exports + core invariants):

```bash
python sanity_check.py
```

## Reproducible Baseline Run

Command:

```bash
python run_demo.py --no-plots --spread 0.025 --adverse-selection-factor 0.45 --commission-rate 0.02 --base-volume 800 --train-size 200 --seed 42
```

Current baseline on the included dataset:
- Matches traded: `1700`
- Total volume: `£1,765,474.62`
- Total costs: `£312,136.33`
- Total P&L: `£43,346.79`
- ROI: `2.46%`
- Sharpe ratio: `0.28`
- Max drawdown: `-£58,164.29`

Because same-day match ordering can affect walk-forward Elo states, the backtester enforces deterministic sorting by `Date`, `HomeTeam`, `AwayTeam`.

## Notebook

Open:

```bash
jupyter notebook market_maker_demo.ipynb
```

Notebook assumptions now match the engine defaults:
- spread `2.5%`
- commission `2%`
- adverse-selection factor `0.45`
- deterministic seed `42`

## Dashboard

Open `dashboard.html`.

It auto-loads `results/backtest_results.csv` on startup and displays the real backtest metrics. If the CSV cannot be fetched (e.g. opened via `file://`), it falls back to synthetic demo data — you can still upload the CSV manually via the UI.

## Important Modeling Assumptions

- Customer flow is simulated from price competitiveness vs Bet365 closing odds.
- Results are sensitive to flow assumptions and adverse-selection penalty calibration.
- No live order book, latency, or quote update dynamics are modeled.

Treat conclusions as simulation-based, not production-validated edge.

## CV/Interview Positioning (Honest Version)

Use this project as:
- a market-making simulation project with explicit risk and cost modeling
- a demonstration of walk-forward evaluation and reproducibility
- an example of diagnosing and correcting backtest bias

Avoid claiming:
- guaranteed profitability
- production readiness
- live execution performance
