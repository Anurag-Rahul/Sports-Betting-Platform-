# Project Summary: Sports Betting Market Maker

## What This Project Demonstrates

A reproducible market-making simulator for football betting markets with:
- Elo + Poisson fair-odds estimation
- spread-based quoting
- inventory-aware quote skewing
- hard position-limit enforcement
- cost-aware backtesting (commission + adverse-selection penalty)

## Technical Components

- `data_loader.py`: loads cached data and normalizes deterministic match order
- `prediction_model.py`: Elo updates + Poisson scoreline probabilities
- `market_maker.py`: quote generation, bet acceptance, limit enforcement
- `backtester.py`: walk-forward simulation and performance metrics
- `visualizer.py`: cumulative P&L, distribution, rolling and monthly charts
- `run_demo.py`: deterministic end-to-end run that exports CSV/JSON/chart outputs
- `sanity_check.py`: verifies export consistency and risk-control invariants

## Baseline Backtest Configuration

- Dataset: EPL 2019-20 to 2023-24 (`1900` matches)
- Training window: first `200` matches
- Trading window: remaining `1700` matches
- Spread: `2.5%`
- Commission: `2%` of handled volume
- Adverse-selection factor: `0.45`
- Seed: `42`

## Baseline Results (Current)

- Total P&L: `£43,346.79`
- Total volume: `£1,765,474.62`
- Total costs: `£312,136.33`
- ROI: `2.46%`
- Sharpe ratio: `0.28`
- Max drawdown: `-£58,164.29`

## Honest Interpretation

- The strategy is mildly profitable in this simulation setup.
- Sharpe is modest; this is not a high-confidence production edge.
- Results are sensitive to customer-flow and adverse-selection assumptions.
- This project is strongest as an engineering + quant research artifact, not as a claim of deployable alpha.

## CV-Ready Positioning

Strong claims to make:
- Built a walk-forward market-making simulator with explicit risk and cost controls.
- Added hard position-limit enforcement and reproducible seeding.
- Exported auditable outputs (CSV/JSON/charts) and an analysis notebook.
- Diagnosed and fixed backtest inflation issues.

Claims to avoid:
- "Production-ready trading bot"
- "Live profitable strategy"
- Any metric without seed/config/data context
