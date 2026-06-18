# Getting Started

## 1. Install

```bash
pip install -r requirements.txt
```

## 2. Run End-to-End Demo

```bash
python run_demo.py --no-plots
```

This will:
- load cached EPL data from `data/premier_league_matches.csv`
- run a deterministic backtest
- write CSV/JSON results and PNG charts to `results/`

## 3. Open Notebook (Optional)

```bash
jupyter notebook market_maker_demo.ipynb
```

## 4. Open Dashboard (Optional)

Open `dashboard.html` in a browser. When served over HTTP it auto-loads `results/backtest_results.csv`. If opened via `file://`, upload the CSV manually through the UI.

## 5. Run Sanity Checks

```bash
python sanity_check.py
```

## Useful CLI Options

```bash
python run_demo.py \
  --spread 0.025 \
  --commission-rate 0.02 \
  --adverse-selection-factor 0.45 \
  --base-volume 800 \
  --train-size 200 \
  --seed 42 \
  --no-plots
```

## Expected Baseline (Seed 42)

With the command above on the bundled dataset:
- ROI: ~`2.46%`
- Sharpe: ~`0.28`
- Max drawdown: ~`-£58k`

## Troubleshooting

- If data download fails: the loader will use cached `data/premier_league_matches.csv`.
- If charts fail in headless environments: use `--no-plots`.
- If outputs differ from baseline: verify the same CLI args and seed.
