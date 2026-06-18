#!/usr/bin/env python3
"""Project sanity checks for reproducible outputs and core invariants."""

import argparse
import json
import math
import os
import tempfile
from typing import List

import pandas as pd

from data_loader import FootballDataLoader
from prediction_model import MatchPredictor
from market_maker import SportsMarketMaker
from backtester import Backtester


def approx_equal(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol


def validate_export_files(results_path: str, summary_path: str) -> List[str]:
    issues: List[str] = []

    if not os.path.exists(results_path):
        issues.append(f"Missing results CSV: {results_path}")
        return issues
    if not os.path.exists(summary_path):
        issues.append(f"Missing summary JSON: {summary_path}")
        return issues

    results = pd.read_csv(results_path)
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    required_cols = {
        "match_pnl",
        "cumulative_pnl",
        "total_volume",
        "total_cost",
        "num_accepted_bets",
        "num_rejected_bets",
    }
    missing = required_cols - set(results.columns)
    if missing:
        issues.append(f"CSV missing required columns: {sorted(missing)}")

    if results.empty:
        issues.append("Results CSV is empty")
        return issues

    if results[list(required_cols & set(results.columns))].isna().any().any():
        issues.append("Results CSV has NaN values in required columns")

    total_pnl_csv = float(results["cumulative_pnl"].iloc[-1])
    total_volume_csv = float(results["total_volume"].sum())
    total_cost_csv = float(results["total_cost"].sum())

    if not approx_equal(total_pnl_csv, float(summary["total_pnl"])):
        issues.append("total_pnl mismatch between CSV and summary JSON")
    if not approx_equal(total_volume_csv, float(summary["total_volume"])):
        issues.append("total_volume mismatch between CSV and summary JSON")
    if not approx_equal(total_cost_csv, float(summary["total_costs"])):
        issues.append("total_costs mismatch between CSV and summary JSON")

    if int(summary["num_wins"]) + int(summary["num_losses"]) != int(summary["total_matches"]):
        issues.append("num_wins + num_losses does not equal total_matches")

    if not math.isfinite(float(summary["sharpe_ratio"])):
        issues.append("sharpe_ratio is not finite")

    return issues


def rerun_core_backtest(seed: int = 42) -> List[str]:
    issues: List[str] = []

    loader = FootballDataLoader(data_dir="data")
    matches = loader.load()

    mm = SportsMarketMaker(
        base_spread=0.025,
        max_position=10000,
        inventory_penalty=0.02,
        sharp_detection_threshold=0.15,
    )
    bt = Backtester(
        market_maker=mm,
        predictor=MatchPredictor(),
        commission_rate=0.02,
        adverse_selection_factor=0.45,
        random_seed=seed,
    )
    bt.run_backtest(matches=matches, train_size=200, base_volume=800)

    if mm.trade_history:
        max_position_pct = max(t["position_pct"] for t in mm.trade_history)
        if max_position_pct > 1.0 + 1e-9:
            issues.append(f"Position limit breached in rerun: max position pct={max_position_pct:.4f}")

    sharp_rate = bt.get_summary_stats().get("sharp_money_rate", 0.0)
    if sharp_rate < 0 or sharp_rate > 100:
        issues.append(f"Invalid sharp_money_rate: {sharp_rate}")

    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description="Run project sanity checks")
    parser.add_argument("--results", default="results/backtest_results.csv")
    parser.add_argument("--summary", default="results/backtest_summary.json")
    parser.add_argument("--skip-rerun", action="store_true", help="Only validate exported files")
    args = parser.parse_args()

    mpl_dir = os.path.join(tempfile.gettempdir(), "mplconfig")
    os.makedirs(mpl_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)

    issues = validate_export_files(args.results, args.summary)

    if not args.skip_rerun:
        issues.extend(rerun_core_backtest(seed=42))

    if issues:
        print("SANITY CHECK FAILED")
        for issue in issues:
            print(f" - {issue}")
        raise SystemExit(1)

    print("SANITY CHECK PASSED")


if __name__ == "__main__":
    main()
