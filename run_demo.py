#!/usr/bin/env python3
"""
QUICK DEMO SCRIPT
=================
Run this to see the market maker in action without Jupyter.
"""

import argparse
import json
import os
import tempfile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the sports market maker demo")
    parser.add_argument("--train-size", type=int, default=200, help="Number of matches used for warm-up training")
    parser.add_argument("--base-volume", type=float, default=800.0, help="Base per-outcome customer betting volume")
    parser.add_argument("--spread", type=float, default=0.025, help="Base quote spread as decimal (e.g. 0.025 = 2.5%)")
    parser.add_argument("--max-position", type=float, default=10000.0, help="Max exposure per outcome")
    parser.add_argument("--inventory-penalty", type=float, default=0.02, help="Inventory skew penalty")
    parser.add_argument("--sharp-threshold", type=float, default=0.15, help="Sharp-flow detection threshold")
    parser.add_argument("--commission-rate", type=float, default=0.02, help="Commission as percent of handled volume")
    parser.add_argument("--operational-cost", type=float, default=0.0, help="Fixed cost per traded match")
    parser.add_argument("--adverse-selection-factor", type=float, default=0.45, help="Penalty multiplier on value-seeking flow")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory to save outputs")
    parser.add_argument("--no-plots", action="store_true", help="Disable interactive plot windows")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Avoid matplotlib cache issues in restricted environments.
    mpl_dir = os.path.join(tempfile.gettempdir(), "mplconfig")
    os.makedirs(mpl_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)

    if args.no_plots:
        import matplotlib
        matplotlib.use("Agg")

    from data_loader import FootballDataLoader
    from prediction_model import MatchPredictor
    from market_maker import SportsMarketMaker
    from backtester import Backtester
    from visualizer import PerformanceVisualizer

    print("=" * 80)
    print("SPORTS MARKET MAKER - DEMO")
    print("=" * 80)
    print()

    # Step 1: Load data
    print("STEP 1: Loading Premier League data...")
    loader = FootballDataLoader(data_dir="data")
    matches = loader.load()
    loader.get_summary(matches)

    # Step 2: Sample prediction on a separately trained model
    print("\nSTEP 2: Sample prediction and market quotes...")
    sample_predictor = MatchPredictor()
    sample_predictor.train_on_history(matches.iloc[:500])

    sample_match = matches.iloc[600]
    sample_prediction = sample_predictor.predict_match(
        sample_match["HomeTeam"],
        sample_match["AwayTeam"],
    )

    mm_preview = SportsMarketMaker(
        base_spread=args.spread,
        max_position=args.max_position,
        inventory_penalty=args.inventory_penalty,
        sharp_detection_threshold=args.sharp_threshold,
    )

    print(f"\n   Match: {sample_match['HomeTeam']} vs {sample_match['AwayTeam']}")
    print(
        f"   Our Fair Odds: H: {sample_prediction['fair_odds']['H']:.2f} | "
        f"D: {sample_prediction['fair_odds']['D']:.2f} | "
        f"A: {sample_prediction['fair_odds']['A']:.2f}"
    )
    print(
        f"   Market Odds:   H: {sample_match['B365H']:.2f} | "
        f"D: {sample_match['B365D']:.2f} | "
        f"A: {sample_match['B365A']:.2f}"
    )

    preview_quotes = mm_preview.quote_odds(sample_prediction["fair_odds"])
    mm_preview.display_quotes(preview_quotes)

    # Step 3: Backtest on a clean model instance
    print("STEP 3: Running backtest...")
    print(
        f"   train_size={args.train_size}, base_volume={args.base_volume:.0f}, "
        f"spread={args.spread:.2%}, adverse={args.adverse_selection_factor:.2f}, seed={args.seed}"
    )
    print()

    predictor = MatchPredictor()
    mm = SportsMarketMaker(
        base_spread=args.spread,
        max_position=args.max_position,
        inventory_penalty=args.inventory_penalty,
        sharp_detection_threshold=args.sharp_threshold,
    )
    backtester = Backtester(
        market_maker=mm,
        predictor=predictor,
        commission_rate=args.commission_rate,
        operational_cost_per_match=args.operational_cost,
        adverse_selection_factor=args.adverse_selection_factor,
        random_seed=args.seed,
    )

    results = backtester.run_backtest(
        matches=matches,
        train_size=args.train_size,
        base_volume=args.base_volume,
    )

    # Step 4: Summary + outputs
    print("\nSTEP 4: Performance summary...")
    backtester.print_summary()

    os.makedirs(args.results_dir, exist_ok=True)
    results_path = os.path.join(args.results_dir, "backtest_results.csv")
    summary_path = os.path.join(args.results_dir, "backtest_summary.json")

    results.to_csv(results_path, index=False)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(backtester.get_summary_stats(), f, indent=2, default=float)

    print("STEP 5: Generating visualizations...")
    viz = PerformanceVisualizer(results)
    viz.create_performance_dashboard(save_dir=args.results_dir, show=not args.no_plots)

    print("\n" + "=" * 80)
    print("DEMO COMPLETE")
    print("=" * 80)
    print(f"Results CSV:      {results_path}")
    print(f"Summary JSON:     {summary_path}")
    print(f"Charts directory: {args.results_dir}")
    print("Notebook:         market_maker_demo.ipynb")
    print("Dashboard:        dashboard.html")
    print("=" * 80)


if __name__ == "__main__":
    main()
