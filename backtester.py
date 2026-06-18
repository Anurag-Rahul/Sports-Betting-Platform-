"""
BACKTESTER
==========
Simulates our market maker trading over historical matches.

For a rookie: This is like a time machine - we go back in time, 
make our quotes, simulate customer bets, and see if we made money!
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from prediction_model import MatchPredictor
from market_maker import SportsMarketMaker


class Backtester:
    """
    Backtest the market maker strategy over historical data.
    
    Process:
    1. For each match, predict fair odds
    2. Quote our market
    3. Simulate customer bets based on bookmaker odds
    4. Settle the match
    5. Track P&L
    """
    
    def __init__(
        self,
        market_maker: SportsMarketMaker,
        predictor: MatchPredictor,
        commission_rate: float = 0.02,
        operational_cost_per_match: float = 0.0,
        adverse_selection_factor: float = 0.45,
        random_seed: Optional[int] = 42
    ):
        """
        Args:
            market_maker: Our market maker instance
            predictor: Our prediction model
            commission_rate: Exchange/operational fee as % of handled volume
            operational_cost_per_match: Flat fixed cost applied per traded match
            adverse_selection_factor: Additional penalty on positive-value flow
            random_seed: Seed for reproducible simulation
        """
        self.mm = market_maker
        self.predictor = predictor
        self.commission_rate = commission_rate
        self.operational_cost_per_match = operational_cost_per_match
        self.adverse_selection_factor = adverse_selection_factor
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)
        self.results = []
        self.match_details = []
    
    def simulate_customer_flow(
        self,
        our_quotes: Dict[str, Dict[str, float]],
        bookmaker_odds: Dict[str, float],
        base_volume: float = 1000
    ) -> List[Dict]:
        """
        Simulate customer betting behavior.
        
        Idea: Customers compare our odds to other bookmakers.
        - If our odds are better, we get MORE volume
        - If our odds are worse, we get LESS volume
        - Sharp bettors bet more when they see value
        
        Args:
            our_quotes: Our quoted odds
            bookmaker_odds: Market consensus (Bet365 odds)
            base_volume: Base amount of betting per outcome
            
        Returns:
            List of simulated bets
        """
        bets = []
        
        for outcome in ['H', 'D', 'A']:
            our_back = our_quotes[outcome]['back']
            market_price = bookmaker_odds[outcome]
            
            # If our odds are better than market, we attract bets
            # If worse, customers go elsewhere
            value = (our_back - market_price) / market_price

            # Most bettors have an outside option: if we are not competitive,
            # they simply do not trade with us.
            if value <= 0:
                continue

            # More realistic order flow:
            # - recreational flow increases gradually with value
            # - sharp flow appears mainly when value is clearly positive
            recreational_share = max(0.0, 2.5 * value)
            sharp_share = max(0.0, 8.0 * (value - 0.01))

            recreational_volume = base_volume * 0.8 * recreational_share
            sharp_volume = base_volume * 0.2 * sharp_share
            total_volume = (recreational_volume + sharp_volume) * self.rng.uniform(0.7, 1.3)

            if total_volume > 10:  # Minimum meaningful bet threshold
                bets.append({
                    'outcome': outcome,
                    'stake': total_volume,
                    'odds': our_back,
                    'value': value,
                    'market_odds': market_price
                })
        
        return bets
    
    def run_backtest(
        self,
        matches: pd.DataFrame,
        train_size: int = 200,
        base_volume: float = 1000
    ) -> pd.DataFrame:
        """
        Run full backtest over historical matches.
        
        Args:
            matches: DataFrame with match data and odds
            train_size: Number of matches to train on before trading
            base_volume: Base betting volume per match
            
        Returns:
            DataFrame with match-by-match results
        """
        print("🚀 Starting backtest...")

        # Enforce deterministic chronological order with a stable tie-break.
        matches = matches.copy()
        matches['Date'] = pd.to_datetime(matches['Date'], errors='coerce')
        matches = matches.sort_values(['Date', 'HomeTeam', 'AwayTeam']).reset_index(drop=True)

        print(f"   Training on first {train_size} matches")
        print(f"   Testing on remaining {len(matches) - train_size} matches\n")

        if self.random_seed is not None:
            self.rng = np.random.default_rng(self.random_seed)

        self.results = []
        self.match_details = []
        
        # Train predictor on initial matches
        train_data = matches.iloc[:train_size]
        self.predictor.train_on_history(train_data)
        
        # Test on remaining matches
        test_data = matches.iloc[train_size:]
        
        print("📊 Trading simulation:")
        print("-" * 80)
        
        cumulative_pnl = 0
        
        for idx, match in test_data.iterrows():
            # Get our prediction
            prediction = self.predictor.predict_match(
                match['HomeTeam'],
                match['AwayTeam']
            )
            
            our_fair_odds = prediction['fair_odds']
            
            # Generate our quotes
            our_quotes = self.mm.quote_odds(our_fair_odds)
            
            # Bookmaker odds from data
            bookmaker_odds = {
                'H': match['B365H'],
                'D': match['B365D'],
                'A': match['B365A']
            }
            
            # Simulate customer bets
            bets = self.simulate_customer_flow(
                our_quotes,
                bookmaker_odds,
                base_volume
            )
            
            # Accept valid bets and track handled stakes
            total_stakes = 0.0
            accepted_bets = []
            rejected_bets = []
            for bet in bets:
                trade = self.mm.accept_bet(
                    outcome=bet['outcome'],
                    stake=bet['stake'],
                    odds=bet['odds'],
                    fair_odds=our_fair_odds,
                    bet_type='back',
                    market_odds=bet['market_odds']
                )
                if trade.get('accepted'):
                    total_stakes += bet['stake']
                    accepted_bets.append({**bet, 'trade': trade})
                else:
                    rejected_bets.append({**bet, 'trade': trade})
            
            # Settle match - pass the stakes we collected
            match_pnl = self.mm.settle_match(match['Result'], stakes_collected=total_stakes)

            # Deduct execution/operational costs.
            if total_stakes > 0:
                commission_cost = total_stakes * self.commission_rate
                fixed_cost = self.operational_cost_per_match
                adverse_cost = (
                    sum(max(0.0, bet['value']) * bet['stake'] for bet in accepted_bets)
                    * self.adverse_selection_factor
                )
                total_cost = commission_cost + fixed_cost + adverse_cost
                match_pnl -= total_cost
                self.mm.total_pnl -= total_cost
            else:
                commission_cost = 0.0
                fixed_cost = 0.0
                adverse_cost = 0.0
                total_cost = 0.0

            cumulative_pnl += match_pnl
            
            # Update Elo ratings with actual result
            self.predictor.elo.update_ratings(
                match['HomeTeam'],
                match['AwayTeam'],
                match['Result']
            )
            
            # Store results
            match_result = {
                'date': match['Date'],
                'home_team': match['HomeTeam'],
                'away_team': match['AwayTeam'],
                'result': match['Result'],
                'our_fair_home': our_fair_odds['H'],
                'market_home': bookmaker_odds['H'],
                'num_requested_bets': len(bets),
                'num_accepted_bets': len(accepted_bets),
                'num_rejected_bets': len(rejected_bets),
                'total_volume': total_stakes,
                'commission_cost': commission_cost,
                'fixed_cost': fixed_cost,
                'adverse_cost': adverse_cost,
                'total_cost': total_cost,
                'match_pnl': match_pnl,
                'cumulative_pnl': cumulative_pnl,
            }
            
            self.results.append(match_result)
            self.match_details.append({
                'match': f"{match['HomeTeam']} vs {match['AwayTeam']}",
                'requested_bets': bets,
                'accepted_bets': accepted_bets,
                'rejected_bets': rejected_bets,
                'pnl': match_pnl,
                'our_quotes': our_quotes,
                'bookmaker_odds': bookmaker_odds
            })
            
            # Print progress every 50 matches
            if len(self.results) % 50 == 0:
                stats = self.mm.get_statistics()
                print(f"Matches: {len(self.results):4d} | "
                      f"P&L: £{cumulative_pnl:8,.0f} | "
                      f"ROI: {stats['roi']:5.2f}% | "
                      f"Sharpe: {self.calculate_sharpe():.2f}")
        
        print("-" * 80)
        print("✅ Backtest complete!\n")
        
        return pd.DataFrame(self.results)
    
    def calculate_sharpe(self) -> float:
        """
        Calculate Sharpe ratio of our P&L.
        
        Sharpe = Mean(returns) / Std(returns) * sqrt(252)
        
        Returns:
            Annualized Sharpe ratio
        """
        if len(self.results) < 2:
            return 0.0
        
        pnls = [r['match_pnl'] for r in self.results]
        
        mean_pnl = np.mean(pnls)
        std_pnl = np.std(pnls, ddof=1)
        
        if std_pnl == 0:
            return 0.0
        
        # Assume ~2 matches per week, 52 weeks = ~100 matches/year
        sharpe = (mean_pnl / std_pnl) * np.sqrt(100)
        
        return sharpe
    
    def get_summary_stats(self) -> Dict:
        """
        Calculate comprehensive performance statistics.
        
        Returns:
            Dictionary of metrics
        """
        if not self.results:
            return {}
        
        df = pd.DataFrame(self.results)
        
        # Calculate max drawdown
        cumulative = df['cumulative_pnl'].values
        running_max = np.maximum.accumulate(cumulative)
        drawdown = cumulative - running_max
        max_drawdown = drawdown.min()
        
        # Win rate
        wins = int((df['match_pnl'] > 0).sum())
        losses = int((df['match_pnl'] < 0).sum())
        win_rate = wins / len(df) * 100
        
        # Profit factor
        gross_profit = df[df['match_pnl'] > 0]['match_pnl'].sum()
        gross_loss = abs(df[df['match_pnl'] < 0]['match_pnl'].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        mm_stats = self.mm.get_statistics()
        
        return {
            'total_matches': int(len(df)),
            'total_pnl': float(cumulative[-1]),
            'total_volume': float(df['total_volume'].sum()),
            'total_costs': float(df['total_cost'].sum()),
            'roi': mm_stats['roi'],
            'sharpe_ratio': self.calculate_sharpe(),
            'win_rate': win_rate,
            'num_wins': wins,
            'num_losses': losses,
            'avg_win': df[df['match_pnl'] > 0]['match_pnl'].mean() if wins > 0 else 0,
            'avg_loss': df[df['match_pnl'] < 0]['match_pnl'].mean() if losses > 0 else 0,
            'max_drawdown': max_drawdown,
            'profit_factor': profit_factor,
            'sharp_money_rate': mm_stats['sharp_money_rate'],
        }
    
    def print_summary(self) -> None:
        """Print a nice summary of backtest results."""
        stats = self.get_summary_stats()
        
        print("\n" + "="*80)
        print("📈 BACKTEST RESULTS SUMMARY")
        print("="*80)
        
        print(f"\n💰 PROFITABILITY:")
        print(f"   Total P&L:              £{stats['total_pnl']:,.2f}")
        print(f"   Total Volume:           £{stats['total_volume']:,.2f}")
        print(f"   Total Costs:            £{stats['total_costs']:,.2f}")
        print(f"   ROI:                    {stats['roi']:.2f}%")
        print(f"   Sharpe Ratio:           {stats['sharpe_ratio']:.2f}")
        
        print(f"\n🎯 WIN/LOSS:")
        print(f"   Matches Traded:         {stats['total_matches']}")
        print(f"   Win Rate:               {stats['win_rate']:.1f}%")
        print(f"   Wins / Losses:          {stats['num_wins']} / {stats['num_losses']}")
        print(f"   Average Win:            £{stats['avg_win']:,.2f}")
        print(f"   Average Loss:           £{stats['avg_loss']:,.2f}")
        print(f"   Profit Factor:          {stats['profit_factor']:.2f}")
        
        print(f"\n📊 RISK METRICS:")
        print(f"   Max Drawdown:           £{stats['max_drawdown']:,.2f}")
        print(f"   Sharp Money Rate:       {stats['sharp_money_rate']:.1f}%")
        
        print("="*80 + "\n")


# Example usage
if __name__ == "__main__":
    from data_loader import FootballDataLoader
    
    # Load data
    loader = FootballDataLoader(data_dir="data")
    matches = loader.load()
    
    # Initialize components
    predictor = MatchPredictor()
    mm = SportsMarketMaker(
        base_spread=0.025,
        max_position=10000,
        inventory_penalty=0.02
    )
    
    # Run backtest
    backtester = Backtester(mm, predictor, commission_rate=0.02, adverse_selection_factor=0.45, random_seed=42)
    results = backtester.run_backtest(matches, train_size=200, base_volume=800)
    
    # Print results
    backtester.print_summary()
