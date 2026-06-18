"""
MARKET MAKER
============
The heart of the project! This is where we:
1. Quote two-sided markets (buy AND sell prices)
2. Manage inventory risk
3. Handle adverse selection from sharp bettors
4. Calculate P&L

For a rookie: This is like being a bookie - you offer odds to both sides
and try to profit from the spread while managing your risk!
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


class SportsMarketMaker:
    """
    A market maker for sports betting.
    
    What we do:
    - Get a "fair value" estimate from our prediction model
    - Quote HIGHER odds when we want to LAY (sell) a bet
    - Quote LOWER odds when we want to BACK (buy) a bet
    - The difference is our SPREAD - our profit margin!
    
    Example:
    Fair odds for Liverpool win: 2.00 (50% probability)
    We quote: BACK at 1.95, LAY at 2.05
    If someone bets £100 on Liverpool:
      - They pay £100, can win £195 (£95 profit)
      - We risk £95 to win £100
    """
    
    def __init__(
        self,
        base_spread: float = 0.05,  # 5% spread on each side
        max_position: float = 10000,  # Max £10k exposure per outcome
        inventory_penalty: float = 0.02,  # 2% adjustment per £5k position
        sharp_detection_threshold: float = 0.15,  # Flag if bet >15% from fair
    ):
        """
        Args:
            base_spread: Percentage spread we add/subtract from fair odds
            max_position: Maximum £ liability we'll accept on one outcome
            inventory_penalty: How much we skew odds when we have big positions
            sharp_detection_threshold: How far from fair odds triggers "sharp money" alert
        """
        self.base_spread = base_spread
        self.max_position = max_position
        self.inventory_penalty = inventory_penalty
        self.sharp_detection_threshold = sharp_detection_threshold
        
        # Track our positions (how much we stand to win/lose)
        self.positions = {'H': 0.0, 'D': 0.0, 'A': 0.0}
        
        # Track all trades
        self.trade_history = []
        
        # Performance metrics
        self.total_pnl = 0.0
        self.total_volume = 0.0
        self.num_trades = 0
        self.sharp_money_flags = 0
    
    def quote_odds(
        self, 
        fair_odds: Dict[str, float],
        current_positions: Optional[Dict[str, float]] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Generate our quoted odds (what we offer to the market).
        
        Process:
        1. Start with fair odds from our model
        2. Add/subtract our spread
        3. Adjust for inventory risk (skew away from big positions)
        
        Args:
            fair_odds: {'H': 2.5, 'D': 3.2, 'A': 3.0} - our model's fair prices
            current_positions: Our current exposure (optional, uses self.positions if None)
            
        Returns:
            {
                'H': {'back': 2.40, 'lay': 2.60},  # Back = lower, Lay = higher
                'D': {'back': 3.04, 'lay': 3.36},
                'A': {'back': 2.85, 'lay': 3.15}
            }
        """
        if current_positions is None:
            current_positions = self.positions
        
        quoted = {}
        
        for outcome in ['H', 'D', 'A']:
            fair = fair_odds[outcome]
            
            # Convert odds to implied probability
            # (e.g., 2.00 odds = 50% probability)
            fair_prob = 1.0 / fair
            
            # Base spread: we quote wider around fair value
            back_prob = fair_prob * (1 + self.base_spread)  # Higher prob = lower odds
            lay_prob = fair_prob * (1 - self.base_spread)  # Lower prob = higher odds
            
            # INVENTORY ADJUSTMENT
            # If we're already exposed to this outcome, widen the spread more!
            # Example: If we have £8k liability on Home win, we DON'T want more Home bets
            position = current_positions.get(outcome, 0.0)
            inventory_adjustment = (position / self.max_position) * self.inventory_penalty
            
            # Skew our quotes away from large positions
            if position > 0:  # We're already exposed
                back_prob += inventory_adjustment  # Make backing less attractive (lower odds)
                lay_prob -= inventory_adjustment * 0.5  # Make laying more attractive
            
            # Convert back to odds
            back_odds = 1.0 / max(back_prob, 0.01)  # Avoid division by zero
            lay_odds = 1.0 / max(lay_prob, 0.01)
            
            # Ensure back < fair < lay (sanity check)
            back_odds = min(back_odds, fair * 0.98)
            lay_odds = max(lay_odds, fair * 1.02)
            
            quoted[outcome] = {
                'back': round(back_odds, 2),
                'lay': round(lay_odds, 2),
                'fair': round(fair, 2)
            }
        
        return quoted
    
    def accept_bet(
        self,
        outcome: str,
        stake: float,
        odds: float,
        fair_odds: Dict[str, float],
        bet_type: str = 'back',
        market_odds: Optional[float] = None
    ) -> Dict:
        """
        Accept a bet from a customer.
        
        Args:
            outcome: 'H', 'D', or 'A'
            stake: Amount customer is betting (£)
            odds: Decimal odds customer gets
            fair_odds: Our fair value estimates
            bet_type: 'back' (customer bets on outcome) or 'lay' (we bet on outcome)
            market_odds: Optional market consensus odds for sharp-flow checks
            
        Returns:
            Trade details including P&L impact
        """
        # Calculate our liability
        if bet_type == 'back':
            # Customer backs outcome at these odds
            # If outcome happens: we pay (stake * odds) - stake
            # If outcome doesn't happen: we win stake
            liability = stake * (odds - 1)
        else:
            # We're laying (selling) the bet
            # If outcome happens: we win stake
            # If outcome doesn't happen: we pay liability
            liability = -stake * (odds - 1)

        # Enforce hard position limits.
        projected_position = self.positions[outcome] + liability
        if abs(projected_position) > self.max_position:
            return {
                'accepted': False,
                'reason': 'position_limit',
                'outcome': outcome,
                'stake': stake,
                'odds': odds,
                'type': bet_type,
                'projected_position': projected_position,
                'max_position': self.max_position
            }

        # Check if this looks like "sharp money" (informed bettor).
        fair_price = fair_odds[outcome]
        reference_price = market_odds if market_odds and market_odds > 0 else fair_price
        price_deviation = abs(odds - reference_price) / reference_price
        is_sharp = price_deviation >= self.sharp_detection_threshold

        if is_sharp:
            self.sharp_money_flags += 1

        # Update position
        self.positions[outcome] = projected_position

        # Check position limits
        position_pct = abs(self.positions[outcome]) / self.max_position

        # Record trade
        trade = {
            'accepted': True,
            'outcome': outcome,
            'stake': stake,
            'odds': odds,
            'type': bet_type,
            'liability': liability,
            'position_after': self.positions[outcome],
            'is_sharp': is_sharp,
            'fair_odds': fair_price,
            'reference_odds': reference_price,
            'price_deviation': price_deviation,
            'position_pct': position_pct
        }
        
        self.trade_history.append(trade)
        self.total_volume += stake
        self.num_trades += 1
        
        return trade
    
    def settle_match(self, result: str, stakes_collected: float = 0.0) -> float:
        """
        Settle all bets after match finishes.
        
        As a bookmaker, we:
        1. COLLECT all stakes from all bets placed
        2. PAY OUT winners (stake × odds)
        
        Our P&L = Stakes Collected - Payouts
        
        Args:
            result: 'H', 'D', or 'A' - actual match result
            stakes_collected: Total stakes we collected from all bets
            
        Returns:
            Our P&L for this match
        """
        # Start with the stakes we collected (our revenue)
        pnl = stakes_collected
        
        # Subtract what we have to pay out to the winner
        # Our liability = stake × (odds - 1), so payout = stake × odds = liability + stake
        # But we already collected the stake, so we just pay the liability
        pnl -= self.positions[result]
        
        self.total_pnl += pnl
        
        # Reset positions for next match
        self.positions = {'H': 0.0, 'D': 0.0, 'A': 0.0}
        
        return pnl
    
    def get_statistics(self) -> Dict:
        """
        Calculate performance statistics.
        
        Returns:
            Dictionary of performance metrics
        """
        if self.num_trades == 0:
            return {
                'total_pnl': 0,
                'total_volume': 0,
                'num_trades': 0,
                'roi': 0,
                'sharp_money_rate': 0,
            }
        
        return {
            'total_pnl': round(self.total_pnl, 2),
            'total_volume': round(self.total_volume, 2),
            'num_trades': self.num_trades,
            'roi': round(100 * self.total_pnl / self.total_volume, 2) if self.total_volume > 0 else 0,
            'avg_trade_size': round(self.total_volume / self.num_trades, 2),
            'sharp_money_rate': round(100 * self.sharp_money_flags / self.num_trades, 2),
            'pnl_per_trade': round(self.total_pnl / self.num_trades, 2),
        }
    
    def display_quotes(self, quotes: Dict[str, Dict[str, float]]) -> None:
        """
        Pretty print our market quotes.
        
        Args:
            quotes: Output from quote_odds()
        """
        print("\n" + "="*60)
        print("📊 MARKET MAKER QUOTES")
        print("="*60)
        print(f"{'Outcome':<12} {'Fair':<8} {'Back':<8} {'Lay':<8} {'Spread':<10}")
        print("-"*60)
        
        for outcome, prices in quotes.items():
            spread = prices['lay'] - prices['back']
            outcome_name = {'H': 'Home Win', 'D': 'Draw', 'A': 'Away Win'}[outcome]
            
            print(f"{outcome_name:<12} {prices['fair']:<8.2f} {prices['back']:<8.2f} "
                  f"{prices['lay']:<8.2f} {spread:<10.2f}")
        
        print("="*60)
        print(f"Current positions: {self.positions}")
        print("="*60 + "\n")


# Example usage
if __name__ == "__main__":
    # Initialize market maker
    mm = SportsMarketMaker(
        base_spread=0.05,
        max_position=10000
    )
    
    # Example: Fair odds from our model
    fair_odds = {
        'H': 2.20,  # Home win
        'D': 3.50,  # Draw
        'A': 3.80   # Away win
    }
    
    # Generate our quotes
    quotes = mm.quote_odds(fair_odds)
    mm.display_quotes(quotes)
    
    # Simulate some bets
    print("💰 Customer bets £1000 on Home win at our 'back' price...")
    trade = mm.accept_bet('H', stake=1000, odds=quotes['H']['back'], 
                          fair_odds=fair_odds, bet_type='back')
    print(f"   Trade accepted! Our liability: £{trade['liability']:.2f}")
    
    print("\n💰 Another customer bets £500 on Away win...")
    trade = mm.accept_bet('A', stake=500, odds=quotes['A']['back'],
                          fair_odds=fair_odds, bet_type='back')
    print(f"   Trade accepted! Our liability: £{trade['liability']:.2f}")
    
    # Show updated positions
    print(f"\n📊 Our current positions: {mm.positions}")
    
    # Settle match (let's say Home won)
    print("\n🏆 Match result: Home Win")
    total_stakes = 1000 + 500  # Stakes we collected
    pnl = mm.settle_match('H', stakes_collected=total_stakes)
    print(f"💷 Our P&L: £{pnl:.2f}")
    
    # Statistics
    print("\n📈 Performance:")
    stats = mm.get_statistics()
    for key, value in stats.items():
        print(f"   {key}: {value}")
