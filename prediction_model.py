"""
PREDICTION MODEL
================
Estimates "true" odds for match outcomes using:
1. Elo ratings (chess-style team strength)
2. Poisson model (predicts goals scored)

For a rookie: Think of this as our "crystal ball" to predict match results.
Of course, it's not perfect - but it gives us a starting point for fair odds!
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
from scipy.stats import poisson


class EloRatingSystem:
    """
    Elo Rating System - borrowed from chess!
    
    How it works:
    - Each team starts with a rating (1500 is average)
    - Win against a strong team? Rating goes up a lot
    - Win against a weak team? Rating goes up a little
    - Lose? Rating goes down
    
    This gives us a simple "team strength" measure.
    """
    
    def __init__(self, k_factor: float = 32, initial_rating: float = 1500):
        """
        Args:
            k_factor: How quickly ratings change (32 is standard)
            initial_rating: Starting rating for new teams
        """
        self.k_factor = k_factor
        self.initial_rating = initial_rating
        self.ratings: Dict[str, float] = {}
    
    def get_rating(self, team: str) -> float:
        """Get current Elo rating for a team."""
        if team not in self.ratings:
            self.ratings[team] = self.initial_rating
        return self.ratings[team]
    
    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """
        Calculate expected result (0 to 1) based on ratings.
        
        Formula from Elo system:
        E_a = 1 / (1 + 10^((rating_b - rating_a) / 400))
        
        Returns:
            Expected score for team A (1 = certain win, 0.5 = even, 0 = certain loss)
        """
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400))
    
    def update_ratings(self, home_team: str, away_team: str, result: str) -> None:
        """
        Update Elo ratings after a match.
        
        Args:
            home_team: Name of home team
            away_team: Name of away team
            result: 'H' (home win), 'D' (draw), or 'A' (away win)
        """
        # Get current ratings
        home_rating = self.get_rating(home_team)
        away_rating = self.get_rating(away_team)
        
        # Expected scores
        home_expected = self.expected_score(home_rating, away_rating)
        away_expected = 1 - home_expected
        
        # Actual scores (1 for win, 0.5 for draw, 0 for loss)
        if result == 'H':
            home_actual, away_actual = 1.0, 0.0
        elif result == 'A':
            home_actual, away_actual = 0.0, 1.0
        else:  # Draw
            home_actual, away_actual = 0.5, 0.5
        
        # Update ratings: new_rating = old_rating + K * (actual - expected)
        self.ratings[home_team] = home_rating + self.k_factor * (home_actual - home_expected)
        self.ratings[away_team] = away_rating + self.k_factor * (away_actual - away_expected)


class PoissonGoalsModel:
    """
    Poisson model for predicting goals.
    
    Idea: Goals in football follow a Poisson distribution
    (random events with a certain average rate)
    
    We estimate:
    - How many goals the home team will score (λ_home)
    - How many goals the away team will score (λ_away)
    
    Then we can calculate probabilities of any scoreline!
    """
    
    def __init__(self, home_advantage: float = 0.3):
        """
        Args:
            home_advantage: Boost to home team's goal expectation
        """
        self.home_advantage = home_advantage
        self.league_avg_goals = 2.7  # Premier League average ~2.7 goals per match
    
    def predict_goals(self, home_rating: float, away_rating: float) -> Tuple[float, float]:
        """
        Predict expected goals for each team.
        
        Simple model:
        λ_home = league_avg * (home_strength / away_defense) * (1 + home_advantage)
        λ_away = league_avg * (away_strength / home_defense)
        
        We approximate strength from Elo ratings.
        
        Returns:
            (expected_home_goals, expected_away_goals)
        """
        # Convert Elo to strength multiplier
        # 1500 Elo = 1.0 strength (average)
        # 1600 Elo = 1.2 strength (20% stronger)
        home_strength = (home_rating / 1500) ** 1.5
        away_strength = (away_rating / 1500) ** 1.5
        
        # Expected goals
        lambda_home = (self.league_avg_goals / 2) * home_strength / away_strength * (1 + self.home_advantage)
        lambda_away = (self.league_avg_goals / 2) * away_strength / home_strength
        
        return lambda_home, lambda_away
    
    def match_probabilities(self, lambda_home: float, lambda_away: float) -> Dict[str, float]:
        """
        Calculate probabilities of Home win, Draw, Away win.
        
        This is the magic part! Using Poisson distribution:
        P(Home scores i goals) = Poisson(λ_home, i)
        P(Away scores j goals) = Poisson(λ_away, j)
        P(i-j scoreline) = P(Home=i) × P(Away=j)
        
        We sum over all possible scorelines up to 10-10.
        
        Args:
            lambda_home: Expected home goals
            lambda_away: Expected away goals
            
        Returns:
            {'H': prob_home_win, 'D': prob_draw, 'A': prob_away_win}
        """
        prob_home = 0.0
        prob_draw = 0.0
        prob_away = 0.0
        
        # Consider scorelines up to 10-10 (covers >99.9% of probability)
        max_goals = 10
        
        for i in range(max_goals + 1):  # Home goals
            for j in range(max_goals + 1):  # Away goals
                # Probability of this exact scoreline
                prob_scoreline = poisson.pmf(i, lambda_home) * poisson.pmf(j, lambda_away)
                
                if i > j:
                    prob_home += prob_scoreline
                elif i < j:
                    prob_away += prob_scoreline
                else:
                    prob_draw += prob_scoreline
        
        return {'H': prob_home, 'D': prob_draw, 'A': prob_away}


class MatchPredictor:
    """
    Combines Elo and Poisson to predict match outcomes.
    
    This is what we'll use to estimate our "fair odds".
    """
    
    def __init__(self):
        self.elo = EloRatingSystem(k_factor=32)
        self.poisson = PoissonGoalsModel(home_advantage=0.3)
        self.prediction_history = []
    
    def train_on_history(self, matches: pd.DataFrame) -> None:
        """
        "Train" the model by updating Elo ratings based on historical results.
        
        Args:
            matches: DataFrame with HomeTeam, AwayTeam, Result columns
        """
        print("🧠 Training prediction model...")
        
        for idx, match in matches.iterrows():
            # Update Elo ratings based on actual result
            self.elo.update_ratings(
                match['HomeTeam'],
                match['AwayTeam'],
                match['Result']
            )
        
        print(f"✅ Trained on {len(matches)} matches")
        print(f"   {len(self.elo.ratings)} teams rated\n")
    
    def predict_match(self, home_team: str, away_team: str) -> Dict[str, float]:
        """
        Predict outcome probabilities for a match.
        
        Args:
            home_team: Home team name
            away_team: Away team name
            
        Returns:
            {'H': prob, 'D': prob, 'A': prob} and also decimal odds
        """
        # Get Elo ratings
        home_rating = self.elo.get_rating(home_team)
        away_rating = self.elo.get_rating(away_team)
        
        # Predict expected goals
        lambda_home, lambda_away = self.poisson.predict_goals(home_rating, away_rating)
        
        # Calculate outcome probabilities
        probs = self.poisson.match_probabilities(lambda_home, lambda_away)
        
        # Convert probabilities to decimal odds
        # Decimal odds = 1 / probability
        # (e.g., 50% probability = 2.00 odds)
        odds = {
            'H': 1.0 / probs['H'] if probs['H'] > 0 else 999.0,
            'D': 1.0 / probs['D'] if probs['D'] > 0 else 999.0,
            'A': 1.0 / probs['A'] if probs['A'] > 0 else 999.0,
        }
        
        return {
            'probabilities': probs,
            'fair_odds': odds,
            'home_rating': home_rating,
            'away_rating': away_rating,
            'expected_goals': (lambda_home, lambda_away)
        }


# Example usage
if __name__ == "__main__":
    # Create sample data
    sample_matches = pd.DataFrame([
        {'HomeTeam': 'Man City', 'AwayTeam': 'Liverpool', 'Result': 'H'},
        {'HomeTeam': 'Arsenal', 'AwayTeam': 'Chelsea', 'Result': 'D'},
        {'HomeTeam': 'Tottenham', 'AwayTeam': 'Man Utd', 'Result': 'A'},
    ])
    
    predictor = MatchPredictor()
    predictor.train_on_history(sample_matches)
    
    # Predict a new match
    prediction = predictor.predict_match('Man City', 'Arsenal')
    
    print("\n📊 Prediction for Man City vs Arsenal:")
    print(f"Probabilities: {prediction['probabilities']}")
    print(f"Fair odds: {prediction['fair_odds']}")
    print(f"Expected goals: {prediction['expected_goals']}")
