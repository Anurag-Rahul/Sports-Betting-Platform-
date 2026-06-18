"""
DATA LOADER
===========
Downloads historical football (soccer) match data from football-data.co.uk
This includes: match results, team stats, and bookmaker odds

For a rookie: This is like downloading a CSV file and cleaning it up!
"""

import pandas as pd
import os
from typing import List, Tuple


class FootballDataLoader:
    """
    Loads historical football match data with results and betting odds.
    
    Why we need this: To backtest our market maker, we need:
    1. Match results (who won?)
    2. Historical odds (what were bookmakers quoting?)
    3. Team statistics (for our prediction model)
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Args:
            data_dir: Where to save downloaded data
        """
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
        # These are direct download URLs from football-data.co.uk
        # E1 = English Premier League
        self.urls = {
            "2023-24": "https://www.football-data.co.uk/mmz4281/2324/E0.csv",
            "2022-23": "https://www.football-data.co.uk/mmz4281/2223/E0.csv",
            "2021-22": "https://www.football-data.co.uk/mmz4281/2122/E0.csv",
            "2020-21": "https://www.football-data.co.uk/mmz4281/2021/E0.csv",
            "2019-20": "https://www.football-data.co.uk/mmz4281/1920/E0.csv",
        }
    
    def download_data(self) -> pd.DataFrame:
        """
        Downloads 5 seasons of Premier League data.
        
        Returns:
            DataFrame with all matches and odds
        """
        all_data = []
        
        print("📥 Downloading Premier League data (2019-2024)...")
        
        for season, url in self.urls.items():
            print(f"  → Fetching {season}...")
            try:
                # Download the CSV file
                df = pd.read_csv(url)
                df['Season'] = season
                all_data.append(df)
            except Exception as e:
                print(f"  ⚠️  Error downloading {season}: {e}")
                continue
        
        if not all_data:
            raise ValueError("Failed to download any data!")
        
        # Combine all seasons
        combined = pd.concat(all_data, ignore_index=True)
        print(f"✅ Downloaded {len(combined)} matches\n")
        
        return combined
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans and processes the raw data.
        
        What this does:
        - Removes incomplete matches
        - Standardizes column names
        - Extracts only the columns we need
        - Converts odds to decimal format
        
        Args:
            df: Raw data from football-data.co.uk
            
        Returns:
            Clean DataFrame ready for analysis
        """
        print("🧹 Cleaning data...")
        
        # Key columns we care about:
        # Date, HomeTeam, AwayTeam - basic match info
        # FTHG, FTAG - Full Time Home/Away Goals (the result!)
        # B365H, B365D, B365A - Bet365 odds for Home/Draw/Away
        # (B365 is one of the most reliable bookmakers)
        
        required_cols = [
            'Date', 'HomeTeam', 'AwayTeam', 
            'FTHG', 'FTAG',  # Full Time Goals
            'B365H', 'B365D', 'B365A',  # Bet365 odds
            'Season'
        ]
        
        # Keep only rows that have all required columns
        available_cols = [col for col in required_cols if col in df.columns]
        df_clean = df[available_cols].copy()
        
        # Remove matches with missing results or odds
        df_clean = df_clean.dropna(subset=['FTHG', 'FTAG', 'B365H', 'B365D', 'B365A'])
        
        # Convert date to datetime
        df_clean['Date'] = pd.to_datetime(df_clean['Date'], format='%d/%m/%Y', errors='coerce')
        
        # Deterministic order for walk-forward backtests.
        df_clean = df_clean.sort_values(['Date', 'HomeTeam', 'AwayTeam']).reset_index(drop=True)
        
        # Add a simple match result column
        # 'H' = Home win, 'D' = Draw, 'A' = Away win
        df_clean['Result'] = df_clean.apply(
            lambda row: 'H' if row['FTHG'] > row['FTAG'] 
                       else ('A' if row['FTAG'] > row['FTHG'] else 'D'),
            axis=1
        )
        
        print(f"✅ Cleaned data: {len(df_clean)} complete matches\n")
        
        return df_clean
    
    def load(self) -> pd.DataFrame:
        """
        Main function: load cached data when available, otherwise
        download and clean fresh data.
        
        Returns:
            Clean match data ready for modeling
        """
        output_path = os.path.join(self.data_dir, 'premier_league_matches.csv')

        # Prefer deterministic local data when available.
        if os.path.exists(output_path):
            print(f"📂 Loading cached data from {output_path}...")
            cached = pd.read_csv(output_path)
            cached['Date'] = pd.to_datetime(cached['Date'], errors='coerce')
            cached = cached.sort_values(['Date', 'HomeTeam', 'AwayTeam']).reset_index(drop=True)
            print(f"✅ Loaded {len(cached)} cached matches\n")
            return cached

        raw_data = self.download_data()
        clean_data = self.clean_data(raw_data)

        # Save to CSV for future use
        clean_data.to_csv(output_path, index=False)
        print(f"💾 Saved to {output_path}\n")

        return clean_data
    
    def get_summary(self, df: pd.DataFrame) -> None:
        """
        Print useful summary statistics about the data.
        
        Args:
            df: Match data
        """
        print("=" * 60)
        print("📊 DATA SUMMARY")
        print("=" * 60)
        print(f"Total matches: {len(df)}")
        print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
        print(f"Seasons: {df['Season'].nunique()}")
        print(f"\nResults breakdown:")
        print(df['Result'].value_counts())
        print(f"\nAverage odds:")
        print(f"  Home win: {df['B365H'].mean():.2f}")
        print(f"  Draw: {df['B365D'].mean():.2f}")
        print(f"  Away win: {df['B365A'].mean():.2f}")
        print("=" * 60)
        print()


# Example usage (for testing)
if __name__ == "__main__":
    loader = FootballDataLoader(data_dir="data")
    df = loader.load()
    loader.get_summary(df)
    print("\n✅ First 5 matches:")
    print(df.head())
