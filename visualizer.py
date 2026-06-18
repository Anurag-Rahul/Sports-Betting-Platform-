"""
VISUALIZER
==========
Creates beautiful charts to understand our market maker's performance.

For a rookie: Pictures are worth a thousand words! These charts will
show if we're making money and help us understand WHY.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict


# Set nice style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


class PerformanceVisualizer:
    """
    Creates visualizations for market maker performance.
    """
    
    def __init__(self, results_df: pd.DataFrame):
        """
        Args:
            results_df: DataFrame from backtester with match results
        """
        self.df = results_df
    
    def plot_cumulative_pnl(self, save_path: str = None, show: bool = True) -> None:
        """
        Plot cumulative P&L over time.
        
        This is the most important chart - shows if we're making money!
        """
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Main P&L line
        ax.plot(
            range(len(self.df)),
            self.df['cumulative_pnl'],
            linewidth=2.5,
            color='#2E86AB',
            label='Cumulative P&L'
        )
        
        # Add zero line
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        
        # Highlight profitable periods in green, losses in red
        ax.fill_between(
            range(len(self.df)),
            self.df['cumulative_pnl'],
            0,
            where=(self.df['cumulative_pnl'] >= 0),
            alpha=0.2,
            color='green',
            label='Profit Zone'
        )
        
        ax.fill_between(
            range(len(self.df)),
            self.df['cumulative_pnl'],
            0,
            where=(self.df['cumulative_pnl'] < 0),
            alpha=0.2,
            color='red',
            label='Loss Zone'
        )
        
        # Formatting
        ax.set_xlabel('Match Number', fontsize=12, fontweight='bold')
        ax.set_ylabel('Cumulative P&L (£)', fontsize=12, fontweight='bold')
        ax.set_title('Market Maker Performance Over Time', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Add final P&L annotation
        final_pnl = self.df['cumulative_pnl'].iloc[-1]
        ax.annotate(
            f'Final P&L: £{final_pnl:,.0f}',
            xy=(len(self.df)-1, final_pnl),
            xytext=(len(self.df)*0.7, final_pnl*1.2),
            fontsize=11,
            fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
            arrowprops=dict(arrowstyle='->', lw=1.5, color='black')
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved cumulative P&L chart to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close(fig)
    
    def plot_match_pnl_distribution(self, save_path: str = None, show: bool = True) -> None:
        """
        Show distribution of match-by-match P&L.
        
        Helps understand: Are we consistently profitable or volatile?
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        ax1.hist(
            self.df['match_pnl'],
            bins=40,
            color='#A23B72',
            alpha=0.7,
            edgecolor='black'
        )
        ax1.axvline(
            x=0,
            color='red',
            linestyle='--',
            linewidth=2,
            label='Break-even'
        )
        ax1.axvline(
            x=self.df['match_pnl'].mean(),
            color='green',
            linestyle='--',
            linewidth=2,
            label=f'Mean: £{self.df["match_pnl"].mean():.0f}'
        )
        ax1.set_xlabel('Match P&L (£)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax1.set_title('Distribution of Match P&L', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Box plot
        box_data = [
            self.df[self.df['match_pnl'] > 0]['match_pnl'],
            self.df[self.df['match_pnl'] < 0]['match_pnl']
        ]
        bp = ax2.boxplot(
            box_data,
            labels=['Winning Matches', 'Losing Matches'],
            patch_artist=True,
            notch=True
        )
        
        # Color boxes
        bp['boxes'][0].set_facecolor('#90EE90')
        bp['boxes'][1].set_facecolor('#FFB6C6')
        
        ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax2.set_ylabel('P&L (£)', fontsize=11, fontweight='bold')
        ax2.set_title('Win vs Loss Magnitude', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved P&L distribution chart to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close(fig)
    
    def plot_rolling_metrics(self, window: int = 20, save_path: str = None, show: bool = True) -> None:
        """
        Show rolling performance metrics.
        
        Args:
            window: Rolling window size (number of matches)
        """
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        
        # Rolling win rate
        rolling_wins = (self.df['match_pnl'] > 0).rolling(window=window).mean() * 100
        axes[0].plot(
            range(len(self.df)),
            rolling_wins,
            linewidth=2,
            color='#F18F01',
            label=f'{window}-match Rolling Win Rate'
        )
        axes[0].axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='50%')
        axes[0].set_ylabel('Win Rate (%)', fontsize=11, fontweight='bold')
        axes[0].set_title(f'Rolling {window}-Match Win Rate', fontsize=12, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Rolling average P&L
        rolling_pnl = self.df['match_pnl'].rolling(window=window).mean()
        axes[1].plot(
            range(len(self.df)),
            rolling_pnl,
            linewidth=2,
            color='#6A4C93',
            label=f'{window}-match Rolling Avg P&L'
        )
        axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        axes[1].fill_between(
            range(len(self.df)),
            rolling_pnl,
            0,
            where=(rolling_pnl >= 0),
            alpha=0.2,
            color='green'
        )
        axes[1].fill_between(
            range(len(self.df)),
            rolling_pnl,
            0,
            where=(rolling_pnl < 0),
            alpha=0.2,
            color='red'
        )
        axes[1].set_xlabel('Match Number', fontsize=11, fontweight='bold')
        axes[1].set_ylabel('Average P&L (£)', fontsize=11, fontweight='bold')
        axes[1].set_title(f'Rolling {window}-Match Average P&L', fontsize=12, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved rolling metrics chart to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close(fig)
    
    def plot_monthly_performance(self, save_path: str = None, show: bool = True) -> None:
        """
        Show performance by month.
        """
        # Extract month from date
        df_monthly = self.df.copy()
        df_monthly['month'] = pd.to_datetime(df_monthly['date']).dt.to_period('M')
        
        # Aggregate by month
        monthly_stats = df_monthly.groupby('month').agg({
            'match_pnl': 'sum',
            'total_volume': 'sum'
        }).reset_index()
        
        monthly_stats['month'] = monthly_stats['month'].astype(str)
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        colors = ['green' if x > 0 else 'red' for x in monthly_stats['match_pnl']]
        
        bars = ax.bar(
            range(len(monthly_stats)),
            monthly_stats['match_pnl'],
            color=colors,
            alpha=0.7,
            edgecolor='black'
        )
        
        ax.axhline(y=0, color='black', linewidth=1)
        ax.set_xlabel('Month', fontsize=11, fontweight='bold')
        ax.set_ylabel('Monthly P&L (£)', fontsize=11, fontweight='bold')
        ax.set_title('Monthly Performance', fontsize=12, fontweight='bold')
        ax.set_xticks(range(len(monthly_stats)))
        ax.set_xticklabels(monthly_stats['month'], rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved monthly performance chart to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close(fig)
    
    def create_performance_dashboard(self, save_dir: str = None, show: bool = True) -> None:
        """
        Create all charts at once.
        
        Args:
            save_dir: Directory to save charts (optional)
        """
        print("📊 Generating performance visualizations...\n")
        
        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)
        
        # Chart 1: Cumulative P&L
        save_path = f"{save_dir}/cumulative_pnl.png" if save_dir else None
        self.plot_cumulative_pnl(save_path, show=show)
        
        # Chart 2: P&L Distribution
        save_path = f"{save_dir}/pnl_distribution.png" if save_dir else None
        self.plot_match_pnl_distribution(save_path, show=show)
        
        # Chart 3: Rolling Metrics
        save_path = f"{save_dir}/rolling_metrics.png" if save_dir else None
        self.plot_rolling_metrics(window=20, save_path=save_path, show=show)
        
        # Chart 4: Monthly Performance
        save_path = f"{save_dir}/monthly_performance.png" if save_dir else None
        self.plot_monthly_performance(save_path, show=show)
        
        print("\n✅ All visualizations generated!")


# Example usage
if __name__ == "__main__":
    # Create sample results for testing
    np.random.seed(42)
    
    dates = pd.date_range('2023-01-01', periods=100, freq='3D')
    sample_results = pd.DataFrame({
        'date': dates,
        'match_pnl': np.random.normal(50, 200, 100),
        'cumulative_pnl': np.cumsum(np.random.normal(50, 200, 100)),
        'total_volume': np.random.uniform(800, 1200, 100)
    })
    
    viz = PerformanceVisualizer(sample_results)
    viz.create_performance_dashboard(save_dir="../results")
