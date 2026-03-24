"""
Backtest Result Visualization
================================
Generates publication-ready charts from backtest output.

Usage:
    python visualize.py                # After running main.py backtest
    python visualize.py --output docs  # Save to docs/ for GitHub
"""

import os
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec

# Style
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "text.color": "#c9d1d9",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "grid.alpha": 0.7,
    "font.family": "sans-serif",
    "font.size": 11,
})

COLORS = {
    "green": "#3fb950",
    "red": "#f85149",
    "blue": "#58a6ff",
    "purple": "#bc8cff",
    "orange": "#d29922",
    "cyan": "#39d2c0",
    "gray": "#8b949e",
    "white": "#c9d1d9",
}


def load_results(result_dir="results"):
    cum_pnl = pd.read_csv(
        os.path.join(result_dir, "cum_pnl.csv"),
        index_col=0, parse_dates=True
    ).squeeze()
    pnl = pd.read_csv(
        os.path.join(result_dir, "pnl_series.csv"),
        index_col=0, parse_dates=True
    ).squeeze()
    positions = pd.read_csv(os.path.join(result_dir, "positions.csv"))
    positions["timestamp"] = pd.to_datetime(positions["timestamp"])

    with open(os.path.join(result_dir, "metrics.json")) as f:
        metrics = json.load(f)

    return cum_pnl, pnl, positions, metrics


def plot_main_dashboard(cum_pnl, pnl, positions, metrics, output_dir):
    """4-panel dashboard: equity curve, drawdown, regime, position mix."""

    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(4, 1, height_ratios=[3, 1.2, 0.8, 0.8], hspace=0.08, figure=fig)

    # --- Panel 1: Equity Curve ---
    ax1 = fig.add_subplot(gs[0])
    wealth = (1 + cum_pnl) * 100  # $100 base

    ax1.fill_between(wealth.index, 100, wealth.values,
                     where=wealth.values >= 100,
                     alpha=0.15, color=COLORS["green"])
    ax1.fill_between(wealth.index, 100, wealth.values,
                     where=wealth.values < 100,
                     alpha=0.15, color=COLORS["red"])
    ax1.plot(wealth.index, wealth.values, color=COLORS["blue"],
             linewidth=1.5, label="Portfolio Value")
    ax1.axhline(100, color=COLORS["gray"], linewidth=0.8, linestyle="--",
                alpha=0.5)

    sr = metrics.get("sharpe_ratio", 0)
    ret = metrics.get("total_return", 0)
    mdd = metrics.get("max_drawdown", 0)
    wr = metrics.get("win_rate", 0)
    n_trades = metrics.get("n_trades", 0)

    info = (f"Return: {ret*100:+.1f}%  |  Sharpe: {sr:.2f}  |  "
            f"MDD: {mdd*100:.1f}%  |  Win Rate: {wr*100:.1f}%  |  "
            f"Trades: {n_trades}")
    ax1.set_title("volume_alt_long — Walk-Forward Backtest",
                   fontsize=16, fontweight="bold", pad=15)
    ax1.text(0.5, 1.02, info, transform=ax1.transAxes,
             ha="center", fontsize=10, color=COLORS["gray"])

    ax1.set_ylabel("Portfolio Value ($)", fontsize=11)
    ax1.legend(loc="upper left", framealpha=0.3)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticklabels([])

    # --- Panel 2: Drawdown ---
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    dd_wealth = 1 + cum_pnl
    running_max = dd_wealth.expanding().max()
    drawdown = (dd_wealth / running_max - 1) * 100

    ax2.fill_between(drawdown.index, 0, drawdown.values,
                     color=COLORS["red"], alpha=0.4)
    ax2.plot(drawdown.index, drawdown.values, color=COLORS["red"],
             linewidth=0.8)
    ax2.set_ylabel("Drawdown (%)", fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticklabels([])

    # --- Panel 3: Regime ---
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    hourly = positions.drop_duplicates(subset=["timestamp"], keep="first")
    if "type" in hourly.columns:
        regime_map = {"regime_cash": 0, "strategy": 1, "basket_vol": 1,
                      "basket_chg": 1, "basket_prof": 1,
                      "bayes_basket": 1, "bayes_cash": 0}
        regime_colors = {0: COLORS["red"], 1: COLORS["green"], 2: COLORS["blue"]}

        # Simple regime: strategy active vs cash
        for _, row in hourly.iterrows():
            t = row["timestamp"]
            is_active = row["type"] not in ("regime_cash", "bayes_cash")
            c = COLORS["green"] if is_active else COLORS["red"]
            ax3.axvspan(t, t + pd.Timedelta(hours=1), alpha=0.3, color=c,
                        linewidth=0)

    ax3.set_ylabel("Active", fontsize=10)
    ax3.set_yticks([])
    ax3.set_xticklabels([])

    # --- Panel 4: Position Direction ---
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    for _, row in hourly.iterrows():
        t = row["timestamp"]
        sig = row.get("signal", 0)
        if sig == 1:
            c = COLORS["green"]
        elif sig == -1:
            c = COLORS["red"]
        else:
            c = COLORS["gray"]
        ax4.axvspan(t, t + pd.Timedelta(hours=1), alpha=0.4, color=c,
                    linewidth=0)

    ax4.set_ylabel("L/S", fontsize=10)
    ax4.set_yticks([])
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax4.tick_params(axis="x", rotation=30)

    plt.savefig(os.path.join(output_dir, "backtest_dashboard.png"),
                dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {output_dir}/backtest_dashboard.png")


def plot_monthly_returns(pnl, output_dir):
    """Monthly returns heatmap-style bar chart."""
    monthly = pnl.resample("W").sum() * 100

    fig, ax = plt.subplots(figsize=(14, 4))
    colors = [COLORS["green"] if v >= 0 else COLORS["red"] for v in monthly.values]
    ax.bar(monthly.index, monthly.values, width=5, color=colors, alpha=0.8)
    ax.axhline(0, color=COLORS["gray"], linewidth=0.8)
    ax.set_ylabel("Weekly Return (%)")
    ax.set_title("Weekly Return Distribution", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.tick_params(axis="x", rotation=30)

    plt.savefig(os.path.join(output_dir, "weekly_returns.png"),
                dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {output_dir}/weekly_returns.png")


def plot_return_distribution(pnl, output_dir):
    """Histogram of hourly returns."""
    fig, ax = plt.subplots(figsize=(8, 5))
    returns_pct = pnl[pnl != 0] * 100

    ax.hist(returns_pct, bins=80, color=COLORS["blue"], alpha=0.7,
            edgecolor="none")
    ax.axvline(returns_pct.mean(), color=COLORS["orange"], linewidth=2,
               linestyle="--", label=f"Mean: {returns_pct.mean():.3f}%")
    ax.axvline(0, color=COLORS["gray"], linewidth=1)
    ax.set_xlabel("Hourly Return (%)")
    ax.set_ylabel("Frequency")
    ax.set_title("Return Distribution (Active Hours)", fontsize=13,
                 fontweight="bold")
    ax.legend(framealpha=0.3)
    ax.grid(True, alpha=0.3, axis="y")

    plt.savefig(os.path.join(output_dir, "return_distribution.png"),
                dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {output_dir}/return_distribution.png")


def main():
    parser = argparse.ArgumentParser(description="Visualize backtest results")
    parser.add_argument("--input", default="results",
                        help="Results directory (default: results/)")
    parser.add_argument("--output", default="docs",
                        help="Output directory for images (default: docs/)")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    print("Loading backtest results...")
    cum_pnl, pnl, positions, metrics = load_results(args.input)

    print(f"Period: {cum_pnl.index[0].strftime('%Y-%m-%d')} → "
          f"{cum_pnl.index[-1].strftime('%Y-%m-%d')}")
    print(f"Return: {metrics['total_return']*100:+.1f}% | "
          f"Sharpe: {metrics['sharpe_ratio']:.2f}")

    print("\nGenerating charts...")
    plot_main_dashboard(cum_pnl, pnl, positions, metrics, args.output)
    plot_monthly_returns(pnl, args.output)
    plot_return_distribution(pnl, args.output)

    print(f"\nAll charts saved to {args.output}/")
    print("These images are ready for README.md on GitHub.")


if __name__ == "__main__":
    main()
