"""
volume_alt_long - Walk-Forward Backtest
=========================================
Adaptive crypto trading strategy with regime detection,
Bayesian gating, and portfolio diversification.

Usage:
    python main.py backtest                     # Default 30-day backtest
    python main.py backtest --days 60           # Custom period
    python main.py backtest --fast              # Skip 1m timeframe (5x faster)
    python main.py backtest --rebalance 4       # 4-hour rebalance interval

Environment:
    BINANCE_API_KEY     - Binance API key (read-only is sufficient)
    BINANCE_API_SECRET  - Binance API secret
"""

import sys
import os
import logging
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from utils.logger import setup_logger
from data.collector import BinanceDataCollector
from strategy.generator import StrategyGenerator
from strategy.signals import SignalCalculator
from strategy.selector import StrategySelector
from backtest.engine import BacktestEngine, WalkForwardBacktester, BayesianGate
from strategy.regime import RegimeDetector

logger = setup_logger()


class VolumeAltLongBacktester:
    """
    Walk-forward backtest engine for the volume_alt_long strategy.

    Pipeline:
      1. Fetch OHLCV data from Binance (public API, no trading permissions needed)
      2. Generate 600+ strategy variants (7 signal types × multiple params)
      3. Walk-forward: expanding-window SR ranking → top-5 portfolio
      4. Regime detection (BTC momentum + volatility + market breadth)
      5. Bayesian gate (win-rate filter to avoid overtrading)
      6. Output: cumulative PnL, Sharpe, drawdown, position log
    """

    def __init__(self):
        self.collector = BinanceDataCollector()
        self.generator = StrategyGenerator()
        self.bt_engine = BacktestEngine()
        self.selector = StrategySelector()
        self._universe = None
        self._strategies = None
        self._latest_data = {}

    def run_backtest(self):
        """Run walk-forward backtest and return result object."""
        logger.info("Preparing walk-forward backtest...")

        universe = self._get_universe()
        strategies = self._get_strategies()

        logger.info(f"Fetching data for {len(universe)} symbols...")
        all_data = self.collector.fetch_all_ohlcv(universe, self._get_timeframes())
        btc_dom = self.collector.fetch_btc_dominance()
        funding_rates = self.collector.fetch_funding_rates(universe)

        rb = config.REBALANCE_INTERVAL_HOURS
        aw = 20 * rb

        print("\n" + "=" * 80)
        print("WALK-FORWARD BACKTEST - volume_alt_long (ADAPTIVE)")
        print(f"Data period:    last {config.BACKTEST_DAYS} days")
        print(f"Universe:       {len(universe)} symbols")
        print(f"Strategy pool:  {len(strategies)} speculative")
        print(f"Rebalance:      every {rb}h (UTC 00:00 aligned)")
        warmup = max(rb, 10)
        print(f"Warmup:         {warmup}h")
        print(f"Adaptive:       SR_recent({aw}h) / SR_past >= 1.0")
        print(f"Positions:      Top-{config.PORTFOLIO_TOP_N} portfolio "
              f"({config.PORTFOLIO_WEIGHT:.0%} each, "
              f"{config.PORTFOLIO_RESERVE:.0%} reserve) / BASKET / CASH")
        print(f"Regime:         {config.N_REGIMES} states "
              f"(RISK_OFF blocks LONG baskets)")
        print("=" * 80)

        wf = WalkForwardBacktester(
            top_percentile=config.TOP_PERCENTILE,
            top_k=config.TOP_K,
            taker_fee=config.TAKER_FEE_RATE,
            rebalance_hours=rb,
        )

        logger.info("Fetching BTCUSDT 1h for regime detection...")
        btc_ohlcv = self.collector.fetch_ohlcv(
            "BTCUSDT", "1h", config.BACKTEST_DAYS
        )
        logger.info(f"  BTC data: {len(btc_ohlcv)} hours")

        result = wf.run(strategies, all_data, btc_dom, funding_rates, btc_ohlcv)
        self._print_summary(result)
        return result

    def _print_summary(self, result):
        print("\n" + "=" * 80)
        print("RESULTS SUMMARY")
        print("=" * 80)
        for k, v in result.to_dict().items():
            print(f"  {k:20s}: {v}")

        if len(result.positions) > 0:
            pos = result.positions
            total_records = len(pos)
            hourly = pos.drop_duplicates(subset=["timestamp"], keep="first")
            n_hours = len(hourly)

            n_long = (pos["signal"] == 1).sum()
            n_short = (pos["signal"] == -1).sum()
            n_cash = (pos["signal"] == 0).sum()

            print(f"\n  Position slots:")
            print(f"    LONG:   {n_long:5d} ({n_long/total_records*100:.1f}%)")
            print(f"    SHORT:  {n_short:5d} ({n_short/total_records*100:.1f}%)")
            print(f"    CASH:   {n_cash:5d} ({n_cash/total_records*100:.1f}%)")

            if "type" in pos.columns:
                n_strat = (hourly["type"] == "strategy").sum()
                n_bvol = (hourly["type"] == "basket_vol").sum()
                n_bbkt = (hourly["type"] == "bayes_basket").sum()
                n_bcash = (hourly["type"] == "bayes_cash").sum()
                n_rcash = (hourly["type"] == "regime_cash").sum()
                print(f"\n  Decision breakdown ({n_hours} hours):")
                print(f"    Strategy portfolio:   {n_strat} ({n_strat/n_hours*100:.1f}%)")
                print(f"    Basket fallback:      {n_bvol + n_bbkt}")
                print(f"    Bayes -> cash:        {n_bcash}")
                print(f"    Regime -> cash:       {n_rcash}")

            active = pos[pos["signal"] != 0]
            if len(active) > 0:
                print(f"\n  Unique symbols traded: {active['symbol'].nunique()}")

                for label, sig_val in [("LONG", 1), ("SHORT", -1)]:
                    syms = pos.loc[pos["signal"] == sig_val, "symbol"] \
                              .value_counts().head(10)
                    if len(syms) > 0:
                        print(f"\n  Top {label} symbols:")
                        for sym, cnt in syms.items():
                            print(f"    {sym:20s}: {cnt:4d} hours")

        print("=" * 80)

    def _get_timeframes(self):
        if config.USE_FAST_TIMEFRAMES:
            return config.TIMEFRAMES_FAST
        return config.TIMEFRAMES

    def _get_universe(self):
        if self._universe is None:
            self._universe = self.collector.get_futures_universe()
        return self._universe

    def _get_strategies(self):
        if self._strategies is None:
            self._strategies = self.generator.generate_all(
                self._get_timeframes()
            )
        return self._strategies


def main():
    parser = argparse.ArgumentParser(
        description="volume_alt_long - Walk-Forward Crypto Backtest"
    )
    parser.add_argument(
        "mode", choices=["backtest"], default="backtest", nargs="?",
        help="Run mode (backtest only)",
    )
    parser.add_argument("--fast", action="store_true",
                        help="Skip 1m timeframe (~5x faster)")
    parser.add_argument("--days", type=int, default=None,
                        help=f"Backtest period in days (default: {config.BACKTEST_DAYS})")
    parser.add_argument("--rebalance", type=int, default=None,
                        choices=config.REBALANCE_VALID_INTERVALS,
                        help=f"Rebalance interval in hours (default: {config.REBALANCE_INTERVAL_HOURS})")

    args = parser.parse_args()

    if args.days:
        config.BACKTEST_DAYS = args.days
        logger.info(f"Backtest period: {args.days} days")

    if args.rebalance:
        config.REBALANCE_INTERVAL_HOURS = args.rebalance
        logger.info(f"Rebalance interval: {args.rebalance}h")

    if args.fast:
        config.USE_FAST_TIMEFRAMES = True
        logger.info("Fast mode: skipping 1m timeframe")

    bot = VolumeAltLongBacktester()
    result = bot.run_backtest()

    # Save result for visualization
    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)

    result.pnl_series.to_csv(os.path.join(output_dir, "pnl_series.csv"))
    result.cum_pnl.to_csv(os.path.join(output_dir, "cum_pnl.csv"))
    result.positions.to_csv(os.path.join(output_dir, "positions.csv"), index=False)

    import json
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(result.to_dict(), f, indent=2, default=str)

    print(f"\nResults saved to {output_dir}/")
    print("Run 'python visualize.py' to generate charts.")


if __name__ == "__main__":
    main()
