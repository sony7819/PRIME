# volume_alt_long

Adaptive walk-forward crypto trading strategy with regime detection, Bayesian gating, and multi-asset portfolio diversification.

## Backtest Performance

![Dashboard](docs/backtest_dashboard.png)

| Metric | Value |
|---|---|
| **Period** | 30 days |
| **Total Return** | +83.38% |
| **Sharpe Ratio** | 6.19 |
| **Max Drawdown** | -20.13% |
| **Win Rate** | 53.9% |
| **Trades** | 172 |

![Weekly Returns](docs/weekly_returns.png)
![Return Distribution](docs/return_distribution.png)

## Strategy Overview

```
782 strategy variants × 50+ symbols
→ Expanding-window Sharpe ranking (no lookahead)
→ Top 10% filtered by adaptive momentum
→ SR-weighted vote → LONG / SHORT / CASH signal
→ Top-5 portfolio (19% each, 5% cash reserve)
→ Regime gate (RISK_OFF blocks LONG baskets)
→ Bayesian gate (min 55% win rate to trade)
```

### Signal Types

| Type | Input | Description |
|---|---|---|
| `vol_ratio` | Volume | Current volume / rolling mean |
| `vol_momentum` | Volume | Rate of change in rolling volume |
| `rsi` | Price | Relative Strength Index |
| `price_momentum` | Price | N-period return |
| `taker_buy_ratio` | Price+Vol | Taker buy proportion |
| `obv_ratio` | Price+Vol | Fast OBV SMA / Slow OBV SMA |
| `btc_dom_change` | External | Inverse BTC dominance change |

### Regime Detection

Composite score from 4 features:
- BTC 24h return (momentum)
- BTC 7d return (trend)
- BTC 72h realized volatility
- Market breadth (% of alts with positive 24h return)

Expanding percentile rank → 3 regimes:
- **RISK_OFF**: SR threshold ×1.5, LONG baskets blocked
- **NEUTRAL**: SR threshold ×1.15
- **RISK_ON**: SR threshold ×0.8

### Bayesian Gate

Beta-Binomial model tracking posterior win probability. Trade only when:
- `P(win) ≥ 55%` **OR** `E[net PnL] > 0`

Prevents overtrading during strategy degradation.

## Architecture

```
volume_alt_long/
├── main.py              # Entry point: backtest runner
├── visualize.py         # Chart generation for results
├── config.py            # All hyperparameters
├── backtest/
│   └── engine.py        # Walk-forward engine, Bayesian gate
├── data/
│   ├── collector.py     # Binance OHLCV fetcher (rate-limited)
│   └── cache.py         # Local parquet cache
├── strategy/
│   ├── generator.py     # Strategy variant enumeration
│   ├── signals.py       # 7 signal computation functions
│   ├── selector.py      # SR-weighted strategy voting
│   └── regime.py        # BTC regime classifier
└── utils/
    └── logger.py        # Logging setup
```

## Quick Start

### 1. Install

```bash
git clone https://github.com/YOUR_USERNAME/volume_alt_long.git
cd volume_alt_long
pip install -r requirements.txt
```

### 2. Configure API Key

A **read-only** Binance API key is sufficient (no trading permissions needed).

```bash
cp .env.example .env
# Edit .env with your Binance API key
```

### 3. Run Backtest

```bash
# 30-day backtest, 4-hour rebalance (recommended)
python main.py backtest --fast --days 30 --rebalance 4

# Results saved to results/
```

### 4. Generate Charts

```bash
python visualize.py
# Charts saved to docs/
```

## Key Design Decisions

### No Lookahead Bias

Every signal is shifted by 1 period (`signal[t] = raw_signal[t-1]`). Expanding SR uses `sr[t-2]` to ensure only finalized candles inform decisions. Regime lookup uses `regime[t-1]`. All verified by timing diagram analysis.

### Adaptive Momentum Filter

Strategies must show improving or stable performance:
```
SR_recent(80h) / SR_past >= 1.0
```
Rejects ~25% of candidates that are deteriorating.

### Portfolio Diversification

5 concurrent positions (19% each) instead of single-asset concentration:
- Natural hedging when holding mixed LONG + SHORT
- Reduces MDD by ~√5 factor vs single position
- 5% cash reserve as buffer

### Walk-Forward (No In-Sample Optimization)

No parameters are optimized on the test period. The expanding window grows from warmup to end — each decision uses only past data.

## Configuration

All parameters are in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `PORTFOLIO_TOP_N` | 5 | Assets per portfolio |
| `PORTFOLIO_WEIGHT` | 0.19 | Weight per asset |
| `REBALANCE_INTERVAL_HOURS` | 4 | Rebalance frequency |
| `N_REGIMES` | 3 | Regime count |
| `BAYES_MIN_WIN_RATE` | 0.55 | Bayesian gate threshold |
| `TOP_PERCENTILE` | 0.10 | Top % strategies for voting |
| `BACKTEST_DAYS` | 365 | Default backtest period |

## Disclaimer

This is a research project for educational purposes. Past backtest performance does not guarantee future results. Cryptocurrency trading involves substantial risk of loss. Do not trade with funds you cannot afford to lose.

## License

MIT
