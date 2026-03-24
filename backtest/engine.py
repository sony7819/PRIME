"""
Backtest Engine (Look-Ahead Bias Free)
========================================
Walk-forward with LONG/SHORT/CASH, adaptive momentum filter.

WARMUP = h (rebalance horizon) instead of 168h.

ADAPTIVE FILTER:
  For each strategy at rebalance time t:
    recent_window = 20 * h
    SR_recent = sharpe(pnl[t - 20h : t])
    SR_past   = sharpe(pnl[0 : t - 20h])
    PASS if SR_recent / SR_past >= 1.0  (improving or stable)
    FAIL otherwise (deteriorating)
  Only strategies passing adaptive filter enter top-k selection.

UNIFIED PnL:
  pnl[t] = signal[t] x (forward_return[t] - funding_rate[t] / 8)
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from strategy.generator import StrategyDef
from strategy.signals import SignalCalculator
from strategy.regime import RegimeDetector
import config

logger = logging.getLogger(__name__)

# Adaptive filter: recent window = 20 x rebalance_hours
ADAPTIVE_RECENT_MULTIPLIER = 20
ADAPTIVE_MIN_RATIO = 1.0


@dataclass
class BacktestResult:
    strategy_name: str
    symbol: str
    sharpe_ratio: float
    total_return: float
    win_rate: float
    n_trades: int
    max_drawdown: float
    pnl_series: pd.Series = field(repr=False, default_factory=pd.Series)

    def to_dict(self) -> dict:
        return {
            "strategy_name": self.strategy_name,
            "symbol": self.symbol,
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "total_return": round(self.total_return, 6),
            "win_rate": round(self.win_rate, 4),
            "n_trades": self.n_trades,
            "max_drawdown": round(self.max_drawdown, 4),
        }


@dataclass
class WalkForwardResult:
    pnl_series: pd.Series
    cum_pnl: pd.Series
    positions: pd.DataFrame
    sharpe_ratio: float
    total_return: float
    win_rate: float
    n_trades: int
    max_drawdown: float

    def to_dict(self) -> dict:
        return {
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "total_return": round(self.total_return, 6),
            "win_rate": round(self.win_rate, 4),
            "n_trades": self.n_trades,
            "max_drawdown": round(self.max_drawdown, 4),
            "n_periods": len(self.pnl_series),
        }


class BacktestEngine:
    """Core computations: shifted signals, unified PnL, SR."""

    def __init__(
        self,
        taker_fee: float = config.TAKER_FEE_RATE,
        funding_rate_8h: float = config.DEFAULT_FUNDING_RATE_8H,
    ):
        self.taker_fee = taker_fee
        self.funding_rate_8h = funding_rate_8h
        self.signal_calc = SignalCalculator()

    def compute_signals_no_lookahead(
        self,
        strategy: StrategyDef,
        ohlcv_by_tf: Dict[str, pd.DataFrame],
        btc_dom: Optional[pd.DataFrame] = None,
        funding_rates: Optional[pd.DataFrame] = None,
    ) -> Optional[pd.Series]:
        """signal_live[t] = raw_signal[t-1]. Returns {-1, 0, 1}."""
        tf = strategy.timeframe
        if tf not in ohlcv_by_tf:
            return None

        ohlcv_strat = ohlcv_by_tf[tf]
        if len(ohlcv_strat) < 20:
            return None

        raw_signals = self.signal_calc.compute(
            strategy, ohlcv_strat, btc_dom, funding_rates
        )

        shifted = raw_signals.shift(1).fillna(0).astype(int)

        if tf != "1h":
            if "1h" not in ohlcv_by_tf:
                return None
            hourly_index = ohlcv_by_tf["1h"].index
            shifted = shifted.reindex(hourly_index, method="ffill").fillna(0).astype(int)

        return shifted

    def compute_strategy_pnl_series(
        self,
        signals: pd.Series,
        hourly_close: pd.Series,
        funding_rates: Optional[pd.DataFrame] = None,
    ) -> pd.Series:
        """pnl[t] = signal[t] x (forward_return[t] - funding/8) - tc"""
        close = hourly_close.astype(float)
        forward_returns = close.pct_change().shift(-1)

        if funding_rates is not None and len(funding_rates) > 0:
            fr = funding_rates["fundingRate"].reindex(close.index, method="ffill")
            funding_per_hour = fr / 8.0
        else:
            funding_per_hour = pd.Series(self.funding_rate_8h / 8.0, index=close.index)

        position_changes = signals.diff().abs().fillna(0)
        tc = position_changes * self.taker_fee

        strat_returns = signals * (forward_returns - funding_per_hour) - tc
        strat_returns = strat_returns.iloc[:-1].dropna()
        return strat_returns

    def compute_expanding_sr(self, pnl_series: pd.Series, min_periods: int = 20) -> pd.Series:
        """Expanding window Sharpe ratio."""
        ann_factor = np.sqrt(24 * 365)
        expanding_mean = pnl_series.expanding(min_periods=min_periods).mean()
        expanding_std = pnl_series.expanding(min_periods=min_periods).std()
        sr = (expanding_mean / expanding_std.replace(0, np.nan)) * ann_factor
        return sr.fillna(0.0)

    @staticmethod
    def compute_sharpe(returns: pd.Series) -> float:
        if len(returns) < 5:
            return 0.0
        std = returns.std()
        if std == 0 or np.isnan(std):
            return 0.0
        return (returns.mean() / std) * np.sqrt(24 * 365)

    @staticmethod
    def slice_sharpe(pnl: pd.Series, start_idx: int, end_idx: int) -> float:
        """Compute Sharpe on a slice of PnL. Returns 0 if insufficient data."""
        if end_idx <= start_idx:
            return 0.0
        slc = pnl.iloc[start_idx:end_idx]
        if len(slc) < 5:
            return 0.0
        std = slc.std()
        if std == 0 or np.isnan(std):
            return 0.0
        return (slc.mean() / std) * np.sqrt(24 * 365)

    @staticmethod
    def max_drawdown(cum_pnl: pd.Series) -> float:
        wealth = 1 + cum_pnl
        peak = wealth.cummax()
        dd = (wealth - peak) / peak
        return dd.min() if len(dd) > 0 else 0.0



# ================================================================
# Bayesian Gate - reduces overtrading
# ================================================================
class BayesianGate:
    """
    Bayesian trade filter using Beta-Binomial model.

    Tracks posterior win probability via Beta(alpha, beta).
    Tracks average win/loss magnitudes via EMA.

    Gate PASSES (trade allowed) when EITHER:
      1) posterior_win_rate >= min_win_rate (default 55%)
      2) expected_net_pnl > 0 (risk-reward beats round-trip cost)

    Gate FAILS -> redirect to funding arbitrage.
    Gate is dormant (always passes) until min_obs outcomes.
    """

    def __init__(
        self,
        alpha0=config.BAYES_ALPHA0,
        beta0=config.BAYES_BETA0,
        min_win_rate=config.BAYES_MIN_WIN_RATE,
        ema_decay=config.BAYES_EMA_DECAY,
        min_obs=config.BAYES_MIN_OBS,
        taker_fee=config.TAKER_FEE_RATE,
    ):
        self.alpha = alpha0
        self.beta = beta0
        self.min_win_rate = min_win_rate
        self.ema_decay = ema_decay
        self.min_obs = min_obs
        self.round_trip_cost = 2 * taker_fee

        self.avg_win = 0.0
        self.avg_loss = 0.0
        self.n_obs = 0
        self.n_pass = 0
        self.n_fail = 0

    @property
    def win_rate(self):
        return self.alpha / (self.alpha + self.beta)

    @property
    def expected_net(self):
        wr = self.win_rate
        return wr * self.avg_win - (1 - wr) * self.avg_loss - self.round_trip_cost

    def check(self):
        if self.n_obs < self.min_obs:
            self.n_pass += 1
            return True
        if self.win_rate >= self.min_win_rate:
            self.n_pass += 1
            return True
        if self.expected_net > 0:
            self.n_pass += 1
            return True
        self.n_fail += 1
        return False

    def update(self, pnl):
        self.n_obs += 1
        if pnl > 0:
            self.alpha += 1
            if self.avg_win == 0:
                self.avg_win = pnl
            else:
                self.avg_win = (1 - self.ema_decay) * self.avg_win + self.ema_decay * pnl
        else:
            self.beta += 1
            loss_abs = abs(pnl) if pnl != 0 else 0.0001
            if self.avg_loss == 0:
                self.avg_loss = loss_abs
            else:
                self.avg_loss = (1 - self.ema_decay) * self.avg_loss + self.ema_decay * loss_abs

    def summary(self):
        return (
            f"Bayes: wr={self.win_rate:.1%} "
            f"E[net]={self.expected_net*100:+.4f}% "
            f"avg_w={self.avg_win*100:.4f}% avg_l={self.avg_loss*100:.4f}% "
            f"obs={self.n_obs} pass={self.n_pass} fail={self.n_fail}"
        )


# ================================================================
# Walk-Forward Backtester
# ================================================================
class WalkForwardBacktester:
    """
    Walk-forward with adaptive momentum filter.

    Warmup = h (rebalance_hours).
    Adaptive: SR_recent / SR_past >= 1.0 required.
    """

    SIGNAL_THRESHOLD = 0.3

    def __init__(
        self,
        top_percentile: float = config.TOP_PERCENTILE,
        top_k: int = config.TOP_K,
        taker_fee: float = config.TAKER_FEE_RATE,
        rebalance_hours: int = config.REBALANCE_INTERVAL_HOURS,
    ):
        self.top_percentile = top_percentile
        self.top_k = top_k
        self.taker_fee = taker_fee
        self.rebalance_hours = rebalance_hours
        self.engine = BacktestEngine(taker_fee=taker_fee)
        # Adaptive: recent window = 20 * h
        self.adaptive_window = ADAPTIVE_RECENT_MULTIPLIER * rebalance_hours
        # min_periods: expanding SR needs this many PnL points before valid
        self.min_periods = max(rebalance_hours, 10)
        # warmup = min_periods (trading before SR is valid is pointless)
        self.warmup_hours = self.min_periods

    def run(
        self,
        strategies: List[StrategyDef],
        all_data: Dict[str, Dict[str, pd.DataFrame]],
        btc_dom: Optional[pd.DataFrame] = None,
        funding_rates: Optional[Dict[str, pd.DataFrame]] = None,
        btc_ohlcv: Optional[pd.DataFrame] = None,
    ) -> WalkForwardResult:
        rb = self.rebalance_hours
        aw = self.adaptive_window

        logger.info("=" * 60)
        logger.info("WALK-FORWARD BACKTEST (ADAPTIVE)")
        logger.info("=" * 60)

        logger.info(f"  Strategies:       {len(strategies)} speculative")
        logger.info(f"  Rebalance:        every {rb}h (UTC 00:00 aligned)")
        logger.info(f"  Warmup:           {self.warmup_hours}h (= rebalance horizon)")
        logger.info(f"  Adaptive window:  {aw}h (= 20 x {rb}h)")
        logger.info(f"  Adaptive filter:  SR_recent/SR_past >= {ADAPTIVE_MIN_RATIO}")

        # ---------------------------------------------------------
        # Phase 1: Pre-compute signals, PnL, expanding SRs
        # ---------------------------------------------------------
        logger.info("Phase 1: Pre-computing signals, PnL series & expanding SRs...")

        all_hourly_indices = []
        for symbol, tf_data in all_data.items():
            if "1h" in tf_data and len(tf_data["1h"]) > 0:
                all_hourly_indices.append(tf_data["1h"].index)

        if not all_hourly_indices:
            raise ValueError("No 1h data available")

        common_index = all_hourly_indices[0]
        for idx in all_hourly_indices[1:]:
            common_index = common_index.union(idx)
        common_index = common_index.sort_values()

        min_data = self.warmup_hours + 10
        if len(common_index) < min_data:
            raise ValueError(f"Insufficient data: {len(common_index)}h < {min_data}h")

        symbols = [s for s in all_data if "1h" in all_data[s] and len(all_data[s]["1h"]) > 20]

        # Store: signals, raw PnL, expanding SR
        signals_matrix: Dict[str, Dict[str, pd.Series]] = {}
        pnl_matrix: Dict[str, Dict[str, pd.Series]] = {}
        expanding_sr_matrix: Dict[str, Dict[str, pd.Series]] = {}

        min_periods = self.min_periods

        for sym_idx, symbol in enumerate(symbols):
            tf_data = all_data[symbol]
            hourly_close = tf_data["1h"]["close"].astype(float)
            fr = funding_rates.get(symbol) if funding_rates else None

            signals_matrix[symbol] = {}
            pnl_matrix[symbol] = {}
            expanding_sr_matrix[symbol] = {}

            for strat in strategies:
                sig = self.engine.compute_signals_no_lookahead(
                    strat, tf_data, btc_dom, fr
                )
                if sig is None or len(sig) < 20:
                    continue

                sig = sig.reindex(common_index).fillna(0).astype(int)

                pnl = self.engine.compute_strategy_pnl_series(
                    sig, hourly_close.reindex(common_index, method="ffill"), fr
                )
                if len(pnl) < min_periods:
                    continue

                exp_sr = self.engine.compute_expanding_sr(pnl, min_periods=min_periods)

                signals_matrix[symbol][strat.name] = sig
                pnl_matrix[symbol][strat.name] = pnl
                expanding_sr_matrix[symbol][strat.name] = exp_sr

            if (sym_idx + 1) % 20 == 0 or sym_idx == 0:
                logger.info(
                    f"  [{sym_idx+1}/{len(symbols)}] {symbol}: "
                    f"{len(signals_matrix.get(symbol, {}))} valid strategies"
                )

        active_symbols = [s for s in symbols if len(signals_matrix.get(s, {})) >= 5]
        logger.info(
            f"Phase 1 complete: {len(active_symbols)} active symbols, "
            f"{np.mean([len(signals_matrix[s]) for s in active_symbols]):.0f} "
            f"strategies/symbol avg"
        )

        # ---------------------------------------------------------
        # Phase 1.5: Regime detection
        # ---------------------------------------------------------
        regime_detector = RegimeDetector()
        if btc_ohlcv is not None and len(btc_ohlcv) > 0:
            regime_series = regime_detector.classify_series(
                btc_ohlcv, all_data, common_index
            )
        else:
            # Fallback: all NEUTRAL
            logger.warning("No BTC OHLCV for regime - defaulting to NEUTRAL")
            regime_series = pd.Series(
                config.N_REGIMES // 2, index=common_index, dtype=int
            )

        # Pre-compute per-regime expanding SR for all strategies
        logger.info("Computing per-regime expanding SRs...")
        regime_sr_matrix = {}  # regime_sr_matrix[symbol][strat_name][regime] = SR at t
        sr_mult = config.REGIME_SR_MULTIPLIER
        # Shift regime by 1: at time t, only regime[t-1] is known
        shifted_regime = regime_series.shift(1)
        for symbol in active_symbols:
            regime_sr_matrix[symbol] = {}
            for sname, pnl in pnl_matrix[symbol].items():
                regime_sr_matrix[symbol][sname] = {}
                for r in range(config.N_REGIMES):
                    mask = shifted_regime.reindex(pnl.index, fill_value=-1) == r
                    masked_pnl = pnl.where(mask, other=np.nan).dropna()
                    if len(masked_pnl) >= self.min_periods:
                        rsr = self.engine.compute_expanding_sr(
                            masked_pnl, min_periods=self.min_periods
                        )
                        regime_sr_matrix[symbol][sname][r] = rsr
        logger.info("  Per-regime SRs computed")

        # ---------------------------------------------------------
        # Phase 2: Walk-forward simulation
        # ---------------------------------------------------------
        trading_start = self.warmup_hours
        oos_len = len(common_index) - trading_start - 1
        logger.info(
            f"Phase 2: Walk-forward (warmup={self.warmup_hours}h, OOS={oos_len}h)..."
        )

        portfolio_returns = []
        positions_log = []
        prev_symbol = None
        prev_signal = 0

        held_symbol = None
        held_signal = 0
        held_type = "cash"
        held_basket = None  # list of symbols when type is basket_*

        # Dual basket tracking (always compute, even when not selected)
        MAJOR = config.MAJOR_SYMBOLS
        BSIZE = config.BASKET_SIZE
        basket_vol_rets = []   # basket A: top volume
        basket_chg_rets = []   # basket B: top volume change rate
        basket_prof_rets = []  # basket C: top (vol_chg * price_return)

        n_adaptive_filtered = 0
        n_adaptive_total = 0

        # Bayesian gate
        bayes_gate = BayesianGate(taker_fee=self.taker_fee)

        # Regime tracking
        regime_counts = {r: 0 for r in range(config.N_REGIMES)}
        current_regime = config.N_REGIMES // 2  # start neutral

        # Portfolio tracking
        prev_portfolio = []
        held_portfolio = []  # [(symbol, signal, weight)]

        for t_pos in range(trading_start, len(common_index) - 1):
            t = common_index[t_pos]
            t_next = common_index[t_pos + 1]

            is_rebalance = (t.hour % rb == 0) and (t.minute == 0)

            if is_rebalance:
                # sr_lookup = t-2: pnl[t-2] uses close[t-1] which IS finalized at time t
                # (t-1 would use pnl[t-1] which needs close[t] = NOT finalized)
                sr_lookup = common_index[max(0, t_pos - 2)]

                # ---- Detect regime FIRST (before scoring) ----
                # Use t-1 regime: at time t, close[t] hasn't finalized yet
                regime_lookup = common_index[t_pos - 1]
                current_regime = int(regime_series.loc[regime_lookup]) if regime_lookup in regime_series.index else (config.N_REGIMES // 2)
                regime_counts[current_regime] = regime_counts.get(current_regime, 0) + 1
                r_name = regime_detector.regime_name(current_regime)

                crypto_scores = {}
                crypto_signals = {}
                crypto_max_sr = {}

                for symbol in active_symbols:
                    sym_srs = expanding_sr_matrix[symbol]
                    sym_sigs = signals_matrix[symbol]
                    sym_pnl = pnl_matrix[symbol]

                    strat_sr_at_t = {}
                    strat_sig_at_t = {}

                    for sname in sym_srs:
                        # --- Expanding SR for ranking ---
                        sr_series = sym_srs[sname]
                        if sr_lookup in sr_series.index:
                            sr_val = sr_series.loc[sr_lookup]
                        elif sr_lookup >= sr_series.index.min():
                            sr_val = sr_series.asof(sr_lookup)
                        else:
                            continue

                        if not np.isfinite(sr_val):
                            continue

                        # --- Adaptive momentum filter ---
                        pnl_s = sym_pnl[sname]
                        # Find index position of sr_lookup in PnL
                        pnl_idx = pnl_s.index.searchsorted(sr_lookup)
                        if pnl_idx < aw:
                            # Not enough data for adaptive split ->
                            # pass filter (allow early strategies)
                            pass
                        else:
                            n_adaptive_total += 1
                            sr_recent = self.engine.slice_sharpe(
                                pnl_s, pnl_idx - aw, pnl_idx
                            )
                            sr_past = self.engine.slice_sharpe(
                                pnl_s, 0, pnl_idx - aw
                            )

                            # Adaptive gate: improving or stable
                            if sr_past > 0 and sr_recent / sr_past < ADAPTIVE_MIN_RATIO:
                                n_adaptive_filtered += 1
                                continue  # REJECT: deteriorating strategy
                            # If sr_past <= 0 and sr_recent > 0: pass (improving)
                            # If sr_past <= 0 and sr_recent <= 0: pass (allow, SR gate handles)

                        strat_sr_at_t[sname] = sr_val
                        sig_s = sym_sigs[sname]
                        strat_sig_at_t[sname] = int(sig_s.loc[t]) if t in sig_s.index else 0

                    if len(strat_sr_at_t) < 3:
                        continue

                    # Sort -> top 10% -> top-k
                    sorted_by_sr = sorted(strat_sr_at_t.items(), key=lambda x: x[1], reverse=True)
                    n_top = max(1, int(len(sorted_by_sr) * self.top_percentile))
                    top_pool = sorted_by_sr[:n_top]
                    top_k = top_pool[:min(self.top_k, len(top_pool))]

                    # SR-weighted vote
                    w_signal = 0.0
                    w_total = 0.0
                    for sname, sr in top_k:
                        w = max(sr, 0.001)
                        w_signal += w * strat_sig_at_t.get(sname, 0)
                        w_total += w

                    vote = w_signal / w_total if w_total > 0 else 0

                    if vote > self.SIGNAL_THRESHOLD:
                        signal = 1
                    elif vote < -self.SIGNAL_THRESHOLD:
                        signal = -1
                    else:
                        signal = 0

                    # Use regime-specific SR if available
                    regime_top_k = []
                    for sname, sr in top_k:
                        r_srs = regime_sr_matrix[symbol].get(sname, {}).get(current_regime)
                        if r_srs is not None and sr_lookup in r_srs.index:
                            r_sr = r_srs.loc[sr_lookup]
                        elif r_srs is not None and sr_lookup >= r_srs.index.min():
                            r_sr = r_srs.asof(sr_lookup)
                        else:
                            r_sr = sr  # fallback to overall SR
                        regime_top_k.append((sname, r_sr if np.isfinite(r_sr) else sr))

                    mean_sr = np.mean([sr for _, sr in regime_top_k])
                    max_sr = max(sr for _, sr in regime_top_k)
                    crypto_scores[symbol] = mean_sr
                    crypto_signals[symbol] = signal
                    crypto_max_sr[symbol] = max_sr

                # ---- Selection: single vs basket vs CASH ----
                # SR threshold adjusts by regime (RISK_OFF = higher bar)
                sr_mult_val = config.REGIME_SR_MULTIPLIER.get(current_regime, 1.0)
                MIN_SR_QUALITY = 1.0 * sr_mult_val

                # A) Top-N portfolio: all quality candidates sorted by score
                PORT_N = config.PORTFOLIO_TOP_N
                PORT_W = config.PORTFOLIO_WEIGHT
                quality_cands = {
                    s: sc for s, sc in crypto_scores.items()
                    if crypto_signals.get(s) != 0
                    and crypto_max_sr.get(s, 0) >= MIN_SR_QUALITY
                }
                # Sort by score descending, take top N
                sorted_cands = sorted(quality_cands.items(), key=lambda x: x[1], reverse=True)
                top_n = sorted_cands[:PORT_N]

                held_portfolio = []  # [(symbol, signal, weight)]
                for sym, sc in top_n:
                    held_portfolio.append((sym, crypto_signals[sym], PORT_W))

                # B) Compute basket members (non-major only)
                non_major = [s for s in active_symbols if s not in MAJOR]
                sym_vol_24h = {}
                sym_vol_chg = {}
                for s in non_major:
                    sd = all_data.get(s, {}).get("1h", pd.DataFrame())
                    if sd.empty:
                        continue
                    vq = sd["volume_quote"].astype(float)
                    if t not in vq.index:
                        continue
                    loc = vq.index.get_loc(t)
                    if loc < 47:
                        continue
                    v_now = vq.iloc[loc-23:loc+1].sum()
                    v_prev = vq.iloc[loc-47:loc-23].sum()
                    sym_vol_24h[s] = v_now
                    if v_prev > 0:
                        sym_vol_chg[s] = (v_now - v_prev) / v_prev

                bask_vol = sorted(sym_vol_24h, key=sym_vol_24h.get, reverse=True)[:BSIZE]
                bask_chg = sorted(sym_vol_chg, key=sym_vol_chg.get, reverse=True)[:BSIZE]

                # Profitability basket: vol_chg * price_return_24h
                sym_prof = {}
                for s in non_major:
                    if s not in sym_vol_chg:
                        continue
                    sd = all_data.get(s, {}).get("1h", pd.DataFrame())
                    if sd.empty:
                        continue
                    cs = sd["close"].astype(float)
                    if t not in cs.index:
                        continue
                    loc_c = cs.index.get_loc(t)
                    if loc_c < 24:
                        continue
                    ret_24h = cs.iloc[loc_c] / cs.iloc[loc_c - 24] - 1
                    score = sym_vol_chg[s] * ret_24h
                    if score > 0:  # both positive = strong momentum
                        sym_prof[s] = score
                bask_prof = sorted(sym_prof, key=sym_prof.get, reverse=True)[:BSIZE]

                def _basket_sr(ret_list):
                    if len(ret_list) < self.min_periods:
                        return -np.inf
                    s = pd.Series(ret_list)
                    # EWM: halflife=48h -> recent 2 days get ~50% of weight
                    ew = s.ewm(halflife=48, min_periods=self.min_periods)
                    ew_mean = ew.mean().iloc[-1]
                    ew_std = ew.std().iloc[-1]
                    if ew_std <= 0 or np.isnan(ew_std):
                        return 0.0
                    return (ew_mean / ew_std) * np.sqrt(24 * 365)

                sr_bvol = _basket_sr(basket_vol_rets)
                sr_bchg = _basket_sr(basket_chg_rets)
                sr_bprof = _basket_sr(basket_prof_rets)

                # C) Choose: portfolio > best basket > CASH
                if len(held_portfolio) > 0:
                    held_type = "strategy"
                    held_basket = None
                    held_symbol = ",".join(s for s, _, _ in held_portfolio)
                    held_signal = held_portfolio[0][1]  # dominant signal for log
                else:
                    # In RISK_OFF: block LONG baskets -> go CASH
                    if regime_detector.is_risk_off(current_regime):
                        held_symbol = None
                        held_signal = 0
                        held_type = "regime_cash"
                        held_basket = None
                        held_portfolio = []
                    else:
                        # Pick best basket by SR
                        bkt_options = []
                        if len(bask_vol) >= 3:
                            bkt_options.append(("BASKET_VOL", bask_vol, "basket_vol", sr_bvol))
                        if len(bask_chg) >= 3:
                            bkt_options.append(("BASKET_CHG", bask_chg, "basket_chg", sr_bchg))
                        if len(bask_prof) >= 3:
                            bkt_options.append(("BASKET_PROF", bask_prof, "basket_prof", sr_bprof))

                        good = [b for b in bkt_options if b[3] > 0]
                        if good:
                            best_bkt = max(good, key=lambda x: x[3])
                        elif bkt_options:
                            pref = {"basket_prof": 3, "basket_chg": 2, "basket_vol": 1}
                            best_bkt = max(bkt_options, key=lambda x: pref.get(x[2], 0))
                        else:
                            best_bkt = None

                        if best_bkt:
                            held_symbol = best_bkt[0]
                            held_basket = best_bkt[1]
                            held_type = best_bkt[2]
                            held_signal = 1
                            held_portfolio = []
                        else:
                            held_symbol = None
                            held_signal = 0
                            held_type = "cash"
                            held_basket = None
                            held_portfolio = []

            # ---- Bayesian Gate (strategy portfolio only) ----
            if is_rebalance and held_type == "strategy":
                if not bayes_gate.check():
                    # Gate blocked: try basket (only if not RISK_OFF), else CASH
                    if not regime_detector.is_risk_off(current_regime) and len(bask_vol) >= 3:
                        held_symbol = "BASKET_VOL"
                        held_basket = bask_vol
                        held_signal = 1
                        held_type = "bayes_basket"
                        held_portfolio = []
                    else:
                        held_symbol = None
                        held_signal = 0
                        held_type = "bayes_cash"
                        held_basket = None
                        held_portfolio = []

            # ---- Use held position ----
            best_symbol = held_symbol
            best_signal = held_signal

            # ---- Compute basket returns ALWAYS (for SR tracking) ----
            def _avg_fwd(members):
                """Equal-weight forward return of basket members."""
                rets = []
                for bs in members:
                    sd = all_data.get(bs, {}).get("1h", pd.DataFrame())
                    if sd.empty:
                        continue
                    cs = sd["close"].astype(float)
                    if t in cs.index and t_next in cs.index:
                        rets.append(cs.loc[t_next] / cs.loc[t] - 1)
                return np.mean(rets) if rets else None

            # Track basket returns (even when not selected, for SR estimation)
            non_major_now = [s for s in active_symbols if s not in MAJOR]
            sv24 = {}
            svc = {}
            for s in non_major_now:
                sd = all_data.get(s, {}).get("1h", pd.DataFrame())
                if sd.empty:
                    continue
                vq = sd["volume_quote"].astype(float)
                if t not in vq.index:
                    continue
                loc = vq.index.get_loc(t)
                if loc < 47:
                    continue
                sv24[s] = vq.iloc[loc-23:loc+1].sum()
                vp = vq.iloc[loc-47:loc-23].sum()
                if vp > 0:
                    svc[s] = (sv24[s] - vp) / vp

            cur_bvol = sorted(sv24, key=sv24.get, reverse=True)[:BSIZE]
            cur_bchg = sorted(svc, key=svc.get, reverse=True)[:BSIZE]

            # Profitability basket tracking
            svp = {}
            for s in non_major_now:
                if s not in svc:
                    continue
                sd = all_data.get(s, {}).get("1h", pd.DataFrame())
                if sd.empty:
                    continue
                cs = sd["close"].astype(float)
                if t in cs.index:
                    lc = cs.index.get_loc(t)
                    if lc >= 24:
                        r24 = cs.iloc[lc] / cs.iloc[lc - 24] - 1
                        sc_ = svc[s] * r24
                        if sc_ > 0:
                            svp[s] = sc_
            cur_bprof = sorted(svp, key=svp.get, reverse=True)[:BSIZE]

            r_bvol = _avg_fwd(cur_bvol) if len(cur_bvol) >= 3 else None
            r_bchg = _avg_fwd(cur_bchg) if len(cur_bchg) >= 3 else None
            r_bprof = _avg_fwd(cur_bprof) if len(cur_bprof) >= 3 else None
            if r_bvol is not None:
                basket_vol_rets.append(r_bvol)
            if r_bchg is not None:
                basket_chg_rets.append(r_bchg)
            if r_bprof is not None:
                basket_prof_rets.append(r_bprof)

            # ---- Portfolio return for [t, t+1) ----
            period_return = 0.0
            tc = 0.0

            # Determine if portfolio changed
            prev_port_set = set((s, sig) for s, sig, _ in prev_portfolio) if prev_portfolio else set()
            curr_port_set = set((s, sig) for s, sig, _ in held_portfolio) if held_portfolio else set()
            port_is_basket = best_symbol is not None and (
                best_symbol.startswith("BASKET") or held_type in ("bayes_basket",)
            )
            position_changed = (prev_port_set != curr_port_set) or (
                port_is_basket and (best_symbol != prev_symbol)
            )

            if position_changed and is_rebalance:
                # TC: count positions entering/exiting
                exiting = prev_port_set - curr_port_set
                entering = curr_port_set - prev_port_set
                n_tc = len(exiting) + len(entering)
                if port_is_basket and not prev_portfolio:
                    n_tc = max(n_tc, 1)
                if not port_is_basket and not held_portfolio and prev_portfolio:
                    n_tc = max(n_tc, 1)
                tc = n_tc * self.taker_fee * config.PORTFOLIO_WEIGHT

            if len(held_portfolio) > 0:
                # Strategy portfolio: weighted sum
                for sym, sig, wt in held_portfolio:
                    sym_data = all_data.get(sym, {}).get("1h", pd.DataFrame())
                    if sym_data.empty:
                        continue
                    close_s = sym_data["close"].astype(float)
                    if t in close_s.index and t_next in close_s.index:
                        fwd = close_s.loc[t_next] / close_s.loc[t] - 1
                        fr = funding_rates.get(sym) if funding_rates else None
                        if fr is not None and len(fr) > 0:
                            rate_s = fr["fundingRate"].astype(float)
                            rate_s = rate_s.reindex(close_s.index, method="ffill")
                            f_rate = rate_s.loc[t] if t in rate_s.index else self.engine.funding_rate_8h
                        else:
                            f_rate = self.engine.funding_rate_8h
                        period_return += wt * sig * (fwd - f_rate / 8.0)
            elif best_signal != 0 and best_symbol is not None and held_basket:
                # Basket position
                r = _avg_fwd(held_basket)
                if r is not None:
                    period_return = best_signal * r

            period_return -= tc

            # ---- Update Bayesian gate with observed outcome ----
            if (len(held_portfolio) > 0 or (best_signal != 0 and held_basket)) and period_return != 0:
                bayes_gate.update(period_return)

            portfolio_returns.append({"timestamp": t, "return": period_return})

            # Build per-symbol position records for stats
            if len(held_portfolio) > 0:
                for sym, sig, wt in held_portfolio:
                    positions_log.append({
                        "timestamp": t,
                        "symbol": sym,
                        "signal": sig,
                        "changed": position_changed and is_rebalance,
                        "is_rebalance": is_rebalance,
                        "type": held_type,
                        "n_assets": len(held_portfolio),
                    })
            else:
                positions_log.append({
                    "timestamp": t,
                    "symbol": best_symbol,
                    "signal": best_signal,
                    "changed": position_changed and is_rebalance,
                    "is_rebalance": is_rebalance,
                    "type": held_type,
                    "n_assets": 0,
                })

            prev_symbol = best_symbol
            prev_signal = best_signal
            prev_portfolio = held_portfolio if held_portfolio else []

            # ---- Log at each rebalance point ----
            if is_rebalance:
                cum = np.prod([1 + r["return"] for r in portfolio_returns]) - 1
                tag = ""
                if held_type == "basket_vol":
                    tag = "[BKT_VOL]"
                elif held_type == "basket_chg":
                    tag = "[BKT_CHG]"
                elif held_type == "basket_prof":
                    tag = "[BKT_PROF]"
                elif held_type == "bayes_basket":
                    tag = "[BAYES->BKT]"
                elif held_type == "bayes_cash":
                    tag = "[BAYES->CASH]"
                elif held_type == "regime_cash":
                    tag = "[REGIME->CASH]"

                r_tag = regime_detector.regime_name(current_regime)[:3]
                if len(held_portfolio) > 0:
                    syms = [s.replace("USDT", "") for s, _, _ in held_portfolio]
                    dirs = ["L" if sig == 1 else "S" for _, sig, _ in held_portfolio]
                    port_str = " ".join(f"{d}:{s}" for d, s in zip(dirs, syms))
                    lbl = f"[{r_tag}] {port_str}"
                elif held_basket:
                    lbl = f"[{r_tag}] LONG {best_symbol} {tag}"
                else:
                    lbl = f"[{r_tag}] CASH {tag}"
                logger.info(
                    f"  [{t.strftime('%m-%d %H:%M')}] {lbl:60s} | "
                    f"Cum: {cum:+.4f} ({cum*100:+.2f}%)"
                )

        # ---------------------------------------------------------
        # Phase 3: Final metrics
        # ---------------------------------------------------------
        logger.info("Phase 3: Final metrics...")

        ret_series = pd.Series(
            [r["return"] for r in portfolio_returns],
            index=pd.DatetimeIndex([r["timestamp"] for r in portfolio_returns]),
        )
        cum_pnl = (1 + ret_series).cumprod() - 1
        pos_df = pd.DataFrame(positions_log)

        # Deduplicate for hourly-level stats (one row per timestamp)
        hourly_df = pos_df.drop_duplicates(subset=["timestamp"], keep="first")
        n_trades = int(hourly_df["changed"].sum()) if len(hourly_df) > 0 else 0

        # Win rate based on portfolio returns (not individual positions)
        active_rets = ret_series[ret_series != 0]
        win_rate = (active_rets > 0).mean() if len(active_rets) > 0 else 0.0

        result = WalkForwardResult(
            pnl_series=ret_series,
            cum_pnl=cum_pnl,
            positions=pos_df,
            sharpe_ratio=self.engine.compute_sharpe(ret_series),
            total_return=cum_pnl.iloc[-1] if len(cum_pnl) > 0 else 0.0,
            win_rate=win_rate,
            n_trades=n_trades,
            max_drawdown=self.engine.max_drawdown(cum_pnl),
        )

        if len(pos_df) > 0:
            # Individual position-slot stats (counts each asset separately)
            n_long = (pos_df["signal"] == 1).sum()
            n_short = (pos_df["signal"] == -1).sum()
            n_cash = (pos_df["signal"] == 0).sum()
            total = len(pos_df)
            logger.info(f"  Position mix: LONG {n_long/total:.1%} | "
                        f"SHORT {n_short/total:.1%} | CASH {n_cash/total:.1%}")

            # Hourly-level stats (one decision per hour)
            n_hours = len(hourly_df)
            n_bvol = (hourly_df["type"] == "basket_vol").sum()
            n_bchg = (hourly_df["type"] == "basket_chg").sum()
            n_bprof = (hourly_df["type"] == "basket_prof").sum()
            n_bbkt = (hourly_df["type"] == "bayes_basket").sum()
            n_bcash = (hourly_df["type"] == "bayes_cash").sum()
            n_rebal = hourly_df["is_rebalance"].sum()
            logger.info(f"  Basket vol:         {n_bvol} ({n_bvol/n_hours:.1%})")
            logger.info(f"  Basket vol-chg:     {n_bchg} ({n_bchg/n_hours:.1%})")
            logger.info(f"  Basket prof:        {n_bprof} ({n_bprof/n_hours:.1%})")
            logger.info(f"  Bayes -> basket:    {n_bbkt} ({n_bbkt/n_hours:.1%})")
            logger.info(f"  Bayes -> cash:      {n_bcash} ({n_bcash/n_hours:.1%})")
            logger.info(f"  Rebalance points:   {n_rebal} (every {rb}h)")
            # Portfolio stats
            n_strat = (hourly_df["type"] == "strategy").sum()
            strat_assets = hourly_df.loc[hourly_df["type"] == "strategy", "n_assets"]
            avg_strat_assets = strat_assets.mean() if len(strat_assets) > 0 else 0
            logger.info(f"  Strategy portfolio:  {n_strat} ({n_strat/n_hours:.1%})")
            logger.info(f"  Avg assets/rebal:   {avg_strat_assets:.1f} "
                        f"(max {config.PORTFOLIO_TOP_N}, weight {config.PORTFOLIO_WEIGHT:.0%} each)")
        logger.info(f"  {bayes_gate.summary()}")

        # Regime stats
        if len(hourly_df) > 0:
            n_rcash = (hourly_df["type"] == "regime_cash").sum()
            logger.info(f"  Regime -> cash:     {n_rcash} ({n_rcash/n_hours:.1%})")
        regime_parts = []
        for r in range(config.N_REGIMES):
            cnt = regime_counts.get(r, 0)
            regime_parts.append(f"{regime_detector.regime_name(r)}={cnt}")
        logger.info(f"  Regime rebalances:  {', '.join(regime_parts)}")

        adapt_rate = n_adaptive_filtered / max(1, n_adaptive_total) * 100
        logger.info(f"  Adaptive filter: {n_adaptive_filtered}/{n_adaptive_total} "
                    f"rejected ({adapt_rate:.1f}%)")

        logger.info("=" * 60)
        logger.info("WALK-FORWARD BACKTEST COMPLETE")
        logger.info(f"  OOS Period:   {common_index[trading_start]} -> {common_index[-1]}")
        logger.info(f"  OOS Hours:    {len(ret_series)}")
        logger.info(f"  Warmup:       {self.warmup_hours}h | Rebalance: {rb}h")
        logger.info(f"  Adaptive:     window={aw}h, filter={ADAPTIVE_MIN_RATIO}")
        logger.info(f"  Total Return: {result.total_return*100:+.2f}%")
        logger.info(f"  Sharpe Ratio: {result.sharpe_ratio:.4f}")
        logger.info(f"  Win Rate:     {result.win_rate:.2%}")
        logger.info(f"  Max Drawdown: {result.max_drawdown:.4f}")
        logger.info(f"  N Trades:     {result.n_trades}")
        logger.info("=" * 60)

        return result
