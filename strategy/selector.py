"""
Strategy Selector (LONG/SHORT/CASH)
=====================================
Selection pipeline:
1. Rank strategies by expanding SR (per symbol)
2. Top 10% -> top-k
3. SR-weighted voting: signal in {-1, 0, +1}
   vote > +0.3  -> LONG
   vote < -0.3  -> SHORT
   else         -> CASH
4. Pick best symbol by mean SR among non-CASH candidates
"""

import logging
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from strategy.generator import StrategyDef
import config

logger = logging.getLogger(__name__)

SIGNAL_THRESHOLD = 0.3


class StrategySelector:
    """Selects best strategies and determines trading signals via voting."""

    def __init__(
        self,
        top_percentile: float = config.TOP_PERCENTILE,
        top_k: int = config.TOP_K,
    ):
        self.top_percentile = top_percentile
        self.top_k = top_k

    def select_and_vote(
        self,
        strategy_srs: Dict[str, Dict[str, float]],
        current_signals: Dict[str, Dict[str, int]],
    ) -> Tuple[Optional[str], int, dict]:
        """
        Parameters
        ----------
        strategy_srs : {symbol: {strategy_name: sharpe_ratio}}
        current_signals : {symbol: {strategy_name: signal in {-1, 0, 1}}}

        Returns
        -------
        (best_symbol, signal, metadata)
        """
        crypto_scores = {}
        crypto_signals = {}
        crypto_meta = {}

        for symbol in strategy_srs:
            if symbol not in current_signals:
                continue

            srs = strategy_srs[symbol]
            cs = current_signals[symbol]

            if len(srs) < 5:
                continue

            sorted_strats = sorted(srs.items(), key=lambda x: x[1], reverse=True)
            n_top = max(1, int(len(sorted_strats) * self.top_percentile))
            top_k = sorted_strats[:min(self.top_k, n_top)]

            # SR-weighted voting
            w_signal = 0.0
            w_total = 0.0
            for sname, sr in top_k:
                w = max(sr, 0.001)
                w_signal += w * cs.get(sname, 0)
                w_total += w

            vote = w_signal / w_total if w_total > 0 else 0

            if vote > SIGNAL_THRESHOLD:
                signal = 1
            elif vote < -SIGNAL_THRESHOLD:
                signal = -1
            else:
                signal = 0

            mean_sr = np.mean([sr for _, sr in top_k])
            crypto_scores[symbol] = mean_sr
            crypto_signals[symbol] = signal
            crypto_meta[symbol] = {
                "top_k": [(n, round(s, 3)) for n, s in top_k],
                "vote": round(vote, 3),
                "mean_sr": round(mean_sr, 3),
                "signal": signal,
            }

        # Pick best symbol among non-CASH
        active = {s: sc for s, sc in crypto_scores.items() if crypto_signals.get(s) != 0}

        if active:
            best = max(active, key=active.get)
            return best, crypto_signals[best], crypto_meta.get(best, {})

        return None, 0, {"reason": "All symbols voted CASH"}
