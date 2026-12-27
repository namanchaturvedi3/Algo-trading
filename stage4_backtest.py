# =============================================================
# stage4_backtest.py
# Backtesting Engine — Backtesting.py + News Sentiment Integration
# =============================================================
# Features:
#   - Enter at NEXT bar open (no look-ahead bias)
#   - Commission model (NSE brokerage + STT estimate)
#   - News sentiment merged onto OHLCV DataFrame
#   - Grid optimization (RSI bounds, confidence threshold)
#   - Walk-forward validation
#   - Sharpe / Sortino / Calmar / Drawdown metrics
#   - HTML equity chart output
#
# Install: pip install backtesting pandas numpy
# Run:     python stage4_backtest.py
# =============================================================

import json
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from pathlib import Path

import config
from utils import get_logger, get_db_connection
from stage3_indicators import calculate_all
from stage2_market_data import load_ohlcv

warnings.filterwarnings("ignore")
log = get_logger("BACKTEST")

try:
    from backtesting import Backtest, Strategy
    from backtesting.lib import crossover
    BT_AVAILABLE = True
    log.info("[OK] backtesting.py imported")
except ImportError:
    BT_AVAILABLE = False
    log.error("[ERROR] backtesting not installed. Run: pip install backtesting")


# ─────────────────────────────────────────────
# 1. NEWS SENTIMENT MERGE
# ─────────────────────────────────────────────

def load_sentiment_series(news_db: str, symbol: str,
                           index: pd.DatetimeIndex) -> pd.Series:
    """
    Load all news_enriched rows mentioning `symbol`, resample to the
    same 5-minute frequency as OHLCV, forward-fill gaps.
    Returns a pd.Series aligned to `index` with values in [-1, +1].
    """
    try:
        with get_db_connection(news_db) as conn:
            df = pd.read_sql_query("""
                SELECT r.fetched_at, e.sentiment_score
                FROM news_raw r
                INNER JOIN news_enriched e ON r.content_hash = e.content_hash
                WHERE e.tickers LIKE ?
                ORDER BY r.fetched_at ASC
            """, conn, params=(f'%"{symbol}"%',))
    except Exception as exc:
        log.warning(f"[WARN] Sentiment load failed: {exc}")
        return pd.Series(0.0, index=index, name="Sentiment_Score")

    if df.empty:
        log.warning(f"[WARN] No news sentiment for {symbol} — using 0.0")
        return pd.Series(0.0, index=index, name="Sentiment_Score")

    df["fetched_at"]     = pd.to_datetime(df["fetched_at"], utc=True)
    df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce").fillna(0)
    df = df.set_index("fetched_at").sort_index()

    # Resample: take mean sentiment within each 5-min window
    resampled = df["sentiment_score"].resample("5min").mean()

    # Align to OHLCV index (which may be IST or tz-naive)
    # Unify timezone handling
    if index.tz is None:
        resampled = resampled.tz_localize(None)
    else:
        resampled = resampled.tz_convert(index.tz)

    # Reindex and forward-fill (news persists until next item)
    aligned = resampled.reindex(index, method="ffill").fillna(0.0)
    aligned.name = "Sentiment_Score"
    log.info(f"[OK] Sentiment merged for {symbol}: {(aligned != 0).sum()} non-zero bars")
    return aligned


# ─────────────────────────────────────────────
# 2. PREPARE DATAFRAME FOR BACKTESTING.PY
# ─────────────────────────────────────────────

def prepare_backtest_df(symbol: str, timeframe: str = "5minute",
                        limit: int = 5000) -> pd.DataFrame:
    """
    Load OHLCV + indicators + news sentiment, return a single DataFrame
    formatted for Backtesting.py (capital-letter OHLCV columns).
    """
    # Load OHLCV
    raw = load_ohlcv(config.TRADING_DB_PATH, symbol, timeframe, limit)
    if raw.empty:
        raise ValueError(f"No OHLCV data for {symbol}. Run Stage 2 first.")

    # Calculate indicators
    df = calculate_all(raw)

    # Rename to Backtesting.py convention
    df = df.rename(columns={
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume",
    })

    # Attach news sentiment
    df["Sentiment_Score"] = load_sentiment_series(
        config.NEWS_DB_PATH, symbol, df.index
    )

    # Drop warmup rows (where most indicators are still NaN)
    df = df.dropna(subset=["RSI_14", "MACD", "BB_Upper", "SMA_20"])

    log.info(f"[OK] Backtest DataFrame: {len(df)} bars for {symbol} ({timeframe})")
    return df


# ─────────────────────────────────────────────
# 3. STRATEGY CLASS
# ─────────────────────────────────────────────

class IndianMultiSignalStrategy(Strategy):
    """
    Multi-signal intraday strategy for NSE equities.

    Signals:
      RSI (oversold/overbought), MACD crossover, Bollinger Bands,
      SMA trend filter, Volume confirmation, News sentiment boost.

    Entry: at NEXT bar's open (Backtesting.py default — no look-ahead).
    Exit : SL / TP set on order; also intraday square-off if applicable.
    """

    # ---- Tunable parameters (optimizable via bt.optimize) ----
    rsi_oversold        = 32     # RSI below this → oversold signal
    rsi_overbought      = 68     # RSI above this → overbought signal
    confidence_min      = 0.50   # Minimum composite confidence to trade
    sentiment_weight    = 0.15   # Extra confidence from bullish news
    volume_multiplier   = 1.2    # Volume must be > this × SMA20 to confirm

    def init(self):
        # All indicator columns are pre-computed in the DataFrame
        # Access via self.data.ColumnName — automatically bar-limited
        self.rsi        = self.data.RSI_14
        self.macd_line  = self.data.MACD
        self.macd_sig   = self.data.MACD_Signal
        self.bb_upper   = self.data.BB_Upper
        self.bb_lower   = self.data.BB_Lower
        self.sma20      = self.data.SMA_20
        self.vol        = self.data.Volume
        self.vol_sma    = self.data.Volume_SMA_20
        self.sentiment  = self.data.Sentiment_Score
        self.atr        = self.data.ATR_14

    def _composite_signal(self):
        """
        Returns (direction, confidence).
        direction: +1 = long, -1 = short, 0 = no trade
        confidence: 0.0 – 1.0
        """
        if len(self.data) < 3:
            return 0, 0.0

        close      = self.data.Close[-1]
        rsi_val    = self.rsi[-1]
        macd_now   = self.macd_line[-1]
        macd_prev  = self.macd_line[-2]
        sig_now    = self.macd_sig[-1]
        sig_prev   = self.macd_sig[-2]
        bb_u       = self.bb_upper[-1]
        bb_l       = self.bb_lower[-1]
        sma        = self.sma20[-1]
        vol        = self.vol[-1]
        vol_sma    = self.vol_sma[-1]
        sentiment  = self.sentiment[-1]

        bull_scores, bear_scores = [], []

        # ---- RSI ----
        if rsi_val is not None and not np.isnan(rsi_val):
            if rsi_val < self.rsi_oversold:
                bull_scores.append(0.30)
            elif rsi_val > self.rsi_overbought:
                bear_scores.append(0.30)

        # ---- MACD crossover ----
        if not any(v is None or np.isnan(v)
                   for v in [macd_now, macd_prev, sig_now, sig_prev]):
            if macd_prev < sig_prev and macd_now > sig_now:   # bullish cross
                bull_scores.append(0.25)
            elif macd_prev > sig_prev and macd_now < sig_now: # bearish cross
                bear_scores.append(0.25)
            elif macd_now > sig_now:                           # already above
                bull_scores.append(0.10)
            elif macd_now < sig_now:                           # already below
                bear_scores.append(0.10)

        # ---- Bollinger Bands ----
        if not any(v is None or np.isnan(v) for v in [close, bb_l, bb_u]):
            if close < bb_l:
                bull_scores.append(0.20)
            elif close > bb_u:
                bear_scores.append(0.20)

        # ---- SMA20 trend filter ----
        if not any(v is None or np.isnan(v) for v in [close, sma]):
            if close > sma:
                bull_scores.append(0.15)
            else:
                bear_scores.append(0.15)

        # ---- Volume confirmation ----
        if not any(v is None or np.isnan(v) for v in [vol, vol_sma]) and vol_sma > 0:
            if vol > vol_sma * self.volume_multiplier:
                # Amplifies whichever direction is stronger
                if sum(bull_scores) > sum(bear_scores):
                    bull_scores.append(0.10)
                elif sum(bear_scores) > sum(bull_scores):
                    bear_scores.append(0.10)

        # ---- News sentiment ----
        if sentiment is not None and not np.isnan(sentiment):
            # sentiment in [-1, +1]; scale to max self.sentiment_weight
            s_contribution = sentiment * self.sentiment_weight
            if s_contribution > 0:
                bull_scores.append(s_contribution)
            elif s_contribution < 0:
                bear_scores.append(abs(s_contribution))

        bull_conf = min(sum(bull_scores), 1.0)
        bear_conf = min(sum(bear_scores), 1.0)

        if bull_conf > bear_conf and bull_conf >= self.confidence_min:
            return +1, bull_conf
        if bear_conf > bull_conf and bear_conf >= self.confidence_min:
            return -1, bear_conf
        return 0, max(bull_conf, bear_conf)

    def next(self):
        direction, confidence = self._composite_signal()

        atr_val = self.atr[-1] if not np.isnan(self.atr[-1]) else 0
        price   = self.data.Close[-1]

        # ---- ENTRY ----
        if not self.position:
            if direction == +1:
                sl = price - 2.0 * atr_val if atr_val else price * (1 - config.STOP_LOSS_PERCENT / 100)
                tp = price + 4.0 * atr_val if atr_val else price * (1 + config.TARGET_PERCENT  / 100)
                self.buy(sl=sl, tp=tp)

            # (Short selling on NSE intraday is possible but complex —
            #  add self.sell() logic here when ready for short strategies)

        # ---- EXIT: forced intraday square-off at penultimate bar ----
        # Backtesting.py closes at last bar anyway, but explicit is better
        elif self.position:
            pass   # SL/TP set on order handles exits automatically


# ─────────────────────────────────────────────
# 4. SINGLE BACKTEST RUN
# ─────────────────────────────────────────────

def run_single_backtest(df: pd.DataFrame, symbol: str,
                        plot: bool = True) -> dict:
    if not BT_AVAILABLE:
        log.error("[ERROR] backtesting.py not installed")
        return {}

    bt = Backtest(
        df,
        IndianMultiSignalStrategy,
        cash         = config.BACKTEST_INITIAL_CAPITAL,
        commission   = config.BACKTEST_COMMISSION,   # per-side fraction
        exclusive_orders = True,
    )

    stats = bt.run()
    _print_stats(stats, symbol, "Single Run")

    if plot:
        out_path = f"logs/backtest_{symbol}.html"
        bt.plot(filename=out_path, open_browser=False)
        log.info(f"[OK] Equity chart saved: {out_path}")

    # Save trade log to CSV
    trades_df = stats._trades
    if not trades_df.empty:
        csv_path = f"logs/trades_{symbol}.csv"
        trades_df.to_csv(csv_path, index=False)
        log.info(f"[OK] Trade log saved: {csv_path}")

    return _stats_to_dict(stats, symbol)


# ─────────────────────────────────────────────
# 5. PARAMETER OPTIMIZATION
# ─────────────────────────────────────────────

def optimize_strategy(df: pd.DataFrame, symbol: str) -> dict:
    if not BT_AVAILABLE:
        return {}

    log.info(f"[INFO] Running optimization for {symbol}...")
    bt = Backtest(
        df,
        IndianMultiSignalStrategy,
        cash       = config.BACKTEST_INITIAL_CAPITAL,
        commission = config.BACKTEST_COMMISSION,
        exclusive_orders = True,
    )

    stats, heatmap = bt.optimize(
        rsi_oversold     = range(25, 40, 5),       # 25, 30, 35
        rsi_overbought   = range(60, 75, 5),       # 60, 65, 70
        confidence_min   = [0.40, 0.45, 0.50, 0.55, 0.60],
        sentiment_weight = [0.0, 0.10, 0.15, 0.20],
        maximize         = "Sharpe Ratio",
        return_heatmap   = True,
        constraint       = lambda p: p.rsi_oversold < p.rsi_overbought,
    )

    _print_stats(stats, symbol, "Optimized")

    best_params = {
        "rsi_oversold":     stats._strategy.rsi_oversold,
        "rsi_overbought":   stats._strategy.rsi_overbought,
        "confidence_min":   stats._strategy.confidence_min,
        "sentiment_weight": stats._strategy.sentiment_weight,
    }
    log.info(f"[OK] Best params for {symbol}: {best_params}")
    return {"stats": _stats_to_dict(stats, symbol), "best_params": best_params}


# ─────────────────────────────────────────────
# 6. WALK-FORWARD VALIDATION
# ─────────────────────────────────────────────

def walk_forward_test(df: pd.DataFrame, symbol: str,
                      n_splits: int = 5,
                      train_frac: float = 0.70) -> list[dict]:
    """
    Anchored walk-forward test:
      Split df into n_splits windows.
      For each window, optimize on train portion → run on out-of-sample.
      Avoids data snooping across windows.
    """
    if not BT_AVAILABLE:
        return []

    log.info(f"[INFO] Walk-forward test: {n_splits} splits, {train_frac:.0%} train")
    n      = len(df)
    window = n // n_splits
    results = []

    for i in range(1, n_splits):
        train_end  = int(window * i * train_frac + window * (1 - train_frac) * (i - 1))
        test_start = train_end
        test_end   = min(test_start + int(window * (1 - train_frac)), n)

        train_df = df.iloc[:train_end].copy()
        test_df  = df.iloc[test_start:test_end].copy()

        if len(test_df) < 100:
            log.warning(f"[WARN] Split {i}: test window too small ({len(test_df)} bars) — skip")
            continue

        log.info(f"[INFO] Split {i}: train={len(train_df)} bars, test={len(test_df)} bars")

        # Optimize on train
        bt_train = Backtest(train_df, IndianMultiSignalStrategy,
                            cash=config.BACKTEST_INITIAL_CAPITAL,
                            commission=config.BACKTEST_COMMISSION,
                            exclusive_orders=True)
        try:
            opt_stats = bt_train.optimize(
                rsi_oversold   = range(25, 40, 5),
                rsi_overbought = range(60, 75, 5),
                confidence_min = [0.40, 0.50, 0.60],
                maximize       = "Sharpe Ratio",
                constraint     = lambda p: p.rsi_oversold < p.rsi_overbought,
            )
            best_params = {
                "rsi_oversold":   opt_stats._strategy.rsi_oversold,
                "rsi_overbought": opt_stats._strategy.rsi_overbought,
                "confidence_min": opt_stats._strategy.confidence_min,
            }
        except Exception as exc:
            log.warning(f"[WARN] Optimization failed for split {i}: {exc}")
            best_params = {}  # Use strategy defaults

        # Test on out-of-sample
        bt_test  = Backtest(test_df, IndianMultiSignalStrategy,
                            cash=config.BACKTEST_INITIAL_CAPITAL,
                            commission=config.BACKTEST_COMMISSION,
                            exclusive_orders=True)
        test_stats = bt_test.run(**best_params)
        result     = _stats_to_dict(test_stats, symbol)
        result["split"]      = i
        result["best_params"] = best_params
        result["test_bars"]  = len(test_df)
        results.append(result)
        _print_stats(test_stats, symbol, f"Walk-Forward Split {i} (OOS)")

    # Summary
    if results:
        avg_sharpe   = np.mean([r["sharpe_ratio"]  for r in results if r["sharpe_ratio"]])
        avg_return   = np.mean([r["total_return"]   for r in results])
        avg_drawdown = np.mean([r["max_drawdown"]   for r in results])
        log.info("=" * 60)
        log.info(f"WALK-FORWARD SUMMARY — {symbol}")
        log.info(f"  Avg Sharpe   : {avg_sharpe:.2f}")
        log.info(f"  Avg Return   : {avg_return:.1f}%")
        log.info(f"  Avg Drawdown : {avg_drawdown:.1f}%")
        log.info("=" * 60)

    return results


# ─────────────────────────────────────────────
# 7. HELPERS
# ─────────────────────────────────────────────

def _print_stats(stats, symbol: str, label: str):
    log.info("=" * 60)
    log.info(f"BACKTEST REPORT — {symbol} [{label}]")
    log.info("=" * 60)
    metrics = [
        ("Return",           f"{stats['Return [%]']:.2f}%"),
        ("Buy & Hold",       f"{stats['Buy & Hold Return [%]']:.2f}%"),
        ("Sharpe Ratio",     f"{stats['Sharpe Ratio']:.3f}"),
        ("Sortino Ratio",    f"{stats['Sortino Ratio']:.3f}"),
        ("Calmar Ratio",     f"{stats['Calmar Ratio']:.3f}"),
        ("Max Drawdown",     f"{stats['Max. Drawdown [%]']:.2f}%"),
        ("Avg Drawdown",     f"{stats['Avg. Drawdown [%]']:.2f}%"),
        ("Win Rate",         f"{stats['Win Rate [%]']:.1f}%"),
        ("Profit Factor",    f"{stats['Profit Factor']:.2f}"),
        ("Expectancy",       f"₹{stats['Expectancy [%]']:.2f}%"),
        ("# Trades",         f"{stats['# Trades']}"),
        ("Exposure Time",    f"{stats['Exposure Time [%]']:.1f}%"),
    ]
    for name, val in metrics:
        log.info(f"  {name:<20}: {val}")
    log.info("=" * 60)


def _stats_to_dict(stats, symbol: str) -> dict:
    def safe(key):
        v = stats.get(key, None)
        return float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else None

    return {
        "symbol":        symbol,
        "total_return":  safe("Return [%]"),
        "buy_hold":      safe("Buy & Hold Return [%]"),
        "sharpe_ratio":  safe("Sharpe Ratio"),
        "sortino_ratio": safe("Sortino Ratio"),
        "calmar_ratio":  safe("Calmar Ratio"),
        "max_drawdown":  safe("Max. Drawdown [%]"),
        "win_rate":      safe("Win Rate [%]"),
        "profit_factor": safe("Profit Factor"),
        "n_trades":      int(stats.get("# Trades", 0) or 0),
        "exposure_pct":  safe("Exposure Time [%]"),
    }


# ─────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────

def run_backtest_pipeline(symbols: list[str] = None,
                          timeframe: str = "5minute",
                          run_optimization: bool = True,
                          run_walkforward:  bool = True):
    log.info("=" * 60)
    log.info("STAGE 4: BACKTESTING ENGINE")
    log.info("=" * 60)
    log.info(f"Commission model: {config.BACKTEST_COMMISSION*100:.3f}% per side")
    log.info("(Includes estimated NSE brokerage + STT + charges)")

    symbols = symbols or ["RELIANCE"]  # Start focused, expand after validation

    all_results = {}
    for symbol in symbols:
        log.info(f"\n{'─'*60}")
        log.info(f"Processing: {symbol}")
        log.info(f"{'─'*60}")
        try:
            df = prepare_backtest_df(symbol, timeframe)

            # A) Baseline single run
            result = run_single_backtest(df, symbol, plot=True)
            all_results[symbol] = {"baseline": result}

            # B) Optimization
            if run_optimization and len(df) >= 500:
                opt = optimize_strategy(df, symbol)
                all_results[symbol]["optimized"] = opt

            # C) Walk-forward (requires substantial data)
            if run_walkforward and len(df) >= 1000:
                wf = walk_forward_test(df, symbol, n_splits=5)
                all_results[symbol]["walk_forward"] = wf
            else:
                log.warning(f"[WARN] {symbol}: Only {len(df)} bars — "
                            "need 1000+ for walk-forward. Collect more data.")

        except Exception as exc:
            log.error(f"[ERROR] {symbol} backtest failed: {exc}")

    # Save summary JSON
    summary_path = "logs/backtest_summary.json"
    Path("logs").mkdir(exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    log.info(f"[OK] Backtest summary saved: {summary_path}")
    log.info("[OK] Stage 4 complete.")
    return all_results


if __name__ == "__main__":
    run_backtest_pipeline(
        symbols          = ["RELIANCE"],
        timeframe        = "5minute",
        run_optimization = True,
        run_walkforward  = True,
    )
