# =============================================================
# stage5_paper_trading.py
# Paper Trading Engine — Simulated live execution (no real orders)
# =============================================================
# Fixes vs original:
#   - IST-aware market hours (not local time)
#   - SL checked against candle LOW (not just close)
#   - TP checked against candle HIGH
#   - ATR-based position sizing
#   - News sentiment wired into signal scoring
#   - Daily loss circuit breaker
#   - Consistent with backtest signal logic
#
# Run:  python stage5_paper_trading.py
# =============================================================

import json
import time
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import config
from utils import get_logger, get_db_connection, is_market_open, is_squareoff_time, telegram
from stage3_indicators import calculate_all
from stage2_market_data import load_ohlcv, AngelOneClient
from stage1_news_engine import get_sentiment_for_symbol

log = get_logger("PAPER")
IST = ZoneInfo("Asia/Kolkata")


# ─────────────────────────────────────────────
# 1. SIGNAL ENGINE (mirrors backtest logic exactly)
# ─────────────────────────────────────────────

def compute_signal(df: pd.DataFrame, symbol: str,
                   news_db: str) -> dict:
    """
    Compute composite signal on the latest completed bar.
    Returns {direction, confidence, atr, price, reason}.
    IMPORTANT: uses df.iloc[-2] as 'latest confirmed bar'
    (iloc[-1] is the still-forming current bar).
    """
    if len(df) < 30:
        return {"direction": 0, "confidence": 0.0}

    row  = df.iloc[-2]    # Last CLOSED candle
    prev = df.iloc[-3]

    close     = row["close"]
    rsi_val   = row.get("RSI_14", np.nan)
    macd_now  = row.get("MACD", np.nan)
    macd_prev = prev.get("MACD", np.nan)
    sig_now   = row.get("MACD_Signal", np.nan)
    sig_prev  = prev.get("MACD_Signal", np.nan)
    bb_u      = row.get("BB_Upper", np.nan)
    bb_l      = row.get("BB_Lower", np.nan)
    sma20     = row.get("SMA_20", np.nan)
    vol       = row.get("volume", 0)
    vol_sma   = row.get("Volume_SMA_20", 1)
    atr_val   = row.get("ATR_14", close * 0.005)

    bull_conf, bear_conf = 0.0, 0.0
    reasons = []

    # RSI
    if not np.isnan(rsi_val):
        if rsi_val < config.CONFIDENCE_THRESHOLD * 60:   # oversold zone
            bull_conf += 0.30; reasons.append(f"RSI={rsi_val:.1f} oversold")
        elif rsi_val > 100 - config.CONFIDENCE_THRESHOLD * 60:
            bear_conf += 0.30; reasons.append(f"RSI={rsi_val:.1f} overbought")

    # MACD crossover
    if not any(np.isnan(v) for v in [macd_now, macd_prev, sig_now, sig_prev]):
        if macd_prev < sig_prev and macd_now > sig_now:
            bull_conf += 0.25; reasons.append("MACD bull cross")
        elif macd_prev > sig_prev and macd_now < sig_now:
            bear_conf += 0.25; reasons.append("MACD bear cross")
        elif macd_now > sig_now:
            bull_conf += 0.10
        else:
            bear_conf += 0.10

    # Bollinger Bands
    if not any(np.isnan(v) for v in [close, bb_l, bb_u]):
        if close < bb_l:
            bull_conf += 0.20; reasons.append("Below BB lower")
        elif close > bb_u:
            bear_conf += 0.20; reasons.append("Above BB upper")

    # SMA20 trend
    if not np.isnan(sma20):
        if close > sma20:
            bull_conf += 0.15
        else:
            bear_conf += 0.15

    # Volume confirmation
    if vol_sma and vol > vol_sma * 1.2:
        if bull_conf > bear_conf:
            bull_conf += 0.10; reasons.append("Volume surge")
        elif bear_conf > bull_conf:
            bear_conf += 0.10

    # News sentiment
    try:
        sent_df = get_sentiment_for_symbol(news_db, symbol, hours_back=4)
        if not sent_df.empty:
            score = float(sent_df["sentiment_score"].iloc[-1])
            contribution = score * 0.15
            if contribution > 0:
                bull_conf += contribution
                reasons.append(f"News sentiment={score:+.2f}")
            elif contribution < 0:
                bear_conf += abs(contribution)
                reasons.append(f"News sentiment={score:+.2f}")
    except Exception:
        pass

    bull_conf = min(bull_conf, 1.0)
    bear_conf = min(bear_conf, 1.0)

    if bull_conf > bear_conf and bull_conf >= config.CONFIDENCE_THRESHOLD:
        return {
            "direction":  1,
            "confidence": bull_conf,
            "atr":        atr_val,
            "price":      close,
            "reason":     "; ".join(reasons),
        }
    if bear_conf > bull_conf and bear_conf >= config.CONFIDENCE_THRESHOLD:
        return {
            "direction":  -1,
            "confidence": bear_conf,
            "atr":        atr_val,
            "price":      close,
            "reason":     "; ".join(reasons),
        }
    return {"direction": 0, "confidence": max(bull_conf, bear_conf)}


# ─────────────────────────────────────────────
# 2. POSITION MANAGER
# ─────────────────────────────────────────────

class PaperPositionManager:

    def __init__(self, db_path: str):
        self.db      = db_path
        self.capital = config.INITIAL_CAPITAL
        self.daily_pnl   = 0.0
        self.daily_trades = 0
        self._load_state()

    def _load_state(self):
        """Resume from DB (survive restarts)."""
        try:
            with get_db_connection(self.db) as conn:
                row = conn.execute("""
                    SELECT SUM(pnl) FROM paper_trades
                    WHERE DATE(created_at)=DATE('now') AND status='CLOSED'
                """).fetchone()
                self.daily_pnl = float(row[0] or 0.0)
                cnt = conn.execute("""
                    SELECT COUNT(*) FROM paper_trades
                    WHERE DATE(created_at)=DATE('now')
                """).fetchone()[0]
                self.daily_trades = cnt or 0
        except Exception:
            pass

    @property
    def open_positions(self) -> list[dict]:
        with get_db_connection(self.db) as conn:
            rows = conn.execute("""
                SELECT * FROM paper_trades WHERE status='OPEN'
            """).fetchall()
        return [dict(r) for r in rows]

    def can_open(self) -> tuple[bool, str]:
        if self.daily_pnl <= -config.MAX_DAILY_LOSS:
            return False, f"Daily loss limit hit (₹{self.daily_pnl:,.0f})"
        if len(self.open_positions) >= config.MAX_POSITIONS:
            return False, f"Max positions ({config.MAX_POSITIONS}) open"
        return True, "OK"

    def position_size(self, price: float, atr: float) -> int:
        """ATR-based position sizing: risk 1% of capital per trade."""
        risk_per_trade  = self.capital * 0.01
        sl_distance     = max(2.0 * atr, price * 0.005)  # at least 0.5%
        qty = int(risk_per_trade / sl_distance)
        # Cap by position_size_percent of capital
        max_qty = int((self.capital * config.POSITION_SIZE_PERCENT / 100) / price)
        return max(1, min(qty, max_qty))

    def open_position(self, symbol: str, signal: dict) -> dict | None:
        ok, reason = self.can_open()
        if not ok:
            log.warning(f"[PAPER] Cannot open {symbol}: {reason}")
            return None

        price   = signal["price"]
        atr     = signal["atr"]
        qty     = self.position_size(price, atr)
        sl      = price - 2.0 * atr
        tp      = price + 4.0 * atr
        now_ist = datetime.now(tz=IST).isoformat()

        with get_db_connection(self.db) as conn:
            conn.execute("""
                INSERT INTO paper_trades
                (symbol,entry_type,entry_price,entry_time,quantity,
                 stop_loss,target,status,confidence)
                VALUES (?,?,?,?,?,?,?,?,?)
            """, (symbol, "BUY", price, now_ist, qty,
                  sl, tp, "OPEN", signal["confidence"]))

        pos = {"symbol": symbol, "entry_price": price, "quantity": qty,
               "stop_loss": sl, "target": tp, "confidence": signal["confidence"]}
        log.info(f"[PAPER] OPEN  {symbol} @ ₹{price:.2f} | qty={qty} | "
                 f"SL={sl:.2f} TP={tp:.2f} | conf={signal['confidence']:.2f}")
        telegram.trade_alert(symbol, "BUY", price, qty,
                             reason=signal.get("reason", ""))
        return pos

    def check_exits(self, symbol: str, candle: pd.Series) -> list[dict]:
        """
        Check SL/TP using candle HIGH and LOW — not just close.
        This matches how Backtesting.py handles fills.
        """
        closed = []
        with get_db_connection(self.db) as conn:
            rows = conn.execute("""
                SELECT * FROM paper_trades
                WHERE symbol=? AND status='OPEN'
            """, (symbol,)).fetchall()

        for row in rows:
            pos        = dict(row)
            exit_price = None
            exit_reason = None

            candle_low  = float(candle.get("low",  pos["entry_price"]))
            candle_high = float(candle.get("high", pos["entry_price"]))

            if candle_low <= pos["stop_loss"]:
                exit_price  = pos["stop_loss"]
                exit_reason = "STOP_LOSS"
            elif candle_high >= pos["target"]:
                exit_price  = pos["target"]
                exit_reason = "TARGET"

            if exit_price:
                pnl = (exit_price - pos["entry_price"]) * pos["quantity"]
                # Deduct commission both sides
                commission = exit_price * pos["quantity"] * config.COMMISSION_PER_SIDE * 2
                pnl -= commission
                now_ist = datetime.now(tz=IST).isoformat()

                with get_db_connection(self.db) as conn:
                    conn.execute("""
                        UPDATE paper_trades
                        SET exit_price=?,exit_time=?,pnl=?,status='CLOSED',exit_reason=?
                        WHERE id=?
                    """, (exit_price, now_ist, pnl, exit_reason, pos["id"]))

                self.daily_pnl    += pnl
                self.daily_trades += 1
                pnl_str = f"₹{pnl:+,.2f}"
                log.info(f"[PAPER] CLOSE {symbol} @ ₹{exit_price:.2f} | "
                         f"{exit_reason} | PnL={pnl_str}")
                telegram.trade_alert(symbol, "SELL", exit_price,
                                     pos["quantity"], pnl=pnl, reason=exit_reason)
                closed.append({**pos, "exit_price": exit_price,
                               "pnl": pnl, "reason": exit_reason})
        return closed

    def squareoff_all(self, prices: dict[str, float]):
        """Force-close all open positions at current market price."""
        for pos in self.open_positions:
            symbol = pos["symbol"]
            price  = prices.get(symbol, pos["entry_price"])
            pnl    = (price - pos["entry_price"]) * pos["quantity"]
            commission = price * pos["quantity"] * config.COMMISSION_PER_SIDE * 2
            pnl -= commission
            now_ist = datetime.now(tz=IST).isoformat()
            with get_db_connection(self.db) as conn:
                conn.execute("""
                    UPDATE paper_trades
                    SET exit_price=?,exit_time=?,pnl=?,status='CLOSED',exit_reason='SQUAREOFF'
                    WHERE id=?
                """, (price, now_ist, pnl, pos["id"]))
            log.info(f"[PAPER] SQUAREOFF {symbol} @ ₹{price:.2f} | PnL=₹{pnl:+,.2f}")
            self.daily_pnl += pnl


# ─────────────────────────────────────────────
# 3. DAILY REPORT
# ─────────────────────────────────────────────

def print_daily_report(pm: PaperPositionManager):
    with get_db_connection(pm.db) as conn:
        rows = conn.execute("""
            SELECT pnl FROM paper_trades
            WHERE DATE(created_at)=DATE('now') AND status='CLOSED'
        """).fetchall()
    pnls     = [r[0] for r in rows if r[0] is not None]
    wins     = sum(1 for p in pnls if p > 0)
    win_rate = wins / len(pnls) * 100 if pnls else 0.0
    log.info("=" * 50)
    log.info("DAILY PAPER TRADING REPORT")
    log.info(f"  Trades   : {len(pnls)}")
    log.info(f"  Win Rate : {win_rate:.1f}%")
    log.info(f"  Total PnL: ₹{pm.daily_pnl:+,.2f}")
    log.info("=" * 50)
    telegram.daily_report(pm.daily_pnl, len(pnls), win_rate, pm.capital)


# ─────────────────────────────────────────────
# 4. MAIN LOOP
# ─────────────────────────────────────────────

def run_paper_trading():
    log.info("=" * 60)
    log.info("STAGE 5: PAPER TRADING ENGINE")
    log.info("=" * 60)

    pm     = PaperPositionManager(config.TRADING_DB_PATH)
    client = AngelOneClient()
    if not client.connect():
        log.error("[ERROR] Cannot connect to Angel One — aborting")
        return

    log.info(f"[INFO] Capital: ₹{pm.capital:,.0f} | "
             f"Max positions: {config.MAX_POSITIONS} | "
             f"Confidence threshold: {config.CONFIDENCE_THRESHOLD}")

    squaredoff_today = False
    reported_today   = False

    while True:
        try:
            if not is_market_open():
                if not reported_today and pm.daily_trades > 0:
                    print_daily_report(pm)
                    reported_today   = True
                    squaredoff_today = False
                time.sleep(60)
                continue

            reported_today = False  # reset for new day

            # Force square-off 15 min before close
            if is_squareoff_time() and not squaredoff_today:
                prices = {}
                for symbol in config.WATCHLIST:
                    df = load_ohlcv(config.TRADING_DB_PATH, symbol, "5minute", limit=5)
                    if not df.empty:
                        prices[symbol] = float(df["close"].iloc[-1])
                pm.squareoff_all(prices)
                squaredoff_today = True
                time.sleep(300)
                continue

            # Per-symbol cycle
            for symbol in config.WATCHLIST:
                df_raw = load_ohlcv(config.TRADING_DB_PATH, symbol, "5minute", limit=300)
                if df_raw.empty or len(df_raw) < 30:
                    continue

                df = calculate_all(df_raw)

                # Check exits first (using latest candle OHLC)
                latest_candle = df_raw.iloc[-1]
                pm.check_exits(symbol, latest_candle)

                # Entry signal
                sig = compute_signal(df, symbol, config.NEWS_DB_PATH)
                if sig["direction"] == 1:
                    # Check not already holding this symbol
                    already_open = any(p["symbol"] == symbol
                                       for p in pm.open_positions)
                    if not already_open:
                        pm.open_position(symbol, sig)

            time.sleep(300)  # 5-minute cycle

        except KeyboardInterrupt:
            log.info("[INFO] Interrupted — printing report and exiting")
            print_daily_report(pm)
            break
        except Exception as exc:
            log.error(f"[ERROR] Main loop: {exc}")
            time.sleep(60)


if __name__ == "__main__":
    run_paper_trading()
