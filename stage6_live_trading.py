# =============================================================
# stage6_live_trading.py
# Live Trading Engine — Real orders via Angel One SmartAPI
# =============================================================
# Safety gates:
#   1. LIVE_TRADING_ENABLED must be True in .env
#   2. Manual confirmation prompt on startup
#   3. Daily loss circuit breaker
#   4. Order confirmation before assuming fill
#   5. Partial fill detection
#   6. tradingsymbol bug fixed (was using token instead of symbol)
#
# Run:  python stage6_live_trading.py
# WARNING: This places REAL orders with REAL money.
# =============================================================

import time
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo

import config
from utils import get_logger, get_db_connection, is_market_open, is_squareoff_time, telegram
from stage3_indicators import calculate_all
from stage2_market_data import load_ohlcv, AngelOneClient
from stage5_paper_trading import compute_signal, PaperPositionManager

log = get_logger("LIVE")
IST = ZoneInfo("Asia/Kolkata")

# Correct Angel One trading symbol suffix for NSE equities
NSE_SYMBOL_SUFFIX = "-EQ"

ANGEL_EXCHANGE_SYMBOL_MAP = {
    # NSE symbol → Angel One tradingsymbol (NOT token)
    "RELIANCE":   "RELIANCE-EQ",
    "TCS":        "TCS-EQ",
    "HDFCBANK":   "HDFCBANK-EQ",
    "INFY":       "INFY-EQ",
    "ICICIBANK":  "ICICIBANK-EQ",
    "HINDUNILVR": "HINDUNILVR-EQ",
    "SBIN":       "SBIN-EQ",
    "AXISBANK":   "AXISBANK-EQ",
    "WIPRO":      "WIPRO-EQ",
    "KOTAKBANK":  "KOTAKBANK-EQ",
}


# ─────────────────────────────────────────────
# 1. SAFETY GATE
# ─────────────────────────────────────────────

def safety_gate() -> bool:
    """Must pass ALL checks before live trading begins."""
    if not config.LIVE_TRADING_ENABLED:
        log.error("[SAFETY] LIVE_TRADING_ENABLED=False in .env — aborting.")
        return False

    log.warning("=" * 60)
    log.warning("  LIVE TRADING MODE — REAL MONEY AT RISK")
    log.warning(f"  Capital: ₹{config.INITIAL_CAPITAL:,.0f}")
    log.warning(f"  Max daily loss: ₹{config.MAX_DAILY_LOSS:,.0f}")
    log.warning(f"  Max positions: {config.MAX_POSITIONS}")
    log.warning("=" * 60)

    try:
        answer = input("  Type 'CONFIRM LIVE TRADING' to proceed: ").strip()
    except EOFError:
        answer = ""

    if answer != "CONFIRM LIVE TRADING":
        log.info("[SAFETY] Confirmation not given — aborting.")
        return False

    log.info("[SAFETY] Gate passed. Live trading starting.")
    return True


# ─────────────────────────────────────────────
# 2. ORDER EXECUTION
# ─────────────────────────────────────────────

class LiveOrderExecutor:

    def __init__(self, client: AngelOneClient, db_path: str):
        self.client  = client
        self.db      = db_path
        self.daily_pnl = 0.0

    def _get_ltp(self, symbol: str) -> float | None:
        """Fetch last traded price via SmartAPI."""
        try:
            token = AngelOneClient.SYMBOL_TOKEN_MAP.get(symbol)
            if not token:
                return None
            resp = self.client._api.ltpData("NSE", symbol + NSE_SYMBOL_SUFFIX, token)
            if resp and resp.get("status"):
                return float(resp["data"]["ltp"])
        except Exception as exc:
            log.error(f"[LTP] {symbol}: {exc}")
        return None

    def place_buy_order(self, symbol: str, qty: int,
                        sl: float, tp: float, confidence: float) -> dict | None:
        """
        Place an NSE intraday MARKET buy order.
        Returns order details if confirmed, None on failure.
        """
        trading_symbol = ANGEL_EXCHANGE_SYMBOL_MAP.get(symbol)
        if not trading_symbol:
            log.error(f"[ORDER] {symbol} not in ANGEL_EXCHANGE_SYMBOL_MAP")
            return None

        token = AngelOneClient.SYMBOL_TOKEN_MAP.get(symbol)

        params = {
            "variety":         "NORMAL",
            "tradingsymbol":   trading_symbol,   # FIX: was token, now correct symbol
            "symboltoken":     token,
            "transactiontype": "BUY",
            "exchange":        "NSE",
            "ordertype":       "MARKET",
            "producttype":     "INTRADAY",
            "duration":        "DAY",
            "quantity":        str(qty),
            "price":           "0",              # market order
            "triggerprice":    "0",
        }

        try:
            resp = self.client._api.placeOrder(params)
            log.info(f"[ORDER] Place response: {resp}")

            if not (resp and resp.get("status")):
                log.error(f"[ORDER] Rejected: {resp}")
                return None

            order_id = resp.get("data", {}).get("orderid")
            if not order_id:
                log.error("[ORDER] No order_id in response")
                return None

            # Confirm fill
            fill = self._confirm_fill(order_id, symbol, qty)
            if fill:
                self._save_live_trade(symbol, fill["avg_price"], qty,
                                      sl, tp, order_id, confidence)
                telegram.trade_alert(symbol, "BUY", fill["avg_price"],
                                     qty, reason=f"conf={confidence:.2f}")
            return fill

        except Exception as exc:
            log.error(f"[ORDER] Exception for {symbol}: {exc}")
            return None

    def _confirm_fill(self, order_id: str, symbol: str,
                      expected_qty: int, max_retries: int = 5) -> dict | None:
        """Poll order book until order is complete or rejected."""
        for attempt in range(max_retries):
            time.sleep(2)
            try:
                book  = self.client._api.orderBook()
                order = next(
                    (o for o in (book.get("data") or [])
                     if str(o.get("orderid")) == str(order_id)),
                    None
                )
                if not order:
                    continue

                status  = order.get("status", "").upper()
                fill_qty = int(order.get("filledshares", 0) or 0)
                avg_px   = float(order.get("averageprice", 0) or 0)

                log.info(f"[FILL] {symbol} order {order_id}: "
                         f"status={status} filled={fill_qty}/{expected_qty} avg={avg_px}")

                if status == "COMPLETE":
                    if fill_qty < expected_qty:
                        log.warning(f"[FILL] Partial fill: {fill_qty}/{expected_qty}")
                    return {"avg_price": avg_px, "filled_qty": fill_qty, "order_id": order_id}

                if status in ("REJECTED", "CANCELLED"):
                    log.error(f"[FILL] Order {order_id} {status}")
                    return None

            except Exception as exc:
                log.error(f"[FILL] Confirm error attempt {attempt+1}: {exc}")

        log.error(f"[FILL] Timeout confirming {order_id}")
        return None

    def place_sell_order(self, symbol: str, qty: int,
                         entry_price: float, reason: str) -> dict | None:
        """Place intraday market sell order to exit position."""
        trading_symbol = ANGEL_EXCHANGE_SYMBOL_MAP.get(symbol)
        token          = AngelOneClient.SYMBOL_TOKEN_MAP.get(symbol)
        params = {
            "variety":         "NORMAL",
            "tradingsymbol":   trading_symbol,
            "symboltoken":     token,
            "transactiontype": "SELL",
            "exchange":        "NSE",
            "ordertype":       "MARKET",
            "producttype":     "INTRADAY",
            "duration":        "DAY",
            "quantity":        str(qty),
            "price":           "0",
            "triggerprice":    "0",
        }
        try:
            resp = self.client._api.placeOrder(params)
            if not (resp and resp.get("status")):
                log.error(f"[SELL] Rejected: {resp}")
                return None
            order_id = resp["data"]["orderid"]
            fill     = self._confirm_fill(order_id, symbol, qty)
            if fill:
                pnl = (fill["avg_price"] - entry_price) * fill["filled_qty"]
                commission = fill["avg_price"] * fill["filled_qty"] * config.COMMISSION_PER_SIDE * 2
                pnl -= commission
                self.daily_pnl += pnl
                self._close_live_trade(symbol, fill["avg_price"], pnl, reason)
                telegram.trade_alert(symbol, "SELL", fill["avg_price"],
                                     fill["filled_qty"], pnl=pnl, reason=reason)
                log.info(f"[LIVE] CLOSED {symbol} | PnL=₹{pnl:+,.2f} | {reason}")
            return fill
        except Exception as exc:
            log.error(f"[SELL] Exception {symbol}: {exc}")
            return None

    def _save_live_trade(self, symbol, price, qty, sl, tp, order_id, confidence):
        now = datetime.now(tz=IST).isoformat()
        with get_db_connection(self.db) as conn:
            conn.execute("""
                INSERT INTO paper_trades
                (symbol,entry_type,entry_price,entry_time,quantity,
                 stop_loss,target,status,confidence)
                VALUES (?,?,?,?,?,?,?,?,?)
            """, (symbol, f"LIVE_BUY:{order_id}", price, now, qty,
                  sl, tp, "OPEN", confidence))

    def _close_live_trade(self, symbol, exit_price, pnl, reason):
        now = datetime.now(tz=IST).isoformat()
        with get_db_connection(self.db) as conn:
            conn.execute("""
                UPDATE paper_trades
                SET exit_price=?,exit_time=?,pnl=?,status='CLOSED',exit_reason=?
                WHERE symbol=? AND status='OPEN' AND entry_type LIKE 'LIVE_BUY%'
                ORDER BY id DESC LIMIT 1
            """, (exit_price, now, pnl, reason, symbol))


# ─────────────────────────────────────────────
# 3. LIVE POSITION MONITOR
# ─────────────────────────────────────────────

class LivePositionMonitor:
    """Track open positions and fire exits based on LTP."""

    def __init__(self, executor: LiveOrderExecutor):
        self.executor  = executor
        self.positions = {}   # symbol → {entry_price, qty, sl, tp}

    def add(self, symbol, entry_price, qty, sl, tp):
        self.positions[symbol] = {
            "entry_price": entry_price, "qty": qty, "sl": sl, "tp": tp
        }

    def check_all(self):
        for symbol, pos in list(self.positions.items()):
            ltp = self.executor._get_ltp(symbol)
            if ltp is None:
                continue
            reason = None
            if ltp <= pos["sl"]:
                reason = "STOP_LOSS"
            elif ltp >= pos["tp"]:
                reason = "TARGET"
            if reason:
                self.executor.place_sell_order(
                    symbol, pos["qty"], pos["entry_price"], reason
                )
                del self.positions[symbol]

    def squareoff_all(self):
        for symbol, pos in list(self.positions.items()):
            self.executor.place_sell_order(
                symbol, pos["qty"], pos["entry_price"], "SQUAREOFF"
            )
        self.positions.clear()


# ─────────────────────────────────────────────
# 4. MAIN LOOP
# ─────────────────────────────────────────────

def run_live_trading():
    log.info("=" * 60)
    log.info("STAGE 6: LIVE TRADING ENGINE")
    log.info("=" * 60)

    if not safety_gate():
        return

    client   = AngelOneClient()
    if not client.connect():
        log.error("[ERROR] Cannot connect to Angel One — aborting")
        return

    executor = LiveOrderExecutor(client, config.TRADING_DB_PATH)
    monitor  = LivePositionMonitor(executor)
    squaredoff_today = False

    while True:
        try:
            if not is_market_open():
                time.sleep(60)
                squaredoff_today = False
                continue

            # Force square-off
            if is_squareoff_time() and not squaredoff_today:
                log.info("[LIVE] Square-off time — closing all positions")
                monitor.squareoff_all()
                squaredoff_today = True
                time.sleep(300)
                continue

            # Daily loss breaker
            if executor.daily_pnl <= -config.MAX_DAILY_LOSS:
                log.warning(f"[LIVE] Daily loss limit hit: ₹{executor.daily_pnl:,.0f}. Stopping.")
                monitor.squareoff_all()
                telegram.send(f"⛔ Daily loss limit hit: ₹{executor.daily_pnl:,.0f}. Trading stopped.")
                break

            # Monitor existing positions
            monitor.check_all()

            # Signal check for new entries
            open_symbols = set(monitor.positions.keys())

            for symbol in config.WATCHLIST:
                if symbol in open_symbols:
                    continue
                if len(monitor.positions) >= config.MAX_POSITIONS:
                    break

                df_raw = load_ohlcv(config.TRADING_DB_PATH, symbol, "5minute", limit=300)
                if df_raw.empty:
                    continue
                df  = calculate_all(df_raw)
                sig = compute_signal(df, symbol, config.NEWS_DB_PATH)

                if sig["direction"] == 1:
                    price = sig["price"]
                    atr   = sig["atr"]
                    qty   = max(1, int((config.INITIAL_CAPITAL * 0.10) / price))
                    sl    = price - 2.0 * atr
                    tp    = price + 4.0 * atr
                    fill  = executor.place_buy_order(
                        symbol, qty, sl, tp, sig["confidence"]
                    )
                    if fill:
                        monitor.add(symbol, fill["avg_price"], fill["filled_qty"], sl, tp)

            time.sleep(60)   # 1-minute check cycle for live

        except KeyboardInterrupt:
            log.info("[LIVE] Interrupted — squaring off and exiting")
            monitor.squareoff_all()
            break
        except Exception as exc:
            log.error(f"[LIVE] Main loop error: {exc}")
            time.sleep(30)


if __name__ == "__main__":
    run_live_trading()
