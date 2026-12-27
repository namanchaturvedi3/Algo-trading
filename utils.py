# =============================================================
# utils.py — Shared Utilities for All Stages
# =============================================================
# Import from here in every stage file:
#   from utils import get_logger, get_db_connection, is_market_open
# =============================================================

import os
import logging
import sqlite3
import requests
from datetime import datetime, date
from contextlib import contextmanager
from zoneinfo import ZoneInfo          # Python 3.9+; else: pip install tzdata

import config

# ─────────────────────────────────────────────
# 1. LOGGER
# ─────────────────────────────────────────────

os.makedirs("logs", exist_ok=True)
os.makedirs("data", exist_ok=True)

def get_logger(name: str = "TRADING") -> logging.Logger:
    """
    Return a module-level logger with file + console handlers.
    Safe to call multiple times — won't add duplicate handlers.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # Already configured

    logger.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))

    fmt = logging.Formatter(
        "%(asctime)s | %(name)-12s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(config.LOG_PATH, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ─────────────────────────────────────────────
# 2. DATABASE
# ─────────────────────────────────────────────

@contextmanager
def get_db_connection(db_path: str, timeout: float = 10.0):
    """
    Thread-safe SQLite context manager with WAL mode enabled.
    Commits on clean exit, rolls back on exception.
    """
    conn = sqlite3.connect(db_path, timeout=timeout)
    conn.row_factory = sqlite3.Row
    # WAL mode allows concurrent reads alongside a single writer
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")   # ms
    try:
        yield conn
        conn.commit()
    except Exception as exc:
        conn.rollback()
        get_logger().error(f"[DB] Transaction rolled back: {exc}")
        raise
    finally:
        conn.close()


# ─────────────────────────────────────────────
# 3. MARKET HOURS (IST-aware)
# ─────────────────────────────────────────────

IST = ZoneInfo("Asia/Kolkata")

def _now_ist() -> datetime:
    return datetime.now(tz=IST)

def is_market_open() -> bool:
    """Return True only during NSE trading hours (IST, weekdays, non-holidays)."""
    now = _now_ist()
    today_str = now.strftime("%Y-%m-%d")

    if now.weekday() >= 5:                    # Saturday / Sunday
        return False
    if today_str in config.NSE_HOLIDAYS:      # NSE holiday
        return False

    open_time  = now.replace(hour=config.MARKET_OPEN_HOUR,
                             minute=config.MARKET_OPEN_MINUTE,
                             second=0, microsecond=0)
    close_time = now.replace(hour=config.MARKET_CLOSE_HOUR,
                             minute=config.MARKET_CLOSE_MINUTE,
                             second=0, microsecond=0)
    return open_time <= now <= close_time

def is_squareoff_time() -> bool:
    """True when intraday positions must be squared off (15:15 IST)."""
    now = _now_ist()
    sq = now.replace(hour=config.MARKET_SQUAREOFF_HOUR,
                     minute=config.MARKET_SQUAREOFF_MINUTE,
                     second=0, microsecond=0)
    close = now.replace(hour=config.MARKET_CLOSE_HOUR,
                        minute=config.MARKET_CLOSE_MINUTE,
                        second=0, microsecond=0)
    return sq <= now <= close

def get_market_status() -> str:
    now = _now_ist()
    today_str = now.strftime("%Y-%m-%d")
    if now.weekday() >= 5:
        return "CLOSED (Weekend)"
    if today_str in config.NSE_HOLIDAYS:
        return "CLOSED (NSE Holiday)"
    open_time  = now.replace(hour=9,  minute=15, second=0, microsecond=0)
    close_time = now.replace(hour=15, minute=30, second=0, microsecond=0)
    if now < open_time:
        return f"PRE-MARKET (opens {open_time.strftime('%H:%M')} IST)"
    if now > close_time:
        return f"CLOSED (closed {close_time.strftime('%H:%M')} IST)"
    return f"OPEN (closes {close_time.strftime('%H:%M')} IST)"


# ─────────────────────────────────────────────
# 4. TELEGRAM NOTIFIER
# ─────────────────────────────────────────────

class TelegramNotifier:
    """
    Sends trade and signal alerts via Telegram Bot API.
    Gracefully disabled if credentials are not configured.
    """

    def __init__(self):
        self.token   = config.TELEGRAM_BOT_TOKEN
        self.chat_id = config.TELEGRAM_CHAT_ID
        self.enabled = bool(self.token and self.chat_id
                            and not self.token.startswith("your_"))
        self._log = get_logger("TELEGRAM")
        if self.enabled:
            self._log.info("[OK] Telegram notifier enabled")
        else:
            self._log.warning("[WARN] Telegram not configured — notifications disabled")

    def send(self, message: str) -> bool:
        if not self.enabled:
            return False
        try:
            url  = f"https://api.telegram.org/bot{self.token}/sendMessage"
            resp = requests.post(
                url,
                json={"chat_id": self.chat_id,
                      "text": message,
                      "parse_mode": "HTML"},
                timeout=10,
            )
            if resp.status_code == 200:
                return True
            self._log.warning(f"[WARN] Telegram API {resp.status_code}: {resp.text[:200]}")
        except Exception as exc:
            self._log.error(f"[ERROR] Telegram send failed: {exc}")
        return False

    def trade_alert(self, symbol: str, action: str, price: float,
                    qty: int, pnl: float = 0.0, reason: str = "") -> bool:
        emoji  = "🟢" if action == "BUY" else ("🔴" if action == "SELL" else "⚪")
        mode   = "PAPER" if config.PAPER_TRADING else "LIVE"
        pnl_ln = f"\n💰 P&L: ₹{pnl:,.2f}" if pnl != 0 else ""
        msg = (
            f"{emoji} <b>{mode} {action}</b>\n\n"
            f"📈 Symbol : {symbol}\n"
            f"💵 Price  : ₹{price:.2f}\n"
            f"📊 Qty    : {qty}\n"
            f"💼 Value  : ₹{price*qty:,.0f}\n"
            f"📝 Reason : {reason}{pnl_ln}\n\n"
            f"⏰ {_now_ist().strftime('%Y-%m-%d %H:%M:%S')} IST"
        )
        return self.send(msg)

    def signal_alert(self, symbol: str, action: str,
                     confidence: float, price: float) -> bool:
        emoji = "🟢" if action == "BUY" else ("🔴" if action == "SELL" else "⚪")
        msg = (
            f"{emoji} <b>SIGNAL</b>\n\n"
            f"📈 Symbol     : {symbol}\n"
            f"📊 Action     : {action}\n"
            f"🎯 Confidence : {confidence*100:.0f}%\n"
            f"💰 Price      : ₹{price:.2f}\n\n"
            f"⏰ {_now_ist().strftime('%Y-%m-%d %H:%M:%S')} IST"
        )
        return self.send(msg)

    def daily_report(self, pnl: float, trades: int,
                     win_rate: float, capital: float) -> bool:
        emoji = "📈" if pnl >= 0 else "📉"
        sign  = "+" if pnl >= 0 else ""
        msg = (
            f"{emoji} <b>DAILY REPORT</b>\n\n"
            f"💰 P&L     : {sign}₹{pnl:,.2f}\n"
            f"📊 Trades  : {trades}\n"
            f"🎯 Win Rate: {win_rate:.1f}%\n"
            f"💵 Capital : ₹{capital:,.0f}\n\n"
            f"📅 {_now_ist().strftime('%Y-%m-%d')} IST"
        )
        return self.send(msg)


# ─────────────────────────────────────────────
# 5. RETRY HELPER
# ─────────────────────────────────────────────

import time

def retry(func, retries: int = 3, delay: float = 2.0, exceptions=(Exception,)):
    """Call func up to `retries` times on specified exceptions."""
    logger = get_logger()
    for attempt in range(1, retries + 1):
        try:
            return func()
        except exceptions as exc:
            logger.warning(f"[RETRY] Attempt {attempt}/{retries} failed: {exc}")
            if attempt < retries:
                time.sleep(delay)
    raise RuntimeError(f"All {retries} retries exhausted")


# Shared singleton (import this in other modules)
telegram = TelegramNotifier()
