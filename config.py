# =============================================================
# config.py — Single Source of Truth for All Settings
# =============================================================
# All stages import from here. Never hardcode credentials
# in stage files. Add python-dotenv: pip install python-dotenv
# =============================================================

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root (works from any working directory)
_env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=_env_path)

def _require(key: str) -> str:
    """Get env var or raise a clear error if missing."""
    val = os.getenv(key)
    if not val or val.startswith("your_"):
        raise EnvironmentError(
            f"[CONFIG ERROR] '{key}' is not set in your .env file.\n"
            f"  → Copy .env.example to .env and fill in your real values."
        )
    return val

def _get(key: str, default: str = "") -> str:
    return os.getenv(key, default)

# ---- Angel One SmartAPI ----
ANGEL_API_KEY        = _require("ANGEL_API_KEY")
ANGEL_CLIENT_CODE    = _require("ANGEL_CLIENT_CODE")
ANGEL_PASSWORD       = _require("ANGEL_PASSWORD")
ANGEL_TOTP_KEY       = _require("ANGEL_TOTP_KEY")

# ---- Telegram ----
TELEGRAM_BOT_TOKEN   = _get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID     = _get("TELEGRAM_CHAT_ID", "")

# ---- LM Studio (FinGPT MT) ----
LM_STUDIO_URL        = _get("LM_STUDIO_URL", "http://192.168.29.61:1234/v1/chat/completions")
LLM_MODEL_NAME       = _get("LLM_MODEL_NAME", "fingpt-mt-llama3-8b-lora")
LLM_TEMPERATURE      = float(_get("LLM_TEMPERATURE", "0.1"))

# ---- Database Paths ----
NEWS_DB_PATH         = _get("NEWS_DB_PATH",    "data/news_data.db")
TRADING_DB_PATH      = _get("TRADING_DB_PATH", "data/trading.db")

# ---- Trading Mode ----
LIVE_TRADING_ENABLED = _get("LIVE_TRADING_ENABLED", "False").lower() == "true"
PAPER_TRADING        = _get("PAPER_TRADING",         "True").lower()  == "true"

# ---- Risk Parameters ----
INITIAL_CAPITAL          = float(_get("INITIAL_CAPITAL",          "100000"))
POSITION_SIZE_PERCENT    = float(_get("POSITION_SIZE_PERCENT",    "10"))
STOP_LOSS_PERCENT        = float(_get("STOP_LOSS_PERCENT",        "2.0"))
TARGET_PERCENT           = float(_get("TARGET_PERCENT",           "4.0"))
CONFIDENCE_THRESHOLD     = float(_get("CONFIDENCE_THRESHOLD",     "0.55"))
MAX_POSITIONS            = int(_get("MAX_POSITIONS",              "3"))
MAX_DAILY_LOSS           = float(_get("MAX_DAILY_LOSS",           "5000"))

# ---- NSE Brokerage / Transaction Costs ----
# NSE intraday approximate all-in cost per side (brokerage + STT + charges)
COMMISSION_PER_SIDE      = 0.0005   # 0.05% per side — conservative estimate
SLIPPAGE_TICKS           = 1        # 1 tick assumed slippage on entry/exit

# ---- Backtesting ----
BACKTEST_INITIAL_CAPITAL = INITIAL_CAPITAL
BACKTEST_COMMISSION      = COMMISSION_PER_SIDE

# ---- News Fetch ----
NEWS_FETCH_LIMIT         = int(_get("NEWS_FETCH_LIMIT",   "20"))
NEWS_PRIORITY_THRESHOLD  = int(_get("NEWS_PRIORITY_THRESHOLD", "3"))
FETCH_TIMEOUT            = int(_get("FETCH_TIMEOUT",      "10"))
MAX_RETRIES              = int(_get("MAX_RETRIES",         "3"))
RETRY_DELAY              = 2  # seconds

# ---- Logging ----
LOG_PATH                 = "logs/trading.log"
LOG_LEVEL                = _get("LOG_LEVEL", "INFO")

# ---- Market Hours (IST) ----
MARKET_OPEN_HOUR         = 9
MARKET_OPEN_MINUTE       = 15
MARKET_CLOSE_HOUR        = 15
MARKET_CLOSE_MINUTE      = 30
MARKET_SQUAREOFF_HOUR    = 15    # Force intraday square-off before close
MARKET_SQUAREOFF_MINUTE  = 15

# ---- Symbols to Trade ----
WATCHLIST = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY",
    "ICICIBANK", "HINDUNILVR", "SBIN", "AXISBANK",
]

# ---- NSE Holidays 2025/2026 (add more as announced) ----
# Format: "YYYY-MM-DD"
NSE_HOLIDAYS = {
    "2025-01-26", "2025-02-19", "2025-03-14", "2025-03-31",
    "2025-04-10", "2025-04-14", "2025-04-18", "2025-05-01",
    "2025-08-15", "2025-08-27", "2025-10-02", "2025-10-02",
    "2025-10-21", "2025-10-22", "2025-11-05", "2025-12-25",
    "2026-01-26", "2026-03-20", "2026-04-02", "2026-04-03",
    "2026-04-14", "2026-05-01", "2026-06-11",
}

# ---- Sanity check on startup ----
if __name__ == "__main__":
    print("[CONFIG] All settings loaded successfully.")
    print(f"  LM Studio URL : {LM_STUDIO_URL}")
    print(f"  LLM Model     : {LLM_MODEL_NAME}")
    print(f"  Trading DB    : {TRADING_DB_PATH}")
    print(f"  Live Trading  : {LIVE_TRADING_ENABLED}")
    print(f"  Commission    : {COMMISSION_PER_SIDE*100:.3f}% per side")
