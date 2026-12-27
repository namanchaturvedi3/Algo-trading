# =============================================================
# stage2_market_data.py
# OHLCV Market Data Engine — Angel One SmartAPI
# =============================================================
# Run:  python stage2_market_data.py
# =============================================================

import pandas as pd
import sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import config
from utils import get_logger, get_db_connection, is_market_open

log = get_logger("MARKET_DATA")
IST = ZoneInfo("Asia/Kolkata")

# ─────────────────────────────────────────────
# 1. DATABASE SETUP
# ─────────────────────────────────────────────

def init_trading_db(db_path: str):
    with get_db_connection(db_path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS ohlcv_data (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol       TEXT    NOT NULL,
            timeframe    TEXT    NOT NULL,
            timestamp    INTEGER NOT NULL,
            timestamp_dt TEXT    NOT NULL,
            open         REAL    NOT NULL,
            high         REAL    NOT NULL,
            low          REAL    NOT NULL,
            close        REAL    NOT NULL,
            volume       INTEGER NOT NULL,
            market_cap   TEXT,
            sector       TEXT,
            UNIQUE(symbol, timeframe, timestamp)
        );

        CREATE TABLE IF NOT EXISTS technical_indicators (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol         TEXT    NOT NULL,
            timeframe      TEXT    NOT NULL,
            timestamp      INTEGER NOT NULL,
            timestamp_dt   TEXT,
            rsi_14         REAL, macd REAL, macd_signal REAL,
            macd_histogram REAL, bb_upper REAL, bb_middle REAL,
            bb_lower REAL, bb_bandwidth REAL, bb_percent REAL,
            sma_10 REAL, sma_20 REAL, sma_50 REAL, sma_200 REAL,
            ema_10 REAL, ema_20 REAL, ema_50 REAL, ema_200 REAL,
            atr_14 REAL, obv REAL, volume_sma_20 REAL,
            UNIQUE(symbol, timeframe, timestamp),
            FOREIGN KEY (symbol, timeframe, timestamp)
                REFERENCES ohlcv_data(symbol, timeframe, timestamp)
        );

        CREATE TABLE IF NOT EXISTS paper_trades (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol       TEXT    NOT NULL,
            entry_type   TEXT    NOT NULL,
            entry_price  REAL    NOT NULL,
            entry_time   TEXT    NOT NULL,
            exit_price   REAL,
            exit_time    TEXT,
            quantity     INTEGER NOT NULL,
            stop_loss    REAL,
            target       REAL,
            pnl          REAL,
            status       TEXT    DEFAULT 'OPEN',
            exit_reason  TEXT,
            confidence   REAL,
            created_at   TEXT    DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_tf   ON ohlcv_data(symbol, timeframe);
        CREATE INDEX IF NOT EXISTS idx_ohlcv_ts          ON ohlcv_data(timestamp);
        CREATE INDEX IF NOT EXISTS idx_ti_symbol_tf      ON technical_indicators(symbol, timeframe);
        """)
    log.info(f"[OK] Trading DB initialised: {db_path}")


# ─────────────────────────────────────────────
# 2. ANGEL ONE CONNECTION
# ─────────────────────────────────────────────

class AngelOneClient:
    """Wrapper around SmartConnect with automatic session refresh."""

    SYMBOL_TOKEN_MAP = {
        # NSE symbol → Angel One instrument token
        "RELIANCE":    "2885",
        "TCS":         "11536",
        "HDFCBANK":    "1333",
        "INFY":        "1594",
        "ICICIBANK":   "4963",
        "HINDUNILVR":  "1394",
        "SBIN":        "3045",
        "AXISBANK":    "5900",
        "WIPRO":       "3787",
        "KOTAKBANK":   "1922",
        # Add more as needed
    }

    MARKET_CAP_TIER = {
        "RELIANCE": "large_cap", "TCS": "large_cap",
        "HDFCBANK": "large_cap", "INFY": "large_cap",
        "ICICIBANK": "large_cap", "HINDUNILVR": "large_cap",
        "SBIN": "large_cap", "AXISBANK": "large_cap",
    }

    TIMEFRAME_MAP = {
        "1minute": "ONE_MINUTE", "5minute": "FIVE_MINUTE",
        "15minute": "FIFTEEN_MINUTE", "1hour": "ONE_HOUR", "1day": "ONE_DAY",
    }

    def __init__(self):
        self._api   = None
        self._token = None

    def connect(self) -> bool:
        try:
            from SmartApi import SmartConnect
            import pyotp
            self._api = SmartConnect(api_key=config.ANGEL_API_KEY)
            totp    = pyotp.TOTP(config.ANGEL_TOTP_KEY).now()
            session = self._api.generateSession(
                config.ANGEL_CLIENT_CODE, config.ANGEL_PASSWORD, totp
            )
            if session and session.get("status"):
                raw_token   = session["data"].get("jwtToken", "")
                self._token = raw_token.replace("Bearer ", "")
                log.info("[OK] Angel One session established")
                return True
            log.error(f"[ERROR] Session failed: {session}")
            return False
        except Exception as exc:
            log.error(f"[ERROR] Angel One connect: {exc}")
            return False

    def fetch_candles(self, symbol: str, timeframe: str = "5minute",
                      days_back: int = 30) -> pd.DataFrame:
        """Fetch OHLCV candles and return as DataFrame."""
        if not self._api:
            raise RuntimeError("Not connected — call connect() first")

        token   = self.SYMBOL_TOKEN_MAP.get(symbol)
        if not token:
            raise ValueError(f"Symbol '{symbol}' not in SYMBOL_TOKEN_MAP")

        tf_str   = self.TIMEFRAME_MAP.get(timeframe, "FIVE_MINUTE")
        now      = datetime.now(tz=IST)
        from_dt  = (now - timedelta(days=days_back)).strftime("%Y-%m-%d %H:%M")
        to_dt    = now.strftime("%Y-%m-%d %H:%M")

        params = {
            "exchange":    "NSE",
            "symboltoken": token,
            "interval":    tf_str,
            "fromdate":    from_dt,
            "todate":      to_dt,
        }

        resp = self._api.getCandleData(params)
        if not resp or not resp.get("status"):
            log.error(f"[ERROR] getCandleData failed: {resp}")
            return pd.DataFrame()

        raw  = resp.get("data", [])
        if not raw:
            log.warning(f"[WARN] No candles returned for {symbol}")
            return pd.DataFrame()

        df = pd.DataFrame(raw, columns=["timestamp_dt", "open", "high", "low", "close", "volume"])
        df["timestamp_dt"] = pd.to_datetime(df["timestamp_dt"])
        df["timestamp"]    = df["timestamp_dt"].astype("int64") // 10**9
        df["symbol"]       = symbol
        df["timeframe"]    = timeframe
        df["market_cap"]   = self.MARKET_CAP_TIER.get(symbol, "unknown")
        df["sector"]       = "unknown"
        log.info(f"[OK] Fetched {len(df)} candles for {symbol} ({timeframe})")
        return df


# ─────────────────────────────────────────────
# 3. SAVE OHLCV
# ─────────────────────────────────────────────

def save_ohlcv(db_path: str, df: pd.DataFrame) -> dict:
    if df.empty:
        return {"inserted": 0, "skipped": 0}
    inserted, skipped = 0, 0
    with get_db_connection(db_path) as conn:
        for _, row in df.iterrows():
            try:
                conn.execute("""
                    INSERT OR IGNORE INTO ohlcv_data
                    (symbol,timeframe,timestamp,timestamp_dt,open,high,low,close,volume,market_cap,sector)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """, (row.symbol, row.timeframe, int(row.timestamp),
                      str(row.timestamp_dt), float(row.open), float(row.high),
                      float(row.low), float(row.close), int(row.volume),
                      row.market_cap, row.sector))
                changes = conn.execute("SELECT changes()").fetchone()[0]
                if changes:
                    inserted += 1
                else:
                    skipped += 1
            except Exception as exc:
                log.error(f"[DB] Row insert error: {exc}")
    log.info(f"[OK] {df['symbol'].iloc[0]}: {inserted} inserted, {skipped} skipped")
    return {"inserted": inserted, "skipped": skipped}


# ─────────────────────────────────────────────
# 4. LOAD FROM DB (used by other stages)
# ─────────────────────────────────────────────

def load_ohlcv(db_path: str, symbol: str, timeframe: str = "5minute",
               limit: int = 2000) -> pd.DataFrame:
    """Load OHLCV from SQLite, returns DataFrame sorted ASC by time."""
    with get_db_connection(db_path) as conn:
        df = pd.read_sql_query("""
            SELECT timestamp, timestamp_dt, open, high, low, close, volume,
                   symbol, market_cap, sector
            FROM ohlcv_data
            WHERE symbol=? AND timeframe=?
            ORDER BY timestamp ASC
            LIMIT ?
        """, conn, params=(symbol, timeframe, limit))
    if df.empty:
        log.warning(f"[WARN] No OHLCV data for {symbol} ({timeframe})")
        return df
    df["timestamp_dt"] = pd.to_datetime(df["timestamp_dt"])
    df = df.set_index("timestamp_dt")
    log.info(f"[OK] Loaded {len(df)} candles for {symbol} ({timeframe})")
    return df


# ─────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────

def run_market_data_pipeline(symbols: list[str] = None,
                              timeframe: str = "5minute",
                              days_back: int = 90):
    log.info("=" * 60)
    log.info("STAGE 2: MARKET DATA ENGINE")
    log.info("=" * 60)

    init_trading_db(config.TRADING_DB_PATH)

    symbols = symbols or config.WATCHLIST
    client  = AngelOneClient()
    if not client.connect():
        log.error("[ERROR] Cannot connect to Angel One — aborting Stage 2")
        return

    for symbol in symbols:
        try:
            df = client.fetch_candles(symbol, timeframe, days_back)
            if not df.empty:
                save_ohlcv(config.TRADING_DB_PATH, df)
        except Exception as exc:
            log.error(f"[ERROR] {symbol}: {exc}")

    log.info("[OK] Stage 2 complete.")


if __name__ == "__main__":
    run_market_data_pipeline(days_back=90)
