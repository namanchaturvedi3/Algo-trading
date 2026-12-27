# =============================================================
# stage3_indicators.py
# Technical Indicators Engine — Calculates & Persists to DB
# =============================================================
# Run:  python stage3_indicators.py
# =============================================================

import numpy as np
import pandas as pd

import config
from utils import get_logger, get_db_connection
from stage2_market_data import load_ohlcv

log = get_logger("INDICATORS")


# ─────────────────────────────────────────────
# 1. INDICATOR CALCULATIONS
# ─────────────────────────────────────────────

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta    = close.diff()
    gain     = delta.where(delta > 0, 0.0)
    loss     = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(close: pd.Series, fast: int = 12, slow: int = 26,
         signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast    = close.ewm(span=fast,   adjust=False).mean()
    ema_slow    = close.ewm(span=slow,   adjust=False).mean()
    macd_line   = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram   = macd_line - signal_line
    return macd_line, signal_line, histogram


def bollinger_bands(close: pd.Series, period: int = 20,
                    num_std: float = 2.0):
    mid       = close.rolling(period).mean()
    std       = close.rolling(period).std()
    upper     = mid + num_std * std
    lower     = mid - num_std * std
    bandwidth = (upper - lower) / mid * 100
    pct_b     = (close - lower) / (upper - lower)
    return upper, mid, lower, bandwidth, pct_b


def sma(close: pd.Series, period: int) -> pd.Series:
    return close.rolling(period).mean()


def ema(close: pd.Series, period: int) -> pd.Series:
    return close.ewm(span=period, adjust=False).mean()


def atr(high: pd.Series, low: pd.Series,
        close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()


# ─────────────────────────────────────────────
# 2. COMBINED CALCULATION
# ─────────────────────────────────────────────

def calculate_all(df: pd.DataFrame) -> pd.DataFrame:
    """Attach all indicators to a copy of the OHLCV DataFrame."""
    out = df.copy()

    out["RSI_14"]         = rsi(out["close"])

    macd_l, sig, hist     = macd(out["close"])
    out["MACD"]           = macd_l
    out["MACD_Signal"]    = sig
    out["MACD_Histogram"] = hist

    bb_u, bb_m, bb_l, bw, pb = bollinger_bands(out["close"])
    out["BB_Upper"]       = bb_u
    out["BB_Middle"]      = bb_m
    out["BB_Lower"]       = bb_l
    out["BB_Bandwidth"]   = bw
    out["BB_Percent"]     = pb

    for p in [10, 20, 50, 200]:
        out[f"SMA_{p}"] = sma(out["close"], p)
        out[f"EMA_{p}"] = ema(out["close"], p)

    out["ATR_14"]         = atr(out["high"], out["low"], out["close"])
    out["OBV"]            = obv(out["close"], out["volume"])
    out["Volume_SMA_20"]  = sma(out["volume"].astype(float), 20)

    # Derived
    out["Price_Change_Pct"] = out["close"].pct_change() * 100
    out["HL_Range_Pct"]     = (out["high"] - out["low"]) / out["close"] * 100
    out["Close_Position"]   = (
        (out["close"] - out["low"]) /
        (out["high"] - out["low"]).replace(0, np.nan)
    )
    return out


# ─────────────────────────────────────────────
# 3. SAVE INDICATORS TO DB
# ─────────────────────────────────────────────

def save_indicators(db_path: str, df: pd.DataFrame,
                    symbol: str, timeframe: str) -> dict:
    """Persist computed indicators to technical_indicators table."""
    inserted, updated, errors = 0, 0, 0

    # Need timestamp column from DB (integer epoch)
    with get_db_connection(db_path) as conn:
        ts_map = dict(conn.execute("""
            SELECT timestamp_dt, timestamp FROM ohlcv_data
            WHERE symbol=? AND timeframe=?
        """, (symbol, timeframe)).fetchall())

    with get_db_connection(db_path) as conn:
        for idx, row in df.iterrows():
            ts_str = str(idx)
            ts     = ts_map.get(ts_str)
            if ts is None:
                continue
            try:
                conn.execute("""
                    INSERT OR REPLACE INTO technical_indicators
                    (symbol,timeframe,timestamp,timestamp_dt,
                     rsi_14,macd,macd_signal,macd_histogram,
                     bb_upper,bb_middle,bb_lower,bb_bandwidth,bb_percent,
                     sma_10,sma_20,sma_50,sma_200,
                     ema_10,ema_20,ema_50,ema_200,
                     atr_14,obv,volume_sma_20)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    symbol, timeframe, int(ts), ts_str,
                    _f(row, "RSI_14"), _f(row, "MACD"), _f(row, "MACD_Signal"),
                    _f(row, "MACD_Histogram"),
                    _f(row, "BB_Upper"), _f(row, "BB_Middle"), _f(row, "BB_Lower"),
                    _f(row, "BB_Bandwidth"), _f(row, "BB_Percent"),
                    _f(row, "SMA_10"), _f(row, "SMA_20"), _f(row, "SMA_50"),
                    _f(row, "SMA_200"),
                    _f(row, "EMA_10"), _f(row, "EMA_20"), _f(row, "EMA_50"),
                    _f(row, "EMA_200"),
                    _f(row, "ATR_14"), _f(row, "OBV"), _f(row, "Volume_SMA_20"),
                ))
                inserted += 1
            except Exception as exc:
                log.error(f"[DB] Indicator save error at {ts_str}: {exc}")
                errors += 1

    log.info(f"[OK] {symbol}: {inserted} indicator rows saved, {errors} errors")
    return {"inserted": inserted, "errors": errors}


def _f(row, col) -> float | None:
    """Safe float extraction — returns None for NaN."""
    v = row.get(col)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return float(v)


# ─────────────────────────────────────────────
# 4. MAIN
# ─────────────────────────────────────────────

def run_indicators_pipeline(symbols: list[str] = None,
                             timeframe: str = "5minute"):
    log.info("=" * 60)
    log.info("STAGE 3: TECHNICAL INDICATORS ENGINE")
    log.info("=" * 60)

    symbols = symbols or config.WATCHLIST

    for symbol in symbols:
        log.info(f"[INFO] Processing {symbol}...")
        df = load_ohlcv(config.TRADING_DB_PATH, symbol, timeframe, limit=5000)
        if df.empty:
            log.warning(f"[WARN] No OHLCV data for {symbol} — run Stage 2 first")
            continue

        df_ind = calculate_all(df)
        save_indicators(config.TRADING_DB_PATH, df_ind, symbol, timeframe)

        # Log latest signal snapshot
        latest = df_ind.iloc[-1]
        log.info(
            f"[SNAPSHOT] {symbol} | "
            f"Close={latest['close']:.2f} | "
            f"RSI={latest['RSI_14']:.1f} | "
            f"MACD={latest['MACD']:.3f} | "
            f"BB%={latest['BB_Percent']:.2f}"
        )

    log.info("[OK] Stage 3 complete.")


if __name__ == "__main__":
    run_indicators_pipeline()
