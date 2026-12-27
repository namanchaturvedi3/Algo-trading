# =============================================================
# run_pipeline.py
# Master Orchestrator — Schedules all stages via APScheduler
# =============================================================
# Replaces running Jupyter notebooks manually.
#
# Install:  pip install apscheduler
# Run:      python run_pipeline.py [--mode paper|backtest|data]
#
# Modes:
#   data      — Stage 1 (news) + Stage 2 (OHLCV) + Stage 3 (indicators)
#   backtest  — data + Stage 4 (backtest)
#   paper     — data on schedule + Stage 5 in loop (default)
#   live      — data on schedule + Stage 6 in loop (requires LIVE_TRADING_ENABLED=True)
# =============================================================

import sys
import argparse
import signal
import time
from zoneinfo import ZoneInfo

import config
from utils import get_logger, is_market_open, telegram

log = get_logger("ORCHESTRATOR")
IST = ZoneInfo("Asia/Kolkata")

try:
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger
    SCHEDULER_AVAILABLE = True
except ImportError:
    SCHEDULER_AVAILABLE = False
    log.warning("[WARN] apscheduler not installed. Run: pip install apscheduler")


# ─────────────────────────────────────────────
# TASK WRAPPERS (each catches its own errors)
# ─────────────────────────────────────────────

def task_news():
    try:
        from stage1_news_engine import run_news_pipeline
        log.info("[SCHED] Running Stage 1: News")
        run_news_pipeline()
    except Exception as exc:
        log.error(f"[SCHED] Stage 1 error: {exc}")

def task_market_data():
    try:
        from stage2_market_data import run_market_data_pipeline
        log.info("[SCHED] Running Stage 2: Market Data")
        run_market_data_pipeline(timeframe="5minute", days_back=1)
    except Exception as exc:
        log.error(f"[SCHED] Stage 2 error: {exc}")

def task_indicators():
    try:
        from stage3_indicators import run_indicators_pipeline
        log.info("[SCHED] Running Stage 3: Indicators")
        run_indicators_pipeline()
    except Exception as exc:
        log.error(f"[SCHED] Stage 3 error: {exc}")

def task_paper_signals():
    """Single-iteration paper trading signal check (scheduler version)."""
    try:
        if not is_market_open():
            return
        from stage2_market_data import load_ohlcv
        from stage3_indicators import calculate_all
        from stage5_paper_trading import compute_signal, PaperPositionManager
        pm = PaperPositionManager(config.TRADING_DB_PATH)
        for symbol in config.WATCHLIST:
            df_raw = load_ohlcv(config.TRADING_DB_PATH, symbol, "5minute", limit=300)
            if df_raw.empty:
                continue
            df  = calculate_all(df_raw)
            # Check exits
            pm.check_exits(symbol, df_raw.iloc[-1])
            # Check entry
            sig = compute_signal(df, symbol, config.NEWS_DB_PATH)
            if sig["direction"] == 1:
                already = any(p["symbol"] == symbol for p in pm.open_positions)
                if not already:
                    pm.open_position(symbol, sig)
    except Exception as exc:
        log.error(f"[SCHED] Paper signal error: {exc}")


# ─────────────────────────────────────────────
# SCHEDULER SETUP
# ─────────────────────────────────────────────

def build_scheduler(mode: str) -> "BlockingScheduler":
    sched = BlockingScheduler(timezone="Asia/Kolkata")

    # ── Data tasks (run every market day) ──────────────────────

    # News: every 30 min between 8:30 and 15:45 IST
    sched.add_job(task_news, CronTrigger(
        day_of_week="mon-fri",
        hour="8-15", minute="*/30",
        timezone="Asia/Kolkata",
    ), id="news", name="News Intelligence")

    # Market data: fetch intraday candles every 5 min during market hours
    sched.add_job(task_market_data, CronTrigger(
        day_of_week="mon-fri",
        hour="9-15", minute="*/5",
        timezone="Asia/Kolkata",
    ), id="ohlcv", name="Market Data")

    # Indicators: recalculate every 5 min (right after data fetch)
    sched.add_job(task_indicators, CronTrigger(
        day_of_week="mon-fri",
        hour="9-15", minute="1-59/5",   # offset by 1 min from data fetch
        timezone="Asia/Kolkata",
    ), id="indicators", name="Indicators")

    # ── Trading tasks ───────────────────────────────────────────
    if mode == "paper":
        sched.add_job(task_paper_signals, CronTrigger(
            day_of_week="mon-fri",
            hour="9-15", minute="2-59/5",  # offset by 2 min
            timezone="Asia/Kolkata",
        ), id="paper", name="Paper Trading Signals")
        log.info("[SCHED] Paper trading signals scheduled (every 5 min 9:02–15:30 IST)")

    return sched


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="NSE Trading System Orchestrator")
    parser.add_argument(
        "--mode",
        choices=["data", "backtest", "paper", "live"],
        default="paper",
        help="Execution mode (default: paper)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run data pipeline once and exit (useful for testing)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    log.info("=" * 60)
    log.info(f"TRADING SYSTEM ORCHESTRATOR — mode={args.mode.upper()}")
    log.info("=" * 60)

    # ── One-shot modes ──────────────────────────────────────────
    if args.once or args.mode == "backtest":
        log.info("[INFO] Running full data pipeline once...")
        task_news()
        task_market_data()
        task_indicators()

        if args.mode == "backtest":
            from stage4_backtest import run_backtest_pipeline
            run_backtest_pipeline(
                symbols          = config.WATCHLIST,
                run_optimization = True,
                run_walkforward  = True,
            )
        log.info("[INFO] Done.")
        return

    if args.mode == "live":
        log.warning("[WARN] Live mode: starting scheduler + live trading engine")
        if not config.LIVE_TRADING_ENABLED:
            log.error("[ERROR] Set LIVE_TRADING_ENABLED=True in .env first")
            sys.exit(1)
        from stage6_live_trading import run_live_trading
        # Run data tasks once before going live
        task_news()
        task_market_data()
        task_indicators()
        run_live_trading()   # blocking
        return

    # ── Scheduled modes (data / paper) ─────────────────────────
    if not SCHEDULER_AVAILABLE:
        log.error("[ERROR] apscheduler not installed. pip install apscheduler")
        sys.exit(1)

    sched = build_scheduler(args.mode)

    def _shutdown(sig, frame):
        log.info("[INFO] Shutdown signal received — stopping scheduler")
        sched.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    log.info("[OK] Scheduler started. Press Ctrl+C to stop.")
    log.info("[INFO] Scheduled jobs:")
    for job in sched.get_jobs():
        log.info(f"  {job.name:<30} next run: {job.next_run_time}")

    telegram.send(f"🚀 Trading system started — mode: {args.mode.upper()}")
    sched.start()


if __name__ == "__main__":
    main()
