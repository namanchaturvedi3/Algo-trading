# NSE Algorithmic Trading System

Multi-stage intraday trading pipeline for NSE equities.
Stack: Python · Angel One SmartAPI · FinBERT · FinGPT MT (LM Studio) · Backtesting.py · SQLite · Telegram

---

## Architecture

```
Stage 1  News Intelligence    (FinBERT + FinGPT MT + NER)
Stage 2  Market Data          (Angel One OHLCV via SmartAPI)
Stage 3  Technical Indicators (RSI, MACD, BB, ATR, OBV, MAs)
Stage 4  Backtesting          (Backtesting.py — no look-ahead, with commissions)
Stage 5  Paper Trading        (Simulated live — signals wired to news)
Stage 6  Live Trading         (Real orders — gated by manual confirm + circuit breakers)
```

---

## Setup

```bash
# 1. Clone / copy project files
cd trading_system

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure credentials
cp .env.example .env
# Edit .env — fill in Angel One keys, Telegram token, LM Studio URL

# 5. Load FinGPT MT in LM Studio
#    Model: FinGPT MT Llama 3 8B LoRA GGUF Q4_K_S
#    Start server at http://192.168.29.61:1234
#    Set LLM_MODEL_NAME in .env to match the model name shown in LM Studio

# 6. Verify config loads cleanly
python config.py
```

---

## Execution

### Daily Development Workflow (Jupyter optional)

```bash
# Collect 90 days of historical data (run once)
python stage2_market_data.py

# Compute indicators on collected data
python stage3_indicators.py

# Run backtest (single stock, then expand)
python stage4_backtest.py
# → Opens logs/backtest_RELIANCE.html in browser
# → Saves logs/trades_RELIANCE.csv
# → Saves logs/backtest_summary.json
```

### Paper Trading (scheduled, production-style)

```bash
# Runs news + data + indicators on schedule, paper trades every 5 min
python run_pipeline.py --mode paper
```

### Backtest Only (one-shot)

```bash
python run_pipeline.py --mode backtest
```

### Live Trading (after thorough paper testing)

```bash
# Set LIVE_TRADING_ENABLED=True in .env ONLY when ready
python run_pipeline.py --mode live
# → Will prompt: "Type 'CONFIRM LIVE TRADING' to proceed"
```

---

## File Structure

```
trading_system/
├── .env                    ← Your secrets (never commit)
├── .env.example            ← Template
├── .gitignore
├── requirements.txt
├── config.py               ← Single source of truth for all settings
├── utils.py                ← Logger, DB, IST market hours, Telegram
├── stage1_news_engine.py   ← RSS fetch + FinBERT + NER + FinGPT MT
├── stage2_market_data.py   ← OHLCV fetch + SQLite persistence
├── stage3_indicators.py    ← Technical indicators calculation + save
├── stage4_backtest.py      ← Backtesting.py strategy + walk-forward
├── stage5_paper_trading.py ← Paper trading loop
├── stage6_live_trading.py  ← Live trading (gated)
├── run_pipeline.py         ← APScheduler orchestrator
├── data/
│   ├── news_data.db        ← News + enrichment (auto-created)
│   └── trading.db          ← OHLCV + indicators + trades (auto-created)
└── logs/
    ├── trading.log
    ├── backtest_SYMBOL.html
    └── trades_SYMBOL.csv
```

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| FinBERT for sentiment | Calibrated probabilities; 5ms/article on CPU |
| FinGPT MT for reasoning | Domain-tuned; sector/impact/themes extraction |
| NER via regex map | More reliable than LLM ticker extraction |
| Backtesting.py | Enforces no look-ahead bias; built-in commission model |
| Next-bar entry | Signal fires on bar N → fill at bar N+1 open |
| ATR-based SL/TP | Adapts to current volatility vs fixed % |
| Walk-forward validation | Detects in-sample overfitting |
| APScheduler | Replaces Jupyter for production scheduling |
| WAL-mode SQLite | Safe concurrent reads during scheduled tasks |

---

## Checklist Before Going Live

- [ ] At least 3 months of paper trading with consistent positive Sharpe > 1.0
- [ ] Walk-forward test passes on out-of-sample data
- [ ] Max drawdown in paper trading within acceptable limit
- [ ] All credentials rotated (never shared/committed)
- [ ] Daily loss limit tested and confirmed working
- [ ] Square-off tested and confirmed working
- [ ] Order confirmation (fill check) tested in paper mode
- [ ] Telegram alerts working

---

## Watchlist (config.py)

RELIANCE · TCS · HDFCBANK · INFY · ICICIBANK · HINDUNILVR · SBIN · AXISBANK

Expand only after validating backtest + paper results per symbol.
