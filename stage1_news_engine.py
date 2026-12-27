# =============================================================
# stage1_news_engine.py
# News Intelligence Engine — FinBERT + FinGPT MT + NER
# =============================================================
# Architecture:
#   FinBERT  → Fast, calibrated sentiment classification
#   FinGPT MT→ Deep reasoning: tickers, sector, impact, context
#   NER      → NSE symbol extraction via curated regex map
#
# Run:  python stage1_news_engine.py
# =============================================================

import re
import json
import time
import hashlib
import sqlite3
import feedparser
import requests
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime, timezone

import config
from utils import get_logger, get_db_connection, retry

log = get_logger("NEWS")

# ─────────────────────────────────────────────
# 1. FINBERT — LOCAL SENTIMENT PIPELINE
# ─────────────────────────────────────────────
# ProsusAI/finbert is a BERT model fine-tuned on financial phrasebank.
# Loads once at startup, runs in ~5ms per headline on CPU.
# Outputs calibrated probabilities: positive / negative / neutral

try:
    from transformers import pipeline as hf_pipeline
    _finbert = hf_pipeline(
        "text-classification",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
        top_k=None,           # return all class probabilities
        truncation=True,
        max_length=512,
    )
    FINBERT_AVAILABLE = True
    log.info("[OK] FinBERT loaded (ProsusAI/finbert)")
except Exception as exc:
    _finbert = None
    FINBERT_AVAILABLE = False
    log.warning(f"[WARN] FinBERT unavailable ({exc}). "
                "Install: pip install transformers torch sentencepiece")


def finbert_sentiment(text: str) -> dict:
    """
    Returns calibrated sentiment probabilities from FinBERT.
    {label: 'positive'|'negative'|'neutral', score: float,
     positive: float, negative: float, neutral: float}
    """
    if not FINBERT_AVAILABLE or not text:
        return {"label": "neutral", "score": 0.5,
                "positive": 0.33, "negative": 0.33, "neutral": 0.34}
    try:
        results = _finbert(text[:512])[0]   # list of {label, score}
        probs = {r["label"]: r["score"] for r in results}
        best  = max(probs, key=probs.get)
        return {
            "label":    best,
            "score":    probs[best],
            "positive": probs.get("positive", 0.0),
            "negative": probs.get("negative", 0.0),
            "neutral":  probs.get("neutral",  0.0),
        }
    except Exception as exc:
        log.error(f"[FinBERT] Inference error: {exc}")
        return {"label": "neutral", "score": 0.5,
                "positive": 0.33, "negative": 0.33, "neutral": 0.34}


# ─────────────────────────────────────────────
# 2. NSE TICKER NER — REGEX + CURATED MAP
# ─────────────────────────────────────────────
# Maps company names / brands → NSE symbol.
# Extend this dict as needed for your watchlist.

NSE_ENTITY_MAP = {
    # Reliance Group
    "reliance industries": "RELIANCE", "reliance": "RELIANCE",
    "jio": "RELIANCE", "jiomart": "RELIANCE",
    # TCS
    "tata consultancy": "TCS", "tcs": "TCS",
    # HDFC Group
    "hdfc bank": "HDFCBANK", "hdfcbank": "HDFCBANK",
    "hdfc life": "HDFCLIFE", "hdfc amc": "HDFCAMC",
    # Infosys
    "infosys": "INFY", "infy": "INFY",
    # ICICI
    "icici bank": "ICICIBANK", "icici": "ICICIBANK",
    "icici prudential": "ICICIPRULI",
    # SBI
    "state bank of india": "SBIN", "sbi": "SBIN",
    # Axis Bank
    "axis bank": "AXISBANK",
    # Wipro
    "wipro": "WIPRO",
    # HUL
    "hindustan unilever": "HINDUNILVR", "hul": "HINDUNILVR",
    # Kotak
    "kotak mahindra": "KOTAKBANK", "kotak": "KOTAKBANK",
    # Asian Paints
    "asian paints": "ASIANPAINT",
    # Bajaj
    "bajaj finance": "BAJFINANCE", "bajaj finserv": "BAJAJFINSV",
    "bajaj auto": "BAJAJ-AUTO",
    # Maruti
    "maruti suzuki": "MARUTI", "maruti": "MARUTI",
    # Sun Pharma
    "sun pharma": "SUNPHARMA", "sun pharmaceutical": "SUNPHARMA",
    # Tata Motors
    "tata motors": "TATAMOTORS", "jaguar land rover": "TATAMOTORS",
    # Tata Steel
    "tata steel": "TATASTEEL",
    # L&T
    "larsen": "LT", "l&t": "LT", "larsen & toubro": "LT",
    # ITC
    "itc": "ITC",
    # Tech Mahindra
    "tech mahindra": "TECHM",
    # HCL
    "hcl technologies": "HCLTECH", "hcl tech": "HCLTECH",
    # Nestle
    "nestle india": "NESTLEIND", "nestle": "NESTLEIND",
    # Ultra Tech
    "ultratech cement": "ULTRACEMCO",
    # Power Grid
    "power grid": "POWERGRID",
    # NTPC
    "ntpc": "NTPC",
    # Adani Group
    "adani ports": "ADANIPORTS", "adani enterprises": "ADANIENT",
    "adani green": "ADANIGREEN", "adani total gas": "ATGL",
    "adani transmission": "ADANITRANS",
    # Add more as needed
}

def extract_tickers_from_text(text: str) -> list[str]:
    """
    Extract NSE tickers from text using the entity map.
    Returns deduplicated list. O(n) over entity map.
    """
    text_lower = text.lower()
    found = set()
    for name, symbol in NSE_ENTITY_MAP.items():
        if name in text_lower:
            found.add(symbol)
    return sorted(found)


# ─────────────────────────────────────────────
# 3. FINGPT MT — DEEP REASONING VIA LM STUDIO
# ─────────────────────────────────────────────

_SYSTEM_PROMPT = """You are FinGPT, an expert financial analyst specialising in Indian equity markets (NSE/BSE).
Analyse the news item and return ONLY a valid JSON object — no markdown, no preamble, no explanation outside the JSON.

JSON schema:
{
  "sector": "<IT|Banking|FMCG|Auto|Energy|Pharma|Metals|Infra|Telecom|Other>",
  "impact": "<high|medium|low>",
  "impact_reason": "<one sentence>",
  "key_themes": ["<theme1>", "<theme2>"],
  "time_sensitivity": "<immediate|short_term|long_term>",
  "confidence": <0.0–1.0>,
  "reasoning": "<2-3 sentence analytical rationale>"
}"""

def fingpt_analyze(title: str, summary: str, finbert_result: dict) -> dict:
    """
    Call FinGPT MT via LM Studio for deep structured analysis.
    FinBERT sentiment is passed as context so FinGPT can focus on
    sector/impact/reasoning rather than re-doing sentiment.
    """
    sentiment_hint = (
        f"FinBERT pre-classification: {finbert_result['label']} "
        f"(positive={finbert_result['positive']:.2f}, "
        f"negative={finbert_result['negative']:.2f})"
    )
    user_content = (
        f"NEWS TITLE: {title}\n\n"
        f"SUMMARY: {summary[:800]}\n\n"
        f"{sentiment_hint}\n\n"
        "Return the JSON analysis now."
    )
    payload = {
        "model": config.LLM_MODEL_NAME,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ],
        "temperature": config.LLM_TEMPERATURE,
        "max_tokens":  512,
    }
    try:
        resp = requests.post(
            config.LM_STUDIO_URL, json=payload,
            timeout=config.FETCH_TIMEOUT * 3,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()

        # Strip markdown fences if model wraps JSON in ```
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$",        "", raw)

        return json.loads(raw)
    except json.JSONDecodeError as exc:
        log.warning(f"[FinGPT] JSON parse error: {exc} | raw: {raw[:200]}")
    except Exception as exc:
        log.error(f"[FinGPT] API error: {exc}")

    # Graceful fallback
    return {
        "sector": "Other", "impact": "low",
        "impact_reason": "FinGPT unavailable",
        "key_themes": [], "time_sensitivity": "short_term",
        "confidence": 0.3, "reasoning": "LLM analysis failed; using FinBERT only.",
    }


# ─────────────────────────────────────────────
# 4. DATABASE SETUP
# ─────────────────────────────────────────────

def init_news_db(db_path: str):
    with get_db_connection(db_path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS news_raw (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            content_hash TEXT    UNIQUE NOT NULL,
            title        TEXT    NOT NULL,
            summary      TEXT,
            source       TEXT,
            category     TEXT,
            url          TEXT,
            published_at TEXT,
            fetched_at   TEXT    NOT NULL
        );

        CREATE TABLE IF NOT EXISTS news_enriched (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            content_hash     TEXT UNIQUE NOT NULL,
            -- FinBERT (calibrated)
            finbert_label    TEXT,
            finbert_positive REAL,
            finbert_negative REAL,
            finbert_neutral  REAL,
            -- Composite sentiment for strategy use (-1 to +1)
            sentiment_score  REAL,
            -- FinGPT deep analysis
            tickers          TEXT,   -- JSON array
            sector           TEXT,
            impact           TEXT,
            impact_reason    TEXT,
            key_themes       TEXT,   -- JSON array
            time_sensitivity TEXT,
            llm_confidence   REAL,
            reasoning        TEXT,
            -- Meta
            processed_at     TEXT,
            FOREIGN KEY (content_hash) REFERENCES news_raw(content_hash)
        );

        CREATE INDEX IF NOT EXISTS idx_news_raw_fetched    ON news_raw(fetched_at);
        CREATE INDEX IF NOT EXISTS idx_news_enriched_score ON news_enriched(sentiment_score);
        CREATE INDEX IF NOT EXISTS idx_news_enriched_hash  ON news_enriched(content_hash);
        """)
    log.info(f"[OK] News DB initialised: {db_path}")


# ─────────────────────────────────────────────
# 5. RSS NEWS SOURCES
# ─────────────────────────────────────────────

RSS_SOURCES = [
    {"url": "https://economictimes.indiatimes.com/markets/rss.cms",   "source": "Economic Times", "category": "markets"},
    {"url": "https://www.moneycontrol.com/rss/MCtopnews.xml",          "source": "Moneycontrol",   "category": "general"},
    {"url": "https://feeds.feedburner.com/ndtvprofit-latest",          "source": "NDTV Profit",    "category": "markets"},
    {"url": "https://www.livemint.com/rss/markets",                    "source": "Livemint",       "category": "markets"},
    {"url": "https://www.businesstoday.in/rss/story",                  "source": "Business Today", "category": "general"},
]

def fetch_rss(source: dict, limit: int = 20) -> list[dict]:
    """Fetch and parse RSS feed into raw items."""
    items = []
    try:
        feed = feedparser.parse(source["url"])
        for entry in feed.entries[:limit]:
            title   = entry.get("title", "").strip()
            summary = BeautifulSoup(
                entry.get("summary", entry.get("description", "")),
                "html.parser"
            ).get_text(" ", strip=True)
            url     = entry.get("link", "")
            pub     = entry.get("published", entry.get("updated", ""))
            content = f"{title} {summary}"
            h       = hashlib.md5(content.encode()).hexdigest()
            items.append({
                "content_hash": h,
                "title":        title,
                "summary":      summary[:1000],
                "source":       source["source"],
                "category":     source["category"],
                "url":          url,
                "published_at": pub,
                "fetched_at":   datetime.now(timezone.utc).isoformat(),
            })
    except Exception as exc:
        log.error(f"[RSS] Failed {source['source']}: {exc}")
    return items


def save_raw_news(db_path: str, items: list[dict]) -> dict:
    inserted, skipped = 0, 0
    with get_db_connection(db_path) as conn:
        for item in items:
            try:
                conn.execute("""
                    INSERT OR IGNORE INTO news_raw
                    (content_hash,title,summary,source,category,url,published_at,fetched_at)
                    VALUES (:content_hash,:title,:summary,:source,:category,:url,:published_at,:fetched_at)
                """, item)
                if conn.execute(
                    "SELECT changes()"
                ).fetchone()[0]:
                    inserted += 1
                else:
                    skipped  += 1
            except Exception as exc:
                log.error(f"[DB] Insert error: {exc}")
    log.info(f"[OK] Raw news: {inserted} inserted, {skipped} skipped")
    return {"inserted": inserted, "skipped": skipped}


# ─────────────────────────────────────────────
# 6. ENRICH PIPELINE
# ─────────────────────────────────────────────

def enrich_item(item: dict) -> dict:
    """
    Run FinBERT + NER + FinGPT on a single news item.
    Returns enrichment dict ready for DB insert.
    """
    text    = f"{item['title']} {item['summary']}"
    tickers = extract_tickers_from_text(text)
    fb      = finbert_sentiment(text)

    # FinGPT only when there is potential market relevance
    if tickers or fb["label"] != "neutral" or fb["score"] > 0.6:
        gpt = fingpt_analyze(item["title"], item["summary"], fb)
        # Supplement ticker list with any FinGPT might surface (if it adds any)
        # We trust our NER map over LLM hallucination, so NER takes precedence
    else:
        gpt = {
            "sector": "Other", "impact": "low",
            "impact_reason": "Low relevance — skipped LLM call",
            "key_themes": [], "time_sensitivity": "long_term",
            "confidence": fb["score"], "reasoning": "Neutral / low-signal item.",
        }

    # Composite sentiment score: -1 (fully negative) → +1 (fully positive)
    # Weighted: FinBERT positive prob - negative prob
    sentiment_score = round(fb["positive"] - fb["negative"], 4)

    return {
        "content_hash":     item["content_hash"],
        "finbert_label":    fb["label"],
        "finbert_positive": round(fb["positive"], 4),
        "finbert_negative": round(fb["negative"], 4),
        "finbert_neutral":  round(fb["neutral"],  4),
        "sentiment_score":  sentiment_score,
        "tickers":          json.dumps(tickers),
        "sector":           gpt.get("sector", "Other"),
        "impact":           gpt.get("impact", "low"),
        "impact_reason":    gpt.get("impact_reason", ""),
        "key_themes":       json.dumps(gpt.get("key_themes", [])),
        "time_sensitivity": gpt.get("time_sensitivity", "short_term"),
        "llm_confidence":   round(float(gpt.get("confidence", 0.3)), 4),
        "reasoning":        gpt.get("reasoning", ""),
        "processed_at":     datetime.now(timezone.utc).isoformat(),
    }


def enrich_pending(db_path: str, batch_size: int = 20):
    """Fetch un-enriched raw items and run the full pipeline."""
    with get_db_connection(db_path) as conn:
        rows = conn.execute("""
            SELECT r.* FROM news_raw r
            LEFT JOIN news_enriched e ON r.content_hash = e.content_hash
            WHERE e.content_hash IS NULL
            ORDER BY r.fetched_at DESC
            LIMIT ?
        """, (batch_size,)).fetchall()

    log.info(f"[INFO] {len(rows)} items pending enrichment")
    inserted, errors = 0, 0

    for row in rows:
        item = dict(row)
        try:
            enriched = enrich_item(item)
            with get_db_connection(db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO news_enriched
                    (content_hash,finbert_label,finbert_positive,finbert_negative,
                     finbert_neutral,sentiment_score,tickers,sector,impact,
                     impact_reason,key_themes,time_sensitivity,llm_confidence,
                     reasoning,processed_at)
                    VALUES
                    (:content_hash,:finbert_label,:finbert_positive,:finbert_negative,
                     :finbert_neutral,:sentiment_score,:tickers,:sector,:impact,
                     :impact_reason,:key_themes,:time_sensitivity,:llm_confidence,
                     :reasoning,:processed_at)
                """, enriched)
            inserted += 1
            log.info(f"[OK] Enriched: {item['title'][:60]} | "
                     f"FinBERT={enriched['finbert_label']} ({enriched['sentiment_score']:+.2f}) | "
                     f"tickers={enriched['tickers']}")
        except Exception as exc:
            log.error(f"[ERROR] Enrichment failed for {item.get('content_hash')}: {exc}")
            errors += 1

    log.info(f"[OK] Enrichment done: {inserted} inserted, {errors} errors")
    return {"inserted": inserted, "errors": errors}


# ─────────────────────────────────────────────
# 7. QUERY HELPERS (used by backtest stage)
# ─────────────────────────────────────────────

def get_sentiment_for_symbol(db_path: str, symbol: str,
                              hours_back: int = 24) -> pd.DataFrame:
    """
    Return time-stamped sentiment_score rows for a given NSE symbol.
    Used to merge news signals onto OHLCV DataFrame in the backtest.
    """
    from datetime import timedelta
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours_back)).isoformat()
    with get_db_connection(db_path) as conn:
        df = pd.read_sql_query("""
            SELECT r.fetched_at, e.sentiment_score, e.finbert_label,
                   e.impact, e.llm_confidence
            FROM news_raw r
            INNER JOIN news_enriched e ON r.content_hash = e.content_hash
            WHERE e.tickers LIKE ?
              AND r.fetched_at >= ?
            ORDER BY r.fetched_at ASC
        """, conn, params=(f'%"{symbol}"%', cutoff))
    if not df.empty:
        df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True)
        df = df.set_index("fetched_at")
    return df


# ─────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────

def run_news_pipeline():
    log.info("=" * 60)
    log.info("STAGE 1: NEWS INTELLIGENCE ENGINE")
    log.info("=" * 60)

    # Init DB
    init_news_db(config.NEWS_DB_PATH)

    # Fetch all RSS sources
    all_items = []
    for source in RSS_SOURCES:
        items = fetch_rss(source, limit=config.NEWS_FETCH_LIMIT)
        log.info(f"[OK] Fetched {len(items)} items from {source['source']}")
        all_items.extend(items)

    # Save raw
    save_raw_news(config.NEWS_DB_PATH, all_items)

    # Enrich with FinBERT + FinGPT
    enrich_pending(config.NEWS_DB_PATH, batch_size=config.NEWS_FETCH_LIMIT)

    log.info("[OK] Stage 1 complete.")


if __name__ == "__main__":
    run_news_pipeline()
