"""
Morning Brew Daily — "Stock of the Week" Performance Tracker
============================================================
Pulls the RSS feed, uses Claude to extract the stock pick from each episode,
fetches historical prices via yfinance, and produces a cumulative portfolio
chart vs. the S&P 500.

Setup
-----
pip install feedparser yfinance pandas matplotlib requests anthropic python-dateutil pytz

Set your Anthropic API key:
  export ANTHROPIC_KEY="sk-ant-..."

Usage
-----
  python podcast_stock_tracker.py            # full run
  python podcast_stock_tracker.py --refresh  # clear cache and re-extract

Cache
-----
picks_cache.json  — one entry per episode date, stores the extracted ticker
                    (or null if none found).  Edit this file to fix bad picks.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta

import feedparser
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import pytz
import requests
import yfinance as yf
from dateutil.parser import parse as parse_date

# ── Configuration ────────────────────────────────────────────────────────────

RSS_FEED_URL        = "https://feeds.megaphone.fm/MOBI8777994188"
INVESTMENT_PER_WEEK = 1_000          # dollars invested each Friday
HOLD_PERIOD_DAYS    = 365
START_DATE          = datetime(2025, 1, 1, tzinfo=pytz.utc)
BENCHMARK_TICKER    = "SPY"          # S&P 500 proxy
CACHE_FILE          = "picks_cache.json"
ANTHROPIC_KEY       = os.getenv("ANTHROPIC_KEY", "")

# ── Cache helpers ─────────────────────────────────────────────────────────────

def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}

def save_cache(cache: dict):
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)

# ── RSS feed ──────────────────────────────────────────────────────────────────

def fetch_episodes() -> list[dict]:
    print(f"Fetching RSS feed …")
    feed = feedparser.parse(RSS_FEED_URL)
    print(f"  {len(feed.entries)} total episodes found")
    episodes = []
    for entry in feed.entries:
        raw_date = entry.get("published", "")
        try:
            pub = parse_date(raw_date)
            if pub.tzinfo is None:
                pub = pytz.utc.localize(pub)
        except Exception:
            continue
        if pub < START_DATE:
            continue
        # Stock of the Week only appears on Fridays. Keep Friday (4) and
        # Thursday (3) as a fallback in case the episode drops a day early.
        if pub.weekday() not in (31, 4):
            continue
        episodes.append({
            "date":        pub,
            "date_key":    pub.strftime("%Y-%m-%d"),
            "title":       entry.get("title", ""),
            "description": entry.get("description") or entry.get("summary", ""),
        })
    episodes.sort(key=lambda e: e["date"])
    print(f"  {len(episodes)} episodes since {START_DATE.date()}")
    return episodes

# ── Claude extraction ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a research assistant parsing podcast show notes for Morning Brew Daily.
Your job: extract the "Stock of the Week" pick from the provided episode text.

Rules:
- Return ONLY valid JSON, no markdown fences, no explanation.
- Schema: {"ticker": "AAPL", "company": "Apple"}
- If no Stock of the Week is mentioned, return: {"ticker": null, "company": null}
- ticker must be the primary US exchange ticker symbol (NYSE or NASDAQ).
- Do NOT return ETFs, mutual funds, or non-US-listed equities unless clearly stated.
- If the company is mentioned but you are unsure of the ticker, set ticker to null and fill company.
"""

def extract_with_claude(episode: dict) -> dict:
    """Call Claude to extract the stock pick. Returns {"ticker": ..., "company": ...}."""
    if not ANTHROPIC_KEY:
        print("  ⚠  ANTHROPIC_KEY not set — skipping Claude extraction.")
        return {"ticker": None, "company": None}

    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_KEY)

    text = f"Title: {episode['title']}\n\nDescription:\n{episode['description'][:3000]}"

    for attempt in range(3):
        try:
            message = client.messages.create(
                model= "claude-haiku-4-5-20251001",
                max_tokens=100,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": text}],
            )
            raw = message.content[0].text.strip()
            # Strip markdown fences if model wraps response in ```json ... ```
            raw = raw.strip("`\n ")
            if raw.startswith("json"):
                raw = raw[4:].strip()
            result = json.loads(raw)
            return result
        except json.JSONDecodeError as e:
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                print(f"  Claude error (bad JSON): {e} — raw: {raw!r}")
                return {"ticker": None, "company": None}
        except Exception as e:
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                print(f"  Claude error: {e}")
                return {"ticker": None, "company": None}

# ── Ticker validation ─────────────────────────────────────────────────────────

def validate_ticker(ticker: str) -> bool:
    """Quick check that yfinance can actually pull data for this symbol."""
    try:
        hist = yf.Ticker(ticker).history(period="5d")
        return not hist.empty
    except Exception:
        return False

def resolve_ticker(company_name: str) -> str | None:
    """
    Fallback: search Yahoo Finance for a company name and return the best
    US-equity ticker, or None.
    """
    try:
        url = "https://query2.finance.yahoo.com/v1/finance/search"
        params = {"q": company_name, "quotesCount": 10, "newsCount": 0}
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, params=params, headers=headers, timeout=5)
        resp.raise_for_status()
        quotes = resp.json().get("quotes", [])
        for q in quotes:
            if q.get("quoteType") == "EQUITY" and q.get("exchange") in ("NMS", "NYQ", "NGM"):
                return q["symbol"]
    except Exception:
        pass
    return None

# ── Price helpers ─────────────────────────────────────────────────────────────

def get_price_on_date(ticker: str, target: datetime) -> float | None:
    """Return the closing price nearest to *target* (within ±7 trading days)."""
    try:
        start = target - timedelta(days=10)
        end   = target + timedelta(days=10)
        hist  = yf.Ticker(ticker).history(start=start, end=end)
        if hist.empty:
            return None
        hist = hist.copy()
        hist["diff"] = abs((hist.index.tz_localize(None) - pd.Timestamp(target.replace(tzinfo=None))).days)
        return float(hist.loc[hist["diff"].idxmin(), "Close"])
    except Exception:
        return None

def get_current_price(ticker: str) -> float | None:
    try:
        info = yf.Ticker(ticker).info
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if price:
            return float(price)
        hist = yf.Ticker(ticker).history(period="1d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1])
    except Exception:
        pass
    return None

# ── Main pipeline ─────────────────────────────────────────────────────────────

def build_picks(episodes: list[dict], cache: dict) -> list[dict]:
    """
    For each episode, return a pick dict:
      {date, ticker, company, buy_price, sell_price, return_pct, still_held}
    Uses cache to avoid redundant Claude calls.
    """
    picks = []
    now = datetime.now(pytz.utc)

    for ep in episodes:
        key = ep["date_key"]

        # ── 1. Extraction (cached) ──────────────────────────────────────────
        if key not in cache:
            print(f"  {key}  Extracting …  {ep['title'][:60]}")
            result = extract_with_claude(ep)
            cache[key] = result
            save_cache(cache)
            time.sleep(0.3)   # be gentle on the API
        else:
            result = cache[key]

        ticker  = result.get("ticker")
        company = result.get("company")

        if not ticker and not company:
            continue   # no pick this episode

        # ── 2. Ticker resolution ────────────────────────────────────────────
        if ticker and not validate_ticker(ticker):
            print(f"    ⚠  {ticker} failed validation — trying company search …")
            ticker = resolve_ticker(company or ticker)

        if not ticker and company:
            ticker = resolve_ticker(company)

        if not ticker:
            print(f"    ✗  Could not resolve ticker for '{company}' ({key})")
            continue

        ticker = ticker.upper()

        # ── 3. Prices ───────────────────────────────────────────────────────
        buy_date  = ep["date"]
        sell_date = buy_date + timedelta(days=HOLD_PERIOD_DAYS)
        still_held = sell_date > now

        buy_price = get_price_on_date(ticker, buy_date)
        if buy_price is None:
            print(f"    ✗  No buy price for {ticker} on {key}")
            continue

        if still_held:
            sell_price = get_current_price(ticker)
        else:
            sell_price = get_price_on_date(ticker, sell_date)

        if sell_price is None:
            print(f"    ✗  No sell price for {ticker}")
            continue

        return_pct = ((sell_price - buy_price) / buy_price) * 100

        picks.append({
            "date":        buy_date,
            "date_key":    key,
            "ticker":      ticker,
            "company":     company or ticker,
            "buy_price":   buy_price,
            "sell_price":  sell_price,
            "return_pct":  return_pct,
            "still_held":  still_held,
        })
        print(f"    ✓  {ticker:6s}  buy ${buy_price:.2f}  →  {'current' if still_held else 'sell'} ${sell_price:.2f}  ({return_pct:+.1f}%)")

    return picks

# ── Benchmark ─────────────────────────────────────────────────────────────────

def build_benchmark(picks: list[dict]) -> pd.Series:
    """
    Simulates the same weekly investment strategy but into SPY instead.
    Returns a Series of cumulative portfolio value indexed by date.
    """
    now = datetime.now(pytz.utc)
    rows = []
    for p in picks:
        buy_date  = p["date"]
        sell_date = buy_date + timedelta(days=HOLD_PERIOD_DAYS)
        still_held = sell_date > now

        buy = get_price_on_date(BENCHMARK_TICKER, buy_date)
        if buy is None:
            continue
        sell = get_current_price(BENCHMARK_TICKER) if still_held else get_price_on_date(BENCHMARK_TICKER, sell_date)
        if sell is None:
            continue
        rows.append({
            "date":       buy_date,
            "return_pct": ((sell - buy) / buy) * 100,
        })

    if not rows:
        return pd.Series(dtype=float)

    df = pd.DataFrame(rows).sort_values("date")
    values = [INVESTMENT_PER_WEEK * (1 + r / 100) for r in df["return_pct"]]
    cumulative = pd.Series(values, index=df["date"]).cumsum()
    return cumulative

# ── Chart ─────────────────────────────────────────────────────────────────────

def plot_results(picks: list[dict], benchmark: pd.Series):
    df = pd.DataFrame(picks).sort_values("date")

    # Cumulative portfolio value
    values = [INVESTMENT_PER_WEEK * (1 + r / 100) for r in df["return_pct"]]
    portfolio = pd.Series(values, index=df["date"]).cumsum()

    total_invested = len(picks) * INVESTMENT_PER_WEEK
    total_value    = portfolio.iloc[-1] if not portfolio.empty else 0
    total_return   = ((total_value - total_invested) / total_invested) * 100

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 10),
        gridspec_kw={"height_ratios": [3, 1]},
    )
    fig.patch.set_facecolor("#0f0f0f")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0f0f0f")
        ax.tick_params(colors="#aaaaaa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")

    # ── Top panel: cumulative value ─────────────────────────────────────────
    ax1.plot(portfolio.index, portfolio.values, color="#00d4aa", linewidth=2.5,
             label="Podcast picks portfolio")

    if not benchmark.empty:
        # Scale benchmark to same starting cash
        bench_scaled = benchmark / benchmark.iloc[0] * portfolio.iloc[0]
        ax1.plot(bench_scaled.index, bench_scaled.values,
                 color="#888888", linewidth=1.5, linestyle="--", label="SPY (same cash)")

    ax1.fill_between(portfolio.index, portfolio.values,
                     portfolio.iloc[0], alpha=0.12, color="#00d4aa")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.set_title(
        f"Morning Brew Daily — Stock of the Week Portfolio\n"
        f"${total_invested:,.0f} invested  →  ${total_value:,.0f}  ({total_return:+.1f}%)",
        color="white", fontsize=14, pad=12,
    )
    ax1.set_ylabel("Portfolio Value", color="#aaaaaa")
    ax1.legend(facecolor="#1a1a1a", edgecolor="#333333", labelcolor="white")
    ax1.grid(axis="y", color="#222222", linewidth=0.8)

    # ── Bottom panel: per-pick return bars ──────────────────────────────────
    colors = ["#00d4aa" if r >= 0 else "#ff4d6d" for r in df["return_pct"]]
    bars = ax2.bar(range(len(df)), df["return_pct"], color=colors, width=0.7)
    ax2.axhline(0, color="#555555", linewidth=0.8)
    ax2.set_xticks(range(len(df)))
    ax2.set_xticklabels(df["ticker"], rotation=60, ha="right", fontsize=8, color="#aaaaaa")
    ax2.set_ylabel("Return %", color="#aaaaaa")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.grid(axis="y", color="#222222", linewidth=0.8)

    plt.tight_layout(pad=2)
    out = "stock_performance.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\n📊  Chart saved → {out}")
    plt.show()

# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary(picks: list[dict]):
    if not picks:
        print("No picks to summarize.")
        return

    df = pd.DataFrame(picks).sort_values("date")
    df["Status"] = df["still_held"].map({True: "holding", False: "closed"})

    display = df[["date_key", "ticker", "company", "buy_price", "sell_price", "return_pct", "Status"]].copy()
    display.columns = ["Date", "Ticker", "Company", "Buy $", "Sell/Cur $", "Return %", "Status"]
    display["Buy $"]        = display["Buy $"].map("${:.2f}".format)
    display["Sell/Cur $"]   = display["Sell/Cur $"].map("${:.2f}".format)
    display["Return %"]     = display["Return %"].map("{:+.1f}%".format)

    print("\n" + "=" * 90)
    print("STOCK OF THE WEEK  —  PERFORMANCE SUMMARY")
    print("=" * 90)
    print(display.to_string(index=False))

    total_invested = len(picks) * INVESTMENT_PER_WEEK
    total_value    = sum(INVESTMENT_PER_WEEK * (1 + p["return_pct"] / 100) for p in picks)
    total_return   = ((total_value - total_invested) / total_invested) * 100
    winners        = sum(1 for p in picks if p["return_pct"] >= 0)

    print("=" * 90)
    print(f"  Picks analysed : {len(picks)}")
    print(f"  Winners / Losers: {winners} / {len(picks) - winners}")
    print(f"  Total invested : ${total_invested:>10,.2f}")
    print(f"  Total value    : ${total_value:>10,.2f}")
    print(f"  Total profit   : ${total_value - total_invested:>+10,.2f}")
    print(f"  Overall return : {total_return:>+.1f}%")
    print("=" * 90)

# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Morning Brew Stock-of-the-Week tracker")
    parser.add_argument("--refresh", action="store_true",
                        help="Clear extraction cache and re-run Claude on all episodes")
    parser.add_argument("--no-chart", action="store_true",
                        help="Skip chart generation")
    args = parser.parse_args()

    if args.refresh and os.path.exists(CACHE_FILE):
        os.remove(CACHE_FILE)
        print(f"Cache cleared.\n")

    cache    = load_cache()
    episodes = fetch_episodes()

    print(f"\nExtracting picks (Claude) …\n")
    picks = build_picks(episodes, cache)

    print(f"\nFetching S&P 500 benchmark …")
    benchmark = build_benchmark(picks)

    print_summary(picks)

    if not args.no_chart:
        plot_results(picks, benchmark)


if __name__ == "__main__":
    main()