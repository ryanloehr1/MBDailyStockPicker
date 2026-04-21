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
START_DATE          = datetime(2024, 1, 1, tzinfo=pytz.utc)
BENCHMARK_TICKER    = "SPY"          # S&P 500 proxy
CACHE_FILE          = "picks_cache.json"
ANTHROPIC_KEY       = os.getenv("ANTHROPIC_KEY", "")

# ── Cache helpers ─────────────────────────────────────────────────────────────

def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE) as f:
                return json.load(f)
        except (json.JSONDecodeError, ValueError):
            print(f"  ⚠  Cache file was corrupt or empty — starting fresh.")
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
        if pub.weekday() not in (3, 4):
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
Your ONLY job: extract the "Stock of the Week" (NOT the dog of the week) pick from the episode text.

Rules:
- Return ONLY a single valid JSON object. No markdown, no arrays, no explanation.
- Schema: {"ticker": "AAPL", "company": "Apple Inc"}
- The show features TWO stocks each week: a "stock of the week" (bullish pick) and a "dog of the week"
  (poor performer). You must return ONLY the stock of the week, never the dog.
- ticker MUST be the exact primary US exchange ticker symbol (NYSE or NASDAQ). Do not guess.
- If the episode clearly names the stock of the week but you are unsure of the ticker,
  set ticker to null and fill company with the full company name.
- If no stock of the week is mentioned at all, return: {"ticker": null, "company": null}
- Do NOT return ETFs, mutual funds, or non-US-listed equities.
- Your response must be parseable by Python json.loads(). A single JSON object only.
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
                model="claude-haiku-4-5-20251001",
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

        # Claude occasionally returns a list instead of a plain object.
        # If so, take the first item that looks like a stock-of-the-week pick.
        if isinstance(result, list):
            result = next((r for r in result if isinstance(r, dict)), {})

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

# ── Portfolio value simulation ────────────────────────────────────────────────

def build_portfolio_value(picks: list[dict]) -> tuple[pd.Series, pd.Series]:
    """
    Simulate investing INVESTMENT_PER_WEEK dollars into each pick on its entry
    date, holding for HOLD_PERIOD_DAYS, then closing the position.

    Also simulates the identical cash flow into SPY for direct comparison.

    Returns two daily Series of total portfolio market value:
        (podcast_value, spy_value)

    Both start at $0 and grow as positions are opened and marked to market.
    Since the same dollars go into both on the same dates, any gap between
    the two lines is purely performance — not a capital deployment difference.
    """
    if not picks:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    now   = datetime.now(pytz.utc)
    start = min(p["date"] for p in picks)

    # Fetch daily closes for all pick tickers + SPY in one shot
    all_tickers = list({p["ticker"] for p in picks}) + [BENCHMARK_TICKER]
    print(f"  Fetching daily price history for {len(all_tickers)} tickers …")
    raw = yf.download(all_tickers, start=start, end=now, progress=False, auto_adjust=True)

    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"]
    else:
        # Single ticker edge case
        closes = raw[["Close"]].rename(columns={"Close": all_tickers[0]})

    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    trading_days = closes.index

    # Pre-compute entry price for each pick (first trading day on/after entry date)
    for p in picks:
        entry_ts = pd.Timestamp(p["date"].replace(tzinfo=None))
        valid = trading_days[trading_days >= entry_ts]
        p["_entry_ts"]    = valid[0] if len(valid) else None
        p["_exit_ts"]     = entry_ts + timedelta(days=HOLD_PERIOD_DAYS)
        ticker = p["ticker"]
        if p["_entry_ts"] is not None and ticker in closes.columns:
            ep = closes.loc[p["_entry_ts"], ticker]
            p["_entry_price_pick"] = ep if pd.notna(ep) and ep > 0 else None
        else:
            p["_entry_price_pick"] = None
        # SPY entry price on same date
        if p["_entry_ts"] is not None and BENCHMARK_TICKER in closes.columns:
            sp = closes.loc[p["_entry_ts"], BENCHMARK_TICKER]
            p["_entry_price_spy"] = sp if pd.notna(sp) and sp > 0 else None
        else:
            p["_entry_price_spy"] = None

    portfolio_vals = []
    spy_vals       = []

    for day in trading_days:
        port_value = 0.0
        spy_value  = 0.0
        for p in picks:
            if p["_entry_ts"] is None:
                continue
            if not (p["_entry_ts"] <= day <= p["_exit_ts"]):
                continue
            ticker = p["ticker"]
            # Podcast pick value
            if p["_entry_price_pick"] and ticker in closes.columns:
                cur = closes.loc[day, ticker]
                if pd.notna(cur):
                    shares = INVESTMENT_PER_WEEK / p["_entry_price_pick"]
                    port_value += shares * cur
            # SPY mirror value
            if p["_entry_price_spy"] and BENCHMARK_TICKER in closes.columns:
                cur_spy = closes.loc[day, BENCHMARK_TICKER]
                if pd.notna(cur_spy):
                    spy_shares = INVESTMENT_PER_WEEK / p["_entry_price_spy"]
                    spy_value += spy_shares * cur_spy

        portfolio_vals.append(port_value)
        spy_vals.append(spy_value)

    port_series = pd.Series(portfolio_vals, index=trading_days)
    spy_series  = pd.Series(spy_vals,       index=trading_days)

    # Zero out days before any money has been deployed
    first_entry = min(
        p["_entry_ts"] for p in picks if p["_entry_ts"] is not None
    )
    port_series = port_series[port_series.index >= first_entry]
    spy_series  = spy_series[spy_series.index  >= first_entry]

    return port_series, spy_series


def build_benchmark(picks):
    # Kept for compatibility with main(); actual benchmark is built inside
    # build_portfolio_value alongside the portfolio.
    return pd.Series(dtype=float)


# ── Chart ─────────────────────────────────────────────────────────────────────

def build_etf_series(picks: list[dict], closes: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    ETF-style series anchored to SPY's price on the first pick date.

    Key design decisions:
    - Each pick is active from _entry_ts to _exit_ts (entry + HOLD_PERIOD_DAYS).
    - While active, its contribution is: close[day] / entry_price.
    - After _exit_ts the position is CLOSED and no longer included. The locked
      final return is reflected in the ETF value via the compounding approach below.
    - Equal weight among however many picks are active on a given day.
    - The ETF value compounds: each week a new position enters the basket at the
      current ETF value, so early strong returns are preserved as a higher base.
    """
    trading_days = closes.index

    first_entry_ts = min(
        p["_entry_ts"] for p in picks if p.get("_entry_ts") is not None
    )
    valid_start = trading_days[trading_days >= first_entry_ts]
    if len(valid_start) == 0:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    start_day   = valid_start[0]
    start_value = float(closes.loc[start_day, BENCHMARK_TICKER])
    if pd.isna(start_value) or start_value <= 0:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    # Pre-compute the locked exit price for each pick (last trading day <= exit date)
    for p in picks:
        if p.get("_entry_ts") is None or p.get("_entry_price_pick") is None:
            p["_exit_price"] = None
            continue
        ticker = p["ticker"]
        if ticker not in closes.columns:
            p["_exit_price"] = None
            continue
        # Find last trading day on or before exit date
        exit_ts = p["_exit_ts"]
        valid_exit = trading_days[trading_days <= exit_ts]
        if len(valid_exit) == 0:
            p["_exit_price"] = None
            continue
        exit_day = valid_exit[-1]
        ep = closes.loc[exit_day, ticker]
        p["_exit_price"] = float(ep) if pd.notna(ep) and ep > 0 else None

    # Build the ETF value day by day using a compounding nav approach.
    # nav tracks the current "net asset value" of one share of the ETF.
    # On each day we compute the equal-weighted average return of active picks
    # relative to the previous day, and apply that to nav.
    etf_vals = []
    spy_vals = []

    days_in_range = trading_days[trading_days >= start_day]
    prev_day = None
    nav = start_value

    for day in days_in_range:
        # Collect day-over-day return ratios for all active picks
        if prev_day is None:
            # First day: all picks active from today contribute ratio = 1.0
            ratios = []
            for p in picks:
                if p.get("_entry_ts") != day:
                    continue
                if p.get("_entry_price_pick") is None:
                    continue
                ticker = p["ticker"]
                if ticker not in closes.columns:
                    continue
                cur = closes.loc[day, ticker]
                if pd.notna(cur) and cur > 0:
                    ratios.append(1.0)
            day_return = 1.0  # no change on first day
        else:
            ratios = []
            for p in picks:
                if p.get("_entry_ts") is None or p.get("_entry_price_pick") is None:
                    continue
                entry = p["_entry_ts"]
                exit_ = p["_exit_ts"]
                ticker = p["ticker"]
                if ticker not in closes.columns:
                    continue

                # Active yesterday and today
                if entry <= prev_day and prev_day <= exit_ and entry <= day and day <= exit_:
                    prev_price = closes.loc[prev_day, ticker]
                    cur_price  = closes.loc[day,      ticker]
                    if pd.notna(prev_price) and pd.notna(cur_price) and prev_price > 0:
                        ratios.append(cur_price / prev_price)

            day_return = sum(ratios) / len(ratios) if ratios else 1.0

        nav = nav * day_return
        etf_vals.append((day, nav))

        spy_price = closes.loc[day, BENCHMARK_TICKER]
        if pd.notna(spy_price):
            spy_vals.append((day, float(spy_price)))

        prev_day = day

    if not etf_vals:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    ed, ev = zip(*etf_vals)
    sd, sv = zip(*spy_vals)
    return pd.Series(list(ev), index=list(ed)), pd.Series(list(sv), index=list(sd))


def plot_results(picks: list[dict], benchmark: pd.Series):
    df = pd.DataFrame(picks).sort_values("date")

    avg_return   = df["return_pct"].mean()
    win_rate     = (df["return_pct"] >= 0).mean() * 100
    total_invested = len(picks) * INVESTMENT_PER_WEEK
    total_value  = sum(INVESTMENT_PER_WEEK * (1 + r / 100) for r in df["return_pct"])
    total_profit = total_value - total_invested

    # Fetch all daily closes once — shared by ETF builder
    now   = datetime.now(pytz.utc)
    start = min(p["date"] for p in picks)
    all_tickers = list({p["ticker"] for p in picks}) + [BENCHMARK_TICKER]
    print(f"  Fetching daily price history for {len(all_tickers)} tickers ...")
    raw = yf.download(all_tickers, start=start, end=now, progress=False, auto_adjust=True)
    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"]
    else:
        closes = raw[["Close"]].rename(columns={"Close": all_tickers[0]})
    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    trading_days = closes.index

    # Pre-compute entry metadata on picks
    for p in picks:
        entry_ts = pd.Timestamp(p["date"].replace(tzinfo=None))
        valid = trading_days[trading_days >= entry_ts]
        p["_entry_ts"]  = valid[0] if len(valid) else None
        p["_exit_ts"]   = entry_ts + timedelta(days=HOLD_PERIOD_DAYS)
        ticker = p["ticker"]
        if p["_entry_ts"] is not None and ticker in closes.columns:
            ep = closes.loc[p["_entry_ts"], ticker]
            p["_entry_price_pick"] = ep if pd.notna(ep) and ep > 0 else None
        else:
            p["_entry_price_pick"] = None

    etf, spy_line = build_etf_series(picks, closes)

    n_picks   = len(picks)
    avg_str   = f"{avg_return:+.1f}"
    wr_str    = f"{win_rate:.0f}"
    pnl_str   = f"{total_profit:+,.0f}"
    etf_final = etf.iloc[-1]      if not etf.empty      else 0.0
    spy_final = spy_line.iloc[-1] if not spy_line.empty else 0.0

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

    # ── Top panel: ETF-style price, both anchored to SPY start price ───────
    if not etf.empty and not spy_line.empty:
        spy_aligned = spy_line.reindex(etf.index, method="nearest")
        ax1.plot(etf.index, etf.values, color="#00d4aa", linewidth=2,
                 label=f"MBD picks ETF  ({etf_final:.2f})")
        ax1.fill_between(etf.index, etf.values, spy_aligned.values,
                         where=(etf.values >= spy_aligned.values),
                         alpha=0.10, color="#00d4aa", label="Outperforming SPY")
        ax1.fill_between(etf.index, etf.values, spy_aligned.values,
                         where=(etf.values <  spy_aligned.values),
                         alpha=0.10, color="#ff4d6d", label="Underperforming SPY")
        ax1.plot(spy_line.index, spy_line.values, color="#888888",
                 linewidth=1.5, linestyle="--", label=f"SPY  ({spy_final:.2f})")

    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}"))
    ax1.set_title(
        f"Morning Brew Daily  -  Stock of the Week vs SPY"
        f"{n_picks} picks  |  avg return {avg_str}%  |  win rate {wr_str}%  |  P&L {pnl_str}",
        color="white", fontsize=13, pad=12, usetex=False,
    )
    ax1.set_ylabel("Price (anchored to SPY on start date)", color="#aaaaaa")
    ax1.legend(facecolor="#1a1a1a", edgecolor="#333333", labelcolor="white", fontsize=9)
    ax1.grid(axis="y", color="#222222", linewidth=0.8)

    # ── Bottom panel: per-pick return bars ──────────────────────────────────
    colors = ["#00d4aa" if r >= 0 else "#ff4d6d" for r in df["return_pct"]]
    ax2.bar(range(len(df)), df["return_pct"], color=colors, width=0.7)
    ax2.axhline(0, color="#555555", linewidth=0.8)
    ax2.set_xticks(range(len(df)))
    ax2.set_xticklabels(df["ticker"], rotation=60, ha="right", fontsize=8, color="#aaaaaa")
    ax2.set_ylabel("Return %%", color="#aaaaaa")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:+.0f}%%"))
    ax2.grid(axis="y", color="#222222", linewidth=0.8)

    plt.tight_layout(pad=2)
    out = "stock_performance.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Chart saved -> {out}")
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

    print_summary(picks)

    if not args.no_chart:
        print(f"\nBuilding index chart …")
        benchmark = build_benchmark(picks)
        plot_results(picks, benchmark)


if __name__ == "__main__":
    main()