import feedparser
import re
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from dateutil.parser import parse as parse_date
import requests
import json
import os
import pytz
import spacy

# Configuration
RSS_FEED_URL = "https://feeds.megaphone.fm/MOBI8777994188"
INVESTMENT_AMOUNT = 1000
HOLD_PERIOD_DAYS = 365
TICKER_CACHE_FILE = "ticker_cache.json"
MANUAL_ENTRIES_FILE = "manual_entries.json"

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except:
    print("⚠️  spaCy model not found. Install via: python -m spacy download en_core_web_sm")
    nlp = None

def fetch_podcast_episodes(feed_url):
    """Fetch all episodes from the RSS feed."""
    print(f"Fetching RSS feed from {feed_url}...")
    feed = feedparser.parse(feed_url)
    print(f"Found {len(feed.entries)} episodes")
    return feed.entries

def load_ticker_cache():
    """Load cached ticker mappings."""
    if os.path.exists(TICKER_CACHE_FILE):
        with open(TICKER_CACHE_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_ticker_cache(cache):
    """Save ticker mappings."""
    with open(TICKER_CACHE_FILE, 'w') as f:
        json.dump(cache, indent=2, fp=f)

def load_manual_entries():
    """Load manual company entries (date -> company)."""
    if os.path.exists(MANUAL_ENTRIES_FILE):
        with open(MANUAL_ENTRIES_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_manual_entries(entries):
    """Save manual entries."""
    with open(MANUAL_ENTRIES_FILE, 'w') as f:
        json.dump(entries, indent=2, fp=f)

def find_sotw_sentence(text):
    """
    Extract the sentence containing "stock of the week".
    Handles various sentence delimiters.
    """
    text_lower = text.lower()
    
    if 'stock of the week' not in text_lower:
        return None
    
    # Split on common sentence delimiters
    sentences = re.split(r'[.!?\n]', text)
    
    for sentence in sentences:
        if 'stock of the week' in sentence.lower():
            return sentence.strip()
    
    return None

def extract_candidates_nlp(sentence):
    """
    Use spaCy NLP on the specific sentence to extract proper nouns.
    Much more effective than running on entire description.
    """
    if not nlp or not sentence:
        return []
    
    doc = nlp(sentence)
    candidates = []
    
    # Blacklist of common words/phrases to exclude
    blacklist = {
        'stock', 'week', 'stock of', 'stock of the', 'stock of the week',
        'the stock', 'the stock of', 'the stock of the week',
        'i', 'a', 'the', 'this', 'that', 'it', 'and', 'or', 'but',
        'making', 'makes', 'made', 'being', 'is', 'are', 'was', 'were',
        'our', 'your', 'their', 'his', 'her', 'its', 'my',
        'dog', 'loser', 'winner', 'pick', 'choice', 'day', 'time'
    }
    
    # Extract ORG and PRODUCT entities
    for ent in doc.ents:
        if ent.label_ in ['ORG', 'PRODUCT', 'GPE']:
            text = ent.text.strip()
            if text.lower() not in blacklist:
                candidates.append(text)
    
    # Also extract noun chunks that are capitalized and look like company names
    for chunk in doc.noun_chunks:
        text = chunk.text.strip()
        # Only if it starts with capital letter and is at least 2 characters
        if text and text[0].isupper() and len(text) >= 2:
            # Filter out blacklisted words (exact match only)
            if text.lower() not in blacklist and text not in candidates:
                candidates.append(text)
    
    return candidates

def ask_user_for_company(date_str, episode_title):
    """
    Prompt user to enter company name manually.
    Only called when extraction fails.
    """
    print(f"\n   ⚠️  Could not automatically find company for {date_str}")
    print(f"   Episode: {episode_title[:70]}")
    print(f"   Enter company name (or 'skip' to skip): ", end='', flush=True)
    
    response = input().strip()
    
    if response.lower() == 'skip':
        return None
    
    return response if response else None

def extract_stock_mentions(description, title, pub_date, ticker_cache, manual_entries):
    """
    Smart extraction combining multiple strategies:
    1. Find the specific sentence with "stock of the week"
    2. Use NLP on just that sentence
    3. Use pattern-based extraction as fallback
    4. Ask user if ambiguous
    """
    
    text = f"{title}. {description}"
    date_key = pub_date.strftime('%Y-%m-%d')
    
    # Check if already manually entered
    if date_key in manual_entries:
        company = manual_entries[date_key]
        print(f"   Using manual entry: '{company}'")
        return [company]
    
    # Find the specific sentence with "stock of the week"
    sotw_sentence = find_sotw_sentence(text)
    
    if not sotw_sentence:
        return []
    
    print(f"   Found SOTW context: {sotw_sentence[:80]}...")
    
    # Strategy 1: Extract using NLP on the focused sentence
    candidates = extract_candidates_nlp(sotw_sentence)
    
    # Strategy 2: Pattern-based fallback for common cases
    if not candidates:
        # Pattern: "Company (ticker)" in sentence
        pattern = r'([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)\s*\(\$?([A-Z]{1,5})\)'
        matches = re.finditer(pattern, sotw_sentence)
        for match in matches:
            company = match.group(1).strip()
            ticker = match.group(2).strip()
            candidates.append(company)
            if company not in ticker_cache:
                ticker_cache[company] = ticker
                save_ticker_cache(ticker_cache)
    
    # Clean candidates
    candidates = list(dict.fromkeys(candidates))  # Remove duplicates
    candidates = [c.strip() for c in candidates if c.strip() and len(c.strip()) > 1]
    
    if not candidates:
        # Ask user
        company = ask_user_for_company(date_key, title)
        if company:
            manual_entries[date_key] = company
            save_manual_entries(manual_entries)
            return [company]
        return []
    
    if len(candidates) == 1:
        return candidates
    
    # Multiple candidates - show user and ask
    print(f"   Found {len(candidates)} candidates: {', '.join(candidates)}")
    print(f"   Which company? (enter number 1-{len(candidates)} or type name): ", end='', flush=True)
    response = input().strip()
    
    try:
        idx = int(response) - 1
        if 0 <= idx < len(candidates):
            selected = candidates[idx]
            manual_entries[date_key] = selected
            save_manual_entries(manual_entries)
            return [selected]
    except:
        pass
    
    # User typed a company name
    if response:
        manual_entries[date_key] = response
        save_manual_entries(manual_entries)
        return [response]
    
    return []

def search_ticker_api(company_name):
    """Search for ticker using Yahoo Finance API."""
    try:
        url = "https://query2.finance.yahoo.com/v1/finance/search"
        params = {
            'q': company_name,
            'quotesCount': 5,
            'newsCount': 0,
            'enableFuzzyQuery': False,
        }
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, params=params, headers=headers, timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            quotes = data.get('quotes', [])
            if quotes:
                ticker = quotes[0].get('symbol')
                name = quotes[0].get('longname') or quotes[0].get('shortname')
                print(f"   ✓ API: {ticker} ({name})")
                return ticker
    except Exception as e:
        pass
    
    return None

def company_to_ticker(company_name, cache):
    """Convert company name to ticker."""
    if company_name in cache:
        return cache[company_name]
    
    ticker = search_ticker_api(company_name)
    if ticker:
        cache[company_name] = ticker
        save_ticker_cache(cache)
        return ticker
    
    return None

def get_stock_price_on_date(ticker, target_date):
    """Get stock closing price on or near a date."""
    try:
        stock = yf.Ticker(ticker)
        start = target_date - timedelta(days=7)
        end = target_date + timedelta(days=7)
        
        hist = stock.history(start=start, end=end)
        if hist.empty:
            return None
        
        hist['date_diff'] = abs((hist.index - pd.Timestamp(target_date)).days)
        closest = hist.loc[hist['date_diff'].idxmin()]
        return closest['Close']
    except:
        return None

def calculate_returns(ticker, buy_date, investment):
    """Calculate returns for 1-year holding period."""
    buy_price = get_stock_price_on_date(ticker, buy_date)
    if buy_price is None:
        return None
    
    sell_date = buy_date + timedelta(days=HOLD_PERIOD_DAYS)
    
    if sell_date < datetime.now(pytz.utc):
        sell_price = get_stock_price_on_date(ticker, sell_date)
    else:
        try:
            stock = yf.Ticker(ticker)
            sell_price = stock.info.get('currentPrice') or stock.info.get('regularMarketPrice')
            if sell_price is None:
                recent = stock.history(period='1d')
                if not recent.empty:
                    sell_price = recent['Close'].iloc[-1]
        except:
            sell_price = None
    
    if sell_price is None:
        return None
    
    shares = investment / buy_price
    final_value = shares * sell_price
    profit = final_value - investment
    return_pct = (profit / investment) * 100
    
    return {
        'buy_price': buy_price,
        'sell_price': sell_price,
        'final_value': final_value,
        'profit': profit,
        'return_pct': return_pct
    }

def main():
    ticker_cache = load_ticker_cache()
    manual_entries = load_manual_entries()
    
    print(f"Loaded {len(ticker_cache)} cached tickers")
    print(f"Loaded {len(manual_entries)} manual entries\n")
    
    episodes = fetch_podcast_episodes(RSS_FEED_URL)
    
    print("Processing episodes with 'Stock of the Week'...\n")
    stock_picks = []
    
    for episode in episodes:
        title = episode.get('title', '')
        description = episode.get('description', '') or episode.get('summary', '')
        pub_date = episode.get('published', '')
        
        if 'stock of the week' not in description.lower() and 'stock of the week' not in title.lower():
            continue
        
        try:
            pub_datetime = parse_date(pub_date)
        except:
            continue
        
        print(f"📅 {pub_datetime.date()} - {title[:50]}")
        
        companies = extract_stock_mentions(description, title, pub_datetime, ticker_cache, manual_entries)
        
        if not companies:
            print(f"   Skipped.\n")
            continue
        
        for company in companies:
            ticker = company_to_ticker(company, ticker_cache)
            
            if ticker is None:
                print(f"   ✗ Could not find ticker\n")
                continue
            
            print(f"   → {company} = {ticker}\n")
            
            stock_picks.append({
                'date': pub_datetime,
                'ticker': ticker,
                'company': company,
            })
    
    if not stock_picks:
        print("No stock picks found.")
        return
    
    print(f"\nCalculating returns for {len(stock_picks)} picks...\n")
    results = []
    
    for pick in stock_picks:
        print(f"Analyzing {pick['ticker']} ({pick['date'].date()})...")
        returns = calculate_returns(pick['ticker'], pick['date'], INVESTMENT_AMOUNT)
        
        if returns:
            results.append({
                'Date': pick['date'],
                'Ticker': pick['ticker'],
                'Buy Price': f"${returns['buy_price']:.2f}",
                'Sell Price': f"${returns['sell_price']:.2f}",
                'Profit': f"${returns['profit']:.2f}",
                'Return %': f"{returns['return_pct']:.2f}%",
                'Final Value': returns['final_value'],
                'Return_Numeric': returns['return_pct']
            })
    
    if not results:
        print("No results.")
        return
    
    df = pd.DataFrame(results).sort_values('Date')
    
    print("\n" + "="*100)
    print("STOCK OF THE WEEK PERFORMANCE")
    print("="*100)
    print(df[['Date', 'Ticker', 'Buy Price', 'Sell Price', 'Return %']].to_string(index=False))
    
    total_invested = len(results) * INVESTMENT_AMOUNT
    total_value = df['Final Value'].sum()
    total_profit = total_value - total_invested
    total_return = (total_profit / total_invested) * 100
    
    print("\n" + "="*100)
    print(f"Total Invested: ${total_invested:,.2f}")
    print(f"Total Value: ${total_value:,.2f}")
    print(f"Total Profit: ${total_profit:,.2f}")
    print(f"Overall Return: {total_return:.2f}%")
    print("="*100)
    
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(df)), df['Return_Numeric'], 
            color=['green' if x > 0 else 'red' for x in df['Return_Numeric']])
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    plt.xlabel('Stock Pick (chronological)')
    plt.ylabel('Return (%)')
    plt.title(f'Morning Brew "Stock of the Week" Performance\n({HOLD_PERIOD_DAYS} day holding period)')
    plt.xticks(range(len(df)), df['Ticker'], rotation=45)
    plt.tight_layout()
    plt.grid(axis='y', alpha=0.3)
    
    plt.savefig('stock_performance.png', dpi=300, bbox_inches='tight')
    print("\n📊 Chart saved as 'stock_performance.png'")
    plt.show()

if __name__ == "__main__":
    main()