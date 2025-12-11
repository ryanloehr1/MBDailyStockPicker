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
# Episodes published before this date will be skipped. Use UTC timezone aware object.
START_DATE_FILTER = datetime(2025, 1, 1, tzinfo=pytz.utc) 

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except:
    print("spaCy model not found. Install via: python -m spacy download en_core_web_sm")
    nlp = None

# --- New Helper Function for Ticker Confirmation ---
def confirm_ticker(company_name, suggested_ticker):
    """Prompts the user to confirm or correct the suggested ticker."""
    print(f"\n   Ticker suggested for '{company_name}': {suggested_ticker}")
    print(f"   Is this correct? (Y/n/type new ticker/skip): ", end='', flush=True)
    # Using input() as in the original script
    response = input().strip()
    
    if response.lower() in ('y', ''):
        return suggested_ticker # Confirmed
    if response.lower() in ('n', 'skip'):
        return None # Rejected/Skipped
    
    return response.upper() # User provided a new ticker

# --- Original Functions ---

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
    """Extract the sentence containing 'stock of the week'."""
    text_lower = text.lower()
    if 'stock of the week' not in text_lower:
        return None
    
    sentences = re.split(r'[.!?\n]', text)
    for sentence in sentences:
        if 'stock of the week' in sentence.lower():
            return sentence.strip()
    return None

def extract_candidates_nlp(sentence):
    """Extract the company name associated with 'stock of the week'."""
    if not nlp or not sentence:
        return []
    
    sotw_lower = sentence.lower()
    sotw_pos = sotw_lower.find('stock of the week')
    
    if sotw_pos == -1:
        return []
    
    blacklist = {
        'stock', 'week', 'stock of', 'stock of the', 'stock of the week',
        'the stock', 'the stock of', 'the stock of the week',
        'i', 'a', 'the', 'this', 'that', 'it', 'and', 'or', 'but',
        'making', 'makes', 'made', 'being', 'is', 'are', 'was', 'were',
        'our', 'you', 'their', 'his', 'her', 'its', 'my',
        'dog', 'loser', 'winner', 'pick', 'choice', 'day', 'time',
        'next', 'up', 'also', 'plus', 'meanwhile', 'struggling', 'cutting',
        'new', 'frontrunning', 'company', 'people', 'can', 'get', 'enough'
    }
    
    text_before = sentence[:sotw_pos].strip()
    sotw_end = sotw_pos + len('stock of the week')
    text_after = sentence[sotw_end:].strip()
    
    text_before = re.sub(r'\s+(and|or|plus|also|meanwhile|while)\s*$', '', text_before, flags=re.IGNORECASE).strip()
    text_after = re.split(r'(while|and|but|because|however|the dog)', text_after)[0].strip()
    text_after = re.sub(r',\s*$', '', text_after).strip()
    
    for text_segment in [text_after, text_before]:
        if not text_segment:
            continue
        
        doc = nlp(text_segment)
        candidates = []
        
        for ent in doc.ents:
            if ent.label_ in ['ORG', 'PRODUCT']:
                text = ent.text.strip()
                if text.lower() not in blacklist:
                    candidates.append(text)
        
        if not candidates:
            for chunk in doc.noun_chunks:
                text = chunk.text.strip()
                if text and text[0].isupper() and len(text) >= 2:
                    if text.lower() not in blacklist:
                        candidates.append(text)
        
        if candidates:
            return [candidates[-1]]
    
    return []

def ask_user_for_company(date_str, episode_title):
    """Prompt user to enter company name manually."""
    print(f"\n   Could not automatically find company for {date_str}")
    print(f"   Episode: {episode_title[:70]}")
    print(f"   Enter company name (or 'skip'): ", end='', flush=True)
    
    response = input().strip()
    
    if response.lower() == 'skip':
        return None
    
    return response if response else None

def extract_stock_mentions(description, title, pub_date, ticker_cache, manual_entries):
    """Extract stock mentions with NLP and manual fallback."""
    text = f"{title}. {description}"
    date_key = pub_date.strftime('%Y-%m-%d')
    
    # Check manual cache first
    if date_key in manual_entries:
        company = manual_entries[date_key]
        if company.lower() != 'skip':
            print(f"   Using manual entry: '{company}'")
            return [company]
        return [] # If manually skipped
    
    sotw_sentence = find_sotw_sentence(text)
    
    if not sotw_sentence:
        # If SOTW not found AND not in manual cache, ask user
        company = ask_user_for_company(date_key, title)
        if company:
            manual_entries[date_key] = company
            save_manual_entries(manual_entries)
            return [company]
        # If user skips, save the skip result to the manual entries
        manual_entries[date_key] = 'skip'
        save_manual_entries(manual_entries)
        return []
    
    print(f"   Found SOTW: {sotw_sentence[:80]}...")
    
    companies = extract_candidates_nlp(sotw_sentence)
    
    if not companies:
        company = ask_user_for_company(date_key, title)
        if company:
            manual_entries[date_key] = company
            save_manual_entries(manual_entries)
            return [company]
        manual_entries[date_key] = 'skip'
        save_manual_entries(manual_entries)
        return []
    
    if len(companies) == 1:
        # One candidate found, proceed to ticker lookup
        return companies
    
    print(f"   Found {len(companies)} candidates: {', '.join(companies)}")
    print(f"   Which? (1-{len(companies)} or type name): ", end='', flush=True)
    response = input().strip()
    
    try:
        idx = int(response) - 1
        if 0 <= idx < len(companies):
            selected = companies[idx]
            manual_entries[date_key] = selected
            save_manual_entries(manual_entries)
            return [selected]
    except:
        pass
    
    if response:
        manual_entries[date_key] = response
        save_manual_entries(manual_entries)
        return [response]
    
    manual_entries[date_key] = 'skip'
    save_manual_entries(manual_entries)
    return []

def search_ticker_api(company_name):
    """Search for ticker using Yahoo Finance API, prioritizing public equities."""
    try:
        url = "https://query2.finance.yahoo.com/v1/finance/search"
        params = {
            'q': company_name,
            'quotesCount': 10,  # Search more results to find an equity
            'newsCount': 0,
            'enableFuzzyQuery': False,
        }
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, params=params, headers=headers, timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            quotes = data.get('quotes', [])
            
            # --- Ticker Filtering Logic Added ---
            for quote in quotes:
                # Prioritize US Equities
                if quote.get('quoteType') == 'EQUITY' and quote.get('exchange') in ['NMS', 'NYQ', 'NGM']:
                    ticker = quote.get('symbol')
                    name = quote.get('longname') or quote.get('shortname')
                    print(f"   API found Equity: {ticker} ({name})")
                    return ticker
            
            # Fallback: take the very first result if no Equity was found
            if quotes:
                ticker = quotes[0].get('symbol')
                name = quotes[0].get('longname') or quotes[0].get('shortname')
                print(f"   API Fallback: {ticker} ({name}) - Quote Type: {quotes[0].get('quoteType')}")
                return ticker
            
    except Exception as e:
        print(f"API search failed: {e}")
        pass
    
    return None

def company_to_ticker(company_name, cache):
    """Convert company name to ticker with user confirmation/correction."""
    
    # 1. Check Cache
    if company_name in cache:
        ticker = cache[company_name]
        print(f"   Using cached ticker: {ticker}")
        return ticker
    
    # 2. Search API
    suggested_ticker = search_ticker_api(company_name)
    
    if not suggested_ticker:
        return None

    # 3. Confirmation Step
    confirmed_ticker = confirm_ticker(company_name, suggested_ticker)
    
    if confirmed_ticker:
        cache[company_name] = confirmed_ticker.upper()
        save_ticker_cache(cache)
        return confirmed_ticker.upper()
    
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
    skipped_count = 0
    
    for episode in episodes:
        title = episode.get('title', '')
        description = episode.get('description', '') or episode.get('summary', '')
        pub_date_raw = episode.get('published', '')
        
        # --- START DATE LOGIC ---
        try:
            pub_datetime = parse_date(pub_date_raw)
            # Make pub_datetime timezone-aware for comparison with START_DATE_FILTER
            if pub_datetime.tzinfo is None:
                pub_datetime = pytz.utc.localize(pub_datetime)
        except:
            # Skip episode if the date cannot be parsed
            continue
        
        if pub_datetime < START_DATE_FILTER:
            skipped_count += 1
            continue
        # --- END OF START DATE LOGIC ---
        
        # Check for keywords, but still run extraction if a manual entry exists for this date.
        if 'stock of the week' not in description.lower() and 'stock of the week' not in title.lower():
            date_key = pub_datetime.strftime('%Y-%m-%d')
            if date_key not in manual_entries:
                 continue
        
        print(f"📅 {pub_datetime.date()} - {title[:50]}")
        
        companies = extract_stock_mentions(description, title, pub_datetime, ticker_cache, manual_entries)
        
        if not companies:
            print(f"   Skipped.\n")
            continue
        
        for company in companies:
            # Ticker confirmation happens inside company_to_ticker
            ticker = company_to_ticker(company, ticker_cache) 
            
            if ticker is None:
                print(f"   Could not find confirmed ticker for {company}.\n")
                continue
            
            # No need to print company=ticker here, it's done inside company_to_ticker
            
            stock_picks.append({
                'date': pub_datetime,
                'ticker': ticker,
                'company': company,
            })
    
    if skipped_count > 0:
        print(f"\nSkipped {skipped_count} episode(s) published before {START_DATE_FILTER.date()}.")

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
    plt.title(f'Podcast "Stock of the Week" Performance\n({HOLD_PERIOD_DAYS} day holding period)')
    plt.xticks(range(len(df)), df['Ticker'], rotation=45)
    plt.tight_layout()
    plt.grid(axis='y', alpha=0.3)
    
    plt.savefig('stock_performance.png', dpi=300, bbox_inches='tight')
    print("\n📊 Chart saved as 'stock_performance.png'")
    plt.show()

if __name__ == "__main__":
    main()