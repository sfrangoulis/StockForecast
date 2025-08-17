import os
import time
import pandas as pd
import yfinance as yf
from collections import Counter
from tqdm import tqdm
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
# ——— your existing term lists ———
negative_market_terms = [
    "crash", "plunge", "collapse", "meltdown", "rout", "nosedive",
    "freefall", "slump", "bust", "breakdown", "wipeout", "dips",
    "pullback", "decline", "retracement", "drop", "fall", "downturn",
    "softening", "slip", "easing", "cooldown", "weak", "soft", "sluggish",
    "poor", "fragile", "anemic", "underperforming", "slow", "tepid",
    "lackluster", "deteriorating", "down", "lower", "negative", "falling",
    "decreasing", "declining", "reduced", "subdued", "contracted", "bearish",
    "receding"
]

positive_market_terms = [
    "surge", "rally", "boom", "recovery", "spike", "jump", "uptick",
    "upswing", "gain", "bounce", "breakout", "rise", "advance", "increase",
    "growth", "improvement", "climb", "escalation", "rebound", "appreciation",
    "uptempo", "strong", "solid", "robust", "healthy", "resilient",
    "vibrant", "high-performing", "fast", "hot", "impressive", "strengthening",
    "up", "higher", "positive", "rising", "gaining", "advancing", "expanded",
    "elevated", "buoyant", "bullish", "accelerating", "better", "best",
    "high", "highest", "record", "peak", "optimistic", "exceeding",
    "outperforming", "top"
]

def count_sentiment_words(symbol):
    """Fetch recent news titles for symbol from the last 24 hours, count occurrences of positive/negative terms."""
    ticker = yf.Ticker(symbol)
    news_items = getattr(ticker, "news", []) or []

    # Compute 24 h‐ago threshold (in seconds since epoch)
    now = time.time()
    one_day_ago = now - 24 * 3600

    # Keep only news with a providerPublishTime ≥ 24 h ago
    recent = []
    for item in news_items:
        ts = item.get("providerPublishTime")  # this is a UNIX timestamp in seconds
        if isinstance(ts, (int, float)) and ts >= one_day_ago:
            recent.append(item)

    # Extract titles
    titles = []
    for item in recent:
        content = item.get("content", {})
        title = content.get("title") or item.get("title")
        if isinstance(title, str):
            titles.append(title.lower())
    text = " ".join(titles)

    # Count terms
    neg_counts = Counter({w: text.count(w) for w in negative_market_terms if text.count(w)})
    pos_counts = Counter({w: text.count(w) for w in positive_market_terms if text.count(w)})

    neg_total = sum(neg_counts.values())
    pos_total = sum(pos_counts.values())
    return neg_counts, pos_counts, neg_total, pos_total
if __name__ == "__main__":
    # 1) Prepare output folder
    out_folder = "data/sp500"
    os.makedirs(out_folder, exist_ok=True)

    # 2) Load current S&P 500 tickers
    wiki_url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    sp500_df = pd.read_html(wiki_url, header=0)[0]
    sp500 = [str(s).strip() for s in sp500_df["Symbol"]]

    # 3) Loop and collect results
    records = []
    for ticker in tqdm(sp500, desc="Scanning tickers"):
        try:
            neg_counts, pos_counts, neg_total, pos_total = count_sentiment_words(ticker)
        except Exception as e:
            # on failure, record zeros and continue
            neg_total, pos_total = 0, 0
        records.append({
            "Ticker": ticker,
            "Negative_Term_Count": neg_total,
            "Positive_Term_Count": pos_total,
            "Overall_Term_Count": neg_total + pos_total
        })
        time.sleep(0.5)  # gentle pause to avoid rate-limits

    # 4) Build DataFrame and export CSV
    result_df = pd.DataFrame(records)
    csv_path = os.path.join(out_folder, "sentiment_counts.csv")
    result_df.to_csv(csv_path, index=False)
    print(f"Done! Sentiment counts written to {csv_path}")
