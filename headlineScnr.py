import yfinance as yf
from collections import Counter

negative_market_terms = [
    "crash", "plunge", "collapse", "meltdown", "rout", "nosedive", "freefall", "slump", "bust", "breakdown", "wipeout",
    "dips", "pullback", "decline", "retracement", "drop", "fall", "downturn", "softening", "slip", "easing", "cooldown",
    "weak", "soft", "sluggish", "poor", "fragile", "anemic", "underperforming", "slow", "tepid", "lackluster", "deteriorating",
    "down", "lower", "negative", "falling", "decreasing", "declining", "reduced", "subdued", "contracted", "bearish", "receding"
]

positive_market_terms = [
    "surge", "rally", "boom", "recovery", "spike", "jump", "uptick", "upswing", "gain", "bounce", "breakout",
    "rise", "advance", "increase", "growth", "improvement", "climb", "escalation", "rebound", "appreciation", "uptempo",
    "strong", "solid", "robust", "healthy", "resilient", "vibrant", "high-performing", "fast", "hot", "impressive", "strengthening",
    "up", "higher", "positive", "rising", "gaining", "advancing", "expanded", "elevated", "buoyant", "bullish", "accelerating",
    "better", "best", "high", "highest", "record", "peak", "optimistic", "exceeding", "outperforming", "top"
]

def count_sentiment_words(symbol):
    ticker = yf.Ticker(symbol)
    news_items = ticker.news

    titles = []
    for item in news_items:
        content = item.get("content", {})
        title = content.get("title")
        if isinstance(title, str) and title:
            titles.append(title.lower())
    text = " ".join(titles)

    neg_counter = Counter({w: text.count(w) for w in negative_market_terms if text.count(w)})
    pos_counter = Counter({w: text.count(w) for w in positive_market_terms if text.count(w)})

    neg_total = sum(neg_counter.values())
    pos_total = sum(pos_counter.values())
    overall_total = neg_total + pos_total

    return neg_counter, pos_counter, neg_total, pos_total, overall_total

if __name__ == "__main__":
    neg_counts, pos_counts, neg_sum, pos_sum, total = count_sentiment_words("AAPL")

    print(f"Total negative terms: {neg_sum}")

    print(f"Total positive terms: {pos_sum}")
