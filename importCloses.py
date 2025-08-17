import os
import time
import yfinance as yf
import pandas as pd
import ssl
from datetime import datetime
from tqdm import tqdm

ssl._create_default_https_context = ssl._create_unverified_context

def download_close(ticker: str, out_folder: str, period: str = "5y") -> None:
    """
    Download historical Open + Close prices for a single ticker:
     - If the CSV exists, append only new rows.
     - Otherwise fetch full period history.
    Writes exactly three columns: Date, Open, Close.
    """
    filename = os.path.join(out_folder, f"{ticker.replace('.', '_')}.csv")
    try:
        if os.path.exists(filename):
            existing = pd.read_csv(filename, parse_dates=["Date"])
            last_date = existing["Date"].max()
            start_str = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

            new = (
                yf.Ticker(ticker)
                  .history(start=start_str)[["Open", "Close"]]
                  .reset_index()
            )
            if not new.empty:
                new.to_csv(filename, mode="a", header=False, index=False)
        else:
            full = (
                yf.Ticker(ticker)
                  .history(period=period)[["Open", "Close"]]
                  .reset_index()
            )
            full.to_csv(filename, index=False)
        # time.sleep(0.5)  # optional throttle
    except Exception as e:
        tqdm.write(f"✗ {ticker}: {e}")

if __name__ == "__main__":
    # 1) Prepare folder
    out_folder = "data/sp500"
    os.makedirs(out_folder, exist_ok=True)

    # 2) Grab list of S&P 500 symbols
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    df = pd.read_html(url, header=0)[0]
    sp500 = [str(t).strip() for t in df["Symbol"]]

    # 3) Single progress bar for all tickers
    for ticker in tqdm(sp500, desc="Downloading closes", unit="ticker"):
        download_close(ticker, out_folder, period="5y")

    print("All done!")