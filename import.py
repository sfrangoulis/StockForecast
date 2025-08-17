import os
import ssl
import yfinance as yf
import pandas as pd
import pandas.errors as pderr
from datetime import datetime, date
from tqdm import tqdm

# disable SSL verification for Yahoo calls
ssl._create_default_https_context = ssl._create_unverified_context

def download_full_history(ticker: str, out_folder: str, period: str = "5y") -> None:
    """
    Download full OHLCV + Div/Splits history for `ticker`.
    - If no CSV exists: fetch entire `period` and write all columns.
    - If a CSV exists:
       • If it's the old 3-column format, overwrite it with full history.
       • Otherwise append only truly new rows.
    """
    filename = os.path.join(out_folder, f"{ticker.replace('.', '_')}.csv")
    tk = yf.Ticker(ticker)

    # Helper to fetch & write full history
    def fetch_and_write_full():
        df_full = tk.history(period=period, actions=True).reset_index()
        if not df_full.empty:
            df_full.to_csv(filename, index=False)

    if os.path.exists(filename):
        # 1) Try reading existing file
        try:
            existing = pd.read_csv(filename, parse_dates=["Date"])
        except pderr.ParserError:
            # old format or corrupted: overwrite with full
            fetch_and_write_full()
            return

        # 2) Check column count: old files had just 3 cols
        if existing.shape[1] <= 3:
            fetch_and_write_full()
            return

        # 3) Otherwise append only new rows
        last_date = existing["Date"].max().date()
        next_date = last_date + pd.Timedelta(days=1)
        today = date.today()
        if next_date > today:
            return  # already up to date

        df_new = (
            tk.history(
                start=next_date.strftime("%Y-%m-%d"),
                end=(today + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                actions=True
            )
            .reset_index()
        )
        if not df_new.empty:
            df_new.to_csv(filename, mode="a", header=False, index=False)

    else:
        # No file yet: fetch full period
        fetch_and_write_full()


if __name__ == "__main__":
    out_folder = "data/sp500"
    os.makedirs(out_folder, exist_ok=True)

    # Grab S&P 500 symbols (bypass SSL via ssl override above)
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    df = pd.read_html(url, header=0)[0]
    sp500 = [str(s).strip() for s in df["Symbol"]]

    for ticker in tqdm(sp500, desc="Downloading full history", unit="ticker"):
        download_full_history(ticker, out_folder, period="5y")

    print("✔ All done!")
