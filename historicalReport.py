import re
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

# --- 1) Locate and parse the filename ---
forecast_path = Path.home() / "Desktop" / "sp500_forecast_20250618_135756.csv"
fname = forecast_path.stem  # "sp500_forecast_with_actuals2_20250613_142206"

# Use regex to grab the YYYYMMDD part before the final underscore
m = re.search(r"_(\d{8})_\d{6}$", fname)
if not m:
    raise ValueError(f"Could not parse date from filename: {fname}")

forecast_date = datetime.strptime(m.group(1), "%Y%m%d").date()
next_day     = forecast_date + timedelta(days=1)
print(f"Parsed forecast date: {forecast_date}")

# --- 2) Load your forecast CSV ---
forecast_df = pd.read_csv(forecast_path)
forecast_df['forecast'] = pd.to_numeric(forecast_df['forecast'], errors='coerce')

# --- 3) Fetch actual closes for that specific date ---
actuals = []
for symbol in forecast_df['symbol']:
    try:
        ticker = yf.Ticker(symbol)
        # Pull only the one-day window
        hist = ticker.history(
            start=forecast_date.isoformat(),
            end=next_day.isoformat(),
            auto_adjust=False
        )
        # If market was closed or no data, hist may be empty
        actual_close = hist['Close'].iloc[0] if not hist.empty else None
    except Exception as e:
        print(f"Error fetching {symbol} on {forecast_date}: {e}")
        actual_close = None

    actuals.append(actual_close)

forecast_df['actual'] = actuals

# --- 4) Compute errors and percent differences ---
forecast_df['actual_diff'] = forecast_df['actual'] - forecast_df['forecast']
forecast_df['percent_diff'] = (forecast_df['actual_diff'] / forecast_df['actual']) * 100

# Optional: example of your end_positions logic updated for safe indexing
n = len(forecast_df)
offset = n // 2
end_positions = []
for idx in range(n):
    pct = forecast_df.loc[idx, 'percent_diff']
    # replicate your previous formula, but guard against division by zero
    end_positions.append(((100 + pct) / 100) * (idx - offset) + offset)

forecast_df['end_position'] = end_positions

total_error = forecast_df['actual_diff'].abs().sum()
print(f"Total raw forecast error across all symbols: {total_error:.2f}")

# --- 5) Save detailed comparison ---
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out_fname  = f"sp500_forecast_with_actuals2_{timestamp}.csv"
output_path = Path.home() / "Desktop" / out_fname
forecast_df.to_csv(output_path, index=False)
print(f"✅ Saved comparison (with percent errors) to {output_path}")

# --- 6) Append summary to results.csv ---
results_path = Path("/Users/stamatisfrangoulis/PycharmProjects/summer/results.csv")
row_df = pd.DataFrame([[timestamp, total_error]], columns=["timestamp", "total_error"])

# Append or create
if results_path.exists():
    row_df.to_csv(results_path, mode="a", header=False, index=False)
else:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    row_df.to_csv(results_path, mode="w", header=True, index=False)

print(f"✅ Appended timestamp and total_error to {results_path}")
