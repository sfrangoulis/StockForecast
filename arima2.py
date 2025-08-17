import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from pathlib import Path
from datetime import datetime

# 1. Point to your gainers folder
data_dir = Path("/Users/stamatisfrangoulis/PycharmProjects/summer/data/sp500")

# 2. Find all CSVs
csv_files = sorted(data_dir.glob("*.csv"))

records = []

for csv_path in csv_files:
    symbol = csv_path.stem
    df = pd.read_csv(csv_path, index_col=0)

    # Ensure datetime index
    df.index = pd.to_datetime(df.index, errors='coerce')
    df = df.dropna(subset=["Close"])  # Drop rows with NaN in Close
    ts = pd.to_numeric(df["Close"], errors='coerce').dropna()

    try:
        # Fit ARIMA(1,1,1)
        model = ARIMA(ts, order=(1, 1, 1))
        results = model.fit()

        # One-step forecast
        fc = results.get_forecast(steps=1)
        forecast = fc.predicted_mean.iloc[0]
        forecast_date = fc.predicted_mean.index[0]

        # Last actual
        last_date = ts.index[-1]
        last_actual = ts.iloc[-1]

        # Margin
        margin = forecast - last_actual

        records.append({
            "symbol": symbol,
            "last_date": last_date,
            "forecast_date": forecast_date,
            "last_actual": last_actual,
            "forecast": forecast,
            "margin": margin,
        })
    except Exception as e:
        print(f"Skipping {symbol} due to error: {e}")

# Dump to DataFrame
out_df = pd.DataFrame(records)
out_df = out_df.sort_values(by="margin", ascending=False)

# Save to Desktop
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
desktop_path = Path.home() / "Desktop" / f"sp500_forecast_{timestamp}.csv"
out_df.to_csv(desktop_path, index=False)

print(f"Saved margin report with timestamps to {desktop_path}")
