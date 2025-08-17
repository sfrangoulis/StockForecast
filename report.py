import pandas as pd
import yfinance as yf
from pathlib import Path
from datetime import datetime

# Load your forecast CSV
forecast_path = Path.home() / "Desktop" / "sp500_forecast_20250626_201745.csv"
forecast_df = pd.read_csv(forecast_path)

# Ensure numeric forecasts
forecast_df['forecast'] = pd.to_numeric(forecast_df['forecast'], errors='coerce')

# Prepare list to hold actuals
actuals = []

# For each symbol, grab the latest close on Yahoo
for symbol in forecast_df['symbol']:
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1d")
        actual_price = hist['Close'].iloc[-1] if not hist.empty else None
    except Exception as e:
        print(f"Error fetching latest for {symbol}: {e}")
        actual_price = None

    actuals.append(actual_price)

# Attach to DataFrame
forecast_df['actual'] = actuals

# Calculate raw error
forecast_df['actual_diff'] = (forecast_df['actual'] - forecast_df['forecast'])

# ---- New: percent difference relative to the actual price ----
forecast_df['percent_diff'] = ((forecast_df['actual_diff'] / forecast_df['actual']) * 100)

end_positions=[]
for i in range(-250,251):
    end_positions.append((((100+forecast_df['percent_diff'][i+250])/100)*(-i))+i)
forecast_df['end_position'] = end_positions

# Optional: if you still want the total raw error
total_error = abs(forecast_df[('actual_diff')]).sum()
print(f"Total raw forecast error across all symbols: {total_error:.2f}")

# Save the detailed comparison CSV to desktop
ts = datetime.now().strftime("%Y%m%d_%H%M%S")

# Build a filename that includes the timestamp
filename = f"sp500_forecast_with_actuals_{ts}.csv"
output_path = Path.home() / "Desktop" / filename

# (Optional) ensure the directory exists
output_path.parent.mkdir(parents=True, exist_ok=True)

# Save
forecast_df.to_csv(output_path, index=False)
print(f"✅ Saved forecast file to {output_path}")
