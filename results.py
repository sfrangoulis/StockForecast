import pandas as pd
import yfinance as yf
from pathlib import Path
from datetime import datetime

# Load your forecast CSV
forecast_path = Path.home() / "Desktop" / "sp500_forecast_20250613_144535.csv"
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
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = Path.home() / "Desktop" / f"sp500_forecast_with_actuals2_{timestamp}.csv"
forecast_df.to_csv(output_path, index=False)
print(f"✅ Saved comparison (with percent errors) to {output_path}")

# ---- APPEND TIMESTAMP & TOTAL ERROR TO results.csv ----
results_path = Path("/Users/stamatisfrangoulis/PycharmProjects/summer/results.csv")

# Prepare a one‐row DataFrame
row_df = pd.DataFrame(
    [[timestamp, total_error]],
    columns=["timestamp", "total_error"]
)

# Append (or create) the results file
if results_path.exists():
    row_df.to_csv(results_path, mode="a", header=False, index=False)
else:
    # Ensure directory exists
    results_path.parent.mkdir(parents=True, exist_ok=True)
    row_df.to_csv(results_path, mode="w", header=True, index=False)

print(f"✅ Appended timestamp and total_error to {results_path}")
