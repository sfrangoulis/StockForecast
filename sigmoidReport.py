import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from datetime import datetime

# --- Load forecast DataFrame ---
forecast_path = Path.home() / "Desktop" / "sp500_forecast_20250626_201745.csv"
forecast_df   = pd.read_csv(forecast_path)

# Ensure numeric types
forecast_df['forecast']    = pd.to_numeric(forecast_df['forecast'], errors='coerce')
forecast_df['last_actual'] = pd.to_numeric(forecast_df.get('last_actual', np.nan), errors='coerce')

# --- Fetch actual prices ---
actuals = []
for symbol in forecast_df['symbol']:
    try:
        hist = yf.Ticker(symbol).history(period="1d")
        actuals.append(hist['Close'].iloc[-1] if not hist.empty else np.nan)
    except Exception:
        actuals.append(np.nan)
forecast_df['actual']      = actuals

# --- Calculate raw error and percent difference ---
forecast_df['actual_diff']  = forecast_df['actual'] - forecast_df['forecast']
forecast_df['percent_diff'] = (forecast_df['actual_diff'] / forecast_df['actual']) * 100

# --- Use existing sigmoid_cutoff from file, do NOT recreate ---
if 'sigmoid_cutoff' not in forecast_df.columns:
    raise KeyError("Column 'sigmoid_cutoff' not found in forecast file.")

# --- Compute positions and profit/loss end_position for non-zero sigmoid_cutoff only ---
n = len(forecast_df)
# equally spaced potential positions from 100 down to -100
potential_positions = np.linspace(100, -100, n)
positions = []
end_positions = []

# profit/loss = position * (actual - last_actual)
for potential, scut, last, actual in zip(
    potential_positions,
    forecast_df['sigmoid_cutoff'],
    forecast_df['last_actual'],
    forecast_df['actual']
):
    # only assign position if sigmoid_cutoff is non-zero
    if scut > 0 and potential > 0 or scut < 0 and potential < 0:
        pos = potential
        profit_loss = pos * (actual - last)
    else:
        pos = 0
        profit_loss = 0
    positions.append(pos)
    end_positions.append(profit_loss)

# Attach new columns
df = forecast_df.copy()
df['position']     = positions
df['end_position'] = end_positions

# ---- Optional: total raw error ----
total_error = df['actual_diff'].abs().sum()
print(f"Total raw forecast error across all symbols: {total_error:.2f}")

# ---- Save detailed comparison CSV to desktop ----
timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = Path.home() / "Desktop" / f"sp500_forecast_with_actuals2_{timestamp}.csv"
df.to_csv(output_path, index=False)
print(f"✅ Saved comparison (with percent errors) to {output_path}")

# ---- Append timestamp & total error to results.csv ----
results_path = Path("/Users/stamatisfrangoulis/PycharmProjects/summer/results.csv")
row_df = pd.DataFrame([[timestamp, total_error]], columns=["timestamp", "total_error"])
if results_path.exists():
    row_df.to_csv(results_path, mode="a", header=False, index=False)
else:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    row_df.to_csv(results_path, mode="w", header=True, index=False)
print(f"✅ Appended timestamp and total_error to {results_path}")
