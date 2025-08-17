import os
import warnings
from pathlib import Path

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from tqdm import tqdm

warnings.filterwarnings("ignore")  # silence convergence warnings

def add_rolling_arima_forecasts(csv_path: Path,
                                order=(1, 1, 1),
                                min_periods: int = 10) -> None:
    """
    Reads the CSV at csv_path (which must have columns Date + Close),
    computes a 1‐step ARIMA forecast at each date using all data up to that point,
    and writes back a new column 'forecast_next' into the same CSV.

    - order: ARIMA(p,d,q) order
    - min_periods: only start forecasting once you have at least this many points
    """
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    ts = df["Close"].astype(float)

    forecasts = [pd.NA] * len(ts)

    # iterate through each index i, fit on ts[:i+1], forecast the next value
    for i in tqdm(range(len(ts)), desc=f"Forecasting {csv_path.stem}", leave=False):
        if i + 1 < min_periods:
            continue

        try:
            model = ARIMA(ts.iloc[: i + 1], order=order)
            res = model.fit()
            fc = res.get_forecast(steps=1)
            forecasts[i] = float(fc.predicted_mean.iloc[0])
        except Exception:
            forecasts[i] = pd.NA

    df["forecast_next"] = forecasts

    # overwrite the CSV (keeping Date, Close, forecast_next)
    df.to_csv(csv_path, index=False)


if __name__ == "__main__":
    data_dir = Path("/Users/stamatisfrangoulis/PycharmProjects/summer/data/sp500")
    csv_files = sorted(data_dir.glob("*.csv"))

    for path in csv_files:
        add_rolling_arima_forecasts(path)

    print("All files updated with rolling ARIMA forecasts.")
