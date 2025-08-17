import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from pathlib import Path

data_dir = Path("/Users/stamatisfrangoulis/PycharmProjects/summer/data/gainers")

csv_files = sorted(data_dir.glob("*.csv"))

for csv_path in csv_files:
    print(f"\n\n=== Processing {csv_path.name} ===")
    df = pd.read_csv(csv_path, parse_dates=True, index_col=0)
    ts = df["Close"].dropna()

    # fit ARIMA(1,1,1)
    order = (1, 1, 1)
    model = ARIMA(ts, order=order)
    results = model.fit()

    # 1‐step forecast
    forecast = results.get_forecast(steps=1).predicted_mean.iloc[0]

    # last actual
    last_actual = ts.iloc[-1]

    # margin (forecast minus last actual)
    margin = forecast - last_actual

    print(
        f"{csv_path.stem} → last actual = {last_actual:.2f}, "
        f"forecast = {forecast:.2f}, margin = {margin:.2f}"
    )




