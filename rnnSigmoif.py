import ssl
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from datetime import datetime

# disable SSL if needed
ssl._create_default_https_context = ssl._create_unverified_context

# --- Config ---
DATA_DIR    = Path('data/sp500')
MODEL_DIR   = Path('models')
SEQ_LENGTH  = 60
HIDDEN_SIZE = 50
NUM_LAYERS  = 2
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Model definition (must match training) ---
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS):
        super().__init__()
        self.lstm   = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.linear(out[:, -1, :])

# prepare position grid
positions = np.arange(-250, 251)  # start positions from -250 to +250

results = []

for csv_path in sorted(DATA_DIR.glob('*.csv')):
    ticker = csv_path.stem

    # 1) load full history
    df = pd.read_csv(csv_path, parse_dates=['Date'], index_col='Date')
    feats = df.select_dtypes('number').columns.tolist()
    data = df[feats].values.astype(float)
    if len(data) < SEQ_LENGTH + 1:
        print(f"Skipping {ticker}: insufficient data")
        continue

    # 2) re-fit scaler & scale
    scaler = MinMaxScaler((0,1)).fit(data)
    scaled = scaler.transform(data)

    # 3) build sequences to compute forecast_date
    n_seqs = len(data) - SEQ_LENGTH

    # 4) load model
    model_path = MODEL_DIR / f'best_model_{ticker}.pth'
    if not model_path.exists():
        print(f"Missing model for {ticker}, skipping")
        continue
    model = LSTMModel(input_size=len(feats)).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    # 5) forecast next Close
    window = torch.tensor(scaled[-SEQ_LENGTH:], dtype=torch.float32) \
                   .unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        scaled_pred = model(window).cpu().item()
    close_idx    = feats.index('Close')
    c_min, c_max = scaler.data_min_[close_idx], scaler.data_max_[close_idx]
    last_actual  = float(df['Close'].iloc[-1])
    forecast_val = scaled_pred * (c_max - c_min) + c_min
    margin       = forecast_val - last_actual

    # compute percentage margin relative to last_actual
    margin_pct   = (margin / last_actual) * 100.0 if last_actual != 0 else np.nan

    # compute end positions for each starting position

    # 6) compute last_date safely
    last_ts = df.index.max()
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize('America/New_York')
    else:
        last_ts = last_ts.tz_convert('America/New_York')
    last_date = last_ts.isoformat(sep=' ')

    results.append({
        'symbol':          ticker,
        'last_date':       last_date,
        'forecast_date':   n_seqs,
        'last_actual':     last_actual,
        'forecast':        forecast_val,
        'margin':          margin,
        'margin_percent':  margin_pct
    })

# 7) assemble, sort by percentage margin desc, and save
out = pd.DataFrame(results)
out = out.sort_values('margin_percent', ascending=False).reset_index(drop=True)

# optionally format percentage column by rounding
out['margin_percent'] = out['margin_percent'].round(2)

# 8) add sigmoid cutoff column based on decreasing thresholds
n = len(out)
thresholds = np.linspace(1, -1, n)
sigmoid_cutoff = []
for pct, th in zip(out['margin_percent'], thresholds):
    if th > 0:
        sigmoid_cutoff.append(pct if pct > th else 0)
    else:
        sigmoid_cutoff.append(pct if pct < th else 0)
out['sigmoid_cutoff'] = sigmoid_cutoff

# write to desktop
desktop = Path.home() / 'Desktop'
desktop.mkdir(exist_ok=True)
now = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f"sp500_forecast_{now}.csv"
out.to_csv(desktop / filename, index=False)
print(f"Wrote {len(out)} rows to {desktop/filename}")
