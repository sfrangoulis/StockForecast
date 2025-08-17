import os
import ssl
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# --- Configuration ---
DATA_DIR = Path('data/sp500')  # Folder containing ticker CSVs
MODEL_DIR = Path('models')
MODEL_DIR.mkdir(exist_ok=True)

SEQ_LENGTH = 60
BATCH_SIZE = 32
HIDDEN_SIZE = 50
NUM_LAYERS = 2
LR = 0.001
EPOCHS = 50
PATIENCE = 10

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# --- Dataset and Model classes ---
class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = X;
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.linear(out[:, -1, :])


# --- Loop over each CSV (ticker) ---
for csv_path in sorted(DATA_DIR.glob('*.csv')):
    ticker = csv_path.stem
    print(f"\n=== Training on {ticker} ===")

    # 1) load
    df = pd.read_csv(csv_path, parse_dates=['Date'], index_col='Date')

    # 2) pick all numeric cols (e.g. Open, High, Low, Close, Volume, Dividends, Stock Splits)
    feature_cols = df.select_dtypes(include='number').columns.tolist()
    data = df[feature_cols].values.astype(float)

    # 3) scale
    scaler = MinMaxScaler(feature_range=(0, 1)).fit(data)
    scaled = scaler.transform(data)

    # 4) build sequences
    X_list, y_list = [], []
    close_idx = feature_cols.index('Close')
    for i in range(SEQ_LENGTH, len(scaled)):
        X_list.append(scaled[i - SEQ_LENGTH:i, :])
        y_list.append(scaled[i, close_idx])
    X = np.stack(X_list)  # (n_samples, SEQ_LENGTH, n_features)
    y = np.array(y_list)  # (n_samples,)

    # 5) to tensors & split
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)
    split = int(0.8 * len(X_t))
    train_X, test_X = X_t[:split], X_t[split:]
    train_y, test_y = y_t[:split], y_t[split:]

    train_loader = DataLoader(SequenceDataset(train_X, train_y),
                              batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(SequenceDataset(test_X, test_y),
                             batch_size=BATCH_SIZE)

    # 6) model / optimizer
    model = LSTMModel(input_size=len(feature_cols)).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # 7) train with early stopping
    best_loss = float('inf')
    patience = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward();
            optimizer.step()

        # quick val on last 10% of train
        model.eval()
        with torch.no_grad():
            val_X = train_X[-max(1, split // 10):].to(device)
            val_y = train_y[-max(1, split // 10):].to(device)
            val_loss = criterion(model(val_X), val_y).item()
        print(f"[{ticker}] Epoch {epoch:02d}  Val Loss: {val_loss:.6f}")

        if val_loss < best_loss:
            best_loss, patience = val_loss, 0
            torch.save(model.state_dict(), MODEL_DIR / f'best_model_{ticker}.pth')
        else:
            patience += 1
            if patience >= PATIENCE:
                print(f"[{ticker}] Early stopping at epoch {epoch}")
                break

    # 8) test evaluation
    model.load_state_dict(torch.load(MODEL_DIR / f'best_model_{ticker}.pth', map_location=device))
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            test_loss += criterion(model(xb), yb).item()
    test_loss /= len(test_loader)
    print(f"[{ticker}] Test Loss: {test_loss:.6f}")
