import yfinance as yf
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def load_data(symbol="GOOG"):
    df = yf.download(symbol, period="5y")
    df = df[["Close"]]
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df.dropna(inplace=True)
    return df

def prepare(df, window=60):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df)

    X, y = [], []
    for i in range(window, len(df)):
        X.append(scaled[i-window:i])
        y.append(scaled[i,0])

    split = int(0.8 * len(X))
    return X[:split], y[:split], X[split:], y[split:], scaler
