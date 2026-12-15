"""LSTM price forecast and a rule-based judgement of price declines."""
import numpy as np
import pandas as pd
import torch
import yfinance as yf
from torch import nn

WINDOW = 30    
HORIZON = 7  
EPOCHS = 60


class PriceLSTM(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 32, batch_first=True)
        self.out = nn.Linear(32, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.out(output[:, -1]).squeeze(-1)


def load_history(ticker, period="5y"):
    hist = yf.Ticker(ticker).history(period=period)
    return hist.dropna(subset=["Close"]) if not hist.empty else hist


def rsi(close, days=14):
    change = close.diff()
    gain = change.clip(lower=0).rolling(days).mean()
    loss = (-change.clip(upper=0)).rolling(days).mean()
    return 100 * gain / (gain + loss)


def train(x, y):
    torch.manual_seed(42)
    model = PriceLSTM(x.shape[2])
    optimiser = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(x)).split(64):
            optimiser.zero_grad()
            loss_fn(model(x[batch]), y[batch]).backward()
            optimiser.step()
    model.eval()
    return model


def lstm_forecast(ticker, hist):
    if len(hist) < 300:
        return "LSTM unavailable: needs at least 300 days of price history."

    close = hist["Close"]
    volume = hist["Volume"].astype(float)
    features = pd.DataFrame({
        "return": np.log(close).diff(),
        "volume": np.log1p(volume) - np.log1p(volume).rolling(20).mean(),
        "trend": close / close.rolling(20).mean() - 1,
        "rsi": rsi(close) / 100,
    }).replace([np.inf, -np.inf], np.nan).fillna(0).iloc[20:]
    prices = close.iloc[20:].to_numpy()
    values = features.to_numpy(dtype=np.float32)

    # Each sample: 30 days of features -> return over the following 7 days
    ends = np.arange(WINDOW - 1, len(values) - HORIZON)
    target = np.log(prices[ends + HORIZON] / prices[ends]).astype(np.float32)
    split = int(len(ends) * 0.8)
    train_count = split - HORIZON   # gap stops test-period prices leaking into training

    # Scale using the training period only
    seen = values[:ends[train_count - 1] + 1]
    mean, std = seen.mean(axis=0), seen.std(axis=0) + 1e-8
    scaled = (values - mean) / std
    x = torch.from_numpy(np.stack([scaled[e - WINDOW + 1:e + 1] for e in ends]))
    scale = float(target[:train_count].std()) + 1e-8
    y = torch.from_numpy(target / scale)

    # 1. Test on the most recent 20% of history, which the model did not train on
    model = train(x[:train_count], y[:train_count])
    with torch.no_grad():
        predicted = model(x[split:]).numpy() * scale
    actual = target[split:]
    error = np.mean(np.abs(predicted - actual))
    no_change_error = np.mean(np.abs(actual))
    direction = np.mean((predicted > 0) == (actual > 0)) * 100
    always_up = np.mean(actual > 0) * 100
    always_one_way = max(always_up, 100 - always_up)
    useful = error < no_change_error and direction > always_one_way

    # 2. Retrain on everything, then forecast from the latest 30 days
    model = train(x, y)
    with torch.no_grad():
        latest = torch.from_numpy(scaled[-WINDOW:][None])
        change = float(np.exp(model(latest).item() * scale) - 1)

    reliability = ("Better than simple guessing in this test (still uncertain)" if useful
                   else "Low (no better than simple guessing)")
    return f"""LSTM Forecast for {ticker}:
7-Day Price: {prices[-1] * (1 + change):.2f}
7-Day Change: {change * 100:+.2f}%
Test Direction Accuracy: {direction:.1f}% (always guessing one way: {always_one_way:.1f}%)
Test Average Error: {error * 100:.2f}% (assuming no change: {no_change_error * 100:.2f}%)
Reliability: {reliability}"""


def judge_decline(ticker, hist, market, lstm_text):
    if len(hist) < 60:
        return "Decline check unavailable: not enough price history."

    close = hist["Close"]
    price = close.iloc[-1]

    def change(series, days):
        return (series.iloc[-1] / series.iloc[-1 - days] - 1) * 100

    day, week, month = change(close, 1), change(close, 5), change(close, 20)
    from_high = (price / close.iloc[-252:].max() - 1) * 100
    header = (f"1 Day: {day:+.2f}%\n5 Days: {week:+.2f}%\n20 Days: {month:+.2f}%\n"
              f"From 52-Week High: {from_high:+.2f}%")

    if not (day <= -2 or week <= -3 or month <= -8 or from_high <= -15):
        return f"Verdict: NO SIGNIFICANT DECLINE\n{header}"

    score, signals = 0, []

    def add(points, reason):
        nonlocal score
        score += points
        signals.append(f"Signal: {reason}")

    if price < close.iloc[-50:].mean():
        add(1, "Price is below its 50-day average")
    if len(close) >= 200 and price < close.iloc[-200:].mean():
        add(2, "Price is below its 200-day average (long-term weakness)")
    if from_high <= -20:
        add(1, "More than 20% below the 52-week high")
    volume = hist["Volume"]
    if day < 0 and volume.iloc[-1] > 1.5 * volume.iloc[-21:-1].mean():
        add(1, "Falling on unusually heavy trading volume")
    if market is not None and len(market) > 20:
        gap = month - change(market["Close"], 20)
        if gap <= -5:
            add(1, f"Trails the market by {-gap:.1f} points over 20 days (company-specific)")
        else:
            signals.append("Signal: Roughly in line with or ahead of the market over 20 days")
    if "Reliability: Better" in lstm_text and "7-Day Change: -" in lstm_text:
        add(1, "LSTM expects a further fall")
    if rsi(close).iloc[-1] < 30:
        signals.append("Signal: RSI below 30 (oversold, a bounce is possible but not certain)")

    verdict = "SERIOUS DECLINE" if score >= 4 else "CAUTION" if score >= 2 else "NORMAL DIP"
    return "\n".join([f"Verdict: {verdict}", header] + signals)