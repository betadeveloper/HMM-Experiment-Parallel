# src/data_loader.py
import time
import datetime as dt
import requests
import numpy as np
import pandas as pd

def fetch_coinbase_candles(
    product_id: str,
    start_iso: str,
    end_iso: str,
    granularity: int,
    max_points: int = 300,
    pause: float = 0.2
) -> pd.DataFrame:
    """
    Fetch Coinbase Exchange OHLCV candles for given product and period.[web:27][web:59][web:65][web:66][web:68]
    """
    base_url = "https://api.exchange.coinbase.com"
    endpoint = f"/products/{product_id}/candles"

    start_dt = dt.datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
    end_dt = dt.datetime.fromisoformat(end_iso.replace("Z", "+00:00"))

    all_rows = []

    current_start = start_dt
    total_days = (end_dt - start_dt).days
    
    while current_start < end_dt:
        current_end = current_start + dt.timedelta(seconds=granularity * max_points)
        if current_end > end_dt:
            current_end = end_dt

        progress = (current_start - start_dt).days
        print(f"      - Fetching {product_id}: {current_start.date()} to {current_end.date()} ({progress}/{total_days} days)")
        
        params = {
            "start": current_start.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "end": current_end.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "granularity": granularity
        }

        resp = requests.get(base_url + endpoint, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            break

        all_rows.extend(data)
        current_start = current_end
        time.sleep(pause)

    if not all_rows:
        raise ValueError("No candle data returned from Coinbase.")

    cols = ["time", "low", "high", "open", "close", "volume"]
    df = pd.DataFrame(all_rows, columns=cols)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.sort_values("time").set_index("time")

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()

    return df
