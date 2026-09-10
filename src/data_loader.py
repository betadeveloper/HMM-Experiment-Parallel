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
    pause: float = 0.2,
    cache_dir: str = None,
    force_refresh: bool = False
) -> pd.DataFrame:
    """
    Fetch Coinbase Exchange OHLCV candles for given product and period.
    
    Uses caching to avoid repeated API calls. If cached data exists and matches
    the requested parameters, it will be loaded from disk instead of fetching
    from the API.
    
    Args:
        product_id: Coinbase product ID (e.g., "BTC-USD")
        start_iso: Start date in ISO format
        end_iso: End date in ISO format
        granularity: Candle granularity in seconds (86400 for daily, 3600 for hourly)
        max_points: Maximum points per API request
        pause: Pause between API requests in seconds
        cache_dir: Directory to cache data (defaults to data/cache)
        force_refresh: If True, bypass cache and fetch fresh data
    
    Returns:
        DataFrame with OHLCV data indexed by timestamp
    """
    from pathlib import Path
    import hashlib
    
    # Set default cache directory
    if cache_dir is None:
        cache_dir = Path(__file__).resolve().parents[1] / "data" / "cache"
    else:
        cache_dir = Path(cache_dir)
    
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Create cache filename from parameters
    cache_key = f"{product_id}_{start_iso}_{end_iso}_{granularity}"
    cache_hash = hashlib.md5(cache_key.encode()).hexdigest()
    cache_file = cache_dir / f"{cache_hash}.csv"
    
    # Try to load from cache
    if not force_refresh and cache_file.exists():
        print(f"      - Loading {product_id} from cache: {cache_file.name}")
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=True)
        return df
    
    # Fetch from API if cache miss or force refresh
    base_url = "https://api.exchange.coinbase.com"
    endpoint = f"/products/{product_id}/candles"

    start_dt = dt.datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
    end_dt = dt.datetime.fromisoformat(end_iso.replace("Z", "+00:00"))

    all_rows = []

    current_start = start_dt
    total_days = (end_dt - start_dt).days
    
    print(f"      - Fetching {product_id} from Coinbase API")
    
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

    # Deduplicate: keep first occurrence of each timestamp to ensure unique daily observations
    before_dedup = len(df)
    df = df[~df.index.duplicated(keep='first')]
    after_dedup = len(df)
    if before_dedup != after_dedup:
        print(f"      - Removed {before_dedup - after_dedup} duplicate timestamps")
    
    # Save to cache
    df.to_csv(cache_file)
    print(f"      - Cached {product_id} data to: {cache_file.name}")

    return df
