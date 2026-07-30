
from src.data_loader import fetch_coinbase_candles
try:
    for p in ["BTC-USD", "ETH-USD", "LTC-USD"]:
        print(f"Fetching {p}")
        df = fetch_coinbase_candles(p, "2017-01-01T00:00:00Z", "2020-12-31T00:00:00Z", 86400)
        print(f"Fetched {p}: {len(df)} rows")
except Exception as e:
    print(f"Error: {e}")
