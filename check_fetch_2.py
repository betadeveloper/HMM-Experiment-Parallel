
from src.data_loader import fetch_coinbase_candles
try:
    for p, start in [("BTC-USD", "2017-01-01T00:00:00Z"), ("ETH-USD", "2017-01-01T00:00:00Z"), ("LTC-USD", "2020-10-01T00:00:00Z")]:
        print(f"Fetching {p}")
        df = fetch_coinbase_candles(p, start, "2020-12-31T00:00:00Z", 86400)
        print(f"Fetched {p}: {len(df)} rows")
except Exception as e:
    print(f"Error: {e}")
