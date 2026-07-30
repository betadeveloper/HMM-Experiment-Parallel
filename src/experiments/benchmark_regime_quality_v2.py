import numpy as np
from hmmlearn.hmm import GaussianHMM
from src.data_loader import fetch_coinbase_candles
from src.features import build_features
from src.config import DataConfig
import time

# Load data
data_cfg = DataConfig(
    product_id="BTC-USD",
    start_iso="2019-01-01T00:00:00Z",
    end_iso="2026-01-01T00:00:00Z",
    granularity=86400,
    vol_window=20
)
candles = fetch_coinbase_candles(
    product_id=data_cfg.product_id,
    start_iso=data_cfg.start_iso,
    end_iso=data_cfg.end_iso,
    granularity=data_cfg.granularity
)
df_feat, X, feature_cols, scaler = build_features(candles, vol_window=data_cfg.vol_window)

# Compare restarts
for n_restarts in [1, 10]:
    best_score = -np.inf
    start_time = time.time()
    for _ in range(n_restarts):
        model = GaussianHMM(
            n_components=3,
            covariance_type='diag',
            n_iter=300,
            init_params='stmc'
        )
        model.fit(X)
        score = model.score(X)
        if score > best_score:
            best_score = score
    duration = time.time() - start_time
    print(f"n_restarts={n_restarts}: Best Log-likelihood={best_score:.2f}, Time={duration:.2f}s")
