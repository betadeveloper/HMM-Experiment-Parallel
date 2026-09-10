from dataclasses import dataclass

@dataclass
class DataConfig:
    product_id: str = "BTC-USD"
    start_iso: str = "2019-01-01T00:00:00Z"
    end_iso: str   = "2026-01-01T00:00:00Z"
    granularity: int = 86400  # 86400 = 1d, 3600 = 1h
    vol_window: int = 20      # rolling volatility window


@dataclass
class HMMConfig:
    n_states: int = 3  # Conceptual: 3-state bull/neutral/bear model, but actual states determined by data
    covariance_type: str = "full"
    n_iter: int = 300
    random_state: int = 42
    train_split: float = 0.8  # 80% train, 20% test
