# src/features.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def build_features(
    candles: pd.DataFrame,
    vol_window: int = 20
) -> tuple[pd.DataFrame, np.ndarray, list[str], StandardScaler]:
    """
    From OHLCV candles, build features for sentiment/regime HMM:
    - log_return
    - range_pct
    - vol_change
    - rolling_vol[web:69][web:70][web:71][web:75]
    """
    df = candles.copy()

    df["log_return"] = np.log(df["close"]).diff()
    df["range_pct"] = (df["high"] - df["low"]) / df["close"].shift(1)
    df["vol_change"] = np.log(df["volume"]).diff()
    df["rolling_vol"] = df["log_return"].rolling(vol_window).std()

    df = df.dropna()

    feature_cols = ["log_return", "range_pct", "vol_change", "rolling_vol"]
    X_raw = df[feature_cols].values

    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    return df, X, feature_cols, scaler
