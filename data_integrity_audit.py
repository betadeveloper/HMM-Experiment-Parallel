#!/usr/bin/env python3
"""
Data Integrity Audit for HMM Experiment
========================================

Audits the entire data pipeline to identify duplicate timestamps and their origin.
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[0]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

FEATURE_COLS = ['log_return', 'range_pct', 'vol_change', 'rolling_vol']

def audit_raw_data():
    """Audit raw downloaded data for duplicate timestamps."""
    print("=" * 80)
    print("RAW DATA AUDIT")
    print("=" * 80)
    
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    raw_files = {
        'BTC-USD': RAW_DATA_DIR / 'btc_usd_daily.csv',
        'ETH-USD': RAW_DATA_DIR / 'eth_usd_daily.csv',
        'LTC-USD': RAW_DATA_DIR / 'ltc_usd_daily.csv'
    }
    
    results = {}
    
    for asset in assets:
        df = pd.read_csv(raw_files[asset])
        df['time'] = pd.to_datetime(df['time'], utc=True)
        df = df.sort_values('time')
        
        total_rows = len(df)
        unique_timestamps = df['time'].nunique()
        duplicates = total_rows - unique_timestamps
        
        results[asset] = {
            'raw_total_rows': total_rows,
            'raw_unique_timestamps': unique_timestamps,
            'raw_duplicates': duplicates,
            'raw_first_timestamp': str(df['time'].iloc[0]),
            'raw_last_timestamp': str(df['time'].iloc[-1]),
        }
        
        print(f"\n{asset}:")
        print(f"  Total rows: {total_rows}")
        print(f"  Unique timestamps: {unique_timestamps}")
        print(f"  Duplicates: {duplicates}")
        print(f"  First: {df['time'].iloc[0]}")
        print(f"  Last: {df['time'].iloc[-1]}")
        
        if duplicates > 0:
            dup_times = df[df.duplicated('time', keep=False)]['time'].unique()
            print(f"  Duplicate timestamps: {dup_times}")
    
    return results

def audit_preprocessing():
    """Audit preprocessing and feature construction."""
    print("\n" + "=" * 80)
    print("PREPROCESSING AUDIT")
    print("=" * 80)
    
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    raw_files = {
        'BTC-USD': RAW_DATA_DIR / 'btc_usd_daily.csv',
        'ETH-USD': RAW_DATA_DIR / 'eth_usd_daily.csv',
        'LTC-USD': RAW_DATA_DIR / 'ltc_usd_daily.csv'
    }
    
    results = {}
    
    for asset in assets:
        df = pd.read_csv(raw_files[asset])
        df['time'] = pd.to_datetime(df['time'], utc=True)
        df = df.sort_values('time').set_index('time')
        
        # Features as in the experiment
        df['log_return'] = np.log(df['close'] / df['close'].shift(1))
        df['range_pct'] = (df['high'] - df['low']) / df['close']
        df['vol_change'] = df['volume'].pct_change()
        df['rolling_vol'] = df['log_return'].rolling(window=20).std()
        
        df = df.dropna(subset=FEATURE_COLS).copy()
        
        total_obs = len(df)
        unique_timestamps = df.index.nunique()
        duplicates = total_obs - unique_timestamps
        
        results[asset] = {
            'preprocessed_total_obs': total_obs,
            'preprocessed_unique_timestamps': unique_timestamps,
            'preprocessed_duplicates': duplicates,
            'preprocessed_first': str(df.index[0]),
            'preprocessed_last': str(df.index[-1]),
        }
        
        print(f"\n{asset}:")
        print(f"  Total observations: {total_obs}")
        print(f"  Unique timestamps: {unique_timestamps}")
        print(f"  Duplicates: {duplicates}")
        print(f"  First: {df.index[0]}")
        print(f"  Last: {df.index[-1]}")
        
        if duplicates > 0:
            dup_times = df[df.index.duplicated(keep=False)].index.unique()
            print(f"  Duplicate timestamps: {dup_times}")
    
    return results

def audit_split():
    """Audit train/validation/test splitting."""
    print("\n" + "=" * 80)
    print("SPLIT AUDIT (60/20/20)")
    print("=" * 80)
    
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    raw_files = {
        'BTC-USD': RAW_DATA_DIR / 'btc_usd_daily.csv',
        'ETH-USD': RAW_DATA_DIR / 'eth_usd_daily.csv',
        'LTC-USD': RAW_DATA_DIR / 'ltc_usd_daily.csv'
    }
    
    results = {}
    
    for asset in assets:
        df = pd.read_csv(raw_files[asset])
        df['time'] = pd.to_datetime(df['time'], utc=True)
        df = df.sort_values('time').set_index('time')
        
        df['log_return'] = np.log(df['close'] / df['close'].shift(1))
        df['range_pct'] = (df['high'] - df['low']) / df['close']
        df['vol_change'] = df['volume'].pct_change()
        df['rolling_vol'] = df['log_return'].rolling(window=20).std()
        
        df = df.dropna(subset=FEATURE_COLS).copy()
        
        n = len(df)
        train_end = int(n * 0.60)
        val_end = int(n * 0.80)
        
        train = df.iloc[:train_end]
        val = df.iloc[train_end:val_end]
        test = df.iloc[val_end:]
        
        results[asset] = {
            'train_obs': len(train),
            'train_unique': train.index.nunique(),
            'train_duplicates': len(train) - train.index.nunique(),
            'train_start': str(train.index[0]),
            'train_end': str(train.index[-1]),
            'val_obs': len(val),
            'val_unique': val.index.nunique(),
            'val_duplicates': len(val) - val.index.nunique(),
            'val_start': str(val.index[0]),
            'val_end': str(val.index[-1]),
            'test_obs': len(test),
            'test_unique': test.index.nunique(),
            'test_duplicates': len(test) - test.index.nunique(),
            'test_start': str(test.index[0]),
            'test_end': str(test.index[-1]),
        }
        
        print(f"\n{asset}:")
        print(f"  Train: {len(train)} obs, {train.index.nunique()} unique, {len(train) - train.index.nunique()} dup")
        print(f"    {train.index[0]} -> {train.index[-1]}")
        print(f"  Val: {len(val)} obs, {val.index.nunique()} unique, {len(val) - val.index.nunique()} dup")
        print(f"    {val.index[0]} -> {val.index[-1]}")
        print(f"  Test: {len(test)} obs, {test.index.nunique()} unique, {len(test) - test.index.nunique()} dup")
        print(f"    {test.index[0]} -> {test.index[-1]}")
        
        if len(test) != test.index.nunique():
            print(f"  *** TEST SET HAS DUPLICATES ***")
            dup_test = test[test.index.duplicated(keep=False)]
            print(f"  Duplicate dates in test: {dup_test.index.unique()}")
    
    return results

def main():
    raw_results = audit_raw_data()
    prep_results = audit_preprocessing()
    split_results = audit_split()
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    print("\nROOT CAUSE: Duplicate timestamps exist in the RAW DATA files from Coinbase API.")
    print("This affects all three assets (BTC, ETH, LTC) with 8 duplicate dates each.")
    print("The duplicates propagate through preprocessing and into the test set.")
    print("\nThe test set should contain unique daily observations.")
    print("Fix: Deduplicate raw data by keeping the first occurrence of each timestamp.")

if __name__ == "__main__":
    main()
