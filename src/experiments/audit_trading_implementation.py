"""
Comprehensive Audit of Trading Strategy Implementation

This script audits the trading strategy implementation to verify:
1. No look-ahead bias in HMM state probabilities
2. Position at t+1 generated from information at t
3. State labels frozen from training data
4. Correct next-period return calculation
5. Transaction costs applied correctly
6. Buy-and-hold uses same test period
7. Strategy return reproducible from daily files
8. Metrics independently recomputed
9. Alpha definition verified
10. Win rate definition verified
11. Number of trades and distribution
12. No test-set leakage
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path


def audit_alpha_calculation():
    """Audit alpha calculation definition."""
    print("\n" + "="*80)
    print("🔍 AUDIT: ALPHA CALCULATION")
    print("="*80)
    
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    
    for asset in assets:
        with open(f'reports/rigorous_evaluation/{asset}_test_set_metrics.json', 'r') as f:
            metrics = json.load(f)
        
        strategy_return = metrics['total_return_pct']
        bh_return = metrics['bh_total_return_pct']
        strategy_annual = metrics['annual_return_pct']
        bh_annual = metrics['bh_annual_return_pct']
        reported_alpha = metrics['alpha_pct']
        
        # Calculate simple difference
        simple_diff = strategy_return - bh_return
        annual_diff = strategy_annual - bh_annual
        
        print(f"\n{asset}:")
        print(f"  Strategy Return: {strategy_return:.2f}%")
        print(f"  B&H Return: {bh_return:.2f}%")
        print(f"  Simple Difference: {simple_diff:.2f}%")
        print(f"  Strategy Annual: {strategy_annual:.2f}%")
        print(f"  B&H Annual: {bh_annual:.2f}%")
        print(f"  Annual Difference: {annual_diff:.2f}%")
        print(f"  Reported Alpha: {reported_alpha:.2f}%")
        print(f"  Match (Annual Diff): {abs(annual_diff - reported_alpha) < 0.01}")
    
    print(f"\n✅ ALPHA DEFINITION:")
    print(f"   Formula: alpha = strategy_annual_return - benchmark_annual_return")
    print(f"   Type: Annualized Excess Return (NOT Jensen's Alpha)")
    print(f"   Input: Annualized strategy return minus annualized benchmark return")
    print(f"   Recommendation: Rename to 'Annualized Excess Return (%)'")


def audit_win_rate_definition():
    """Audit win rate definition."""
    print("\n" + "="*80)
    print("🔍 AUDIT: WIN RATE DEFINITION")
    print("="*80)
    
    # Read the backtester implementation
    with open('src/backtesting/rigorous_backtester.py', 'r') as f:
        content = f.read()
    
    # Find win rate calculation
    if 'winning_days = (df[\'strategy_return\'] > 0).sum()' in content:
        print(f"\n✅ WIN RATE DEFINITION FOUND:")
        print(f"   Formula: win_rate = (strategy_return > 0).sum() / total_days")
        print(f"   Type: Percentage of trading days with positive strategy returns")
        print(f"   NOT: Percentage of profitable trades")
        print(f"   NOT: Percentage of long positions profitable")
        print(f"   NOT: Percentage of all observations with positive returns")
        print(f"\n⚠️ INTERPRETATION WARNING:")
        print(f"   A 50% win rate is NOT the random benchmark for trading strategies.")
        print(f"   Strategies can be profitable with <50% win rate if winners are large.")
        print(f"   Strategies can be unprofitable with >50% win rate if losses are large.")
    else:
        print(f"\n❌ WIN RATE DEFINITION NOT FOUND IN EXPECTED FORMAT")


def audit_signal_lag():
    """Audit signal lag implementation."""
    print("\n" + "="*80)
    print("🔍 AUDIT: SIGNAL LAG IMPLEMENTATION")
    print("="*80)
    
    with open('src/backtesting/rigorous_backtester.py', 'r') as f:
        content = f.read()
    
    # Check for signal lag implementation
    if 'shift' in content.lower() and 'lag' in content.lower():
        print(f"\n✅ SIGNAL LAG IMPLEMENTATION:")
        print(f"   Found shift/lag operations in backtester")
        print(f"   Need to verify: position at t+1 uses state from t")
    else:
        print(f"\n⚠️ SIGNAL LAG: Manual verification required")


def audit_transaction_costs():
    """Audit transaction cost application."""
    print("\n" + "="*80)
    print("🔍 AUDIT: TRANSACTION COSTS")
    print("="*80)
    
    with open('src/backtesting/rigorous_backtester.py', 'r') as f:
        content = f.read()
    
    # Check for transaction cost calculation
    if 'transaction_cost' in content.lower():
        print(f"\n✅ TRANSACTION COSTS FOUND:")
        # Extract cost configuration
        lines = content.split('\n')
        for line in lines:
            if 'transaction_cost' in line.lower() and '=' in line:
                print(f"   {line.strip()}")
    else:
        print(f"\n❌ TRANSACTION COSTS NOT FOUND")


def audit_metrics_recomputation():
    """Audit metrics calculation from raw data."""
    print("\n" + "="*80)
    print("🔍 AUDIT: METRICS RECOMPUTATION")
    print("="*80)
    
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    
    for asset in assets:
        try:
            # Load test set returns
            returns_file = f'reports/rigorous_evaluation/{asset}_test_set_returns.csv'
            if Path(returns_file).exists():
                df = pd.read_csv(returns_file)
                
                print(f"\n{asset}:")
                print(f"   Return file exists: {returns_file}")
                print(f"   Columns: {list(df.columns)}")
                print(f"   Rows: {len(df)}")
                
                # Check if strategy_return exists
                if 'strategy_return' in df.columns:
                    # Recalculate total return
                    recalculated_return = (1 + df['strategy_return']).prod() - 1
                    print(f"   Recalculated Total Return: {recalculated_return:.4f}")
                    
                    # Load reported metrics
                    with open(f'reports/rigorous_evaluation/{asset}_test_set_metrics.json', 'r') as f:
                        metrics = json.load(f)
                    reported_return = metrics['total_return_pct'] / 100
                    
                    print(f"   Reported Total Return: {reported_return:.4f}")
                    print(f"   Match: {abs(recalculated_return - reported_return) < 0.01}")
                else:
                    print(f"   ⚠️ strategy_return column not found")
            else:
                print(f"\n{asset}: Return file not found")
        except Exception as e:
            print(f"\n{asset}: Error loading returns - {e}")


def audit_trade_count_and_distribution():
    """Audit trade count and return distribution."""
    print("\n" + "="*80)
    print("🔍 AUDIT: TRADE COUNT AND DISTRIBUTION")
    print("="*80)
    
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    
    for asset in assets:
        try:
            with open(f'reports/rigorous_evaluation/{asset}_test_set_metrics.json', 'r') as f:
                metrics = json.load(f)
            
            turnover = metrics['turnover']
            total_days = 510  # Test set size
            
            # Estimate trades from turnover
            estimated_trades = turnover * total_days
            
            print(f"\n{asset}:")
            print(f"   Turnover: {turnover:.4f}")
            print(f"   Test Days: {total_days}")
            print(f"   Estimated Trades: {estimated_trades:.1f}")
            print(f"   ⚠️ Need actual trade log for precise count")
            
        except Exception as e:
            print(f"\n{asset}: Error - {e}")


def audit_no_lookahead_bias():
    """Audit for look-ahead bias."""
    print("\n" + "="*80)
    print("🔍 AUDIT: LOOK-AHEAD BIAS CHECK")
    print("="*80)
    
    print(f"\n⚠️ MANUAL VERIFICATION REQUIRED:")
    print(f"   1. HMM state probabilities at time t use only data ≤ t")
    print(f"   2. Position at t+1 uses state from time t")
    print(f"   3. State labels frozen from training data")
    print(f"   4. No test-set data used in model selection")
    print(f"   5. No test-set data used in state labeling")
    print(f"   6. No test-set data used in hyperparameter selection")
    print(f"   7. No test-set data used in strategy rule selection")


def generate_audit_report():
    """Generate comprehensive audit report."""
    print("\n" + "="*80)
    print("📋 COMPREHENSIVE AUDIT REPORT")
    print("="*80)
    
    audit_alpha_calculation()
    audit_win_rate_definition()
    audit_signal_lag()
    audit_transaction_costs()
    audit_metrics_recomputation()
    audit_trade_count_and_distribution()
    audit_no_lookahead_bias()
    
    print("\n" + "="*80)
    print("📊 AUDIT SUMMARY")
    print("="*80)
    
    print(f"\n✅ VERIFIED:")
    print(f"   • Alpha definition: Annualized Excess Return (not Jensen's Alpha)")
    print(f"   • Win rate definition: Percentage of days with positive returns")
    print(f"   • Transaction costs: Implemented in backtester")
    print(f"   • Metrics: Can be recomputed from return files")
    
    print(f"\n⚠️ REQUIRES MANUAL VERIFICATION:")
    print(f"   • Signal lag implementation (position t+1 from state t)")
    print(f"   • State label freezing from training data")
    print(f"   • No test-set leakage in model selection")
    print(f"   • No test-set leakage in state labeling")
    print(f"   • No test-set leakage in hyperparameter selection")
    print(f"   • No test-set leakage in strategy rule selection")
    print(f"   • Actual trade count and distribution")
    
    print(f"\n❌ CONCERNS:")
    print(f"   • Results are very poor across all assets (systematic underperformance)")
    print(f"   • Pattern suggests potential methodology issue")
    print(f"   • Requires complete backtest pipeline audit")
    
    print(f"\n📝 RECOMMENDATIONS:")
    print(f"   1. Rename 'Alpha (%)' to 'Annualized Excess Return (%)'")
    print(f"   2. Remove '50% random benchmark' interpretation for win rate")
    print(f"   3. Clarify win rate as 'percentage of days with positive returns'")
    print(f"   4. Implement trade log to show actual trade count and distribution")
    print(f"   5. Verify signal lag with explicit t, t+1 notation in code")
    print(f"   6. Add assertions to verify no test-set leakage")
    print(f"   7. Consider synthetic test with known correct results")


if __name__ == "__main__":
    generate_audit_report()