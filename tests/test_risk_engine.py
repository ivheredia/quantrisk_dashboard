import sys
import os
import numpy as np
import pandas as pd

# Add parent directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from risk_engine.data_loader import fetch_portfolio_data, calculate_log_returns, get_portfolio_stats
from risk_engine.metrics import (
    calculate_historical_var_cvar,
    calculate_parametric_var_cvar,
    calculate_monte_carlo_var_cvar,
    calculate_all_risk_metrics
)
from risk_engine.stress_testing import run_stress_test, get_predefined_scenarios


def test_quant_engine():
    print("=== Testing QuantRisk Engine ===")
    tickers = ["AAPL", "MSFT", "NVDA"]
    weights = [0.4, 0.3, 0.3]
    
    print(f"Fetching data for tickers: {tickers}...")
    prices = fetch_portfolio_data(tickers, years_back=1)
    print(f"Prices shape: {prices.shape}")
    assert not prices.empty, "Prices dataframe should not be empty"
    
    log_returns = calculate_log_returns(prices)
    print(f"Log returns shape: {log_returns.shape}")
    assert not log_returns.empty, "Log returns should not be empty"
    
    stats = get_portfolio_stats(log_returns, weights)
    print(f"Portfolio Annual Return: {stats['portfolio_annual_return']:.2%}")
    print(f"Portfolio Annual Volatility: {stats['portfolio_annual_vol']:.2%}")
    print(f"Sharpe Ratio: {stats['sharpe_ratio']:.2f}")
    
    capital = 100000
    confidence = 0.95
    
    print("\n--- Testing Risk Metrics (1-Day & 10-Day) ---")
    all_metrics, _ = calculate_all_risk_metrics(log_returns, weights, confidence, capital, num_simulations=5000)
    
    for horizon in ["1D", "10D"]:
        print(f"\nHorizon: {horizon}")
        for method, res in all_metrics[horizon].items():
            print(f"  [{method:12s}] VaR ($): ${res['var_dollar']:10,.2f} ({res['var_pct']:.2%}) | CVaR ($): ${res['cvar_dollar']:10,.2f} ({res['cvar_pct']:.2%})")
            assert res['var_dollar'] > 0, f"VaR dollar should be positive for {method}"
            assert res['cvar_dollar'] >= res['var_dollar'], f"CVaR dollar should be >= VaR dollar for {method}"
            
    print("\n--- Testing Stress Testing ---")
    scenarios = get_predefined_scenarios()
    scen_name = "Fintech Crisis 2008"
    scen = scenarios[scen_name]
    
    stress_res = run_stress_test(
        weights=stats["weights"],
        daily_mean=stats["daily_mean"],
        daily_cov=stats["daily_cov"],
        confidence_level=confidence,
        horizon_days=1,
        initial_capital=capital,
        vol_multiplier=scen["vol_multiplier"],
        return_shift_pct=scen["return_shift_pct"],
        num_simulations=5000
    )
    
    print(f"Scenario: {scen_name}")
    print(f"Baseline 1D VaR (MC): ${stress_res['baseline']['monte_carlo']['var_dollar']:,.2f}")
    print(f"Stressed 1D VaR (MC): ${stress_res['stressed']['monte_carlo']['var_dollar']:,.2f}")
    print(f"VaR Increase: +${stress_res['var_increase_dollar']:,.2f} (+{stress_res['var_increase_pct']:.1f}%)")
    
    assert stress_res['stressed']['monte_carlo']['var_dollar'] > stress_res['baseline']['monte_carlo']['var_dollar'], "Stressed VaR should be higher than baseline"
    
    print("\n✅ All QuantRisk Engine Tests Passed Successfully!")


if __name__ == "__main__":
    test_quant_engine()
