import numpy as np
from .metrics import calculate_parametric_var_cvar, calculate_monte_carlo_var_cvar


def get_predefined_scenarios():
    """
    Returns predefined historical and hypothetical stress testing scenarios.
    """
    return {
        "Fintech Crisis 2008": {
            "description": "Simula la volatilidad extrema y el colapso del mercado visto en 2008.",
            "vol_multiplier": 2.0,       # +100% Volatility
            "return_shift_pct": -0.15,   # -15% Return shift
        },
        "Tech Crash 2000": {
            "description": "Simula una corrección severa del sector tecnológico.",
            "vol_multiplier": 1.5,       # +50% Volatility
            "return_shift_pct": -0.10,   # -10% Return shift
        },
        "Inflation & Rate Shock": {
            "description": "Simula un entorno de tasas al alza y choque inflacionario.",
            "vol_multiplier": 1.3,       # +30% Volatility
            "return_shift_pct": -0.05,   # -5% Return shift
        },
        "Black Swan Event": {
            "description": "Simula un evento de cola extrema de baja probabilidad y alto impacto.",
            "vol_multiplier": 2.5,       # +150% Volatility
            "return_shift_pct": -0.25,   # -25% Return shift
        },
    }


def run_stress_test(
    weights,
    daily_mean,
    daily_cov,
    confidence_level=0.95,
    horizon_days=1,
    initial_capital=100000,
    vol_multiplier=1.0,
    return_shift_pct=0.0,
    num_simulations=10000,
):
    """
    Applies stress shocks to expected returns and covariance matrix, re-calculating VaR and CVaR.
    
    Parameters:
        weights (np.ndarray): Asset weights.
        daily_mean (pd.Series or np.ndarray): Daily log returns mean.
        daily_cov (pd.DataFrame or np.ndarray): Daily covariance matrix.
        confidence_level (float): Confidence level (0.95, 0.99).
        horizon_days (int): Horizon (1 or 10 days).
        initial_capital (float): Portfolio value.
        vol_multiplier (float): Multiplier for volatility (1.0 = baseline, 1.5 = +50% vol).
        return_shift_pct (float): Parallel shift added to horizon return (-0.05 = -5% shock).
        num_simulations (int): Monte Carlo simulations count.
        
    Returns:
        dict: Baseline vs Stressed risk metrics comparison.
    """
    w = np.array(weights, dtype=float)
    mu_d = np.array(daily_mean, dtype=float)
    cov_d = np.array(daily_cov, dtype=float)
    
    # 1. Compute Baseline Metrics
    baseline_param = calculate_parametric_var_cvar(
        w, mu_d, cov_d, confidence_level, horizon_days, initial_capital
    )
    baseline_mc = calculate_monte_carlo_var_cvar(
        w, mu_d, cov_d, confidence_level, horizon_days, initial_capital, num_simulations
    )
    
    # 2. Apply Stress Shocks
    # Shocked covariance: Variance scales with vol_multiplier^2
    cov_stressed = cov_d * (vol_multiplier ** 2)
    
    # Shocked mean returns: shift added per day over horizon
    daily_shift = return_shift_pct / horizon_days
    mu_stressed = mu_d + daily_shift
    
    # 3. Compute Stressed Metrics
    stressed_param = calculate_parametric_var_cvar(
        w, mu_stressed, cov_stressed, confidence_level, horizon_days, initial_capital
    )
    stressed_mc = calculate_monte_carlo_var_cvar(
        w, mu_stressed, cov_stressed, confidence_level, horizon_days, initial_capital, num_simulations
    )
    
    # Capital at Risk Increase
    var_increase_dollar = stressed_mc["var_dollar"] - baseline_mc["var_dollar"]
    var_increase_pct = (
        (var_increase_dollar / baseline_mc["var_dollar"]) * 100.0 if baseline_mc["var_dollar"] > 0 else 0.0
    )
    
    cvar_increase_dollar = stressed_mc["cvar_dollar"] - baseline_mc["cvar_dollar"]
    
    return {
        "vol_multiplier": vol_multiplier,
        "return_shift_pct": return_shift_pct,
        "baseline": {
            "parametric": baseline_param,
            "monte_carlo": baseline_mc,
        },
        "stressed": {
            "parametric": stressed_param,
            "monte_carlo": stressed_mc,
        },
        "var_increase_dollar": float(var_increase_dollar),
        "var_increase_pct": float(var_increase_pct),
        "cvar_increase_dollar": float(cvar_increase_dollar),
    }
