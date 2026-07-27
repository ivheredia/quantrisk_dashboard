import numpy as np
import pandas as pd
from scipy.stats import norm


def calculate_historical_var_cvar(portfolio_log_returns, confidence_level=0.95, horizon_days=1, initial_capital=100000):
    """
    Computes Historical Value at Risk (VaR) and Conditional VaR (CVaR / Expected Shortfall).
    
    Parameters:
        portfolio_log_returns (pd.Series or np.ndarray): Daily portfolio log returns.
        confidence_level (float): Confidence level (e.g. 0.95 for 95%).
        horizon_days (int): Horizon in days (1 or 10).
        initial_capital (float): Initial portfolio value in dollars.
        
    Returns:
        dict: Dollar VaR, Percentage VaR, Dollar CVaR, Percentage CVaR, Losses distribution.
    """
    returns_series = pd.Series(portfolio_log_returns).dropna()
    
    if horizon_days > 1:
        # Multi-day cumulative log returns using rolling sum
        h_returns = returns_series.rolling(window=horizon_days).sum().dropna()
    else:
        h_returns = returns_series

    # Portfolio dollar loss: L = V_0 * (1 - exp(r))
    losses_dollar = initial_capital * (1.0 - np.exp(h_returns))
    losses_pct = 1.0 - np.exp(h_returns)  # Positive value means a loss
    
    alpha = confidence_level
    var_dollar = np.percentile(losses_dollar, alpha * 100)
    var_pct = np.percentile(losses_pct, alpha * 100)
    
    # CVaR is the conditional mean of losses exceeding VaR
    cvar_dollar = losses_dollar[losses_dollar >= var_dollar].mean()
    cvar_pct = losses_pct[losses_pct >= var_pct].mean()
    
    return {
        "var_dollar": float(var_dollar),
        "var_pct": float(var_pct),
        "cvar_dollar": float(cvar_dollar),
        "cvar_pct": float(cvar_pct),
        "losses_dollar": losses_dollar.values,
        "losses_pct": losses_pct.values,
    }


def calculate_parametric_var_cvar(weights, daily_mean, daily_cov, confidence_level=0.95, horizon_days=1, initial_capital=100000):
    """
    Computes Parametric (Variance-Covariance) VaR and CVaR assuming normal distribution.
    
    Parameters:
        weights (np.ndarray): Asset weights vector.
        daily_mean (pd.Series or np.ndarray): Daily expected log returns vector.
        daily_cov (pd.DataFrame or np.ndarray): Daily covariance matrix.
        confidence_level (float): Confidence level.
        horizon_days (int): Horizon in days.
        initial_capital (float): Portfolio value.
        
    Returns:
        dict: Dollar VaR, Percentage VaR, Dollar CVaR, Percentage CVaR.
    """
    w = np.array(weights, dtype=float)
    mu_d = np.array(daily_mean, dtype=float)
    cov_d = np.array(daily_cov, dtype=float)
    
    # Scaling to horizon
    mu_h = np.dot(w, mu_d) * horizon_days
    sigma_d = np.sqrt(np.dot(w.T, np.dot(cov_d, w)))
    sigma_h = sigma_d * np.sqrt(horizon_days)
    
    z_alpha = norm.ppf(confidence_level)
    
    # Parametric return cutoff
    var_return_cutoff = mu_h - z_alpha * sigma_h
    # Dollar Loss = V_0 * (1 - exp(return_cutoff))
    var_dollar = initial_capital * (1.0 - np.exp(var_return_cutoff))
    var_pct = 1.0 - np.exp(var_return_cutoff)
    
    # Analytical CVaR for Normal Distribution
    # Expected return given return <= cutoff: E[R | R <= cutoff] = mu - sigma * pdf(z) / (1 - confidence)
    pdf_z = norm.pdf(z_alpha)
    cvar_return_cutoff = mu_h - sigma_h * (pdf_z / (1.0 - confidence_level))
    cvar_dollar = initial_capital * (1.0 - np.exp(cvar_return_cutoff))
    cvar_pct = 1.0 - np.exp(cvar_return_cutoff)
    
    return {
        "var_dollar": float(var_dollar),
        "var_pct": float(var_pct),
        "cvar_dollar": float(cvar_dollar),
        "cvar_pct": float(cvar_pct),
    }


def calculate_monte_carlo_var_cvar(
    weights,
    daily_mean,
    daily_cov,
    confidence_level=0.95,
    horizon_days=1,
    initial_capital=100000,
    num_simulations=10000,
    seed=42,
):
    """
    Computes Monte Carlo VaR and CVaR using Geometric Brownian Motion with Cholesky decomposition.
    
    Parameters:
        weights (np.ndarray): Portfolio weights.
        daily_mean (pd.Series or np.ndarray): Daily asset mean log returns.
        daily_cov (pd.DataFrame or np.ndarray): Daily covariance matrix.
        confidence_level (float): Confidence level.
        horizon_days (int): Forecast horizon (days).
        initial_capital (float): Initial portfolio value.
        num_simulations (int): Number of Monte Carlo paths.
        seed (int): Random seed.
        
    Returns:
        dict: Dollar VaR, Percentage VaR, Dollar CVaR, Percentage CVaR,
              losses array, simulated portfolio values array, simulated paths matrix.
    """
    np.random.seed(seed)
    
    w = np.array(weights, dtype=float)
    mu_d = np.array(daily_mean, dtype=float)
    cov_d = np.array(daily_cov, dtype=float)
    num_assets = len(w)
    
    # Asset volatilities
    sigma_d = np.sqrt(np.diag(cov_d))
    
    # Cholesky Decomposition with near-pd handling fallback
    try:
        L = np.linalg.cholesky(cov_d)
    except np.linalg.LinAlgError:
        # Fallback to Eigenvalue Decomposition for positive semi-definite matrix
        eigvals, eigvecs = np.linalg.eigh(cov_d)
        eigvals = np.maximum(eigvals, 1e-10)
        cov_pd = np.dot(eigvecs, np.dot(np.diag(eigvals), eigvecs.T))
        L = np.linalg.cholesky(cov_pd)
        
    # Drift term for Geometric Brownian Motion: (mu - 0.5 * sigma^2)
    drift = mu_d - 0.5 * (sigma_d ** 2)
    
    # Simulate paths for each asset: (num_simulations, horizon_days, num_assets)
    Z = np.random.normal(size=(num_simulations, horizon_days, num_assets))
    
    # Correlated random shocks: epsilon = Z @ L.T
    correlated_shocks = np.einsum('sth,ah->sta', Z, L)
    
    # Log return per day for each path and asset
    daily_sim_returns = drift + correlated_shocks
    
    # Cumulative log return over horizon
    cum_sim_returns = np.sum(daily_sim_returns, axis=1)  # shape: (num_simulations, num_assets)
    
    # Final asset price multiplier S_{i,h} / S_{i,0}
    asset_growth_factors = np.exp(cum_sim_returns)
    
    # Portfolio value at horizon for each simulation
    # V_h = V_0 * sum(w_i * S_{i,h} / S_{i,0})
    simulated_portfolio_values = initial_capital * np.dot(asset_growth_factors, w)
    
    # Dollar losses (positive value = loss)
    simulated_losses_dollar = initial_capital - simulated_portfolio_values
    simulated_losses_pct = (initial_capital - simulated_portfolio_values) / initial_capital
    
    # Calculate VaR and CVaR
    var_dollar = np.percentile(simulated_losses_dollar, confidence_level * 100)
    var_pct = np.percentile(simulated_losses_pct, confidence_level * 100)
    
    cvar_dollar = simulated_losses_dollar[simulated_losses_dollar >= var_dollar].mean()
    cvar_pct = simulated_losses_pct[simulated_losses_pct >= var_pct].mean()
    
    # Generate sample portfolio value paths over time for spaghetti visualization (first 50 simulations)
    # Cumulative return paths shape: (num_simulations, horizon_days + 1)
    sample_sims = min(50, num_simulations)
    daily_cum_returns = np.cumsum(daily_sim_returns[:sample_sims], axis=1) # shape: (sample_sims, horizon_days, num_assets)
    # Prepend 0 log returns for day 0
    zero_day = np.zeros((sample_sims, 1, num_assets))
    full_log_paths = np.concatenate([zero_day, daily_cum_returns], axis=1)
    
    # Portfolio paths
    sample_paths = np.zeros((sample_sims, horizon_days + 1))
    for step in range(horizon_days + 1):
        factors = np.exp(full_log_paths[:, step, :])
        sample_paths[:, step] = initial_capital * np.dot(factors, w)
        
    return {
        "var_dollar": float(var_dollar),
        "var_pct": float(var_pct),
        "cvar_dollar": float(cvar_dollar),
        "cvar_pct": float(cvar_pct),
        "losses_dollar": simulated_losses_dollar,
        "losses_pct": simulated_losses_pct,
        "simulated_values": simulated_portfolio_values,
        "sample_paths": sample_paths,
    }


def calculate_all_risk_metrics(log_returns, weights, confidence_level=0.95, initial_capital=100000, num_simulations=10000):
    """
    Convenience wrapper to compute 1-day and 10-day metrics for all three methodologies.
    
    Returns:
        dict: Nested metrics for 1-day and 10-day horizons across Historical, Parametric, and Monte Carlo.
    """
    stats = get_portfolio_stats_helper(log_returns, weights)
    w = stats["weights"]
    mu_d = stats["daily_mean"]
    cov_d = stats["daily_cov"]
    p_log_returns = stats["portfolio_log_returns"]
    
    results = {}
    for h in [1, 10]:
        h_key = f"{h}D"
        hist = calculate_historical_var_cvar(p_log_returns, confidence_level, h, initial_capital)
        param = calculate_parametric_var_cvar(w, mu_d, cov_d, confidence_level, h, initial_capital)
        mc = calculate_monte_carlo_var_cvar(w, mu_d, cov_d, confidence_level, h, initial_capital, num_simulations)
        
        results[h_key] = {
            "Historical": hist,
            "Parametric": param,
            "Monte Carlo": mc,
        }
        
    return results, stats


def get_portfolio_stats_helper(log_returns, weights):
    from .data_loader import get_portfolio_stats
    return get_portfolio_stats(log_returns, weights)
