import datetime
import numpy as np
import pandas as pd
import yfinance as yf


def fetch_portfolio_data(tickers, years_back=2):
    """
    Downloads historical adjusted closing prices for a list of tickers.
    
    Parameters:
        tickers (list of str): Ticker symbols (e.g. ['AAPL', 'MSFT', 'NVDA'])
        years_back (int): Number of historical years to fetch.
        
    Returns:
        pd.DataFrame: Cleaned DataFrame of historical prices (dates x tickers).
    """
    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=int(years_back * 365.25))
    
    tickers = [t.strip().upper() for t in tickers if t.strip()]
    if not tickers:
        raise ValueError("No valid tickers provided.")
        
    data = yf.download(tickers, start=start_date, end=end_date, progress=False)
    
    if data.empty:
        raise ValueError("No price data retrieved from YFinance for tickers: " + ", ".join(tickers))
        
    # Handle single ticker vs multi ticker structure
    if isinstance(data.columns, pd.MultiIndex):
        if 'Adj Close' in data.columns.levels[0]:
            prices = data['Adj Close']
        elif 'Close' in data.columns.levels[0]:
            prices = data['Close']
        else:
            prices = data.iloc[:, 0:len(tickers)]
    else:
        if 'Adj Close' in data.columns:
            prices = data[['Adj Close']]
        elif 'Close' in data.columns:
            prices = data[['Close']]
        else:
            prices = data
            
    # Ensure DataFrame format and clean missing values
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
        
    prices = prices.dropna(how='all').ffill().bfill()
    
    # Check if all requested tickers are in columns
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        # If yfinance returned a single-level df with uppercase/lowercase mismatch
        cols_upper = {col.upper(): col for col in prices.columns}
        renames = {}
        for m in missing:
            if m in cols_upper:
                renames[cols_upper[m]] = m
        if renames:
            prices = prices.rename(columns=renames)
            
    return prices


def calculate_log_returns(prices):
    """
    Calculates vectorized logarithmic daily returns: r_t = ln(P_t / P_{t-1}).
    
    Parameters:
        prices (pd.DataFrame): Asset prices.
        
    Returns:
        pd.DataFrame: Log returns.
    """
    log_returns = np.log(prices / prices.shift(1)).dropna()
    return log_returns


def get_portfolio_stats(log_returns, weights):
    """
    Calculates key portfolio statistical moments and matrices.
    
    Parameters:
        log_returns (pd.DataFrame): Daily asset log returns.
        weights (np.ndarray): Portfolio asset weights (sum to 1).
        
    Returns:
        dict: Mean returns, covariance matrix, correlation matrix,
              portfolio daily/annualized returns and volatility.
    """
    weights = np.array(weights, dtype=float)
    weights = weights / np.sum(weights)  # Ensure normalized weights
    
    daily_mean = log_returns.mean()
    daily_cov = log_returns.cov()
    corr_matrix = log_returns.corr()
    
    # Portfolio daily metrics
    portfolio_daily_return = np.dot(weights, daily_mean)
    portfolio_daily_vol = np.sqrt(np.dot(weights.T, np.dot(daily_cov, weights)))
    
    # Annualized metrics (252 trading days)
    portfolio_annual_return = portfolio_daily_return * 252
    portfolio_annual_vol = portfolio_daily_vol * np.sqrt(252)
    sharpe_ratio = (portfolio_annual_return - 0.02) / portfolio_annual_vol if portfolio_annual_vol > 0 else 0.0
    
    # Individual asset log returns aggregated into portfolio log returns series
    portfolio_log_returns = log_returns.dot(weights)
    
    return {
        "weights": weights,
        "daily_mean": daily_mean,
        "daily_cov": daily_cov,
        "corr_matrix": corr_matrix,
        "portfolio_daily_return": portfolio_daily_return,
        "portfolio_daily_vol": portfolio_daily_vol,
        "portfolio_annual_return": portfolio_annual_return,
        "portfolio_annual_vol": portfolio_annual_vol,
        "sharpe_ratio": sharpe_ratio,
        "portfolio_log_returns": portfolio_log_returns,
    }
