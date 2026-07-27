# 📈 QuantRisk Dashboard

QuantRisk Dashboard is a local and cloud-ready portfolio risk management platform built in Python using **Streamlit**, **Plotly**, **NumPy**, and **SciPy**.

It provides quantitative risk metrics, Value at Risk (VaR), and Conditional Value at Risk (CVaR / Expected Shortfall) across **Historical**, **Parametric (Variance-Covariance)**, and **Monte Carlo (Geometric Brownian Motion with Cholesky decomposition)** methodologies, along with interactive stress testing scenarios.

---

## ✨ Features

- **Portfolio Configuration**: Dynamic ticker input via `yfinance`, weight allocation, and initial capital input.
- **Quantitative Risk Engine**:
  - Logarithmic returns & covariance matrix calculation.
  - 1-Day and 10-Day VaR & CVaR at 90%, 95%, and 99% confidence levels.
  - Multi-asset Monte Carlo simulation maintaining asset return correlation via Cholesky decomposition.
- **Interactive Visualizations**:
  - Asset correlation heatmaps & allocation donut charts.
  - Overlaid loss distribution histograms comparing Historical vs. Simulated losses.
  - 50-path simulated portfolio trajectory spaghetti plots.
- **Stress Testing Engine**:
  - Predefined scenarios: *2008 Financial Crisis*, *2000 Tech Crash*, *Inflation Rate Shock*, and *Black Swan Event*.
  - Custom volatility multipliers and parallel return market shifts.

---

## 🛠️ Local Installation & Running

1. **Clone the repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/quantrisk_dashboard.git
   cd quantrisk_dashboard
   ```

2. **Create a virtual environment and install dependencies**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application**:
   ```bash
   streamlit run app.py
   ```

---

## 🌐 Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/).
3. Connect your GitHub account, select your repository `quantrisk_dashboard`, set Main file path to `app.py`, and click **Deploy**!
