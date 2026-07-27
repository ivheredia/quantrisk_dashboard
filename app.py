import os
import sys
import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Ensure risk_engine is importable
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from risk_engine.data_loader import fetch_portfolio_data, calculate_log_returns, get_portfolio_stats
from risk_engine.metrics import (
    calculate_historical_var_cvar,
    calculate_parametric_var_cvar,
    calculate_monte_carlo_var_cvar,
    calculate_all_risk_metrics,
)
from risk_engine.stress_testing import run_stress_test, get_predefined_scenarios


# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="QuantRisk Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS FOR HIGH-END QUANT AESTHETICS ---
st.markdown(
    """
    <style>
    /* Dark quantitative dashboard palette */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    
    /* Headers & Text */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', -apple-system, sans-serif;
        font-weight: 700;
        color: #f0f6fc !important;
    }
    
    .subtitle {
        color: #8b949e;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(22, 27, 34, 0.8), rgba(33, 38, 45, 0.9));
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.25rem;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.4);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .metric-card:hover {
        border-color: #58a6ff;
        transform: translateY(-2px);
    }
    
    .metric-title {
        color: #8b949e;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #58a6ff;
        margin: 0.3rem 0;
    }

    .metric-value-danger {
        color: #ff7b72;
    }

    .metric-value-warning {
        color: #d29922;
    }
    
    .metric-subtitle {
        color: #7d8590;
        font-size: 0.8rem;
    }

    /* Custom Tables */
    div[data-testid="stTable"] table {
        border-collapse: separate;
        border-spacing: 0;
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #30363d;
    }

    div[data-testid="stTable"] th {
        background-color: #161b22 !important;
        color: #58a6ff !important;
    }

    /* Streamlit Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #161b22;
        padding: 8px;
        border-radius: 12px;
        border: 1px solid #30363d;
    }

    .stTabs [data-baseweb="tab"] {
        height: 48px;
        border-radius: 8px;
        color: #8b949e;
        font-weight: 600;
    }

    .stTabs [aria-selected="true"] {
        background-color: #21262d !important;
        color: #58a6ff !important;
        border: 1px solid #30363d;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --- MAIN HEADER ---
st.markdown("<h1>📈 QuantRisk Dashboard</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='subtitle'>Plataforma de Análisis de Riesgo de Portafolio: Value at Risk (VaR), CVaR y Pruebas de Estrés</p>",
    unsafe_allow_html=True,
)


# --- SIDEBAR INPUTS ---
st.sidebar.markdown("### 📌 Configuración del Portafolio")

tickers_input = st.sidebar.text_input(
    "Tickers (separados por coma):",
    value="AAPL, MSFT, NVDA, GOOGL, AMZN",
    help="Ingresa símbolos de YFinance válidos.",
)
tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

initial_capital = st.sidebar.number_input(
    "Capital Inicial ($):",
    min_value=1000.0,
    max_value=100000000.0,
    value=100000.0,
    step=10000.0,
    format="%.2f",
)

years_back = st.sidebar.selectbox(
    "Histórico de Precios:",
    options=[1, 2, 3, 5],
    index=1,
    format_func=lambda x: f"{x} año(s)",
)

# Weights Configuration
st.sidebar.markdown("#### Pesos de los Activos")
equal_weights = st.sidebar.checkbox("Pesos Iguales", value=True)

weights = []
if equal_weights or len(tickers) == 0:
    if len(tickers) > 0:
        weights = [1.0 / len(tickers)] * len(tickers)
else:
    raw_weights = []
    for ticker in tickers:
        w = st.sidebar.number_input(
            f"Peso {ticker} (%)", min_value=0.0, max_value=100.0, value=100.0 / len(tickers)
        )
        raw_weights.append(w)
    total_raw = sum(raw_weights)
    if total_raw > 0:
        weights = [w / total_raw for w in raw_weights]
    else:
        weights = [1.0 / len(tickers)] * len(tickers)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Parámetros de Riesgo")

confidence_level = st.sidebar.select_slider(
    "Nivel de Confianza (1 - α):",
    options=[0.90, 0.95, 0.99],
    value=0.95,
    format_func=lambda x: f"{int(x * 100)}%",
)

horizon_days = st.sidebar.radio(
    "Horizonte Temporal:",
    options=[1, 10],
    index=0,
    format_func=lambda x: f"{x} Día(s)",
)

num_simulations = st.sidebar.slider(
    "Simulaciones Monte Carlo:",
    min_value=1000,
    max_value=20000,
    value=10000,
    step=1000,
)


# --- DATA FETCHING & PROCESSING ---
@st.cache_data(ttl=3600, show_spinner=False)
def load_data(ticker_list, yrs):
    return fetch_portfolio_data(ticker_list, years_back=yrs)


with st.spinner("📥 Cargando datos de mercado y procesando métricas..."):
    try:
        prices_df = load_data(tickers, years_back)
        log_returns_df = calculate_log_returns(prices_df)
        
        # Adjust tickers in case yfinance filtered some out
        valid_tickers = list(log_returns_df.columns)
        if len(valid_tickers) != len(tickers):
            tickers = valid_tickers
            weights = [1.0 / len(tickers)] * len(tickers)
            
        stats = get_portfolio_stats(log_returns_df, weights)
        
        # Calculate Risk Metrics across horizons
        hist_metrics = calculate_historical_var_cvar(
            stats["portfolio_log_returns"], confidence_level, horizon_days, initial_capital
        )
        param_metrics = calculate_parametric_var_cvar(
            stats["weights"], stats["daily_mean"], stats["daily_cov"], confidence_level, horizon_days, initial_capital
        )
        mc_metrics = calculate_monte_carlo_var_cvar(
            stats["weights"], stats["daily_mean"], stats["daily_cov"], confidence_level, horizon_days, initial_capital, num_simulations
        )
        
    except Exception as e:
        st.error(f"❌ Error al cargar datos: {str(e)}")
        st.stop()


# --- DASHBOARD TABS ---
tab1, tab2, tab3 = st.tabs([
    "📊 Resumen & Métricas de Riesgo",
    "🎲 Distribución de Pérdidas & Monte Carlo",
    "⚡ Pruebas de Estrés (Stress Testing)",
])


# ==========================================
# TAB 1: EXECUTIVE SUMMARY & METRICS
# ==========================================
with tab1:
    st.markdown(f"### 🎯 Resumen del Portafolio (Capital: ${initial_capital:,.2f})")
    
    # KPI Metric Cards Row
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    
    with kpi1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Volatilidad Anual</div>
                <div class="metric-value">{stats['portfolio_annual_vol']:.2%}</div>
                <div class="metric-subtitle">Retorno Esperado: {stats['portfolio_annual_return']:.2%}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
    with kpi2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Ratio Sharpe (Rf = 2%)</div>
                <div class="metric-value">{stats['sharpe_ratio']:.2f}</div>
                <div class="metric-subtitle">Retorno/Riesgo Ajustado</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">VaR Monte Carlo ({horizon_days}D @ {int(confidence_level*100)}%)</div>
                <div class="metric-value metric-value-warning">${mc_metrics['var_dollar']:,.2f}</div>
                <div class="metric-subtitle">{mc_metrics['var_pct']:.2%} del capital total</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">CVaR / ES ({horizon_days}D @ {int(confidence_level*100)}%)</div>
                <div class="metric-value metric-value-danger">${mc_metrics['cvar_dollar']:,.2f}</div>
                <div class="metric-subtitle">Pérdida promedio en cola ({mc_metrics['cvar_pct']:.2%})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    
    # Comparison Matrix across Methods
    st.markdown("### 📋 Comparativa de Metodologías de Riesgo")
    
    all_res, _ = calculate_all_risk_metrics(
        log_returns_df, weights, confidence_level, initial_capital, num_simulations=num_simulations
    )
    
    comp_data = []
    for h_label, h_dict in [("1 Día", all_res["1D"]), ("10 Días", all_res["10D"])]:
        for method_name, m_val in h_dict.items():
            comp_data.append({
                "Horizonte": h_label,
                "Metodología": method_name,
                "VaR ($)": f"${m_val['var_dollar']:,.2f}",
                "VaR (%)": f"{m_val['var_pct']:.2%}",
                "CVaR / Expected Shortfall ($)": f"${m_val['cvar_dollar']:,.2f}",
                "CVaR (%)": f"{m_val['cvar_pct']:.2%}",
            })
            
    st.table(pd.DataFrame(comp_data))
    
    st.markdown("---")
    
    # Plots Row: Allocation & Historical Cumulative Performance
    col_left, col_right = st.columns([1, 2])
    
    with col_left:
        st.markdown("#### 🥧 Asignación de Activos")
        fig_donut = px.pie(
            names=tickers,
            values=weights,
            hole=0.5,
            color_discrete_sequence=px.colors.sequential.Tealgrn,
        )
        fig_donut.update_layout(
            margin=dict(t=20, b=20, l=20, r=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9"),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_right:
        st.markdown("#### 📉 Rendimiento Histórico Acumulado")
        # Compute cumulative wealth normalized to 100
        cum_returns = (1 + log_returns_df).cumprod()
        port_cum = (1 + stats["portfolio_log_returns"]).cumprod()
        cum_returns["PORTAFOLIO"] = port_cum
        
        fig_perf = px.line(
            cum_returns,
            x=cum_returns.index,
            y=cum_returns.columns,
            color_discrete_map={"PORTAFOLIO": "#58a6ff"},
        )
        fig_perf.update_layout(
            margin=dict(t=20, b=20, l=20, r=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9"),
            xaxis_title="",
            yaxis_title="Factor de Crecimiento",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_perf, use_container_width=True)

    # Correlation Heatmap
    st.markdown("#### 🔗 Matriz de Correlación de Activos")
    fig_corr = px.imshow(
        stats["corr_matrix"],
        text_auto=".2f",
        color_continuous_scale="Blues",
        aspect="auto",
    )
    fig_corr.update_layout(
        margin=dict(t=20, b=20, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c9d1d9"),
    )
    st.plotly_chart(fig_corr, use_container_width=True)


# ==========================================
# TAB 2: LOSS DISTRIBUTION & MONTE CARLO
# ==========================================
with tab2:
    st.markdown("### 🎲 Distribución de Pérdidas y Simulación de Monte Carlo")
    st.markdown(
        f"Comparación entre la distribución histórica de pérdidas y las {num_simulations:,} trayectorias simuladas vía Movimiento Browniano Geométrico con descomposición de Cholesky."
    )
    
    col_hist, col_mc = st.columns(2)
    
    with col_hist:
        st.markdown(f"#### Histogramas de Pérdida en $ ({horizon_days}D Horizon)")
        
        fig_loss = go.Figure()
        
        # Historical losses trace
        fig_loss.add_trace(go.Histogram(
            x=hist_metrics["losses_dollar"],
            name="Histórico",
            opacity=0.6,
            marker_color="#38d9a9",
            nbinsx=50,
        ))
        
        # Monte Carlo losses trace
        fig_loss.add_trace(go.Histogram(
            x=mc_metrics["losses_dollar"],
            name="Monte Carlo",
            opacity=0.5,
            marker_color="#58a6ff",
            nbinsx=60,
        ))
        
        # VaR and CVaR lines
        fig_loss.add_vline(
            x=mc_metrics["var_dollar"],
            line_dash="dash",
            line_color="#d29922",
            annotation_text=f"VaR MC (${mc_metrics['var_dollar']:,.0f})",
            annotation_position="top right",
        )
        fig_loss.add_vline(
            x=mc_metrics["cvar_dollar"],
            line_dash="solid",
            line_color="#ff7b72",
            annotation_text=f"CVaR MC (${mc_metrics['cvar_dollar']:,.0f})",
            annotation_position="top left",
        )
        
        fig_loss.update_layout(
            barmode="overlay",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9"),
            xaxis_title="Pérdida en Capital ($)",
            yaxis_title="Frecuencia",
            legend=dict(orientation="h", y=1.1),
        )
        st.plotly_chart(fig_loss, use_container_width=True)

    with col_mc:
        st.markdown("#### 🍝 Trayectorias Simuladas del Portafolio")
        
        # Spaghetti plot of sample paths
        sample_paths = mc_metrics["sample_paths"]
        days = list(range(horizon_days + 1))
        
        fig_paths = go.Figure()
        for i in range(sample_paths.shape[0]):
            fig_paths.add_trace(go.Scatter(
                x=days,
                y=sample_paths[i, :],
                mode="lines",
                line=dict(width=1, color="rgba(88, 166, 255, 0.2)"),
                showlegend=False,
            ))
            
        # Add mean path & initial capital line
        mean_path = np.mean(sample_paths, axis=0)
        fig_paths.add_trace(go.Scatter(
            x=days,
            y=mean_path,
            mode="lines+markers",
            name="Trayectoria Promedio",
            line=dict(width=3, color="#58a6ff"),
        ))
        
        fig_paths.add_hline(
            y=initial_capital,
            line_dash="dot",
            line_color="#8b949e",
            annotation_text=f"Capital Inicial (${initial_capital:,.0f})",
        )
        
        fig_paths.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9"),
            xaxis_title="Días de Simulación",
            yaxis_title="Valor del Portafolio ($)",
            showlegend=True,
        )
        st.plotly_chart(fig_paths, use_container_width=True)

    # Statistical Moments
    st.markdown("#### 📐 Estadísticos de Cola de la Distribución Simulada")
    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    
    losses = mc_metrics["losses_dollar"]
    mean_l = np.mean(losses)
    std_l = np.std(losses)
    skew_l = pd.Series(losses).skew()
    kurt_l = pd.Series(losses).kurtosis()
    
    col_s1.metric("Pérdida Media ($)", f"${mean_l:,.2f}")
    col_s2.metric("Desviación Estándar ($)", f"${std_l:,.2f}")
    col_s3.metric("Sesgo (Skewness)", f"{skew_l:.2f}")
    col_s4.metric("Curtosis en Cola", f"{kurt_l:.2f}")


# ==========================================
# TAB 3: STRESS TESTING
# ==========================================
with tab3:
    st.markdown("### ⚡ Pruebas de Estrés (Stress Testing)")
    st.markdown(
        "Aplica shocks directos a la matriz de covarianza (volatilidad) y desplazamientos paralelos a los retornos esperados para simular escenarios de crisis financiera."
    )
    
    scenarios = get_predefined_scenarios()
    scen_choice = st.selectbox(
        "Selecciona un Escenario de Estrés Predefinido o Personalizado:",
        options=list(scenarios.keys()) + ["Personalizado"],
    )
    
    if scen_choice != "Personalizado":
        sel_scen = scenarios[scen_choice]
        st.info(f"ℹ️ **{scen_choice}**: {sel_scen['description']}")
        default_vol = sel_scen["vol_multiplier"]
        default_shift = sel_scen["return_shift_pct"] * 100.0
    else:
        default_vol = 1.5
        default_shift = -10.0
        
    col_shock1, col_shock2 = st.columns(2)
    with col_shock1:
        vol_mult = st.slider(
            "Multiplicador de Volatilidad (Shock Covarianza):",
            min_value=1.0,
            max_value=3.0,
            value=float(default_vol),
            step=0.1,
            format="%.1fx",
            help="1.0x = Volatilidad Normal, 2.0x = +100% de Volatilidad",
        )
    with col_shock2:
        return_shift = st.slider(
            "Desplazamiento Paralelo de Retornos (%):",
            min_value=-30.0,
            max_value=10.0,
            value=float(default_shift),
            step=1.0,
            format="%.1f%%",
            help="-10% = Caída paralela del mercado de 10%",
        )
        
    # Execute Stress Test
    stress_results = run_stress_test(
        weights=stats["weights"],
        daily_mean=stats["daily_mean"],
        daily_cov=stats["daily_cov"],
        confidence_level=confidence_level,
        horizon_days=horizon_days,
        initial_capital=initial_capital,
        vol_multiplier=vol_mult,
        return_shift_pct=return_shift / 100.0,
        num_simulations=num_simulations,
    )
    
    st.markdown("---")
    
    # Stress Metrics KPI Cards
    s_col1, s_col2, s_col3, s_col4 = st.columns(4)
    
    base_var = stress_results["baseline"]["monte_carlo"]["var_dollar"]
    str_var = stress_results["stressed"]["monte_carlo"]["var_dollar"]
    base_cvar = stress_results["baseline"]["monte_carlo"]["cvar_dollar"]
    str_cvar = stress_results["stressed"]["monte_carlo"]["cvar_dollar"]
    
    with s_col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">VaR Base ({horizon_days}D @ {int(confidence_level*100)}%)</div>
                <div class="metric-value">${base_var:,.2f}</div>
                <div class="metric-subtitle">Condición Normal de Mercado</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s_col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">VaR Estresado ({horizon_days}D @ {int(confidence_level*100)}%)</div>
                <div class="metric-value metric-value-danger">${str_var:,.2f}</div>
                <div class="metric-subtitle">Bajo Choque de Estrés</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s_col3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Incremento en VaR ($)</div>
                <div class="metric-value metric-value-warning">+${stress_results['var_increase_dollar']:,.2f}</div>
                <div class="metric-subtitle">+{stress_results['var_increase_pct']:.1f}% de riesgo adicional</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s_col4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">CVaR Estresado</div>
                <div class="metric-value metric-value-danger">${str_cvar:,.2f}</div>
                <div class="metric-subtitle">Pérdida Máxima Esperada en Cola</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    
    # Visual Bar Chart: Baseline vs Stressed VaR / CVaR
    st.markdown("#### 📊 Comparativa de Riesgo: Base vs Estresado")
    
    categories = ["VaR Paramétrico", "VaR Monte Carlo", "CVaR Paramétrico", "CVaR Monte Carlo"]
    baseline_vals = [
        stress_results["baseline"]["parametric"]["var_dollar"],
        stress_results["baseline"]["monte_carlo"]["var_dollar"],
        stress_results["baseline"]["parametric"]["cvar_dollar"],
        stress_results["baseline"]["monte_carlo"]["cvar_dollar"],
    ]
    stressed_vals = [
        stress_results["stressed"]["parametric"]["var_dollar"],
        stress_results["stressed"]["monte_carlo"]["var_dollar"],
        stress_results["stressed"]["parametric"]["cvar_dollar"],
        stress_results["stressed"]["monte_carlo"]["cvar_dollar"],
    ]
    
    fig_stress = go.Figure(data=[
        go.Bar(name="Normal / Baseline", x=categories, y=baseline_vals, marker_color="#58a6ff"),
        go.Bar(name="Escenario Estresado", x=categories, y=stressed_vals, marker_color="#ff7b72"),
    ])
    
    fig_stress.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c9d1d9"),
        yaxis_title="Riesgo en Capital ($)",
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig_stress, use_container_width=True)
