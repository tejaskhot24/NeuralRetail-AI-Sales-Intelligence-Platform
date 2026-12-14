

"""
NeuralRetail - AI-Powered Sales Intelligence Dashboard
Fully refactored with theme support and optimized layout
"""

from pathlib import Path
import sys
import datetime
import io
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_option_menu import option_menu

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api_client import api_is_available, fetch_churn_predictions, fetch_dashboard_summary, fetch_forecast, fetch_inventory_status, fetch_weekly_forecast  # noqa: E402
from core import (  # noqa: E402
    build_customer_rfm,
    bottom_products_frame,
    churn_rate_from_cleaned,
    daily_demand_frame,
    load_cleaned_data,
    load_customer_rfm,
    load_customer_segments,
    load_inventory_status,
    load_churn_model,
    load_prophet_model,
    monthly_sales_frame,
    top_product,
    top_products_frame,
)

try:
    import pickle
    from forecasting import aggregate_weekly, build_features, predict_future
except Exception:  # pragma: no cover - forecasting deps optional for dashboard fallback
    pickle = None

# Page config
st.set_page_config(
    page_title="NeuralRetail | AI-Powered Sales Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================================
# THEME DETECTION & CSS
# ============================================================================

def get_theme_mode() -> str:
    """Detect current Streamlit theme mode using JavaScript"""
    # Use JavaScript to detect the actual browser/system theme preference
    js_code = """
    <script>
        const theme = window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
        window.parent.postMessage({type: 'streamlit:setComponentValue', value: theme}, '*');
    </script>
    """
    # For now, we'll use a session state variable that can be toggled
    if "theme_mode" not in st.session_state:
        st.session_state.theme_mode = "light"  # Default to light
    
    return st.session_state.theme_mode


def load_css():
    """Load theme-aware CSS with CSS variables for dark/light mode support"""
    
    # Theme detection
    theme = get_theme_mode()
    is_dark = theme == "dark"
    
    # JavaScript to detect system theme preference and auto-switch
    js_theme_detection = """
    <script>
        // Detect system theme preference
        const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
        
        // Listen for theme changes
        window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', e => {
            const newTheme = e.matches ? 'dark' : 'light';
            // Force page reload to apply new theme
            setTimeout(() => window.location.reload(), 100);
        });
    </script>
    """
    
    # CSS Variables for theme support
    st.markdown(f"""
    {js_theme_detection}
    <style>
        :root {{
            /* Theme variables - dynamically set */
            --bg-primary: {'#0E1117' if is_dark else '#F0F4F8'};
            --bg-secondary: {'#1E2128' if is_dark else '#FFFFFF'};
            --bg-card: {'#1E2128' if is_dark else '#FFFFFF'};
            --bg-hover: {'#2A2D35' if is_dark else '#F8FAFC'};
            --bg-sidebar: {'#1A1C23' if is_dark else '#FFFFFF'};
            --text-primary: {'#FAFAFA' if is_dark else '#1A2332'};
            --text-secondary: {'#A0A0A0' if is_dark else '#5A6C7D'};
            --text-muted: {'#6C6C6C' if is_dark else '#999999'};
            --border-color: {'#2A2D35' if is_dark else '#E8ECF0'};
            --shadow-color: {'rgba(255,255,255,0.05)' if is_dark else 'rgba(0,0,0,0.06)'};
            --primary: #007BFF;
            --primary-dark: #0056B3;
            --primary-light: {'#1A3A5C' if is_dark else '#E8F4FD'};
            --success: #28A745;
            --danger: #DC3545;
            --warning: #FFC107;
            --info: #17A2B8;
            --purple: #6F42C1;
            --radius: 12px;
            --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }}

        /* Force theme on all containers */
        .stApp, .stApp > div, [data-testid="stAppViewContainer"] {{
            background: var(--bg-primary) !important;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"],
        [data-testid="stSidebarContent"] {{
            background: var(--bg-sidebar) !important;
            border-right: 1px solid var(--border-color) !important;
        }}
        section[data-testid="stSidebar"] * {{
            color: var(--text-primary) !important;
        }}

        /* Headers and text */
        h1, h2, h3, h4, h5, h6, p, div, span, label {{
            color: var(--text-primary) !important;
        }}

        /* Buttons */
        .stButton > button {{
            background: var(--primary) !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.4rem 1.2rem !important;
            font-weight: 600 !important;
            font-size: 0.8rem !important;
            transition: var(--transition) !important;
        }}
        .stButton > button:hover {{
            transform: translateY(-2px) !important;
            box-shadow: 0 4px 16px rgba(0,123,255,0.3) !important;
        }}
        
        /* Download buttons specifically */
        .stDownloadButton > button {{
            background: var(--primary) !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.4rem 1.2rem !important;
            font-weight: 600 !important;
            font-size: 0.8rem !important;
            transition: var(--transition) !important;
        }}
        .stDownloadButton > button:hover {{
            transform: translateY(-2px) !important;
            box-shadow: 0 4px 16px rgba(0,123,255,0.3) !important;
        }}

        /* KPI Cards - Optimized */
        .kpi-card {{
            background: var(--bg-card) !important;
            padding: 0.8rem 1rem !important;
            border-radius: var(--radius) !important;
            border-left: 4px solid var(--primary) !important;
            border: 1px solid var(--border-color) !important;
            box-shadow: 0 2px 8px var(--shadow-color) !important;
            transition: var(--transition) !important;
            height: auto !important;
            min-height: 80px !important;
        }}
        .kpi-card:hover {{
            transform: translateY(-3px) !important;
            box-shadow: 0 6px 20px var(--shadow-color) !important;
        }}
        .kpi-card .kpi-icon {{
            font-size: 1.4rem !important;
            margin-bottom: 0.2rem !important;
            opacity: 0.8 !important;
        }}
        .kpi-card .kpi-label {{
            font-size: 0.6rem !important;
            text-transform: uppercase !important;
            letter-spacing: 0.5px !important;
            color: var(--text-secondary) !important;
            font-weight: 600 !important;
        }}
        .kpi-card .kpi-value {{
            font-size: 1.5rem !important;
            font-weight: 700 !important;
            color: var(--text-primary) !important;
            letter-spacing: -0.5px !important;
            line-height: 1.2 !important;
        }}
        .kpi-card .kpi-change {{
            font-size: 0.65rem !important;
            font-weight: 500 !important;
            display: inline-flex !important;
            align-items: center !important;
            gap: 0.2rem !important;
        }}
        .kpi-card .kpi-change.positive {{ color: var(--success) !important; }}
        .kpi-card .kpi-change.negative {{ color: var(--danger) !important; }}
        .kpi-card .kpi-change.neutral {{ color: var(--warning) !important; }}
        .kpi-card .kpi-sub {{
            font-size: 0.6rem !important;
            color: var(--text-secondary) !important;
            margin-top: 0.15rem !important;
        }}
        .kpi-card.primary {{ border-left-color: #007BFF !important; }}
        .kpi-card.secondary {{ border-left-color: #FFC107 !important; }}
        .kpi-card.success {{ border-left-color: #28A745 !important; }}
        .kpi-card.danger {{ border-left-color: #DC3545 !important; }}
        .kpi-card.info {{ border-left-color: #17A2B8 !important; }}
        .kpi-card.purple {{ border-left-color: #6F42C1 !important; }}

        /* Custom Cards - Optimized */
        .custom-card {{
            background: var(--bg-card) !important;
            padding: 1rem 1.25rem !important;
            margin-top: 1.25rem;
            border-radius: var(--radius) !important;
            border: 1px solid var(--border-color) !important;
            box-shadow: 0 2px 8px var(--shadow-color) !important;
            margin-bottom: 16px !important;
            transition: var(--transition) !important;
        }}
        .custom-card:hover {{
            box-shadow: 0 4px 16px var(--shadow-color) !important;
        }}
        .custom-card .card-header {{
            display: flex !important;
            justify-content: space-between !important;
            align-items: center !important;
            margin-bottom: 0.75rem !important;
            padding-bottom: 0.5rem !important;
            border-bottom: 2px solid var(--border-color) !important;
        }}
        .custom-card .card-title {{
            font-size: 0.9rem !important;
            font-weight: 600 !important;
            color: var(--text-primary) !important;
            display: flex !important;
            align-items: center !important;
            gap: 0.5rem !important;
        }}
        .custom-card .card-badge {{
            font-size: 0.6rem !important;
            padding: 0.15rem 0.6rem !important;
            border-radius: 12px !important;
            background: var(--bg-primary) !important;
            color: var(--text-secondary) !important;
        }}

        /* Metric Cards */
        .metric-card {{
            background: var(--bg-card) !important;
            padding: 1rem !important;
            border-radius: var(--radius) !important;
            text-align: center !important;
            border: 1px solid var(--border-color) !important;
            box-shadow: 0 2px 8px var(--shadow-color) !important;
            transition: var(--transition) !important;
        }}
        .metric-card:hover {{ transform: translateY(-2px) !important; }}
        .metric-card .metric-number {{
            font-size: 1.8rem !important;
            font-weight: 700 !important;
            color: var(--primary) !important;
        }}
        .metric-card .metric-label {{
            font-size: 0.7rem !important;
            color: var(--text-secondary) !important;
            margin-top: 0.1rem !important;
        }}

        /* Sidebar Brand */
        .sidebar-brand {{
            text-align: center !important;
            padding: 1.2rem 1rem 1.5rem 1rem !important;
            border-bottom: 1px solid var(--border-color) !important;
            margin-bottom: 1rem !important;
        }}
        .sidebar-brand .logo-icon {{ font-size: 2.2rem !important; display: block !important; margin-bottom: 0.3rem !important; }}
        .sidebar-brand .brand-name {{
            font-size: 1.4rem !important;
            font-weight: 700 !important;
            color: var(--primary) !important;
            letter-spacing: -0.5px !important;
        }}
        .sidebar-brand .brand-tagline {{
            font-size: 0.55rem !important;
            color: var(--text-secondary) !important;
            letter-spacing: 2px !important;
            text-transform: uppercase !important;
            margin-top: 0.15rem !important;
        }}
        .sidebar-brand .brand-version {{
            font-size: 0.5rem !important;
            color: var(--text-muted) !important;
            letter-spacing: 1px !important;
            margin-top: 0.3rem !important;
        }}

        .sidebar-nav-section {{ padding: 0 0.5rem !important; }}
        .sidebar-nav-section .nav-label {{
            color: var(--text-secondary) !important;
            font-size: 0.55rem !important;
            letter-spacing: 2px !important;
            text-transform: uppercase !important;
            padding: 0 1rem !important;
            margin-bottom: 0.5rem !important;
            opacity: 0.6 !important;
        }}

        .sidebar-user {{
            margin-top: 1.5rem !important;
            padding: 0.8rem !important;
            background: var(--bg-primary) !important;
            border-radius: var(--radius) !important;
            border: 1px solid var(--border-color) !important;
        }}
        .sidebar-user .user-row {{ display: flex !important; align-items: center !important; gap: 0.6rem !important; }}
        .sidebar-user .user-avatar {{
            width: 34px !important; height: 34px !important; border-radius: 50% !important;
            background: linear-gradient(135deg, var(--primary), var(--purple)) !important;
            display: flex !important; align-items: center !important; justify-content: center !important;
            color: white !important; font-weight: 700 !important; font-size: 0.8rem !important;
            flex-shrink: 0 !important;
        }}
        .sidebar-user .user-name {{ color: var(--text-primary) !important; font-size: 0.8rem !important; font-weight: 600 !important; }}
        .sidebar-user .user-role {{ color: var(--text-secondary) !important; font-size: 0.6rem !important; }}
        .sidebar-user .user-status {{
            display: inline-flex !important; align-items: center !important; gap: 0.3rem !important;
            font-size: 0.55rem !important; color: var(--success) !important;
        }}
        .sidebar-user .user-status .dot {{
            width: 5px !important; height: 5px !important; border-radius: 50% !important;
            background: var(--success) !important; display: inline-block !important;
            animation: pulse 2s infinite !important;
        }}

        @keyframes pulse {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.3; }} }}

        /* Dashboard Header */
        .dashboard-header {{
            background: var(--bg-card) !important;
            padding: 1.25rem 1.5rem !important;
            border-radius: var(--radius) !important;
            margin-bottom: 1.25rem !important;
            border: 1px solid var(--border-color) !important;
            box-shadow: 0 2px 8px var(--shadow-color) !important;
        }}
        .dashboard-header .header-content {{
            display: flex !important;
            justify-content: space-between !important;
            align-items: center !important;
            flex-wrap: wrap !important;
            gap: 0.8rem !important;
        }}
        .dashboard-header .header-left h1 {{
            font-size: 1.4rem !important;
            font-weight: 700 !important;
            color: var(--text-primary) !important;
            margin: 0 !important;
        }}
        .dashboard-header .header-left .subtitle {{
            color: var(--text-secondary) !important;
            font-size: 0.75rem !important;
            margin-top: 0.1rem !important;
        }}
        .dashboard-header .header-right {{
            display: flex !important;
            align-items: center !important;
            gap: 1rem !important;
        }}
        .dashboard-header .header-right .date-badge {{
            background: var(--bg-primary) !important;
            padding: 0.3rem 1rem !important;
            border-radius: 20px !important;
            color: var(--text-secondary) !important;
            font-size: 0.7rem !important;
            border: 1px solid var(--border-color) !important;
        }}
        .dashboard-header .header-right .status-badge {{
            display: flex !important;
            align-items: center !important;
            gap: 0.4rem !important;
            background: rgba(40,167,69,0.08) !important;
            padding: 0.3rem 1rem !important;
            border-radius: 20px !important;
            color: var(--success) !important;
            font-size: 0.7rem !important;
            border: 1px solid rgba(40,167,69,0.1) !important;
        }}
        .dashboard-header .header-right .status-badge .dot {{
            width: 6px !important; height: 6px !important; border-radius: 50% !important;
            background: var(--success) !important; display: inline-block !important;
            animation: pulse 2s infinite !important;
        }}

        /* Badges */
        .badge {{
            padding: 0.15rem 0.6rem !important;
            border-radius: 10px !important;
            font-size: 0.6rem !important;
            font-weight: 600 !important;
            display: inline-block !important;
        }}
        .badge-success {{ background: rgba(40,167,69,0.15) !important; color: var(--success) !important; }}
        .badge-danger {{ background: rgba(220,53,69,0.15) !important; color: var(--danger) !important; }}
        .badge-warning {{ background: rgba(255,193,7,0.15) !important; color: var(--warning) !important; }}
        .badge-info {{ background: rgba(23,162,184,0.15) !important; color: var(--info) !important; }}
        .badge-primary {{ background: rgba(0,123,255,0.15) !important; color: var(--primary) !important; }}

        /* DataFrames */
        .stDataFrame {{
            border-radius: var(--radius) !important;
            overflow: hidden !important;
            border: 1px solid var(--border-color) !important;
        }}
        .stDataFrame thead th {{
            background: var(--bg-primary) !important;
            color: var(--text-primary) !important;
            font-weight: 600 !important;
            font-size: 0.7rem !important;
            text-transform: uppercase !important;
            letter-spacing: 0.5px !important;
            padding: 0.5rem 0.8rem !important;
            border-bottom: 2px solid var(--border-color) !important;
        }}
        .stDataFrame tbody td {{
            padding: 0.4rem 0.8rem !important;
            font-size: 0.75rem !important;
            color: var(--text-primary) !important;
            border-bottom: 1px solid var(--border-color) !important;
        }}
        .stDataFrame tbody tr:hover {{
            background: var(--bg-hover) !important;
        }}

        /* Section Divider */
        .section-divider {{
            margin: 1.5rem 0 1rem 0 !important;
            border: none !important;
            height: 1px !important;
            background: var(--border-color) !important;
        }}

        /* Footer */
        .dashboard-footer {{
            text-align: center !important;
            padding: 1.5rem 0 0.5rem 0 !important;
            margin-top: 1.5rem !important;
            border-top: 1px solid var(--border-color) !important;
            color: var(--text-secondary) !important;
            font-size: 0.7rem !important;
        }}
        .dashboard-footer .footer-brand {{
            font-weight: 600 !important;
            color: var(--primary) !important;
        }}

        /* Scrollbar */
        ::-webkit-scrollbar {{ width: 5px !important; height: 5px !important; }}
        ::-webkit-scrollbar-track {{ background: var(--bg-primary) !important; }}
        ::-webkit-scrollbar-thumb {{
            background: var(--primary) !important;
            border-radius: 10px !important;
        }}
        ::-webkit-scrollbar-thumb:hover {{ background: var(--primary-dark) !important; }}

        /* Responsive */
        @media (max-width: 768px) {{
            .dashboard-header {{ padding: 1rem !important; }}
            .dashboard-header .header-left h1 {{ font-size: 1.1rem !important; }}
            .kpi-card .kpi-value {{ font-size: 1.2rem !important; }}
            .custom-card {{ padding: 0.8rem !important; }}
        }}
    </style>
    """, unsafe_allow_html=True)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_chart_template() -> str:
    """Get the appropriate Plotly template - always use white for better readability"""
    return "plotly_white"


def get_chart_colors() -> dict:
    """Get theme-appropriate chart colors"""
    theme = get_theme_mode()
    if theme == "dark":
        return {
            "grid_color": "rgba(255,255,255,0.1)",
            "text_color": "#FAFAFA",
            "bg_color": "#0E1117",
            "line_color": "#007BFF"
        }
    else:
        return {
            "grid_color": "rgba(0,0,0,0.06)",
            "text_color": "#1A2332",
            "bg_color": "#FFFFFF",
            "line_color": "#007BFF"
        }


def format_currency(value: float) -> str:
    return f"${value:,.2f}"


def get_current_date() -> str:
    return datetime.datetime.now().strftime("%B %d, %Y")


def create_kpi_card(label: str, value: str, icon: str = "📊", 
                     change: str = None, change_type: str = "neutral", 
                     sub: str = None, variant: str = "primary") -> str:
    """Build a compact KPI card without extra whitespace"""
    parts = [
        f'<div class="kpi-card {variant}">',
        f'<div class="kpi-icon">{icon}</div>',
        f'<div class="kpi-label">{label}</div>',
        f'<div class="kpi-value">{value}</div>',
    ]
    if change:
        arrow = "↑" if change_type == "positive" else "↓" if change_type == "negative" else "→"
        parts.append(f'<div class="kpi-change {change_type}">{arrow} {change}</div>')
    if sub:
        parts.append(f'<div class="kpi-sub">{sub}</div>')
    parts.append('</div>')
    return "".join(parts)


def render_metric_card(value: str, label: str, icon: str = "📊") -> str:
    return (
        '<div class="metric-card">'
        f'<div style="font-size:1.2rem; margin-bottom:0.15rem;">{icon}</div>'
        f'<div class="metric-number">{value}</div>'
        f'<div class="metric-label">{label}</div>'
        '</div>'
    )


def build_zip_bytes(file_paths: list[Path]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in file_paths:
            if path.exists():
                zf.write(path, arcname=path.name)
    buffer.seek(0)
    return buffer.getvalue()


def model_last_trained(model_path: Path) -> str:
    if not model_path.exists():
        return "Not trained yet"
    ts = datetime.datetime.fromtimestamp(model_path.stat().st_mtime)
    return ts.strftime("%Y-%m-%d %H:%M")


def _build_churn_payload(rfm_df: pd.DataFrame) -> list[dict]:
    return [
        {
            "customer_id": int(row.CustomerID),
            "recency": int(row.Recency),
            "frequency": int(row.Frequency),
            "monetary": float(row.Monetary),
        }
        for row in rfm_df.itertuples(index=False)
    ]


# ============================================================================
# DATA LOADING FUNCTIONS
# ============================================================================

def _load_overview_summary() -> dict:
    if api_is_available():
        try:
            return fetch_dashboard_summary()
        except Exception:
            pass
    cleaned_df = load_cleaned_data()
    inventory_df = load_inventory_status()
    return {
        "total_revenue": float(cleaned_df["Revenue"].sum()),
        "total_customers": int(cleaned_df["CustomerID"].nunique()),
        "churn_rate": churn_rate_from_cleaned(cleaned_df),
        "top_product": top_product(cleaned_df),
        "low_stock_items": int((inventory_df["StockStatus"] == "Low Stock").sum()),
        "total_orders": int(len(cleaned_df)),
        "avg_order_value": float(cleaned_df["Revenue"].mean()),
    }


def compute_month_over_month(cleaned_df: pd.DataFrame) -> dict:
    df = cleaned_df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Period"] = df["InvoiceDate"].dt.to_period("M")
    monthly = df.groupby("Period").agg(Revenue=("Revenue", "sum"), Orders=("Revenue", "size")).sort_index()
    result = {"revenue_change_pct": None, "orders_change_pct": None}
    if len(monthly) >= 2:
        last_rev, prev_rev = monthly["Revenue"].iloc[-1], monthly["Revenue"].iloc[-2]
        last_ord, prev_ord = monthly["Orders"].iloc[-1], monthly["Orders"].iloc[-2]
        if prev_rev:
            result["revenue_change_pct"] = (last_rev - prev_rev) / prev_rev * 100
        if prev_ord:
            result["orders_change_pct"] = (last_ord - prev_ord) / prev_ord * 100
    return result


def compute_top_product_revenue(cleaned_df: pd.DataFrame) -> tuple[str, float]:
    grouped = cleaned_df.groupby("Description", as_index=False)["Revenue"].sum()
    grouped = grouped.sort_values("Revenue", ascending=False)
    if grouped.empty:
        return "—", 0.0
    top_row = grouped.iloc[0]
    return str(top_row["Description"]), float(top_row["Revenue"])


# ============================================================================
# RENDER FUNCTIONS
# ============================================================================

def render_header(title: str, subtitle: str, icon: str = "📊") -> None:
    """Render a compact dashboard header"""
    st.markdown(f"""
    <div class="dashboard-header">
        <div class="header-content">
            <div class="header-left">
                <h1>{icon} {title}</h1>
                <div class="subtitle">{subtitle}</div>
            </div>
            <div class="header-right">
                <div class="date-badge">📅 {get_current_date()}</div>
                <div class="status-badge"><span class="dot"></span> System Online</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_executive_overview() -> None:
    render_header("Executive Overview", "High-level business snapshot", "📊")

    try:
        cleaned_df = apply_filters(load_cleaned_data())
        monthly_sales = monthly_sales_frame(cleaned_df)
    except FileNotFoundError as exc:
        st.error(f"Missing processed data file: {exc}")
        return

    if cleaned_df.empty:
        st.warning("No transactions match the selected filters. Try widening the date range or resetting filters to 'All'.")
        return

    summary = {
        "total_revenue": float(cleaned_df["Revenue"].sum()),
        "total_customers": int(cleaned_df["CustomerID"].nunique()),
        "churn_rate": churn_rate_from_cleaned(cleaned_df),
        "total_orders": int(cleaned_df["InvoiceNo"].nunique()),
        "avg_order_value": float(cleaned_df.groupby("InvoiceNo")["Revenue"].sum().mean()),
        "low_stock_items": 0,
    }
    inv_path = PROJECT_ROOT / "data" / "processed" / "inventory_status.csv"
    if inv_path.exists():
        summary["low_stock_items"] = int((load_inventory_status()["StockStatus"] == "Low Stock").sum())
    top_name, top_revenue = compute_top_product_revenue(cleaned_df)

    # KPI Row - Compact
    mom = compute_month_over_month(cleaned_df)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        rev_change = f"{mom['revenue_change_pct']:.1f}% vs last month" if mom["revenue_change_pct"] is not None else None
        rev_type = "positive" if (mom["revenue_change_pct"] or 0) >= 0 else "negative"
        st.markdown(create_kpi_card(
            "Total Revenue", format_currency(summary["total_revenue"]),
            icon="💰", change=rev_change, change_type=rev_type, variant="primary"
        ), unsafe_allow_html=True)
    with col2:
        st.markdown(create_kpi_card(
            "Total Customers", f"{summary['total_customers']:,}", icon="👥", variant="info"
        ), unsafe_allow_html=True)
    with col3:
        st.markdown(create_kpi_card(
            "Churn Rate", f"{summary['churn_rate']:.1f}%", icon="⚠️",
            sub="Customers inactive 90+ days", variant="danger"
        ), unsafe_allow_html=True)
    with col4:
        display_name = top_name[:25] + "..." if len(top_name) > 25 else top_name
        st.markdown(create_kpi_card(
            "Top Product", display_name, icon="🏆",
            sub=f"Revenue: {format_currency(top_revenue)}", variant="warning"
        ), unsafe_allow_html=True)

    # Charts Row
    col1, col2 = st.columns([2, 1])
    with col1:
        with st.container():
            st.markdown('<div class="custom-card">📈 Monthly Sales Trend</div>', unsafe_allow_html=True)
            # st.markdown('<div class="card-header"><div class="card-title">📈 Monthly Sales Trend</div></div>', unsafe_allow_html=True)
            
            monthly_fig = px.line(
                monthly_sales, x="Month", y="Revenue", markers=True,
                labels={"Month": "Month", "Revenue": "Revenue ($)"},
                template=get_chart_template(),
                color_discrete_sequence=["#007BFF"]
            )
            chart_colors = get_chart_colors()
            monthly_fig.update_layout(
                height=350, margin=dict(l=20, r=20, t=20, b=20),
                hovermode="x unified", showlegend=False,
                xaxis=dict(gridcolor=chart_colors["grid_color"], showgrid=True),
                yaxis=dict(gridcolor=chart_colors["grid_color"], showgrid=True, tickprefix="$"),
            )
            st.plotly_chart(monthly_fig, width='stretch')
            st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        with st.container():
            st.markdown('<div class="custom-card">🏆 Top Product</div>', unsafe_allow_html=True)
            # st.markdown('<div class="card-header"><div class="card-title">🏆 Top Product</div></div>', unsafe_allow_html=True)
            st.markdown(
                '<div style="text-align: center; padding: 0.5rem 0;">'
                '<div style="font-size: 3rem; margin-bottom: 0.3rem;">🏆</div>'
                f'<div style="font-size: 1rem; font-weight: 600; color: var(--text-primary); line-height: 1.3;">{top_name}</div>'
                f'<div style="font-size: 0.8rem; color: var(--text-secondary); margin-top: 0.2rem;">Revenue: {format_currency(top_revenue)}</div>'
                '<div style="margin-top: 0.5rem;"><span class="badge badge-primary">⭐ #1 by Revenue</span></div>'
                '</div>',
                unsafe_allow_html=True
            )
            st.markdown('</div>', unsafe_allow_html=True)

    # Metric Row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(render_metric_card(f"{summary['total_orders']:,}", "Total Orders", "📦"), unsafe_allow_html=True)
    with col2:
        st.markdown(render_metric_card(format_currency(summary['avg_order_value']), "Avg. Order Value", "💳"), unsafe_allow_html=True)
    with col3:
        st.markdown(render_metric_card(f"{summary['low_stock_items']:,}", "Low Stock Items", "⚠️"), unsafe_allow_html=True)
    with col4:
        unique_products = cleaned_df["StockCode"].nunique()
        st.markdown(render_metric_card(f"{unique_products:,}", "Unique Products", "🏷️"), unsafe_allow_html=True)

    # Forecast & risk metric row
    comp = _read_report_csv("forecast_model_comparison.csv")
    if comp is not None and comp.empty:
        comp = None
    risk_df = _read_report_csv("inventory_risk_by_category.csv")
    if risk_df is not None and risk_df.empty:
        risk_df = None
    m1, m2, m3 = st.columns(3)
    with m1:
        if comp is not None:
            best = comp.sort_values("wape").iloc[0]
            st.markdown(render_metric_card(f"{best['mape']:.1f}%", f"Best MAPE ({best['model']})", "🎯"), unsafe_allow_html=True)
    with m2:
        if comp is not None:
            best = comp.sort_values("wape").iloc[0]
            st.markdown(render_metric_card(f"{best['wape']:.1f}%", "Best WAPE (CV)", "📊"), unsafe_allow_html=True)
    with m3:
        if risk_df is not None:
            st.markdown(render_metric_card(format_currency(float(risk_df['revenue_at_risk'].sum())), "Revenue at Risk (12w)", "🚨"), unsafe_allow_html=True)


def render_sales_dashboard() -> None:
    render_header("Sales Dashboard", "Sales performance and product mix analysis", "📈")

    try:
        cleaned_df = apply_filters(load_cleaned_data())
        monthly_sales = monthly_sales_frame(cleaned_df)
        top_products = top_products_frame(cleaned_df)
        bottom_products = bottom_products_frame(cleaned_df)
    except FileNotFoundError as exc:
        st.error(f"Missing processed data file: {exc}")
        return

    if cleaned_df.empty:
        st.warning("No transactions match the selected filters. Try widening the date range or resetting filters to 'All'.")
        return

    total_revenue = cleaned_df["Revenue"].sum()
    total_orders = len(cleaned_df)
    avg_order = cleaned_df["Revenue"].mean()
    unique_products = cleaned_df["StockCode"].nunique()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(create_kpi_card("Total Revenue", format_currency(total_revenue), icon="💰", variant="primary"), unsafe_allow_html=True)
    with col2:
        st.markdown(create_kpi_card("Total Orders", f"{total_orders:,}", icon="📦", variant="success"), unsafe_allow_html=True)
    with col3:
        st.markdown(create_kpi_card("Avg. Order Value", format_currency(avg_order), icon="💳", variant="info"), unsafe_allow_html=True)
    with col4:
        st.markdown(create_kpi_card("Unique Products", f"{unique_products:,}", icon="🏷️", variant="purple"), unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        with st.container():
            st.markdown('<div class="custom-card">📊 Monthly Revenue Trend</div>', unsafe_allow_html=True)
            # st.markdown('<div class="card-header"><div class="card-title">📊 Monthly Revenue Trend</div></div>', unsafe_allow_html=True)
            sales_fig = px.line(
                monthly_sales, x="Month", y="Revenue", markers=True,
                template=get_chart_template(),
                color_discrete_sequence=["#FFC107"]
            )
            chart_colors = get_chart_colors()
            sales_fig.update_layout(
                height=350, margin=dict(l=20, r=20, t=20, b=20),
                hovermode="x unified", showlegend=False,
                xaxis=dict(gridcolor=chart_colors["grid_color"], showgrid=True),
                yaxis=dict(gridcolor=chart_colors["grid_color"], showgrid=True, tickprefix="$"),
            )
            st.plotly_chart(sales_fig, width='stretch')
            st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        with st.container():
            st.markdown('<div class="custom-card">🏆 Top 10 Products</div>', unsafe_allow_html=True)
            # st.markdown('<div class="card-header"><div class="card-title">🏆 Top 10 Products</div></div>', unsafe_allow_html=True)
            top_fig = px.bar(
                top_products.head(10), x="Revenue", y="Description", orientation="h",
                color="Revenue", color_continuous_scale=px.colors.sequential.Blues,
                labels={"Revenue": "Revenue ($)", "Description": ""},
                template=get_chart_template()
            )
            chart_colors = get_chart_colors()
            top_fig.update_layout(
                height=350, margin=dict(l=10, r=20, t=10, b=20),
                coloraxis_showscale=False,
                xaxis=dict(gridcolor=chart_colors["grid_color"], showgrid=True, tickprefix="$"),
                yaxis=dict(gridcolor=chart_colors["grid_color"], showgrid=True),
            )
            top_fig.update_traces(texttemplate="$%{x:,.0f}", textposition="outside")
            st.plotly_chart(top_fig, width='stretch')
            st.markdown('</div>', unsafe_allow_html=True)

    # Bottom Products
    with st.container():
        st.markdown('<div class="custom-card">📉 Bottom 10 Products</div>', unsafe_allow_html=True)
        # st.markdown('<div class="card-header"><div class="card-title">📉 Bottom 10 Products</div></div>', unsafe_allow_html=True)
        bottom_fig = px.bar(
            bottom_products.head(10), x="Revenue", y="Description", orientation="h",
            color="Revenue", color_continuous_scale=px.colors.sequential.OrRd,
            labels={"Revenue": "Revenue ($)", "Description": ""},
            template=get_chart_template()
        )
        chart_colors = get_chart_colors()
        bottom_fig.update_layout(
            height=320, margin=dict(l=10, r=20, t=10, b=20),
            coloraxis_showscale=False,
            xaxis=dict(gridcolor=chart_colors["grid_color"], showgrid=True, tickprefix="$"),
            yaxis=dict(gridcolor=chart_colors["grid_color"], showgrid=True),
        )
        bottom_fig.update_traces(texttemplate="$%{x:,.0f}", textposition="outside")
        st.plotly_chart(bottom_fig, width='stretch')
        st.markdown('</div>', unsafe_allow_html=True)


def render_customer_dashboard() -> None:
    render_header("Customer Dashboard", "Customer value, churn risk, and segmentation", "👥")

    try:
        rfm_df = load_customer_rfm()
        segments_df = load_customer_segments()
    except FileNotFoundError as exc:
        st.error(f"Missing processed data file: {exc}")
        return

    churn_probability_df = None
    if api_is_available():
        try:
            churn_probability_df = fetch_churn_predictions(_build_churn_payload(rfm_df))
        except Exception:
            churn_probability_df = None

    if churn_probability_df is None:
        churn_model = load_churn_model()
        churn_probability = churn_model.predict_proba(rfm_df[["Recency", "Frequency", "Monetary"]])[:, 1]
        churn_probability_df = pd.DataFrame({
            "customer_id": rfm_df["CustomerID"].astype(int),
            "churn_probability": churn_probability,
            "churn_label": (churn_probability >= 0.5).astype(int),
        })

    risk_df = rfm_df.merge(churn_probability_df, left_on="CustomerID", right_on="customer_id", how="left")
    high_risk_df = risk_df.sort_values("churn_probability", ascending=False)

    total_customers = rfm_df["CustomerID"].nunique()
    high_risk_count = (risk_df["churn_probability"] > 0.5).sum()
    avg_recency = rfm_df["Recency"].mean()
    avg_monetary = rfm_df["Monetary"].mean()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(create_kpi_card("Total Customers", f"{total_customers:,}", icon="👥", variant="primary"), unsafe_allow_html=True)
    with col2:
        st.markdown(create_kpi_card(
            "High Risk Customers", f"{high_risk_count:,}", icon="⚠️",
            sub=f"{high_risk_count/total_customers:.1%} of total", variant="danger"
        ), unsafe_allow_html=True)
    with col3:
        st.markdown(create_kpi_card("Avg. Recency", f"{avg_recency:.1f} days", icon="📅", variant="info"), unsafe_allow_html=True)
    with col4:
        st.markdown(create_kpi_card("Avg. Customer Value", format_currency(avg_monetary), icon="💰", variant="success"), unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        with st.container():
            st.markdown('<div class="custom-card">📊 Customer Segment Distribution</div>', unsafe_allow_html=True)
            # st.markdown('<div class="card-header"><div class="card-title">📊 Customer Segment Distribution</div></div>', unsafe_allow_html=True)
            segment_counts = segments_df.groupby("Segment", as_index=False).size().sort_values("size", ascending=False)
            segment_fig = px.pie(
                segment_counts, values="size", names="Segment",
                template=get_chart_template(), hole=0.4,
                color_discrete_sequence=["#007BFF", "#17A2B8", "#28A745", "#6F42C1", "#FFC107"]
            )
            chart_colors = get_chart_colors()
            segment_fig.update_layout(
                height=350, margin=dict(l=20, r=20, t=20, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
                paper_bgcolor=chart_colors["bg_color"],
                font=dict(color=chart_colors["text_color"])
            )
            segment_fig.update_traces(textinfo="percent+label", textposition="inside")
            st.plotly_chart(segment_fig, width='stretch')
            st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        with st.container():
            st.markdown('<div class="custom-card">⚠️ High-Risk Customers</div>', unsafe_allow_html=True)
            # st.markdown('<div class="card-header"><div class="card-title">⚠️ High-Risk Customers</div></div>', unsafe_allow_html=True)
            high_risk_display = high_risk_df.head(10)[["CustomerID", "Recency", "Frequency", "Monetary", "churn_probability"]].copy()
            high_risk_display["churn_probability"] = high_risk_display["churn_probability"].apply(lambda x: f"{x:.1%}")
            st.dataframe(
                high_risk_display, width='stretch', height=300, hide_index=True,
                column_config={
                    "CustomerID": st.column_config.NumberColumn("ID", format="%d"),
                    "Recency": st.column_config.NumberColumn("Recency", format="%d days"),
                    "Frequency": st.column_config.NumberColumn("Orders", format="%d"),
                    "Monetary": st.column_config.NumberColumn("Spend", format="$%.0f"),
                    "churn_probability": st.column_config.TextColumn("Churn Risk"),
                }
            )
            st.markdown('</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _weekly_actuals() -> pd.DataFrame:
    cleaned_df = load_cleaned_data()
    weekly = aggregate_weekly(cleaned_df, level="category")
    total = weekly.groupby("period", as_index=False)["y"].sum().rename(columns={"y": "actual"})
    return total.sort_values("period")


@st.cache_data(show_spinner=False)
def _weekly_featured() -> pd.DataFrame:
    cleaned_df = load_cleaned_data()
    weekly = aggregate_weekly(cleaned_df, level="category")
    return build_features(weekly)


def _local_weekly_forecast(horizon_weeks: int) -> pd.DataFrame | None:
    bundle_path = PROJECT_ROOT / "models" / "best_forecast_model.pkl"
    if pickle is None or not bundle_path.exists():
        return None
    with bundle_path.open("rb") as fh:
        bundle = pickle.load(fh)
    fc = predict_future(bundle, _weekly_featured(), horizon_weeks=horizon_weeks)
    return fc.groupby("period", as_index=False)[["yhat", "yhat_lower", "yhat_upper"]].sum().sort_values("period")


def render_demand_forecast() -> None:
    render_header("Demand Forecast Dashboard", "Weekly revenue forecast with uncertainty bounds", "🔮")

    horizon_weeks = st.selectbox("Forecast horizon", [4, 8, 12, 26, 52], index=2, format_func=lambda w: f"{w} weeks")

    forecast_df = None
    model_name = "ensemble_top3"
    if api_is_available():
        try:
            payload = fetch_weekly_forecast(horizon_weeks=horizon_weeks)
            forecast_df = payload
        except Exception:
            forecast_df = None
    if forecast_df is None:
        forecast_df = _local_weekly_forecast(horizon_weeks)
    if forecast_df is None:
        st.warning("Forecast artifact not available. Run `python src/forecast_experiment.py` first.")
        return

    forecast_df["period"] = pd.to_datetime(forecast_df["period"] if "period" in forecast_df.columns else forecast_df["ds"])
    actuals = _weekly_actuals()

    comparison_path = PROJECT_ROOT / "reports" / "forecast_model_comparison.csv"
    best_row = None
    if comparison_path.exists():
        comp = pd.read_csv(comparison_path)
        if not comp.empty:
            best_row = comp.sort_values("wape").iloc[0]

    last_actual = actuals["actual"].tail(horizon_weeks).mean() if len(actuals) else 0
    last_forecast = forecast_df["yhat"].mean()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(create_kpi_card(
            "Best Model", str(best_row["model"]) if best_row is not None else model_name, icon="🏆",
            sub=f"WAPE {best_row['wape']:.1f}%" if best_row is not None else "", variant="success"
        ), unsafe_allow_html=True)
    with col2:
        st.markdown(create_kpi_card(
            "MAPE", f"{best_row['mape']:.1f}%" if best_row is not None else "—", icon="🎯",
            sub="Rolling-origin CV", variant="primary"
        ), unsafe_allow_html=True)
    with col3:
        st.markdown(create_kpi_card(
            "WAPE", f"{best_row['wape']:.1f}%" if best_row is not None else "—", icon="📊",
            sub="Weighted abs. % error", variant="info"
        ), unsafe_allow_html=True)
    with col4:
        st.markdown(create_kpi_card(
            "Avg Weekly Forecast", format_currency(last_forecast), icon="📈",
            sub=f"Actual avg: {format_currency(last_actual)}", variant="secondary"
        ), unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="custom-card">📈 Actual vs Forecast (weekly total revenue)</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=forecast_df["period"], y=forecast_df["yhat_upper"], line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=forecast_df["period"], y=forecast_df["yhat_lower"], name="Interval", fill="tonexty", fillcolor="rgba(0,123,255,0.12)", line=dict(color="rgba(0,0,0,0)")))
        fig.add_trace(go.Scatter(x=actuals["period"], y=actuals["actual"], name="Actual", line=dict(color="#28A745", width=2.5)))
        fig.add_trace(go.Scatter(x=forecast_df["period"], y=forecast_df["yhat"], name="Forecast", line=dict(color="#007BFF", width=3, dash="dash")))
        template = get_chart_template()
        chart_colors = get_chart_colors()
        fig.update_layout(template=template, height=380, margin=dict(l=20, r=20, t=20, b=20), hovermode="x unified",
                          xaxis=dict(gridcolor=chart_colors["grid_color"], showgrid=True),
                          yaxis=dict(gridcolor=chart_colors["grid_color"], showgrid=True, tickprefix="$"),
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig, width='stretch')
        st.markdown('</div>', unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="custom-card">📉 Forecast residuals (actual − predicted, in-sample OOF)</div>', unsafe_allow_html=True)
        oof_path = PROJECT_ROOT / "reports" / "oof_ensemble_top3.csv"
        if not oof_path.exists():
            oof_path = PROJECT_ROOT / "reports" / "ensemble_oof_predictions.csv"
        if oof_path.exists():
            oof = pd.read_csv(oof_path, parse_dates=["period"])
            oof_total = oof.groupby("period", as_index=False).agg(actual=("actual", "sum"), prediction=("prediction", "sum")).sort_values("period")
            oof_total["residual"] = oof_total["actual"] - oof_total["prediction"]
            rfig = px.bar(oof_total, x="period", y="residual", color=np.where(oof_total["residual"] >= 0, "Over-forecast", "Under-forecast"),
                          color_discrete_map={"Over-forecast": "#DC3545", "Under-forecast": "#28A745"}, height=300)
            rfig.update_layout(template=get_chart_template(), margin=dict(l=20, r=20, t=30, b=20), xaxis_title="", yaxis_title="Residual ($)", showlegend=False)
            st.plotly_chart(rfig, width='stretch')
        else:
            st.info("Run `python src/forecast_experiment.py` to generate OOF residuals.")
        st.markdown('</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown('<div class="custom-card">🏆 Model comparison (rolling-origin CV)</div>', unsafe_allow_html=True)
        if comparison_path.exists():
            st.dataframe(comp, width='stretch', hide_index=True)
        else:
            st.info("No comparison table yet.")
        st.markdown('</div>', unsafe_allow_html=True)
    with col_right:
        st.markdown('<div class="custom-card">🧩 Error by category</div>', unsafe_allow_html=True)
        err_path = PROJECT_ROOT / "reports" / "error_by_category.csv"
        if err_path.exists():
            err = pd.read_csv(err_path)
            st.dataframe(err, width='stretch', hide_index=True)
        else:
            st.info("No category diagnostics yet.")
        st.markdown('</div>', unsafe_allow_html=True)


def render_inventory_dashboard() -> None:
    render_header("Inventory Dashboard", "Inventory monitoring with reorder signals", "📦")

    inventory_df = None
    if api_is_available():
        try:
            inventory_df = fetch_inventory_status()
        except Exception:
            inventory_df = None

    if inventory_df is None:
        try:
            inventory_df = load_inventory_status()
        except FileNotFoundError as exc:
            st.error(f"Missing processed data file: {exc}")
            return

    total_products = len(inventory_df)
    low_stock_count = int((inventory_df["StockStatus"] == "Low Stock").sum())
    avg_reorder_point = float(inventory_df["ReorderPoint"].mean())
    avg_safety_stock = float(inventory_df["SafetyStock"].mean())

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(create_kpi_card("Total Products", f"{total_products:,}", icon="📦", variant="primary"), unsafe_allow_html=True)
    with col2:
        st.markdown(create_kpi_card(
            "Low Stock Items", f"{low_stock_count:,}", icon="⚠️",
            sub=f"{low_stock_count/total_products:.1%} of inventory", variant="danger"
        ), unsafe_allow_html=True)
    with col3:
        st.markdown(create_kpi_card("Avg. Reorder Point", f"{avg_reorder_point:.2f}", icon="📊", variant="info"), unsafe_allow_html=True)
    with col4:
        st.markdown(create_kpi_card("Avg. Safety Stock", f"{avg_safety_stock:.2f}", icon="🛡️", variant="success"), unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="custom-card">⚠️ Low Stock Products</div>', unsafe_allow_html=True)
        # st.markdown('<div class="card-header"><div class="card-title">⚠️ Low Stock Products</div></div>', unsafe_allow_html=True)

        low_stock_df = inventory_df[inventory_df["StockStatus"] == "Low Stock"]
        if len(low_stock_df) > 0:
            display_df = low_stock_df[["StockCode", "ProductName", "AverageDailyDemand",
                                        "ReorderPoint", "SafetyStock", "CurrentStock"]].copy()
            display_df["Urgency"] = display_df.apply(
                lambda x: "Critical" if x["CurrentStock"] < x["SafetyStock"]
                else "High" if x["CurrentStock"] < x["ReorderPoint"] * 0.5
                else "Medium", axis=1
            )
            st.dataframe(
                display_df, width='stretch', height=350, hide_index=True,
                column_config={
                    "StockCode": st.column_config.TextColumn("SKU", width="small"),
                    "ProductName": st.column_config.TextColumn("Product Name", width="large"),
                    "AverageDailyDemand": st.column_config.NumberColumn("Daily Demand", format="%.2f"),
                    "ReorderPoint": st.column_config.NumberColumn("Reorder Point", format="%.2f"),
                    "SafetyStock": st.column_config.NumberColumn("Safety Stock", format="%.2f"),
                    "CurrentStock": st.column_config.NumberColumn("Current Stock", format="%d"),
                }
            )
        else:
            st.success("✅ All products have adequate stock levels!")
        st.markdown('</div>', unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="custom-card">📊 Inventory Status Distribution</div>', unsafe_allow_html=True)
        # st.markdown('<div class="card-header"><div class="card-title">📊 Inventory Status Distribution</div></div>', unsafe_allow_html=True)
        status_counts = inventory_df.groupby("StockStatus", as_index=False).size()
        status_fig = px.bar(
            status_counts, x="StockStatus", y="size", color="StockStatus",
            color_discrete_map={"Low Stock": "#DC3545", "Adequate": "#28A745"},
            text="size", template=get_chart_template(),
            labels={"StockStatus": "Status", "size": "Products"}
        )
        chart_colors = get_chart_colors()
        status_fig.update_layout(
            height=280, margin=dict(l=20, r=20, t=20, b=20),
            showlegend=False,
            xaxis=dict(gridcolor=chart_colors["grid_color"], showgrid=True),
            yaxis=dict(gridcolor=chart_colors["grid_color"], showgrid=True),
        )
        status_fig.update_traces(textposition="outside")
        st.plotly_chart(status_fig, width='stretch')
        st.markdown('</div>', unsafe_allow_html=True)


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the global sidebar filters to a transactions dataframe."""
    filters = st.session_state.get("filters")
    if not filters:
        return df
    out = df.copy()
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"])
    if filters.get("date_start") and filters.get("date_end"):
        out = out[(out["InvoiceDate"].dt.date >= filters["date_start"]) & (out["InvoiceDate"].dt.date <= filters["date_end"])]
    for key, col in [("country", "Country"), ("category", "Category"), ("customer_type", "CustomerType")]:
        if filters.get(key):
            out = out[out[col] == filters[key]]
    return out


def _read_report_csv(name: str) -> pd.DataFrame | None:
    path = PROJECT_ROOT / "reports" / name
    return pd.read_csv(path) if path.exists() else None


def render_customer_analytics() -> None:
    render_header("Customer Analytics", "RFM segments, lifetime value and cohort retention", "👥")

    profiles = _read_report_csv("segment_profiles.csv")
    if profiles is not None:
        with st.container():
            st.markdown('<div class="custom-card">🎯 RFM Segment Profiles</div>', unsafe_allow_html=True)
            show = profiles[["Segment", "customers", "customer_share_pct", "revenue", "revenue_share_pct",
                             "avg_order_value", "avg_recency", "avg_frequency", "recommended_action"]].copy()
            show["customers"] = show["customers"].map(lambda v: f"{v:,}")
            show["revenue"] = show["revenue"].map(lambda v: format_currency(v))
            show["avg_order_value"] = show["avg_order_value"].map(lambda v: format_currency(v))
            show["customer_share_pct"] = show["customer_share_pct"].map(lambda v: f"{v:.1f}%")
            show["revenue_share_pct"] = show["revenue_share_pct"].map(lambda v: f"{v:.1f}%")
            st.dataframe(show, width='stretch', hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(profiles, names="Segment", values="revenue", title="Revenue share by segment",
                         color_discrete_sequence=px.colors.qualitative.Pastel)
            fig.update_layout(template=get_chart_template(), height=380)
            st.plotly_chart(fig, width='stretch')
        with col2:
            fig2 = px.bar(profiles.sort_values("customers"), x="customers", y="Segment", orientation="h",
                          title="Customers by segment", color="customers",
                          color_continuous_scale="Blues", template=get_chart_template())
            fig2.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig2, width='stretch')

    clv_path = PROJECT_ROOT / "data" / "processed" / "customer_clv.csv"
    retention_path = PROJECT_ROOT / "reports" / "cohort_retention.csv"
    if clv_path.exists() and retention_path.exists():
        clv = pd.read_csv(clv_path)
        with st.container():
            st.markdown('<div class="custom-card">💎 Customer Lifetime Value & Cohort Retention</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                st.metric("Median CLV", format_currency(clv["clv"].median()))
                st.metric("Top-decile CLV", format_currency(clv["clv"].quantile(0.9)))
                top_clv = clv.nlargest(10, "clv")[["CustomerID", "Segment", "clv", "orders", "revenue"]].copy()
                top_clv["clv"] = top_clv["clv"].map(format_currency)
                top_clv["revenue"] = top_clv["revenue"].map(format_currency)
                st.dataframe(top_clv.rename(columns={"clv": "CLV", "orders": "Orders", "revenue": "Revenue"}), width='stretch', hide_index=True)
            with c2:
                retention = pd.read_csv(retention_path, index_col=0)
                fig3 = px.imshow(retention.iloc[:18, :12], color_continuous_scale="YlGnBu",
                                 labels=dict(x="Months since first purchase", y="Cohort", color="Retention %"),
                                 aspect="auto", zmin=0, zmax=100)
                fig3.update_layout(template=get_chart_template(), height=380, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig3, width='stretch')
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("Run `python src/customer_analytics.py` to generate segment and cohort artifacts.")


def render_inventory_risk() -> None:
    render_header("Inventory Risk", "Forecast demand vs stock cover by category", "⚠️")

    risk = _read_report_csv("inventory_risk_by_category.csv")
    summary_path = PROJECT_ROOT / "reports" / "inventory_risk_summary.md"
    if risk is None:
        st.info("Run `python src/inventory_risk.py` to generate inventory risk artifacts.")
        return

    total_at_risk = float(risk["revenue_at_risk"].sum())
    high = int((risk["stockout_risk"] == "High").sum())
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(create_kpi_card("Revenue at Risk", format_currency(total_at_risk), icon="🚨", variant="danger"), unsafe_allow_html=True)
    with col2:
        st.markdown(create_kpi_card("Stockout-risk Categories", str(high), icon="📦", variant="warning"), unsafe_allow_html=True)
    with col3:
        st.markdown(create_kpi_card("Overstock Categories", str(int(risk["overstock_risk"].sum())), icon="🧊", variant="info"), unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="custom-card">📊 Weeks of cover vs forecast demand</div>', unsafe_allow_html=True)
        fig = px.bar(risk.sort_values("weeks_of_cover"), x="Category", y="weeks_of_cover",
                     color="stockout_risk", color_discrete_map={"High": "#DC3545", "Medium": "#FFC107", "Low": "#28A745"},
                     title="Weeks of inventory cover (stockout < 4w, medium < 8w)", template=get_chart_template(), height=380)
        fig.add_hline(y=4, line_dash="dash", line_color="#DC3545", annotation_text="stockout threshold")
        fig.update_layout(margin=dict(l=20, r=20, t=40, b=20), yaxis_title="Weeks of cover")
        st.plotly_chart(fig, width='stretch')
        st.markdown('</div>', unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="custom-card">🧾 Risk detail</div>', unsafe_allow_html=True)
        show = risk.copy()
        for c in ["stock_units", "forecast_weekly_units", "forecast_weekly_revenue", "revenue_at_risk"]:
            show[c] = show[c].map(lambda v: f"{v:,.0f}")
        show["avg_price"] = show["avg_price"].map(lambda v: f"{v:.2f}")
        show["weeks_of_cover"] = show["weeks_of_cover"].map(lambda v: f"{v:.1f}")
        st.dataframe(show, width='stretch', hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

    if summary_path.exists():
        with st.expander("Methodology notes"):
            st.markdown(summary_path.read_text(encoding="utf-8"))


def render_key_findings() -> None:
    render_header("Key Findings", "Business insights from the data", "💡")
    path = PROJECT_ROOT / "reports" / "key_findings.md"
    if not path.exists():
        st.info("Run `python src/business_insights.py` to generate findings.")
        return
    st.markdown(path.read_text(encoding="utf-8"))


def render_reports_export() -> None:
    render_header("Reports & Export", "Download processed datasets and model artifacts", "📥")

    available_files = [
        ("Cleaned Data", PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv", "📊"),
        ("Customer Segments", PROJECT_ROOT / "data" / "processed" / "customer_segments.csv", "👥"),
        ("Inventory Status", PROJECT_ROOT / "data" / "processed" / "inventory_status.csv", "📦"),
    ]
    model_files = [
        ("Prophet Forecast Model", PROJECT_ROOT / "models" / "prophet_model.pkl"),
        ("Churn Prediction Model", PROJECT_ROOT / "models" / "churn_model.pkl"),
        ("K-Means Segmentation", PROJECT_ROOT / "models" / "kmeans_model.pkl"),
    ]

    col1, col2 = st.columns(2)
    for idx, (label, file_path, icon) in enumerate(available_files):
        col = col1 if idx % 2 == 0 else col2
        with col:
            location_text = str(file_path.relative_to(PROJECT_ROOT)) if file_path.exists() else "Not available"
            st.markdown(
                '<div class="custom-card" style="padding: 1rem;">'
                '<div style="display: flex; align-items: flex-start; gap: 0.8rem;">'
                f'<div style="font-size: 1.6rem; flex-shrink: 0;">{icon}</div>'
                '<div style="flex: 1;">'
                f'<div style="font-weight: 600; font-size: 0.95rem; color: var(--text-primary);">{label}</div>'
                f'<div style="font-size: 0.7rem; color: var(--text-secondary); margin-top: 0.1rem;">📁 {location_text}</div>'
                '</div></div></div>',
                unsafe_allow_html=True
            )
            if file_path.exists():
                st.download_button(
                    label=f"⬇️ Download", data=file_path.read_bytes(),
                    file_name=file_path.name, mime="text/csv",
                    key=f"download_{label.replace(' ', '_')}"
                )

    with st.container():
        st.markdown('<div class="custom-card">🤖 Model Artifacts</div>', unsafe_allow_html=True)
        # st.markdown('<div class="card-header"><div class="card-title">🤖 Model Artifacts</div></div>', unsafe_allow_html=True)
        for label, model_path in model_files:
            status = "✅" if model_path.exists() else "⏳"
            color = "var(--success)" if model_path.exists() else "var(--text-secondary)"
            detail = model_last_trained(model_path) if model_path.exists() else "Not trained yet"
            st.markdown(
                '<div style="display: flex; justify-content: space-between; align-items: center; '
                'padding: 0.4rem 0.3rem; border-bottom: 1px solid var(--border-color);">'
                f'<span style="font-size: 0.8rem; color: var(--text-primary);">'
                f'<span style="color: {color};">{status}</span> <strong>{label}</strong></span>'
                f'<span style="font-size: 0.65rem; color: var(--text-secondary);">{detail}</span>'
                '</div>',
                unsafe_allow_html=True
            )
        st.markdown('</div>', unsafe_allow_html=True)

    all_paths = [p for _, p, _ in available_files] + [p for _, p in model_files]
    existing_paths = [p for p in all_paths if p.exists()]

    if existing_paths:
        zip_bytes = build_zip_bytes(existing_paths)
        st.download_button(
            label="📦 Download All (ZIP)",
            data=zip_bytes,
            file_name="neuralretail_export.zip",
            mime="application/zip",
        )


# ============================================================================
# SIDEBAR
# ============================================================================

def render_sidebar() -> str:
    """Render sidebar and return selected page"""
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand">'
            '<span class="logo-icon">📊</span>'
            '<div class="brand-name">NeuralRetail</div>'
            '<div class="brand-tagline">AI-POWERED SALES INTELLIGENCE</div>'
            '<div class="brand-version">v1.0 · Amdox Technologies</div>'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown('<div class="sidebar-nav-section">', unsafe_allow_html=True)
        st.markdown('<div class="nav-label">Main Navigation</div>', unsafe_allow_html=True)

        page = option_menu(
            menu_title=None,
            options=[
                "Executive Overview", "Sales Dashboard", "Customer Dashboard",
                "Demand Forecast Dashboard", "Customer Analytics", "Inventory Dashboard",
                "Inventory Risk", "Key Findings", "Reports & Export",
            ],
            icons=["house-fill", "graph-up-arrow", "people-fill", "cloud-sun", "person-badge", "box-seam-fill", "exclamation-triangle", "lightbulb", "download"],
            menu_icon="cast",
            default_index=0,
            styles={
                "container": {"padding": "0.5rem", "background": "var(--bg-card)", "border-radius": "12px", "border": "1px solid rgba(255,255,255,0.08)"},
                "icon": {"color": "var(--text-primary)", "font-size": "1rem"},
                "nav-link": {
                    "font-size": "0.8rem", "text-align": "left", "margin": "0.1rem 0",
                    "padding": "0.5rem 0.8rem", "border-radius": "8px",
                    "color": "#007BFF !important",
                    "background": "transparent",
                    "transition": "all 0.3s ease",
                    "border-left": "3px solid transparent",
                },
                "nav-link-hover": {
                    "background": "#1D4ED8",
                    "color": "#FFFFFF !important",
                    "border-left": "3px solid #3B82F6",
                    "padding-left": "1.2rem",
                },
                "nav-link-selected": {
                    "background": "#2563EB",
                    "color": "#FFFFFF !important",
                    "font-weight": "600",
                    "border-left": "3px solid #3B82F6",
                },
            }
        )
        st.markdown('</div>', unsafe_allow_html=True)

        # Global filters
        st.markdown('<div class="sidebar-nav-section">', unsafe_allow_html=True)
        st.markdown('<div class="nav-label">Filters</div>', unsafe_allow_html=True)
        try:
            _fdf = load_cleaned_data()
            f_dates = pd.to_datetime(_fdf["InvoiceDate"])
            date_range = st.date_input(
                "Date range",
                value=(f_dates.min().date(), f_dates.max().date()),
                min_value=f_dates.min().date(),
                max_value=f_dates.max().date(),
            )
            countries = ["All"] + sorted(_fdf["Country"].dropna().unique().tolist())
            categories = ["All"] + sorted(_fdf["Category"].dropna().unique().tolist())
            cust_types = ["All"] + sorted(_fdf["CustomerType"].dropna().unique().tolist())
            country = st.selectbox("Country", countries)
            category = st.selectbox("Category", categories)
            cust_type = st.selectbox("Customer type", cust_types)
            st.session_state["filters"] = {
                "date_start": date_range[0] if isinstance(date_range, tuple) else date_range,
                "date_end": date_range[1] if isinstance(date_range, tuple) else date_range,
                "country": None if country == "All" else country,
                "category": None if category == "All" else category,
                "customer_type": None if cust_type == "All" else cust_type,
            }
        except Exception:
            st.session_state["filters"] = None
        st.markdown('</div>', unsafe_allow_html=True)

        # Theme Toggle
        st.markdown('<div class="sidebar-nav-section">', unsafe_allow_html=True)
        st.markdown('<div class="nav-label">Appearance</div>', unsafe_allow_html=True)
        
        current_theme = st.session_state.get("theme_mode", "light")
        if st.button(f"🌙 Switch to {'Light' if current_theme == 'dark' else 'Dark'} Mode", key="theme_toggle"):
            st.session_state.theme_mode = "dark" if current_theme == "light" else "light"
            st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="sidebar-user">'
            '<div class="user-row">'
            '<div class="user-avatar">TJ</div>'
            '<div>'
            '<div class="user-name">Analyst</div>'
            '<div class="user-role">Data Science Team</div>'
            '<div class="user-status"><span class="dot"></span> Online</div>'
            '</div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True
        )

    return page


# ============================================================================
# MAIN
# ============================================================================

def check_data_files() -> bool:
    """Check if required data and model files exist, show upload UI if missing"""
    # Check if either full or sample dataset exists
    has_full_data = (PROJECT_ROOT / "data/processed/cleaned_data.csv").exists()
    has_sample_data = (PROJECT_ROOT / "data/processed/cleaned_data_sample.csv").exists()
    
    required_files = {
        "customer_rfm.csv": "data/processed/customer_rfm.csv",
        "customer_segments.csv": "data/processed/customer_segments.csv",
        "inventory_status.csv": "data/processed/inventory_status.csv"
    }
    
    # Only require cleaned_data if neither full nor sample exists
    if not has_full_data and not has_sample_data:
        required_files["cleaned_data.csv (or sample)"] = "data/processed/cleaned_data.csv"
    
    required_models = {
        "churn_model.pkl": "models/churn_model.pkl",
        "prophet_model.pkl": "models/prophet_model.pkl",
        "kmeans_model.pkl": "models/kmeans_model.pkl"
    }
    
    missing_data = [name for name, path in required_files.items() if not Path(PROJECT_ROOT / path).exists()]
    missing_models = [name for name, path in required_models.items() if not Path(PROJECT_ROOT / path).exists()]
    
    if missing_data or missing_models:
        st.markdown("""
        <div class="dashboard-header">
            <div class="header-content">
                <div class="header-left">
                    <h1>📁 Data Setup Required</h1>
                    <div class="subtitle">Please upload the required files to continue</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        if missing_data:
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.markdown("### Missing Data Files")
            st.markdown("The following data files are required:")
            for file in missing_data:
                st.markdown(f"- **{file}**")
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.markdown("### Upload Data Files")
            
            for file_name in missing_data:
                # Handle both full and sample upload options
                if "cleaned_data" in file_name:
                    st.markdown("**Upload either the full dataset (100MB) or sample (37MB):**")
                    col1, col2 = st.columns(2)
                    with col1:
                        full_file = st.file_uploader("Upload full cleaned_data.csv", type=["csv"], key="upload_full")
                        if full_file:
                            file_path = PROJECT_ROOT / "data/processed/cleaned_data.csv"
                            file_path.parent.mkdir(parents=True, exist_ok=True)
                            with open(file_path, "wb") as f:
                                f.write(full_file.getbuffer())
                            st.success("✓ Full dataset uploaded successfully")
                    with col2:
                        sample_file = st.file_uploader("Upload cleaned_data_sample.csv", type=["csv"], key="upload_sample")
                        if sample_file:
                            file_path = PROJECT_ROOT / "data/processed/cleaned_data_sample.csv"
                            file_path.parent.mkdir(parents=True, exist_ok=True)
                            with open(file_path, "wb") as f:
                                f.write(sample_file.getbuffer())
                            st.success("✓ Sample dataset uploaded successfully")
                else:
                    uploaded_file = st.file_uploader(f"Upload {file_name}", type=["csv"], key=f"upload_{file_name}")
                    if uploaded_file:
                        file_path = PROJECT_ROOT / required_files[file_name]
                        file_path.parent.mkdir(parents=True, exist_ok=True)
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        st.success(f"✓ {file_name} uploaded successfully")
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        if missing_models:
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.markdown("### Missing Model Files")
            st.markdown("The following model files are required:")
            for file in missing_models:
                st.markdown(f"- **{file}**")
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.markdown("### Upload Model Files")
            
            for file_name in missing_models:
                uploaded_file = st.file_uploader(f"Upload {file_name}", type=["pkl"], key=f"upload_{file_name}")
                if uploaded_file:
                    file_path = PROJECT_ROOT / required_models[file_name]
                    file_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    st.success(f"✓ {file_name} uploaded successfully")
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.info("🔄 Please refresh the page after uploading all files.")
        if st.button("Refresh Page"):
            st.rerun()
        
        return False
    
    return True


def main() -> None:
    # Load theme-aware CSS
    load_css()
    
    # Check for required data files
    if not check_data_files():
        return

    # Render sidebar and get selected page
    page = render_sidebar()

    # Render selected page
    if page == "Executive Overview":
        render_executive_overview()
    elif page == "Sales Dashboard":
        render_sales_dashboard()
    elif page == "Customer Dashboard":
        render_customer_dashboard()
    elif page == "Demand Forecast Dashboard":
        render_demand_forecast()
    elif page == "Customer Analytics":
        render_customer_analytics()
    elif page == "Inventory Dashboard":
        render_inventory_dashboard()
    elif page == "Inventory Risk":
        render_inventory_risk()
    elif page == "Key Findings":
        render_key_findings()
    else:
        render_reports_export()

    # Footer
    st.markdown(
        '<div class="dashboard-footer">'
        '<div><span class="footer-brand">NeuralRetail™</span> v1.0</div>'
        '<div style="font-size: 0.65rem; margin-top: 0.15rem; color: var(--text-muted);">'
        'Powered by Amdox Technologies · Data Science & Analytics Division'
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()