import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import sys
sys.path.insert(0, ".")
from utils.data_processor import load_data, preprocess, get_company_summary, get_feature_cols
from models.predictor import train_model, get_feature_importance, forecast_profit, MODELS

# ── Configuration ─────────────────────────────────────────────────────────────
PLOT_TEMPLATE = "plotly_dark"

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Profit Growth Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>

/* ── App Background (gradient) ── */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f172a, #1e293b, #312e81);
    color: #e2e8f0;
}

/* ── Sidebar Glass ── */
[data-testid="stSidebar"] {
    background: rgba(15, 23, 42, 0.65);
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* ── Glass Card ── */
.glass-card {
    background: rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.08);
    padding: 16px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.25);
    transition: all 0.3s ease;
}

.glass-card:hover {
    background: rgba(255, 255, 255, 0.08);
    border-color: rgba(255,255,255,0.12);
    box-shadow: 0 12px 40px rgba(0,0,0,0.35);
}

/* ── Section Header ── */
.section-header {
    background: linear-gradient(90deg, #a78bfa, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 18px;
    font-weight: 700;
    margin: 0.5rem 0;
}

/* ── Chart Container ── */
.chart-container {
    background: rgba(255, 255, 255, 0.03);
    border-radius: 12px;
    padding: 1rem;
    border: 1px solid rgba(255,255,255,0.05);
}

</style>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    uploaded = st.file_uploader("📊 Upload CSV", type="csv", key="uploader")
    if uploaded is None:
        st.info("Using default sample data (~sample_data.csv).")
        uploaded = "data/sample_data.csv"
    st.divider()
    st.subheader("🤖 ML Settings")
    model_name = st.selectbox("Prediction model", list(MODELS.keys()))
    forecast_quarters = st.slider("Forecast quarters ahead", 1, 8, 4)
    st.divider()
    st.caption("Built with Streamlit + scikit-learn")

# ── Load & Preprocess ─────────────────────────────────────────────────────────
@st.cache_data
def get_data(file):
    df = load_data(file)
    return preprocess(df)

try:
    df = get_data(uploaded)
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

companies = sorted(df["Company"].unique().tolist())
industries = sorted(df["Industry"].unique().tolist()) if "Industry" in df.columns else []

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.subheader("🔍 Filters")
    selected_companies = st.multiselect("Companies", companies, default=companies)
    if industries:
        selected_industries = st.multiselect("Industries", industries, default=industries)
        df_filtered = df[df["Company"].isin(selected_companies) & df["Industry"].isin(selected_industries)]
    else:
        df_filtered = df[df["Company"].isin(selected_companies)]

if df_filtered.empty:
    st.warning("No data matches your filters.")
    st.stop()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 📈 Company Profit Growth Analyzer")
st.caption(f"Analyzing {len(df_filtered)} records across {df_filtered['Company'].nunique()} companies")
st.markdown('<div class="glass-card">', unsafe_allow_html=True)

st.markdown('<div class="section-header">Revenue vs Net Profit</div>', unsafe_allow_html=True)

# Create header figure
fig = go.Figure()
for company in selected_companies:
    cdf = df_filtered[df_filtered["Company"] == company]
    fig.add_bar(name=f"{company} Revenue", x=cdf["Year"].astype(str) + " " + cdf["Quarter"], y=cdf["Revenue"], opacity=0.6)
    fig.add_scatter(name=f"{company} Profit", x=cdf["Year"].astype(str) + " " + cdf["Quarter"], y=cdf["Net_Profit"], mode="lines+markers")
fig.update_layout(template=PLOT_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")

st.plotly_chart(fig, width='stretch', key='header_revenue_profit')

st.markdown('</div>', unsafe_allow_html=True)
# ── KPI Cards ─────────────────────────────────────────────────────────────────
summary = get_company_summary(df_filtered)
total_rev = df_filtered["Revenue"].sum()
total_profit = df_filtered["Net_Profit"].sum()
avg_margin = df_filtered["Profit_Margin"].mean()
avg_growth = df_filtered["Profit_Growth"].mean()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Revenue", f"${total_rev/1e6:.1f}M")
k2.metric("Total Net Profit", f"${total_profit/1e6:.1f}M")
k3.metric("Avg Profit Margin", f"{avg_margin:.1f}%")
k4.metric("Avg Profit Growth", f"{avg_growth:.1f}%")

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "📉 Trend Analysis", "🤖 ML Prediction",
    "🔮 Forecast", "📋 Data Table"
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Revenue vs Net Profit</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        fig = go.Figure()
        for company in selected_companies:
            cdf = df_filtered[df_filtered["Company"] == company]
            fig.add_bar(name=f"{company} Revenue", x=cdf["Year"].astype(str) + " " + cdf["Quarter"], y=cdf["Revenue"], opacity=0.6)
            fig.add_scatter(name=f"{company} Profit", x=cdf["Year"].astype(str) + " " + cdf["Quarter"], y=cdf["Net_Profit"], mode="lines+markers")
        fig.update_layout(template=PLOT_TEMPLATE,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width='stretch', key='tab1_revenue_profit')

    with col2:
        st.markdown('<div class="section-header">Profit Margin Over Time</div>', unsafe_allow_html=True)
        fig2 = px.line(
            df_filtered, x="Period", y="Profit_Margin", color="Company",
            markers=True, labels={"Profit_Margin": "Margin (%)", "Period": "Period (Quarter)"}
        )
        fig2.update_layout(template=PLOT_TEMPLATE,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, width='stretch', key='tab1_profit_margin')

    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<div class="section-header">Company Performance Summary</div>', unsafe_allow_html=True)
        fig3 = px.bar(
            summary.sort_values("Total_Profit", ascending=True),
            x="Total_Profit", y="Company", orientation="h",
            color="Avg_Margin", color_continuous_scale="Viridis",
            labels={"Total_Profit": "Total Net Profit ($)", "Avg_Margin": "Avg Margin (%)"},
            text_auto=".2s"
        )
        fig3.update_layout(template=PLOT_TEMPLATE,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, width='stretch', key='tab1_company_summary')

    with col4:
        st.markdown('<div class="section-header">Cost Structure Breakdown</div>', unsafe_allow_html=True)
        cost_cols = ["COGS", "Operating_Expenses", "Marketing_Spend", "R&D_Spend"]
        cost_data = df_filtered[cost_cols].mean()
        fig4 = px.pie(
            values=cost_data.values, names=cost_data.index,
            hole=0.45, color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig4.update_layout(template=PLOT_TEMPLATE,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig4, width='stretch', key='tab1_cost_structure')

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — TREND ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Year-over-Year Profit Growth (%)</div>', unsafe_allow_html=True)
        annual = df_filtered.groupby(["Company", "Year"]).agg(
            Annual_Profit=("Net_Profit", "sum"),
            Annual_Revenue=("Revenue", "sum")
        ).reset_index()
        annual["Profit_Growth_YoY"] = annual.groupby("Company")["Annual_Profit"].pct_change() * 100
        fig5 = px.bar(annual.dropna(), x="Year", y="Profit_Growth_YoY", color="Company",
                      barmode="group", labels={"Profit_Growth_YoY": "YoY Growth (%)"})
        fig5.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.5)
        fig5.update_layout(template=PLOT_TEMPLATE,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig5, width='stretch', key='tab2_yoy_growth')

    with col2:
        st.markdown('<div class="section-header">Gross vs Net Margin Comparison</div>', unsafe_allow_html=True)
        fig6 = go.Figure()
        for company in selected_companies:
            cdf = df_filtered[df_filtered["Company"] == company]
            period = cdf["Year"].astype(str) + " " + cdf["Quarter"]
            fig6.add_scatter(x=period, y=cdf["Gross_Margin"], name=f"{company} Gross", mode="lines")
            fig6.add_scatter(x=period, y=cdf["Profit_Margin"], name=f"{company} Net", mode="lines", line=dict(dash="dot"))
        fig6.update_layout(template=PLOT_TEMPLATE,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig6, width='stretch', key='tab2_margin_comparison')

    st.markdown('<div class="section-header">Correlation Heatmap — Financial Drivers</div>', unsafe_allow_html=True)
    num_cols = ["Revenue", "COGS", "Operating_Expenses", "Net_Profit",
                "Marketing_Spend", "R&D_Spend", "Profit_Margin", "Employees"]
    corr = df_filtered[num_cols].corr().round(2)
    fig7 = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                     zmin=-1, zmax=1, aspect="auto")
    fig7.update_layout(template=PLOT_TEMPLATE,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig7, width='stretch', key='tab2_correlation_heatmap')

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ML PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Train a Profit Prediction Model</div>', unsafe_allow_html=True)

    feature_cols = get_feature_cols()
    available_features = [f for f in feature_cols if f in df_filtered.columns]
    selected_features = st.multiselect("Select input features", available_features, default=available_features)
    target = st.selectbox("Target variable", ["Net_Profit", "Profit_Margin", "Revenue"])

    if len(selected_features) < 2:
        st.warning("Select at least 2 features.")
    else:
        if st.button("🚀 Train Model", type="primary"):
            with st.spinner(f"Training {model_name}..."):
                try:
                    pipe, metrics, X_test, y_test, y_pred = train_model(
                        df_filtered, selected_features, target, model_name
                    )
                    st.session_state["pipe"] = pipe
                    st.session_state["metrics"] = metrics
                    st.session_state["X_test"] = X_test
                    st.session_state["y_test"] = y_test
                    st.session_state["y_pred"] = y_pred
                    st.session_state["features"] = selected_features
                    st.session_state["target"] = target
                    st.success(f"✅ {model_name} trained successfully!")
                except Exception as e:
                    st.error(f"Training error: {e}")

        if "metrics" in st.session_state:
            m = st.session_state["metrics"]
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("R² Score", m["R² Score"])
            c2.metric("MAE", f"${m['MAE']:,.0f}")
            c3.metric("RMSE", f"${m['RMSE']:,.0f}")
            c4.metric("CV R² Mean", m["CV R² Mean"])
            c5.metric("CV R² Std", f"±{m['CV R² Std']}")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown('<div class="section-header">Actual vs Predicted</div>', unsafe_allow_html=True)
                y_test = st.session_state["y_test"]
                y_pred = st.session_state["y_pred"]
                fig8 = go.Figure()
                fig8.add_scatter(x=y_test.values, y=y_pred, mode="markers",
                                 marker=dict(color="#6366f1", opacity=0.7, size=8),
                                 name="Predictions")
                min_v, max_v = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
                fig8.add_scatter(x=[min_v, max_v], y=[min_v, max_v],
                                 mode="lines", line=dict(color="red", dash="dash"), name="Perfect fit")
                fig8.update_layout(template=PLOT_TEMPLATE,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig8, width='stretch', key='tab3_actual_vs_predicted')

            with col2:
                st.markdown('<div class="section-header">Feature Importance</div>', unsafe_allow_html=True)
                fi = get_feature_importance(
                    st.session_state["pipe"],
                    st.session_state["features"],
                    model_name
                )
                if fi is not None:
                    fig9 = px.bar(fi, x="Importance", y="Feature", orientation="h",
                                  color="Importance", color_continuous_scale="Purples",
                                  text_auto=".3f")
                    fig9.update_layout(template=PLOT_TEMPLATE,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig9, width='stretch', key='tab3_feature_importance')
                else:
                    st.info("Feature importance not available for this model.")

            st.markdown('<div class="section-header">Residual Analysis</div>', unsafe_allow_html=True)
            residuals = y_test.values - y_pred
            fig10 = make_subplots(rows=1, cols=2, subplot_titles=["Residuals Distribution", "Residuals vs Predicted"])
            fig10.add_histogram(x=residuals, nbinsx=20, name="Residuals", row=1, col=1, marker_color="#6366f1")
            fig10.add_scatter(x=y_pred, y=residuals, mode="markers",
                              marker=dict(color="#f59e0b", opacity=0.7), name="Residuals", row=1, col=2)
            fig10.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=2)
            fig10.update_layout(template=PLOT_TEMPLATE,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig10, width='stretch', key='tab3_residual_analysis')

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — FORECAST
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Future Profit Forecast</div>', unsafe_allow_html=True)

    if "pipe" not in st.session_state:
        st.info("🤖 Please train a model in the **ML Prediction** tab first.")
    else:
        forecast_company = st.selectbox("Select company to forecast", selected_companies)

        with st.spinner("Generating forecast..."):
            try:
                fc_df = forecast_profit(
                    st.session_state["pipe"], df_filtered,
                    forecast_company, st.session_state["features"], forecast_quarters
                )
                hist = df_filtered[df_filtered["Company"] == forecast_company][
                    ["Period", "Net_Profit", "Revenue"]
                ].copy()
                hist["Type"] = "Historical"

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**{forecast_company} — Profit Forecast**")
                    fig11 = go.Figure()
                    fig11.add_scatter(x=hist["Period"], y=hist["Net_Profit"],
                                      mode="lines+markers", name="Historical Profit",
                                      line=dict(color="#6366f1"))
                    fig11.add_scatter(x=fc_df["Period"], y=fc_df["Predicted_Profit"],
                                      mode="lines+markers", name="Forecasted Profit",
                                      line=dict(color="#10b981", dash="dash"),
                                      marker=dict(symbol="star", size=10))
                    fig11.add_vrect(
                        x0=hist["Period"].max(), x1=fc_df["Period"].max(),
                        fillcolor="lightgreen", opacity=0.08, line_width=0, annotation_text="Forecast zone"
                    )
                    fig11.update_layout(template=PLOT_TEMPLATE,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig11, width='stretch', key='tab4_profit_forecast')

                with col2:
                    st.markdown("**Forecast Table**")
                    display_fc = fc_df[["Year", "Quarter", "Predicted_Revenue", "Predicted_Profit"]].copy()
                    display_fc.columns = ["Year", "Quarter", "Predicted Revenue ($)", "Predicted Profit ($)"]
                    display_fc["Predicted Revenue ($)"] = display_fc["Predicted Revenue ($)"].apply(lambda x: f"${x:,.0f}")
                    display_fc["Predicted Profit ($)"] = display_fc["Predicted Profit ($)"].apply(lambda x: f"${x:,.0f}")
                    st.dataframe(display_fc, width='stretch', hide_index=True)

                    growth_pct = ((fc_df["Predicted_Profit"].iloc[-1] - hist["Net_Profit"].iloc[-1]) /
                                  abs(hist["Net_Profit"].iloc[-1])) * 100
                    st.metric("Expected profit change over forecast period", f"{growth_pct:.1f}%",
                              delta=f"{growth_pct:.1f}%")
            except Exception as e:
                st.error(f"Forecast error: {e}")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — DATA TABLE
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">Full Dataset</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        search = st.text_input("Search company name", "")
    with col2:
        show_cols = st.multiselect("Columns", df_filtered.columns.tolist(),
                                   default=["Company", "Year", "Quarter", "Revenue",
                                            "Net_Profit", "Profit_Margin", "Revenue_Growth"])

    display_df = df_filtered.copy()
    if search:
        display_df = display_df[display_df["Company"].str.contains(search, case=False)]

    st.dataframe(
        display_df[show_cols].reset_index(drop=True),
        width='stretch',
        height=420
    )

    csv_data = display_df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download filtered data as CSV", csv_data,
                       "filtered_profit_data.csv", "text/csv")

    st.divider()
    st.markdown('<div class="section-header">Company Summary Table</div>', unsafe_allow_html=True)
    fmt_summary = summary.copy()
    fmt_summary["Total_Revenue"] = fmt_summary["Total_Revenue"].apply(lambda x: f"${x:,.0f}")
    fmt_summary["Total_Profit"] = fmt_summary["Total_Profit"].apply(lambda x: f"${x:,.0f}")
    fmt_summary["Peak_Profit"] = fmt_summary["Peak_Profit"].apply(lambda x: f"${x:,.0f}")
    fmt_summary["Avg_Margin"] = fmt_summary["Avg_Margin"].apply(lambda x: f"{x:.1f}%")
    fmt_summary["Avg_Profit_Growth"] = fmt_summary["Avg_Profit_Growth"].apply(lambda x: f"{x:.1f}%")
    st.dataframe(fmt_summary, width='stretch', hide_index=True)
