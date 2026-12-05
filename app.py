"""Food delivery analytics dashboard.

Run from this folder with: streamlit run app.py
The notebook's source CSV is not bundled, so upload it or place it beside this file.
"""

from pathlib import Path
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(page_title="Food Delivery | Analytics", page_icon="🍽️", layout="wide")

COLORS = {"navy": "#14213D", "blue": "#4361EE", "teal": "#2EC4B6", "amber": "#F4A261", "red": "#E76F51", "muted": "#64748B"}
ALIASES = {
    "date": ["Order_Date", "order_date", "date", "created_at", "order_datetime"],
    "time": ["Time_taken (min)", "delivery_time", "delivery_minutes", "time_taken"],
    "revenue": ["Revenue", "revenue", "order_amount", "total_amount", "sales", "amount", "price"],
    "customer": ["Customer_ID", "customer_id", "customerid", "user_id", "customer"],
    "item": ["Item", "item", "product", "product_name", "menu_item"],
    "order_type": ["Type_of_order", "order_type", "order_category"],
    "payment": ["Payment_Method", "payment_method", "payment_type", "payment"],
    "hour": ["Order_Hour", "order_hour", "hour", "order_time", "Time_Orderd"],
    "city": ["City", "city", "area", "zone"],
}


def find_col(df, key):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for candidate in ALIASES[key]:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def fmt_num(value, suffix=""):
    return "—" if pd.isna(value) else f"{value:,.1f}{suffix}"


def style_fig(fig, height=360):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=12, r=12, t=52, b=12),
        font=dict(family="Inter, Segoe UI, sans-serif", color=COLORS["navy"]),
        title_font=dict(size=17), legend_title_text="",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False, linecolor="#E8EDF4")
    fig.update_yaxes(gridcolor="#EEF2F7", zeroline=False)
    return fig


@st.cache_data(show_spinner=False)
def read_data(data: bytes, suffix: str):
    import io
    if suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(io.BytesIO(data))
    return pd.read_csv(io.BytesIO(data))


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="st-"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(180deg,#F6F8FC 0%,#FBFCFE 45%,#F6F8FC 100%);}
.block-container {padding-top:1.5rem;max-width:1500px;}
.hero {padding:25px 30px;border-radius:22px;background:linear-gradient(120deg,#14213D 0%,#243B70 62%,#4361EE 100%);color:white;margin-bottom:18px;box-shadow:0 16px 34px rgba(20,33,61,.16);}
.hero h1 {margin:0;font-size:2rem;letter-spacing:-.04em;color:white;}
.hero p {margin:6px 0 0;color:#DCE6FF;font-size:.97rem;}
.metric-label {color:#64748B;font-size:.78rem;font-weight:700;text-transform:uppercase;letter-spacing:.08em;}
.insight {padding:15px 17px;border:1px solid #E7ECF4;border-radius:14px;background:white;margin:8px 0;color:#24324A;}
.small-note {color:#64748B;font-size:.84rem;}
</style>
<div class="hero"><h1>🍽️ Food Delivery Analytics</h1><p>Performance, customer patterns, and delivery operations — grounded in your uploaded data.</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Data source")
    uploaded = st.file_uploader("Upload the food delivery dataset", type=["csv", "xlsx", "xls"])
    st.caption("The notebook expects `food_delivery_dataset.csv`. Place it beside app.py or upload it here.")

    if uploaded:
        source_data, suffix = uploaded.getvalue(), Path(uploaded.name).suffix
    else:
        candidates = [Path(__file__).parent / "food_delivery_dataset.csv", Path(__file__).parent.parent / "food_delivery_dataset.csv"]
        candidate = next((p for p in candidates if p.exists()), None)
        source_data, suffix = (candidate.read_bytes(), candidate.suffix) if candidate else (None, None)

if source_data is None:
    st.info("No dataset file was found. Upload the CSV/XLSX referenced by the notebook to populate the dashboard. No sample data or estimated business findings are shown.")
    st.markdown("**Notebook fields recognized automatically:** `Order_Date`, `Time_taken (min)`, `distance_km`, `Delivery_person_Ratings`, `Delivery_person_Age`, `Road_traffic_density`, `Weather_conditions`, `Type_of_order`, `Type_of_vehicle`, `Festival`, and `City`.")
    st.stop()

try:
    raw = read_data(source_data, suffix)
except Exception as exc:
    st.error(f"Could not read this file: {exc}")
    st.stop()

if raw.empty:
    st.warning("The selected dataset contains no rows.")
    st.stop()

df = raw.copy()
date_col, time_col = find_col(df, "date"), find_col(df, "time")
revenue_col, customer_col = find_col(df, "revenue"), find_col(df, "customer")
item_col, order_type_col = find_col(df, "item"), find_col(df, "order_type")
payment_col, hour_col = find_col(df, "payment"), find_col(df, "hour")
city_col = find_col(df, "city")
if date_col:
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
if time_col:
    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
if revenue_col:
    df[revenue_col] = pd.to_numeric(df[revenue_col].astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")

with st.sidebar:
    st.markdown("## Filters")
    view = df.copy()
    if date_col and df[date_col].notna().any():
        lo, hi = df[date_col].min().date(), df[date_col].max().date()
        period = st.date_input("Order date range", (lo, hi), min_value=lo, max_value=hi)
        if isinstance(period, tuple) and len(period) == 2:
            view = view[view[date_col].dt.date.between(period[0], period[1])]
    filter_cols = [c for c in [city_col, "Type_of_order", "Type_of_vehicle", "Road_traffic_density", "Weather_conditions", "Festival", payment_col] if c and c in view.columns]
    for col in dict.fromkeys(filter_cols):
        vals = sorted(view[col].dropna().astype(str).unique().tolist())
        selected = st.multiselect(col.replace("_", " "), vals, default=vals, key=f"filter_{col}")
        view = view[view[col].astype(str).isin(selected)]

if view.empty:
    st.warning("No records match the selected filters.")
    st.stop()

st.caption(f"Showing **{len(view):,}** of {len(df):,} records · {len(df.columns)} source columns")
kpi_cols = st.columns(5)
orders = len(view)
revenue = view[revenue_col].sum(min_count=1) if revenue_col else None
avg_order = revenue / view[revenue_col].notna().sum() if revenue_col and view[revenue_col].notna().any() else None
avg_delivery = view[time_col].mean() if time_col else None
customers = view[customer_col].nunique() if customer_col else None
kpis = [("Orders / records", f"{orders:,}"), ("Revenue", "—" if revenue is None or pd.isna(revenue) else f"{revenue:,.2f}"), ("Average order value", "—" if avg_order is None or pd.isna(avg_order) else f"{avg_order:,.2f}"), ("Avg. delivery time", fmt_num(avg_delivery, " min")), ("Customers", "—" if customers is None else f"{customers:,}")]
for slot, (label, value) in zip(kpi_cols, kpis):
    with slot:
        st.markdown(f'<div class="metric-label">{label}</div>', unsafe_allow_html=True)
        st.metric(label, value)

st.markdown("### Sales & order activity")
left, right = st.columns(2)
with left:
    if date_col and view[date_col].notna().any():
        dated = view.dropna(subset=[date_col]).set_index(date_col)
        frequency = st.radio("Sales interval", ["Daily", "Monthly"], horizontal=True, key="sales_interval")
        rule = "D" if frequency == "Daily" else "MS"
        sales = dated[revenue_col].resample(rule).sum(min_count=1) if revenue_col else dated.resample(rule).size()
        series = sales.rename("Revenue" if revenue_col else "Orders").reset_index()
        series_title = "revenue" if revenue_col else "orders (record count)"
        fig = px.area(series, x=date_col, y=series.columns[-1], title=f"{frequency} {series_title}", color_discrete_sequence=[COLORS["blue"]])
        st.plotly_chart(style_fig(fig), use_container_width=True)
    else:
        st.info("Sales and order trends need a valid date column. The notebook field is `Order_Date`.")
with right:
    if date_col and view[date_col].notna().any():
        trend = view.dropna(subset=[date_col]).groupby(view[date_col].dt.day_name()).size().rename("Orders").reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]).dropna().reset_index()
        trend.columns = ["Weekday", "Orders"]
        st.plotly_chart(style_fig(px.bar(trend, x="Weekday", y="Orders", title="Order volume by weekday", color_discrete_sequence=[COLORS["teal"]])), use_container_width=True)
    else:
        st.info("Order trend chart requires a date column.")

st.markdown("### Peak-hour activity")
if hour_col:
    order_hours = pd.to_numeric(view[hour_col].astype("string").str.extract(r"(\d{1,2})", expand=False), errors="coerce")
    hourly_orders = order_hours.dropna().astype(int).value_counts().sort_index().rename_axis("Hour").reset_index(name="Orders")
    if not hourly_orders.empty:
        hourly_orders["Hour"] = hourly_orders["Hour"].map(lambda hour: f"{hour:02d}:00")
        fig = px.bar(hourly_orders, x="Hour", y="Orders", title="Orders by recorded order hour", color_discrete_sequence=[COLORS["teal"]])
        st.plotly_chart(style_fig(fig), use_container_width=True)
    else:
        st.info("The order-time column has no parseable hour values in the current selection.")
else:
    st.info("Peak-hour analysis requires an order-time field such as `Time_Orderd` or `Order_Hour`.")

st.markdown("### Products, order types & payments")
cols = st.columns(3)
with cols[0]:
    if item_col:
        top = view[item_col].dropna().astype(str).value_counts().head(10).sort_values().rename_axis("Item").reset_index(name="Orders")
        st.plotly_chart(style_fig(px.bar(top, x="Orders", y="Item", orientation="h", title="Top ordered items", color_discrete_sequence=[COLORS["blue"]]), 390), use_container_width=True)
    else: st.info("Item-level sales are unavailable: the source has no product or menu-item field.")
with cols[1]:
    if order_type_col:
        types = view[order_type_col].fillna("Unknown").astype(str).value_counts().rename_axis("Order type").reset_index(name="Orders")
        st.plotly_chart(style_fig(px.bar(types, x="Order type", y="Orders", title="Orders by type", color_discrete_sequence=[COLORS["teal"]]), 390), use_container_width=True)
    else: st.info("Order-type breakdown is unavailable in the source data.")
with cols[2]:
    if payment_col:
        pays = view[payment_col].fillna("Unknown").astype(str).value_counts().rename_axis("Payment method").reset_index(name="Orders")
        st.plotly_chart(style_fig(px.pie(pays, names="Payment method", values="Orders", hole=.62, title="Payment methods", color_discrete_sequence=px.colors.qualitative.Safe), 390), use_container_width=True)
    else: st.info("Payment method field is unavailable in the source data.")

st.markdown("### Customer analysis")
if customer_col:
    counts = view[customer_col].dropna().astype(str).value_counts()
    if counts.empty:
        st.info("No customer identifiers are available in the current selection.")
    else:
        customer_metrics = st.columns(3)
        repeat_count = int((counts > 1).sum())
        customer_metrics[0].metric("Unique customers", f"{counts.size:,}")
        customer_metrics[1].metric("Repeat customers", f"{repeat_count:,}")
        customer_metrics[2].metric("Repeat-customer share", f"{repeat_count / counts.size:.1%}")
        frequency = counts.value_counts().sort_index().rename_axis("Orders per customer").reset_index(name="Customers")
        st.plotly_chart(style_fig(px.bar(frequency, x="Orders per customer", y="Customers", title="Customer order frequency", color_discrete_sequence=[COLORS["blue"]])), use_container_width=True)
else:
    st.info("Customer behavior cannot be measured: the notebook dataset has no customer identifier. Delivery-person IDs are not treated as customer IDs.")

st.markdown("### Delivery operations")
ops_left, ops_right = st.columns(2)
traffic_col = "Road_traffic_density" if "Road_traffic_density" in view.columns else None
with ops_left:
    if time_col and traffic_col:
        by_traffic = view.groupby(traffic_col, dropna=False)[time_col].mean().sort_values(ascending=False).rename("Avg. minutes").reset_index()
        st.plotly_chart(style_fig(px.bar(by_traffic, x=traffic_col, y="Avg. minutes", title="Average delivery time by traffic", color="Avg. minutes", color_continuous_scale="Tealgrn")), use_container_width=True)
    elif time_col:
        st.plotly_chart(style_fig(px.histogram(view.dropna(subset=[time_col]), x=time_col, nbins=24, title="Delivery time distribution", color_discrete_sequence=[COLORS["teal"]])), use_container_width=True)
    else: st.info("Delivery duration field is unavailable.")
with ops_right:
    weather_col = "Weather_conditions" if "Weather_conditions" in view.columns else None
    if time_col and weather_col and traffic_col:
        matrix = view.pivot_table(index=weather_col, columns=traffic_col, values=time_col, aggfunc="mean")
        st.plotly_chart(style_fig(px.imshow(matrix, text_auto=".1f", aspect="auto", color_continuous_scale="YlOrRd", title="Average delivery minutes · weather × traffic")), use_container_width=True)
    elif time_col and "distance_km" in view.columns:
        scatter = view.dropna(subset=[time_col, "distance_km"])
        st.plotly_chart(style_fig(px.scatter(scatter, x="distance_km", y=time_col, trendline="ols", opacity=.55, title="Distance vs. delivery time", labels={"distance_km":"Distance (km)", time_col:"Minutes"}, color_discrete_sequence=[COLORS["blue"]])), use_container_width=True)
    else: st.info("Weather/traffic comparison or distance analysis is unavailable from these columns.")

st.markdown("### Data-backed insights & actions")
insights = []
if date_col and view[date_col].notna().any():
    monthly_orders = view.dropna(subset=[date_col]).groupby(view[date_col].dt.to_period("M")).size()
    if len(monthly_orders) > 1:
        change = (monthly_orders.iloc[-1] / monthly_orders.iloc[-2] - 1) * 100 if monthly_orders.iloc[-2] else None
        if change is not None: insights.append(f"Orders changed **{change:+.1f}%** from {monthly_orders.index[-2]} to {monthly_orders.index[-1]}. Compare staffing and promotions across these periods.")
if hour_col:
    hours = pd.to_numeric(view[hour_col].astype("string").str.extract(r"(\d{1,2})", expand=False), errors="coerce")
    if hours.notna().any():
        peak = int(hours.value_counts().idxmax())
        peak_count = int(hours.value_counts().max())
        insights.append(f"The busiest recorded hour is **{peak:02d}:00** ({peak_count:,} orders). Align rider coverage and restaurant staffing with this observed peak.")
if item_col:
    topitem = view[item_col].dropna().astype(str).value_counts()
    if len(topitem): insights.append(f"**{topitem.index[0]}** is the most ordered item ({topitem.iloc[0]:,} records). Check its availability and prep capacity during busy periods.")
if order_type_col:
    top_type = view[order_type_col].dropna().astype(str).value_counts()
    if len(top_type): insights.append(f"**{top_type.index[0]}** is the most common order type ({top_type.iloc[0]:,} records). Use this category mix when planning menu coverage; item-level popularity is not available in the source.")
if time_col and traffic_col:
    traffic = view.groupby(traffic_col)[time_col].mean().dropna()
    if len(traffic) >= 2:
        slow, fast = traffic.idxmax(), traffic.idxmin()
        insights.append(f"Average delivery takes longest in **{slow}** traffic ({traffic.max():.1f} min) versus **{fast}** ({traffic.min():.1f} min). Review ETA buffers and rider allocation for slower conditions.")
if time_col and traffic_col and "Weather_conditions" in view.columns:
    combined = view.groupby(["Weather_conditions", traffic_col])[time_col].mean().dropna()
    if not combined.empty:
        worst_weather, worst_traffic = combined.idxmax()
        insights.append(f"The slowest observed weather/traffic combination is **{worst_weather} + {worst_traffic}** ({combined.max():.1f} min on average). Set a more realistic ETA for this condition and review rider availability.")
if time_col and "Delivery_person_Ratings" in view.columns:
    med = view[time_col].median()
    rating = pd.to_numeric(view["Delivery_person_Ratings"], errors="coerce")
    slow_rating = rating[view[time_col] >= med].mean()
    quick_rating = rating[view[time_col] < med].mean()
    if pd.notna(slow_rating) and pd.notna(quick_rating): insights.append(f"Mean rider rating is {slow_rating:.2f} for deliveries at/above median time and {quick_rating:.2f} for faster deliveries. Review customer feedback alongside late deliveries.")
if insights:
    for insight in insights: st.markdown(f'<div class="insight">{insight}</div>', unsafe_allow_html=True)
else:
    st.info("The available columns do not support a reliable business insight after the current filters. Add dates, product, traffic, or customer identifiers to unlock more analysis.")

with st.expander("Dataset details"):
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(raw):,}")
    b.metric("Columns", f"{len(raw.columns):,}")
    c.metric("Exact duplicate rows", f"{raw.duplicated().sum():,}")
    st.dataframe(raw.head(100), use_container_width=True, hide_index=True)
    st.caption("Unavailable KPIs and charts are shown as unavailable; this dashboard does not impute sales, customer IDs, payment methods, products, or order times.")
