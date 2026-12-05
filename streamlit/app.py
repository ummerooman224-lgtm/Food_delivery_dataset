"""Food Delivery Analytics Platform. Run with `streamlit run streamlit/app.py`."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.analytics import DISTANCE, RATING, TIME, build_insights, grouped_mean, kpi_summary, numeric_series
from utils.assistant import answer_question
from utils.charts import PALETTE, bar_chart, empty_chart, histogram, scatter_chart, style_chart
from utils.data_loader import load_dataset, load_uploaded_dataset, validate_dataset

st.set_page_config(page_title="Food Delivery Intelligence", page_icon="FD", layout="wide", initial_sidebar_state="expanded")
DATA_PATH = PROJECT_ROOT / "data" / "food_delivery_dataset_sample.csv"
SECTIONS = (
    "Executive Overview",
    "Delivery Performance",
    "Traffic & Weather Analysis",
    "Customer & Order Analysis",
    "Vehicle Analysis",
    "Interactive Data Explorer",
    "Intelligent Food Delivery Assistant",
    "About Dataset",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="st-"] {font-family:'Manrope',sans-serif;}
.stApp {background:radial-gradient(ellipse at 92% 0%,rgba(221,239,231,.42),transparent 30%),linear-gradient(180deg,#F5F8F5 0%,#FCFDFC 52%,#F3F7F4 100%);color:#19372E;}
.block-container {padding-top:1.25rem;max-width:1540px;}
[data-testid="stSidebar"] {background:#EEF4EF;border-right:1px solid #DFE8E2;}
.hero {padding:23px 27px;border-radius:9px;background:linear-gradient(112deg,#183B32 0%,#21634E 64%,#3B8067 100%);color:white;margin-bottom:16px;box-shadow:0 12px 28px rgba(24,59,50,.13);}
.hero h1 {margin:0;color:white;font-size:1.8rem;}
.hero p {margin:6px 0 0;color:#DBECE4;font-size:.92rem;}
.notice {padding:12px 15px;border:1px solid #ECD6A7;border-left:4px solid #D7943C;border-radius:6px;background:#FFF8E9;color:#604A23;margin:10px 0 18px;}
.insight {padding:13px 15px;border:1px solid #DCE7E0;border-left:4px solid #D7943C;border-radius:6px;background:#fff;margin:8px 0;color:#24382F;}
[data-testid="stMetric"] {background:rgba(255,255,255,.86);border:1px solid #DFE8E2;border-radius:8px;padding:13px 15px;}
.stTabs [data-baseweb="tab-list"] {gap:8px;}
small,.muted {color:#61776C;}
</style>
<div class="hero"><h1>Food Delivery Intelligence</h1><p>Delivery performance, service quality, and operational patterns in one place.</p></div>
""", unsafe_allow_html=True)


def fmt(value: Any, suffix: str = "", decimals: int = 1) -> str:
    try:
        if value is None or pd.isna(value):
            return "Not available"
        return f"{float(value):,.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return "Not available"


def render_kpis(frame: pd.DataFrame) -> dict[str, Any]:
    summary = kpi_summary(frame)
    cells = st.columns(5)
    metrics = [
        ("Delivery records", f"{summary['records']:,}", None),
        ("Avg. delivery time", fmt(summary["average_delivery_minutes"], " min"), None),
        ("Avg. delivery-person rating", fmt(summary["average_rating"], " / 5", 2), f"{summary['rated_records']:,} valid ratings"),
        ("Avg. delivery distance", fmt(summary["average_distance_km"], " km", 2), None),
        ("Fast deliveries", fmt(summary["fast_delivery_share_percent"], "%", 1), "Uses the supplied delivery_speed label" if summary["fast_delivery_share_percent"] is not None else "No source speed category"),
    ]
    for cell, (label, value, help_text) in zip(cells, metrics):
        cell.metric(label, value, help=help_text)
    return summary


def render_sidebar(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    st.sidebar.markdown("## Navigation")
    section = st.sidebar.radio("Dashboard sections", SECTIONS, label_visibility="collapsed", key="active_section")
    st.sidebar.markdown("---")
    st.sidebar.markdown("## Data filters")
    working = frame.copy()
    filter_keys: list[str] = []
    date_column = "Order_Date" if "Order_Date" in working.columns else None
    if date_column and working[date_column].notna().any():
        dates = working[date_column].dropna()
        date_key = "filter_date_range"
        filter_keys.append(date_key)
        date_range = st.sidebar.date_input("Order date range", value=(dates.min().date(), dates.max().date()), min_value=dates.min().date(), max_value=dates.max().date(), key=date_key)
        if isinstance(date_range, tuple) and len(date_range) == 2:
            working = working[working[date_column].dt.date.between(date_range[0], date_range[1])]

    select_columns = {
        "City": "City",
        "Type_of_vehicle": "Vehicle type",
        "Type_of_order": "Order type",
        "Weather_conditions": "Weather",
        "Road_traffic_density": "Traffic density",
        "delivery_speed": "Delivery speed",
        "Festival": "Festival",
    }
    for column, label in select_columns.items():
        if column not in working.columns:
            continue
        key = f"filter_{column}"
        filter_keys.append(key)
        options = sorted(working[column].dropna().astype(str).unique().tolist())
        selected = st.sidebar.multiselect(label, options, default=options, key=key)
        working = working[working[column].astype(str).isin(selected)]

    for column, label in ((TIME, "Delivery time (min)"), (DISTANCE, "Distance (km)"), (RATING, "Delivery-person rating")):
        if column not in working.columns:
            continue
        numeric = pd.to_numeric(working[column], errors="coerce")
        valid = numeric.dropna()
        if valid.empty or valid.min() >= valid.max():
            continue
        key = f"filter_range_{column}"
        filter_keys.append(key)
        lower, upper = float(valid.min()), float(valid.max())
        value = st.sidebar.slider(label, min_value=lower, max_value=upper, value=(lower, upper), key=key)
        working = working[numeric.between(value[0], value[1])]

    if st.sidebar.button("Reset filters", icon="🔁", width="stretch"):
        for key in filter_keys:
            st.session_state.pop(key, None)
        st.session_state.pop("explorer_search", None)
        st.rerun()
    st.sidebar.caption(f"{len(working):,} of {len(frame):,} records selected")
    return working, section


def chart_or_empty(frame: pd.DataFrame, column: str, title: str) -> None:
    values = numeric_series(frame, column)
    figure = histogram(frame, column, title) if not values.empty else empty_chart(title)
    st.plotly_chart(figure, width="stretch")


def render_overview(frame: pd.DataFrame) -> None:
    st.subheader("Executive Overview")
    summary = render_kpis(frame)
    operational = st.columns(4)
    operational[0].metric("Fastest delivery", fmt(summary["fastest_delivery_minutes"], " min"))
    operational[1].metric("Slowest delivery", fmt(summary["slowest_delivery_minutes"], " min"))
    operational[2].metric("Multiple-delivery assignments", f"{summary['total_multiple_delivery_assignments']:,}" if summary["total_multiple_delivery_assignments"] is not None else "Not available")
    operational[3].metric("Records with multiple deliveries", f"{summary['records_with_multiple_deliveries']:,}" if summary["records_with_multiple_deliveries"] is not None else "Not available")
    if summary["revenue"] is None:
        st.caption("Revenue and average order value are unavailable because this dataset contains no order-value field.")
    left, right = st.columns(2)
    with left:
        chart_or_empty(frame, TIME, "Delivery time distribution")
    with right:
        if "City" in frame.columns:
            table = grouped_mean(frame, "City")
            st.plotly_chart(bar_chart(table, "Average (min)", "City", "Average delivery time by city", horizontal=True), width="stretch")
        else:
            st.info("City is not available in this dataset.")
    left, right = st.columns(2)
    with left:
        if "Type_of_vehicle" in frame.columns:
            table = grouped_mean(frame, "Type_of_vehicle")
            st.plotly_chart(bar_chart(table, "Type_of_vehicle", "Average (min)", "Delivery performance by vehicle", color="Type_of_vehicle"), width="stretch")
        else:
            st.info("Vehicle type is not available.")
    with right:
        if "Type_of_order" in frame.columns:
            counts = frame["Type_of_order"].dropna().value_counts().rename_axis("Order type").reset_index(name="Records")
            figure = px.pie(counts, names="Order type", values="Records", hole=.58, title="Order type mix", color_discrete_sequence=PALETTE["sequence"])
            st.plotly_chart(style_chart(figure), width="stretch")
        else:
            st.info("Order type is not available.")
    if "delivery_speed" in frame.columns:
        counts = frame["delivery_speed"].dropna().value_counts().rename_axis("Delivery speed").reset_index(name="Records")
        st.plotly_chart(bar_chart(counts, "Delivery speed", "Records", "Records by supplied delivery-speed category", color="Delivery speed"), width="stretch")
    if "Order_Date" in frame.columns and frame["Order_Date"].notna().any():
        grain = st.radio("Trend interval", ["Daily", "Monthly"], horizontal=True, key="overview_trend_grain")
        dated = frame.dropna(subset=["Order_Date"]).set_index("Order_Date")
        series = dated.resample("D" if grain == "Daily" else "MS").size().rename("Delivery records").reset_index()
        figure = px.area(series, x="Order_Date", y="Delivery records", title=f"{grain} delivery records", color_discrete_sequence=[PALETTE["forest"]])
        st.plotly_chart(style_chart(figure), width="stretch")
    st.markdown("### Data-derived highlights")
    for item in build_insights(frame):
        st.markdown(f'<div class="insight">{item}</div>', unsafe_allow_html=True)


def render_delivery_performance(frame: pd.DataFrame) -> None:
    st.subheader("Delivery Performance")
    times = numeric_series(frame, TIME)
    if times.empty:
        st.warning("No valid delivery duration values are available in this selection.")
        return
    metrics = st.columns(5)
    values = [("Average", times.mean()), ("Median", times.median()), ("Fastest", times.min()), ("Slowest", times.max()), ("90th percentile", times.quantile(.9))]
    for slot, (label, value) in zip(metrics, values):
        slot.metric(label, f"{value:,.1f} min")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(histogram(frame, TIME, "Delivery time distribution"), width="stretch")
    with right:
        if DISTANCE in frame.columns:
            paired = frame[[DISTANCE, TIME]].apply(pd.to_numeric, errors="coerce").dropna()
            st.plotly_chart(scatter_chart(paired, DISTANCE, TIME, "Delivery time vs. distance"), width="stretch")
            correlation = paired[DISTANCE].corr(paired[TIME]) if len(paired) > 1 else np.nan
            st.metric("Distance and time correlation", fmt(correlation, "", 3), help="Descriptive correlation; it does not establish cause.")
        else:
            st.info("Distance values are unavailable.")
    if "delivery_speed" in frame.columns:
        speed_data = frame[["delivery_speed", TIME]].copy()
        speed_data[TIME] = pd.to_numeric(speed_data[TIME], errors="coerce")
        speed_data = speed_data.dropna()
        figure = px.box(speed_data, x="delivery_speed", y=TIME, color="delivery_speed", title="Delivery time across supplied speed categories", color_discrete_sequence=PALETTE["sequence"], points="outliers")
        st.plotly_chart(style_chart(figure), width="stretch")
    if "multiple_deliveries" in frame.columns:
        table = grouped_mean(frame.assign(multiple_deliveries=frame["multiple_deliveries"].astype("string").fillna("Unknown")), "multiple_deliveries")
        st.plotly_chart(bar_chart(table, "multiple_deliveries", "Average (min)", "Delivery time by multiple-delivery count", color="multiple_deliveries"), width="stretch")
    if "City" in frame.columns:
        table = grouped_mean(frame, "City")
        st.plotly_chart(bar_chart(table, "Average (min)", "City", "Delivery time by city", horizontal=True), width="stretch")


def render_traffic_weather(frame: pd.DataFrame) -> None:
    st.subheader("Traffic & Weather Analysis")
    traffic, weather = "Road_traffic_density", "Weather_conditions"
    left, right = st.columns(2)
    for slot, column, title in ((left, traffic, "Average delivery time by traffic density"), (right, weather, "Average delivery time by weather")):
        with slot:
            if column in frame.columns:
                table = grouped_mean(frame, column)
                st.plotly_chart(bar_chart(table, "Average (min)", column, title, horizontal=True), width="stretch")
            else:
                st.info(f"`{column}` is not available in this dataset.")
    if traffic in frame.columns and weather in frame.columns and TIME in frame.columns:
        matrix = frame.pivot_table(index=weather, columns=traffic, values=TIME, aggfunc="mean", observed=False)
        if not matrix.empty:
            figure = px.imshow(matrix, text_auto=".1f", aspect="auto", color_continuous_scale=[[0, "#E8F1EB"], [.55, "#70A88A"], [1, "#D7943C"]], title="Average delivery minutes - weather x traffic", labels={"color": "Minutes"})
            st.plotly_chart(style_chart(figure, 430), width="stretch")
            st.caption("These are observational comparisons. Traffic and weather relationships do not prove causation.")
        combined = frame.groupby([weather, traffic], dropna=False)[TIME].agg(["mean", "count"]).reset_index().rename(columns={"mean": "Average minutes", "count": "Records"}).sort_values("Average minutes", ascending=False)
        st.dataframe(combined, width="stretch", hide_index=True)


def render_customer_order(frame: pd.DataFrame) -> None:
    st.subheader("Customer & Order Analysis")
    st.info("This CSV has no customer ID or customer feedback field. Rating data is delivery-person rating, not a customer rating.")
    left, right = st.columns(2)
    if RATING in frame.columns:
        ratings = numeric_series(frame, RATING)
        with left:
            if not ratings.empty:
                st.metric("Average delivery-person rating", f"{ratings.mean():.2f} / 5", f"{len(ratings):,} valid ratings")
                chart_or_empty(frame, RATING, "Delivery-person rating distribution")
        with right:
            if "Delivery_person_Age" in frame.columns:
                age_data = frame[["Delivery_person_Age", RATING]].apply(pd.to_numeric, errors="coerce").dropna()
                figure = px.scatter(age_data, x="Delivery_person_Age", y=RATING, title="Delivery-person age vs. rating", opacity=.6, color_discrete_sequence=[PALETTE["amber"]])
                st.plotly_chart(style_chart(figure), width="stretch")
    left, right = st.columns(2)
    with left:
        if "Type_of_order" in frame.columns:
            counts = frame["Type_of_order"].value_counts().rename_axis("Order type").reset_index(name="Records")
            st.plotly_chart(bar_chart(counts, "Order type", "Records", "Order type counts", color="Order type"), width="stretch")
    with right:
        if "multiple_deliveries" in frame.columns:
            counts = frame["multiple_deliveries"].value_counts(dropna=False).sort_index().rename_axis("Multiple deliveries").reset_index(name="Records")
            st.plotly_chart(bar_chart(counts, "Multiple deliveries", "Records", "Records by multiple-delivery count"), width="stretch")


def render_vehicle(frame: pd.DataFrame) -> None:
    st.subheader("Vehicle Analysis")
    column = "Type_of_vehicle"
    if column not in frame.columns:
        st.info("Vehicle type is not available in this dataset.")
        return
    present = sorted(frame[column].dropna().astype(str).unique())
    st.caption("Only vehicle categories present in the selected records are shown: " + ", ".join(present))
    if TIME in frame.columns:
        table = grouped_mean(frame, column)
        st.plotly_chart(bar_chart(table, "Average (min)", column, "Average delivery time by vehicle", horizontal=True), width="stretch")
    if DISTANCE in frame.columns:
        distance = frame.groupby(column, dropna=False)[DISTANCE].agg(["mean", "count"]).reset_index().rename(columns={"mean": "Average distance (km)", "count": "Records"})
        st.plotly_chart(bar_chart(distance, column, "Average distance (km)", "Average delivery distance by vehicle", color=column), width="stretch")
    if TIME in frame.columns and DISTANCE in frame.columns:
        speed_frame = frame[[column, TIME, DISTANCE]].apply(lambda values: values if values.name == column else pd.to_numeric(values, errors="coerce"))
        speed_frame = speed_frame.dropna()
        speed_frame = speed_frame[speed_frame[TIME] > 0]
        if not speed_frame.empty:
            speed_frame["Average speed (km/h)"] = speed_frame[DISTANCE] / (speed_frame[TIME] / 60)
            speed = speed_frame.groupby(column)["Average speed (km/h)"].mean().reset_index()
            st.plotly_chart(bar_chart(speed, column, "Average speed (km/h)", "Calculated average delivery speed by vehicle", color=column), width="stretch")


def render_data_explorer(frame: pd.DataFrame, metadata: dict[str, Any]) -> None:
    st.subheader("Interactive Data Explorer")
    st.caption(f"Filtered selection: {len(frame):,} records | {len(frame.columns)} columns")
    query = st.text_input("Search visible records", placeholder="Search across the filtered table", key="explorer_search")
    displayed = frame
    if query.strip():
        match = displayed.astype("string").apply(lambda column: column.str.contains(query, case=False, na=False, regex=False)).any(axis=1)
        displayed = displayed[match]
    st.caption(f"Search results: {len(displayed):,}")
    st.dataframe(displayed, width="stretch", hide_index=True, height=440)
    st.download_button("Download filtered CSV", data=displayed.to_csv(index=False).encode("utf-8"), file_name="food_delivery_filtered.csv", mime="text/csv", width="content")
    st.caption(f"Cleaning removed {metadata['duplicate_rows_removed']:,} exact duplicate rows; missing numeric values were not imputed.")


def render_assistant(frame: pd.DataFrame) -> None:
    st.subheader("Intelligent Food Delivery Data Assistant")
    st.caption("Local Pandas-powered question answering. No external model, API key, or network request is used.")
    prompts = ["What is the average delivery time?", "Which vehicle has the lowest average delivery time?", "What is the average delivery-person rating?", "How does traffic relate to delivery time?", "What are the main insights from this dataset?"]
    suggestion_columns = st.columns(len(prompts))
    for index, (slot, prompt) in enumerate(zip(suggestion_columns, prompts)):
        if slot.button(prompt, key=f"assistant_suggestion_{index}", width="stretch"):
            st.session_state["assistant_pending_question"] = prompt
    history: list[dict[str, str]] = st.session_state.setdefault("assistant_history", [])
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    prompt = st.chat_input("Ask about delivery time, vehicles, traffic, weather, ratings, distance, or order types", key="assistant_chat_input")
    prompt = prompt or st.session_state.pop("assistant_pending_question", None)
    if not prompt:
        return
    history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    result = answer_question(frame, prompt)
    with st.chat_message("assistant"):
        st.markdown(result["answer"])
        chart = result.get("chart")
        if chart:
            data = chart["data"]
            if chart["kind"] == "histogram":
                figure = px.histogram(data, x=chart["x"], nbins=25, title=chart["title"], color_discrete_sequence=[PALETTE["forest"]])
            else:
                figure = bar_chart(data, chart["x"], chart["y"], chart["title"], horizontal=chart.get("horizontal", False))
            st.plotly_chart(style_chart(figure), width="stretch")
    history.append({"role": "assistant", "content": result["answer"]})


def render_about(frame: pd.DataFrame, metadata: dict[str, Any]) -> None:
    st.subheader("About Dataset")
    st.markdown('<div class="notice"><strong>Synthetic sample data.</strong> These 1,000 records are generated sample data, not verified real-world deliveries or company performance. Use the dashboard to explore the sample only.</div>', unsafe_allow_html=True)
    left, right, third = st.columns(3)
    left.metric("Rows after cleaning", f"{len(frame):,}")
    right.metric("Fields", f"{len(frame.columns):,}")
    third.metric("Exact duplicates removed", f"{metadata['duplicate_rows_removed']:,}")
    if "Order_Date" in frame.columns and frame["Order_Date"].notna().any():
        st.write(f"Date coverage: {frame['Order_Date'].min():%d %b %Y} to {frame['Order_Date'].max():%d %b %Y}")
    st.markdown("#### Data quality")
    quality = pd.DataFrame({"Column": frame.columns, "Data type": frame.dtypes.astype(str).values, "Missing values": frame.isna().sum().values, "Missing %": (frame.isna().mean().values * 100).round(2)})
    st.dataframe(quality, width="stretch", hide_index=True)
    invalid = {column: count for column, count in metadata["invalid_values"].items() if count}
    if invalid:
        st.warning("Unparseable values were converted to missing and retained for transparent filtering: " + ", ".join(f"{column}: {count}" for column, count in invalid.items()))
    st.markdown("#### Source fields")
    st.write(", ".join(map(str, frame.columns)))
    st.caption("No customer IDs, customer satisfaction scores, payment methods, menu item identifiers, or revenue values are present in this sample. Those metrics are intentionally not fabricated.")


def main() -> None:
    if not DATA_PATH.is_file():
        st.error(f"Bundled dataset is missing: `{DATA_PATH}`. Restore `data/food_delivery_dataset_sample.csv` or provide a CSV upload in the sidebar.")
        st.stop()
    try:
        base_data, base_metadata = load_dataset(str(DATA_PATH))
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not load the bundled CSV: {error}")
        st.stop()

    with st.sidebar:
        st.markdown("## Dataset")
        uploaded = st.file_uploader("Optionally use another CSV/XLSX", type=["csv", "xlsx", "xls"], help="The bundled sample loads automatically. An upload overrides it for this session only.")
        if uploaded is not None:
            try:
                base_data, base_metadata = load_uploaded_dataset(uploaded.getvalue(), uploaded.name)
            except (OSError, ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
                st.error(f"Could not load the uploaded dataset: {error}")
                st.stop()
        validation_errors = validate_dataset(base_data)
        if validation_errors:
            st.error("Selected dataset is missing fields needed for core analyses:\n\n" + "\n".join(validation_errors))
            st.stop()
        st.caption(f"Source: {base_metadata['source_path']}")

    if base_metadata["synthetic_sample"]:
        st.markdown('<div class="notice"><strong>Synthetic sample dataset.</strong> All displayed results describe this sample only, not verified company or real-world delivery performance.</div>', unsafe_allow_html=True)
    filtered, section = render_sidebar(base_data)
    if filtered.empty:
        st.warning("No records match the selected filters. Use Reset filters to restore the full dataset.")
        st.stop()
    st.caption(f"Showing {len(filtered):,} of {len(base_data):,} cleaned records")

    if section == "Executive Overview":
        render_overview(filtered)
    elif section == "Delivery Performance":
        render_delivery_performance(filtered)
    elif section == "Traffic & Weather Analysis":
        render_traffic_weather(filtered)
    elif section == "Customer & Order Analysis":
        render_customer_order(filtered)
    elif section == "Vehicle Analysis":
        render_vehicle(filtered)
    elif section == "Interactive Data Explorer":
        render_data_explorer(filtered, base_metadata)
    elif section == "Intelligent Food Delivery Assistant":
        render_assistant(filtered)
    elif section == "About Dataset":
        render_about(base_data, base_metadata)


if __name__ == "__main__":
    main()

