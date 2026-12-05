from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="Food Delivery Performance",
    page_icon="🍔",
    layout="wide",
)

TIME_COLUMN = "Time_taken (min)"
DISTANCE_COLUMN = "distance_km"
NUMERIC_COLUMNS = [
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "multiple_deliveries",
    TIME_COLUMN,
    DISTANCE_COLUMN,
]
CATEGORICAL_COLUMNS = [
    "Road_traffic_density",
    "Weather_conditions",
    "Type_of_order",
    "Type_of_vehicle",
    "Festival",
    "City",
    "delivery_speed",
]


def load_and_clean_data(source: object) -> tuple[pd.DataFrame, int]:
    """Load a CSV and apply the cleaning steps used in the analysis notebook."""
    data = pd.read_csv(source)
    duplicate_count = int(data.duplicated().sum())
    data = data.dropna(how="all").copy()

    if "Order_Date" in data.columns:
        data["Order_Date"] = pd.to_datetime(data["Order_Date"], errors="coerce")

    for column in NUMERIC_COLUMNS:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
            median = data[column].median()
            if pd.notna(median):
                data[column] = data[column].fillna(median)

    for column in CATEGORICAL_COLUMNS:
        if column in data.columns:
            values = data[column].astype("string").str.strip()
            values = values.replace(
                {"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "null": pd.NA, "None": pd.NA}
            )
            data[column] = values.fillna("Unknown")

    return data, duplicate_count


def format_metric(value: object, suffix: str = "", decimals: int = 2) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:,.{decimals}f}{suffix}"


def render_dashboard(data: pd.DataFrame, duplicate_count: int) -> None:
    required = [TIME_COLUMN, DISTANCE_COLUMN]
    missing = [column for column in required if column not in data.columns]
    if missing:
        st.error(
            "The uploaded CSV is missing required column(s): "
            + ", ".join(f"`{column}`" for column in missing)
        )
        st.caption("Please upload a food-delivery CSV containing delivery time and distance.")
        return

    data = data.copy()
    data[TIME_COLUMN] = pd.to_numeric(data[TIME_COLUMN], errors="coerce")
    data[DISTANCE_COLUMN] = pd.to_numeric(data[DISTANCE_COLUMN], errors="coerce")
    valid_time = data[TIME_COLUMN].where(data[TIME_COLUMN] > 0)
    data["delivery_speed_kmh"] = data[DISTANCE_COLUMN] / (valid_time / 60)

    st.title("Food Delivery Performance Dashboard")
    st.write("Explore delivery times, distances, traffic patterns, and operational insights.")

    total_deliveries = len(data)
    avg_time = data[TIME_COLUMN].mean()
    avg_distance = data[DISTANCE_COLUMN].mean()
    avg_speed = data["delivery_speed_kmh"].replace([np.inf, -np.inf], np.nan).mean()
    avg_rating = (
        pd.to_numeric(data["Delivery_person_Ratings"], errors="coerce").mean()
        if "Delivery_person_Ratings" in data.columns
        else np.nan
    )

    first_row = st.columns(4)
    first_row[0].metric("Total deliveries", f"{total_deliveries:,}")
    first_row[1].metric("Average delivery time", format_metric(avg_time, " min"))
    first_row[2].metric("Average distance", format_metric(avg_distance, " km"))
    first_row[3].metric("Average speed", format_metric(avg_speed, " km/h"))

    if "Delivery_person_Ratings" in data.columns:
        st.metric("Average rider rating", format_metric(avg_rating, " / 5"))

    st.divider()
    left, right = st.columns(2)

    if "Road_traffic_density" in data.columns:
        traffic = (
            data.groupby("Road_traffic_density", dropna=False)[TIME_COLUMN]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
        )
        with left:
            st.subheader("Average delivery time by traffic")
            figure = px.bar(
                traffic,
                x="Road_traffic_density",
                y=TIME_COLUMN,
                color="Road_traffic_density",
                labels={
                    "Road_traffic_density": "Road traffic density",
                    TIME_COLUMN: "Average time (min)",
                },
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            figure.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Minutes")
            st.plotly_chart(figure, width="stretch")
    else:
        with left:
            st.info("Traffic chart unavailable: `Road_traffic_density` column not found.")

    with right:
        st.subheader("Distance versus delivery time")
        plot_data = data[[DISTANCE_COLUMN, TIME_COLUMN]].dropna()
        if plot_data.empty:
            st.info("Distance chart unavailable: there are no complete distance/time rows.")
        else:
            if len(plot_data) > 2000:
                plot_data = plot_data.sample(n=2000, random_state=42)
            figure = px.scatter(
                plot_data,
                x=DISTANCE_COLUMN,
                y=TIME_COLUMN,
                labels={
                    DISTANCE_COLUMN: "Distance (km)",
                    TIME_COLUMN: "Delivery time (min)",
                },
                opacity=0.65,
            )
            if len(plot_data) > 1 and plot_data[DISTANCE_COLUMN].nunique() > 1:
                slope, intercept = np.polyfit(
                    plot_data[DISTANCE_COLUMN], plot_data[TIME_COLUMN], deg=1
                )
                x_range = np.array(
                    [plot_data[DISTANCE_COLUMN].min(), plot_data[DISTANCE_COLUMN].max()]
                )
                figure.add_trace(
                    go.Scatter(
                        x=x_range,
                        y=slope * x_range + intercept,
                        mode="lines",
                        name="Trendline",
                        line={"color": "darkred"},
                    )
                )
            st.plotly_chart(figure, width="stretch")

    if {"Weather_conditions", "Road_traffic_density"}.issubset(data.columns):
        st.subheader("Weather and traffic combinations")
        combined = (
            data.groupby(
                ["Weather_conditions", "Road_traffic_density"], dropna=False
            )[TIME_COLUMN]
            .mean()
            .sort_values(ascending=False)
            .head(5)
            .reset_index()
        )
        combined = combined.rename(columns={TIME_COLUMN: "Average time (min)"})
        st.dataframe(combined, width="stretch", hide_index=True)

    st.subheader("Business insights")
    if "Road_traffic_density" in data.columns:
        traffic = data.groupby("Road_traffic_density")[TIME_COLUMN].mean().dropna()
        if not traffic.empty:
            st.write(
                f"- **Traffic:** deliveries in **{traffic.idxmax()}** traffic take "
                f"the longest on average ({traffic.max():.1f} minutes)."
            )

    correlation_data = data[[DISTANCE_COLUMN, TIME_COLUMN]].dropna()
    correlation = correlation_data[DISTANCE_COLUMN].corr(correlation_data[TIME_COLUMN])
    if pd.notna(correlation):
        st.write(
            f"- **Distance and time:** their Pearson correlation is **{correlation:.2f}**. "
            "Use the scatter plot to inspect the relationship and its variation."
        )

    with st.expander("Dataset quality and preview"):
        st.write(
            f"Rows: {len(data):,} · Columns: {data.shape[1]:,} · "
            f"Duplicate rows in uploaded data: {duplicate_count:,}"
        )
        summary = pd.DataFrame(
            {
                "Data type": data.dtypes.astype(str),
                "Missing values": data.isna().sum(),
                "Missing (%)": (data.isna().mean() * 100).round(2),
            }
        )
        st.dataframe(summary, width="stretch")
        st.dataframe(data.head(20), width="stretch", hide_index=True)


st.sidebar.header("Upload dataset")
uploaded_file = st.sidebar.file_uploader("Choose a food-delivery CSV file", type=["csv"])

local_csv = Path(__file__).with_name("food_delivery_dataset.csv")
if uploaded_file is not None:
    source = uploaded_file
    source_label = uploaded_file.name
elif local_csv.exists():
    source = local_csv
    source_label = local_csv.name
else:
    source = None
    source_label = ""

if source is None:
    st.title("Food Delivery Performance Dashboard")
    st.info("Upload `food_delivery_dataset.csv` from the sidebar to explore the dashboard.")
else:
    try:
        cleaned_data, duplicates = load_and_clean_data(source)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not read `{source_label}`: {error}")
    else:
        render_dashboard(cleaned_data, duplicates)
