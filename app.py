import hashlib
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError


PROJECT_DIR = Path(__file__).resolve().parent
for dotenv_path in (PROJECT_DIR / ".env", PROJECT_DIR.parent / ".env" / ".env"):
    if dotenv_path.is_file():
        load_dotenv(dotenv_path=dotenv_path, override=False)

st.set_page_config(
    page_title="Food Delivery Intelligence",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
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


st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(20, 184, 166, .13), transparent 34%),
            linear-gradient(145deg, #08111f 0%, #0c1728 52%, #101b2c 100%);
        color: #e7eef8;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1524 0%, #101b2c 100%);
        border-right: 1px solid rgba(148, 163, 184, .13);
    }
    [data-testid="stMetric"] {
        background: rgba(17, 30, 48, .82);
        border: 1px solid rgba(148, 163, 184, .16);
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 12px 30px rgba(0, 0, 0, .14);
    }
    [data-testid="stMetricLabel"] p {
        color: #9fb0c6;
        font-size: .82rem;
        letter-spacing: .04em;
    }
    [data-testid="stMetricValue"] {
        color: #f3f7fc;
        font-weight: 700;
    }
    h1, h2, h3 { letter-spacing: -.025em; }
    .hero-kicker {
        color: #52d6c3;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .35rem;
    }
    .hero-copy {
        color: #a9b8cb;
        font-size: 1.02rem;
        margin-top: -.5rem;
        margin-bottom: 1.4rem;
    }
    .stChatMessage {
        background: rgba(17, 30, 48, .74);
        border: 1px solid rgba(148, 163, 184, .14);
        border-radius: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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


def format_metric(value: object, suffix: str = "", decimals: int = 1) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:,.{decimals}f}{suffix}"


def get_openai_api_key() -> str | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("OPENAI_API_KEY")
        except StreamlitSecretNotFoundError:
            return None
    if not isinstance(api_key, str) or not api_key.strip():
        return None
    api_key = api_key.strip()
    if any(ord(character) < 33 or ord(character) > 126 for character in api_key):
        return None
    return api_key


def get_openai_model() -> str:
    model = os.getenv("OPENAI_MODEL")
    if not model:
        try:
            model = st.secrets.get("OPENAI_MODEL")
        except StreamlitSecretNotFoundError:
            model = None
    if isinstance(model, str) and model.strip():
        return model.strip()
    return "gpt-4o-mini"


def get_dataset_id(data: pd.DataFrame) -> str:
    row_hashes = pd.util.hash_pandas_object(data, index=True).values.tobytes()
    column_names = "|".join(map(str, data.columns)).encode("utf-8")
    return hashlib.sha256(column_names + row_hashes).hexdigest()[:16]


def apply_filters(data: pd.DataFrame, dataset_id: str) -> pd.DataFrame:
    filtered = data.copy()
    st.sidebar.subheader("Interactive filters")

    if "Order_Date" in filtered.columns:
        dates = filtered["Order_Date"].dropna()
        if not dates.empty:
            minimum_date = dates.min().date()
            maximum_date = dates.max().date()
            selected_dates = st.sidebar.date_input(
                "Order date range",
                value=(minimum_date, maximum_date),
                min_value=minimum_date,
                max_value=maximum_date,
                key=f"date-filter-{dataset_id}",
            )
            if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
                start_date, end_date = selected_dates
                filtered = filtered.loc[
                    filtered["Order_Date"].dt.date.between(start_date, end_date)
                ]

    filter_columns = {
        "Road_traffic_density": "Traffic",
        "Weather_conditions": "Weather",
        "City": "City",
        "Type_of_order": "Order type",
        "Type_of_vehicle": "Vehicle",
    }
    for column, label in filter_columns.items():
        if column not in filtered.columns:
            continue
        options = sorted(filtered[column].dropna().astype(str).unique().tolist())
        selected = st.sidebar.multiselect(
            label,
            options=options,
            default=options,
            key=f"filter-{column}-{dataset_id}",
        )
        filtered = filtered.loc[filtered[column].astype(str).isin(selected)]

    if TIME_COLUMN in filtered.columns:
        times = pd.to_numeric(filtered[TIME_COLUMN], errors="coerce").dropna()
        if not times.empty and times.min() < times.max():
            lower = int(np.floor(times.min()))
            upper = int(np.ceil(times.max()))
            selected_time = st.sidebar.slider(
                "Delivery time (minutes)",
                min_value=lower,
                max_value=upper,
                value=(lower, upper),
                key=f"time-filter-{dataset_id}",
            )
            filtered = filtered.loc[
                filtered[TIME_COLUMN].between(selected_time[0], selected_time[1])
            ]

    return filtered


def configure_figure(figure: go.Figure) -> go.Figure:
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#d9e4f2"},
        margin={"l": 18, "r": 18, "t": 38, "b": 18},
        legend={"bgcolor": "rgba(0,0,0,0)"},
    )
    return figure


def build_dataset_context(data: pd.DataFrame, duplicate_count: int) -> str:
    row_count, column_count = data.shape
    missing_columns = data.isna().sum()
    missing_columns = missing_columns[missing_columns > 0].sort_values(ascending=False)
    lines = [
        f"Current filtered dataset: {row_count} rows, {column_count} columns.",
        f"Duplicate rows in original uploaded data: {duplicate_count}.",
        "Columns: " + ", ".join(map(str, data.columns[:60])) + ".",
    ]
    if not missing_columns.empty:
        missing_summary = ", ".join(
            f"{column}: {int(count)}" for column, count in missing_columns.head(12).items()
        )
        lines.append("Remaining missing values: " + missing_summary + ".")

    numeric_columns = [
        column
        for column in [
            "Delivery_person_Age",
            "Delivery_person_Ratings",
            "multiple_deliveries",
            DISTANCE_COLUMN,
            TIME_COLUMN,
        ]
        if column in data.columns
    ]
    if numeric_columns:
        stats = data[numeric_columns].describe().round(2).to_string()
        lines.append("Numeric aggregate statistics (not individual rows):\n" + stats)

    for column in ["Road_traffic_density", "Weather_conditions", "City"]:
        if column in data.columns and TIME_COLUMN in data.columns:
            grouped = (
                data.groupby(column, dropna=False)[TIME_COLUMN]
                .agg(["mean", "count"])
                .sort_values("mean", ascending=False)
                .head(8)
                .round(2)
            )
            lines.append(f"Average delivery time by {column}:\n{grouped.to_string()}")

    if {DISTANCE_COLUMN, TIME_COLUMN}.issubset(data.columns):
        correlation = data[DISTANCE_COLUMN].corr(data[TIME_COLUMN])
        if pd.notna(correlation):
            lines.append(f"Distance/time Pearson correlation: {correlation:.3f}.")
    return "\n\n".join(lines)


def request_ai_answer(question: str, history: list[dict[str, str]], context: str) -> str:
    api_key = get_openai_api_key()
    if not api_key:
        raise ValueError(
            "OpenAI API key is missing or malformed. Configure OPENAI_API_KEY in "
            "the environment, project .env file, or Streamlit Secrets."
        )

    system_message = (
        "You are a clear, practical food-delivery operations analyst. Answer in the "
        "language used by the user. Ground dataset claims only in the aggregate context "
        "below; never invent metrics or claim correlation proves causation. If the "
        "dataset cannot answer something, say what information is missing. Explain "
        "insights, trade-offs, and practical next steps in an understandable way. "
        "Only aggregate statistics are provided, never raw customer or rider rows.\n\n"
        "DATASET CONTEXT:\n"
        f"{context}"
    )
    body = json.dumps(
        {
            "model": get_openai_model(),
            "messages": [
                {"role": "system", "content": system_message},
                *history[-10:],
                {"role": "user", "content": question},
            ],
            "max_tokens": 700,
            "temperature": 0.25,
        }
    ).encode("utf-8")
    api_request = Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(api_request, timeout=60) as response:
            response_data = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise RuntimeError(
            f"OpenAI returned HTTP {error.code}. Check the API key, model access, and billing."
        ) from error
    except URLError as error:
        raise RuntimeError(f"Could not connect to OpenAI: {error.reason}") from error
    except TimeoutError as error:
        raise RuntimeError("The OpenAI request timed out. Please try again.") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("OpenAI returned an unreadable response.") from error

    choices = response_data.get("choices") if isinstance(response_data, dict) else None
    answer = choices[0].get("message", {}).get("content") if choices else None
    if not answer or not isinstance(answer, str):
        raise RuntimeError("OpenAI response did not contain a text answer.")
    return answer


def render_overview(data: pd.DataFrame, duplicate_count: int) -> None:
    if TIME_COLUMN not in data.columns or DISTANCE_COLUMN not in data.columns:
        st.error(
            f"The CSV must include `{TIME_COLUMN}` and `{DISTANCE_COLUMN}` columns "
            "to render delivery performance analytics."
        )
        return

    chart_data = data.copy()
    chart_data[TIME_COLUMN] = pd.to_numeric(chart_data[TIME_COLUMN], errors="coerce")
    chart_data[DISTANCE_COLUMN] = pd.to_numeric(
        chart_data[DISTANCE_COLUMN], errors="coerce"
    )
    valid_time = chart_data[TIME_COLUMN].where(chart_data[TIME_COLUMN] > 0)
    chart_data["delivery_speed_kmh"] = chart_data[DISTANCE_COLUMN] / (valid_time / 60)

    avg_rating = (
        pd.to_numeric(chart_data["Delivery_person_Ratings"], errors="coerce").mean()
        if "Delivery_person_Ratings" in chart_data.columns
        else np.nan
    )
    avg_speed = chart_data["delivery_speed_kmh"].replace([np.inf, -np.inf], np.nan).mean()
    metrics = st.columns(4)
    metrics[0].metric("Deliveries", f"{len(chart_data):,}")
    metrics[1].metric(
        "Avg. delivery time", format_metric(chart_data[TIME_COLUMN].mean(), " min")
    )
    metrics[2].metric(
        "Avg. delivery distance", format_metric(chart_data[DISTANCE_COLUMN].mean(), " km")
    )
    metrics[3].metric("Avg. delivery speed", format_metric(avg_speed, " km/h"))

    secondary_metrics = []
    if "Delivery_person_Ratings" in chart_data.columns:
        secondary_metrics.append(("Avg. rider rating", format_metric(avg_rating, " / 5")))
    if "Delivery_person_Age" in chart_data.columns:
        avg_age = pd.to_numeric(chart_data["Delivery_person_Age"], errors="coerce").mean()
        secondary_metrics.append(("Avg. rider age", format_metric(avg_age, " yrs")))
    delivery_times = chart_data[TIME_COLUMN].dropna()
    if not delivery_times.empty:
        secondary_metrics.extend(
            [
                ("Fastest delivery", format_metric(delivery_times.min(), " min")),
                ("Longest delivery", format_metric(delivery_times.max(), " min")),
            ]
        )
    if secondary_metrics:
        secondary_columns = st.columns(min(len(secondary_metrics), 4))
        for index, (label, value) in enumerate(secondary_metrics):
            secondary_columns[index % len(secondary_columns)].metric(label, value)

    st.markdown("#### Performance patterns")
    left, right = st.columns(2)
    with left:
        st.markdown("##### Delivery time by traffic")
        if "Road_traffic_density" in chart_data.columns:
            traffic = (
                chart_data.groupby("Road_traffic_density", dropna=False)[TIME_COLUMN]
                .mean()
                .sort_values(ascending=False)
                .reset_index()
            )
            figure = px.bar(
                traffic,
                x="Road_traffic_density",
                y=TIME_COLUMN,
                color="Road_traffic_density",
                color_discrete_sequence=px.colors.qualitative.Safe,
                labels={
                    "Road_traffic_density": "Traffic density",
                    TIME_COLUMN: "Average time (min)",
                },
            )
            figure.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Minutes")
            st.plotly_chart(configure_figure(figure), width="stretch")
        else:
            st.info("Add a `Road_traffic_density` column to see this chart.")

    with right:
        st.markdown("##### Distance and delivery time")
        scatter_data = chart_data[[DISTANCE_COLUMN, TIME_COLUMN]].dropna()
        if scatter_data.empty:
            st.info("No complete distance/time rows are available for this chart.")
        else:
            if len(scatter_data) > 2500:
                scatter_data = scatter_data.sample(n=2500, random_state=42)
            figure = px.scatter(
                scatter_data,
                x=DISTANCE_COLUMN,
                y=TIME_COLUMN,
                opacity=0.68,
                labels={
                    DISTANCE_COLUMN: "Distance (km)",
                    TIME_COLUMN: "Delivery time (min)",
                },
                color_discrete_sequence=["#42d6c4"],
            )
            if len(scatter_data) > 1 and scatter_data[DISTANCE_COLUMN].nunique() > 1:
                slope, intercept = np.polyfit(
                    scatter_data[DISTANCE_COLUMN], scatter_data[TIME_COLUMN], deg=1
                )
                x_range = np.array(
                    [scatter_data[DISTANCE_COLUMN].min(), scatter_data[DISTANCE_COLUMN].max()]
                )
                figure.add_trace(
                    go.Scatter(
                        x=x_range,
                        y=slope * x_range + intercept,
                        mode="lines",
                        name="Trend",
                        line={"color": "#ffb86b", "width": 3},
                    )
                )
            st.plotly_chart(configure_figure(figure), width="stretch")

    lower_left, lower_right = st.columns(2)
    with lower_left:
        st.markdown("##### Delivery time distribution")
        time_data = chart_data[TIME_COLUMN].dropna()
        if time_data.empty:
            st.info("No delivery-time values are available.")
        else:
            figure = px.histogram(
                time_data,
                x=TIME_COLUMN,
                nbins=24,
                labels={TIME_COLUMN: "Delivery time (min)"},
                color_discrete_sequence=["#8b9cff"],
            )
            figure.update_layout(xaxis_title="Minutes", yaxis_title="Deliveries")
            st.plotly_chart(configure_figure(figure), width="stretch")

    with lower_right:
        st.markdown("##### Weather and traffic")
        pair_columns = {"Weather_conditions", "Road_traffic_density"}
        if pair_columns.issubset(chart_data.columns):
            combined = (
                chart_data.groupby(
                    ["Weather_conditions", "Road_traffic_density"], dropna=False
                )[TIME_COLUMN]
                .mean()
                .sort_values(ascending=False)
                .head(8)
                .reset_index()
                .rename(columns={TIME_COLUMN: "Avg. time (min)"})
            )
            figure = px.bar(
                combined,
                x="Avg. time (min)",
                y="Weather_conditions",
                color="Road_traffic_density",
                orientation="h",
                barmode="group",
                labels={
                    "Weather_conditions": "Weather",
                    "Road_traffic_density": "Traffic",
                },
                color_discrete_sequence=["#48c9b0", "#5686e8", "#f0a35e"],
            )
            figure.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(configure_figure(figure), width="stretch")
        else:
            st.info("Add weather and traffic columns to compare combined conditions.")

    st.markdown("##### Delivery time by distance band")
    distance_data = chart_data[[DISTANCE_COLUMN, TIME_COLUMN]].dropna().copy()
    distance_data = distance_data.loc[distance_data[DISTANCE_COLUMN] >= 0]
    if distance_data.empty:
        st.info("No non-negative distances are available for distance-band analysis.")
    else:
        distance_labels = ["0-5 km", "5-10 km", "10-15 km", "15-20 km", "20-25 km", "25-30 km", ">30 km"]
        distance_data["Distance band"] = pd.cut(
            distance_data[DISTANCE_COLUMN],
            bins=[-np.inf, 5, 10, 15, 20, 25, 30, np.inf],
            labels=distance_labels,
            include_lowest=True,
        )
        distance_summary = (
            distance_data.groupby("Distance band", observed=False)[TIME_COLUMN]
            .mean()
            .dropna()
            .rename("Average time (min)")
            .reset_index()
        )
        if distance_summary.empty:
            st.info("No delivery-time values could be grouped into distance bands.")
        else:
            figure = px.bar(
                distance_summary,
                x="Distance band",
                y="Average time (min)",
                color_discrete_sequence=["#42d6c4"],
            )
            st.plotly_chart(configure_figure(figure), width="stretch")

    st.markdown("#### Quick business readout")
    insight_columns = st.columns(4)
    if "Road_traffic_density" in chart_data.columns:
        traffic = chart_data.groupby("Road_traffic_density")[TIME_COLUMN].mean().dropna()
        if not traffic.empty:
            insight_columns[0].markdown(
                f"**Longest average delay**  \n{traffic.idxmax()} traffic · "
                f"{traffic.max():.1f} min"
            )
    if {"Weather_conditions", "Road_traffic_density"}.issubset(chart_data.columns):
        combined = (
            chart_data.groupby(
                ["Weather_conditions", "Road_traffic_density"], dropna=False
            )[TIME_COLUMN]
            .mean()
            .dropna()
            .sort_values(ascending=False)
        )
        if not combined.empty:
            weather, traffic_level = combined.index[0]
            mean_time = combined.iloc[0]
            insight_columns[1].markdown(
                f"**Slowest combined conditions**  \n{weather} + {traffic_level} · "
                f"{mean_time:.1f} min"
            )
    correlation = chart_data[DISTANCE_COLUMN].corr(chart_data[TIME_COLUMN])
    if pd.notna(correlation):
        insight_columns[2].markdown(
            f"**Distance/time correlation**  \n{correlation:.2f} · "
            f"{len(chart_data):,} filtered deliveries"
        )
    insight_columns[3].markdown(
        f"**Data quality**  \n{duplicate_count:,} duplicate rows in source"
    )


def render_ai_chat(data: pd.DataFrame, duplicate_count: int, dataset_id: str) -> None:
    st.subheader("Ask your food-delivery data")
    st.caption(
        "Ask about delays, traffic, distance, weather, or operational actions. "
        "Only aggregate statistics are sent to OpenAI; individual dataset rows are not."
    )

    api_key_available = bool(get_openai_api_key())
    if not api_key_available:
        st.warning(
            "OpenAI is not configured. Set `OPENAI_API_KEY` in your environment, "
            "project `.env`, or Streamlit Cloud Secrets to enable the AI analyst."
        )

    history_key = f"food-delivery-chat-{dataset_id}"
    if history_key not in st.session_state:
        st.session_state[history_key] = []
    history = st.session_state[history_key]

    if not history:
        with st.chat_message("assistant"):
            st.markdown(
                "I can explain the current filtered dataset, highlight patterns, and "
                "suggest practical next steps. What would you like to understand?"
            )
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt_columns = st.columns(3)
    suggestions = [
        "What is driving the longest delivery times?",
        "How strongly does distance relate to delivery time?",
        "Suggest three practical ways to reduce delays.",
    ]
    selected_suggestion = None
    for index, (column, suggestion) in enumerate(zip(prompt_columns, suggestions)):
        if column.button(
            suggestion,
            key=f"suggestion-{dataset_id}-{index}",
            width="stretch",
        ):
            selected_suggestion = suggestion

    typed_question = st.chat_input(
        "Ask a question about this food-delivery data",
        disabled=not api_key_available,
    )
    question = typed_question or selected_suggestion
    if not question:
        return
    if not api_key_available:
        st.error("AI chat needs an OpenAI API key configured in `.env`.")
        return

    history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Analyzing the filtered delivery data..."):
            try:
                answer = request_ai_answer(
                    question,
                    history[:-1],
                    build_dataset_context(data, duplicate_count),
                )
            except ValueError as error:
                st.error(str(error))
                return
            except RuntimeError as error:
                st.error(f"OpenAI request failed: {error}")
                return
        st.markdown(answer)
    history.append({"role": "assistant", "content": answer})


def render_data_explorer(data: pd.DataFrame, duplicate_count: int) -> None:
    st.subheader("Dataset explorer")
    st.caption("Inspect the cleaned, currently filtered data and export it for further analysis.")
    summary = pd.DataFrame(
        {
            "Data type": data.dtypes.astype(str),
            "Missing values": data.isna().sum(),
            "Missing (%)": (data.isna().mean() * 100).round(2),
            "Unique values": data.nunique(dropna=True),
        }
    )
    st.info(
        f"{len(data):,} filtered rows · {data.shape[1]:,} columns · "
        f"{duplicate_count:,} duplicate rows found in the uploaded source."
    )
    st.markdown("##### Column profile")
    st.dataframe(summary, width="stretch")
    st.markdown("##### Cleaned data preview")
    st.dataframe(data.head(100), width="stretch", hide_index=True)
    st.download_button(
        "Download cleaned filtered CSV",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="food_delivery_cleaned.csv",
        mime="text/csv",
        type="primary",
    )


st.sidebar.markdown("## FOOD / DELIVERY")
st.sidebar.caption("Operations intelligence workspace")
st.sidebar.markdown("---")
uploaded_file = st.sidebar.file_uploader(
    "Upload delivery dataset",
    type=["csv"],
    help="CSV needs `Time_taken (min)` and `distance_km` columns for the main analytics.",
)

local_csv = PROJECT_DIR / "food_delivery_dataset.csv"
if uploaded_file is not None:
    source = uploaded_file
    source_label = uploaded_file.name
elif local_csv.exists():
    source = local_csv
    source_label = local_csv.name
else:
    source = None
    source_label = ""

st.markdown('<div class="hero-kicker">Operations intelligence</div>', unsafe_allow_html=True)
st.title("Food Delivery Performance")
st.markdown(
    '<div class="hero-copy">A live view of delivery speed, service reliability, '
    "and the conditions behind every delay.</div>",
    unsafe_allow_html=True,
)

if source is None:
    st.info(
        "Upload your food-delivery CSV from the sidebar to unlock the dashboard, "
        "interactive filters, data explorer, and AI analyst."
    )
else:
    try:
        cleaned_data, duplicate_count = load_and_clean_data(source)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        st.error(f"Could not read `{source_label}`: {error}")
    else:
        if TIME_COLUMN not in cleaned_data.columns or DISTANCE_COLUMN not in cleaned_data.columns:
            render_overview(cleaned_data, duplicate_count)
        else:
            dataset_id = get_dataset_id(cleaned_data)
            filtered_data = apply_filters(cleaned_data, dataset_id)
            st.sidebar.caption(f"Showing {len(filtered_data):,} of {len(cleaned_data):,} rows")
            filtered_id = get_dataset_id(filtered_data)
            overview_tab, analyst_tab, explorer_tab = st.tabs(
                ["Overview", "AI analyst", "Data explorer"]
            )
            with overview_tab:
                render_overview(filtered_data, duplicate_count)
            with analyst_tab:
                render_ai_chat(filtered_data, duplicate_count, filtered_id)
            with explorer_tab:
                render_data_explorer(filtered_data, duplicate_count)
