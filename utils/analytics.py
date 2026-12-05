"""Reusable Pandas metrics and data-derived insight calculations."""

from typing import Any

import numpy as np
import pandas as pd

TIME = "Time_taken (min)"
DISTANCE = "distance_km"
RATING = "Delivery_person_Ratings"


def numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce").dropna()


def kpi_summary(frame: pd.DataFrame) -> dict[str, Any]:
    durations = numeric_series(frame, TIME)
    distances = numeric_series(frame, DISTANCE)
    ratings = numeric_series(frame, RATING)
    multiple = numeric_series(frame, "multiple_deliveries")
    fast_share = None
    if "delivery_speed" in frame.columns:
        speed = frame["delivery_speed"].astype("string").str.strip().str.casefold()
        valid_speed = speed.dropna()
        if not valid_speed.empty:
            fast_share = float(valid_speed.eq("fast").mean() * 100)
    speed_kmh = np.nan
    if TIME in frame.columns and DISTANCE in frame.columns:
        pair = pd.DataFrame({TIME: pd.to_numeric(frame[TIME], errors="coerce"), DISTANCE: pd.to_numeric(frame[DISTANCE], errors="coerce")}).dropna()
        pair = pair[pair[TIME] > 0]
        if not pair.empty:
            speed_kmh = float((pair[DISTANCE] / (pair[TIME] / 60)).mean())
    return {
        "records": int(len(frame)),
        "average_delivery_minutes": float(durations.mean()) if not durations.empty else np.nan,
        "median_delivery_minutes": float(durations.median()) if not durations.empty else np.nan,
        "fastest_delivery_minutes": float(durations.min()) if not durations.empty else np.nan,
        "slowest_delivery_minutes": float(durations.max()) if not durations.empty else np.nan,
        "p90_delivery_minutes": float(durations.quantile(.9)) if not durations.empty else np.nan,
        "average_rating": float(ratings.mean()) if not ratings.empty else np.nan,
        "rated_records": int(ratings.size),
        "average_distance_km": float(distances.mean()) if not distances.empty else np.nan,
        "total_multiple_delivery_assignments": int(multiple.clip(lower=0).sum()) if not multiple.empty else None,
        "records_with_multiple_deliveries": int(multiple.gt(0).sum()) if not multiple.empty else None,
        "fast_delivery_share_percent": fast_share,
        "average_speed_kmh": speed_kmh,
        "unique_customers": int(frame["Customer_ID"].nunique()) if "Customer_ID" in frame.columns else None,
        "revenue": float(numeric_series(frame, "Revenue").sum()) if "Revenue" in frame.columns else None,
    }


def grouped_mean(frame: pd.DataFrame, category: str, metric: str = TIME) -> pd.DataFrame:
    if category not in frame.columns or metric not in frame.columns:
        return pd.DataFrame(columns=[category, "Average (min)", "Records"])
    data = frame[[category, metric]].copy()
    data[metric] = pd.to_numeric(data[metric], errors="coerce")
    data[category] = data[category].astype("string").fillna("Unknown")
    grouped = data.groupby(category, dropna=False)[metric].agg(["mean", "count"]).reset_index()
    return grouped.rename(columns={"mean": "Average (min)", "count": "Records"}).sort_values("Average (min)", ascending=False)


def build_insights(frame: pd.DataFrame) -> list[str]:
    insights: list[str] = []
    if TIME in frame.columns:
        time_values = numeric_series(frame, TIME)
        if not time_values.empty:
            p25, p75 = time_values.quantile([.25, .75])
            iqr = p75 - p25
            outlier_count = int(((time_values < p25 - 1.5 * iqr) | (time_values > p75 + 1.5 * iqr)).sum())
            insights.append(f"Delivery times range from {time_values.min():.1f} to {time_values.max():.1f} minutes; {outlier_count:,} records fall outside the 1.5×IQR range. These are statistical flags, not confirmed service failures.")
    for category, label in (("City", "city"), ("Type_of_vehicle", "vehicle"), ("Type_of_order", "order type"), ("Road_traffic_density", "traffic condition"), ("Weather_conditions", "weather condition")):
        grouped = grouped_mean(frame, category)
        grouped = grouped[grouped["Records"] > 0]
        if not grouped.empty:
            slow = grouped.iloc[0]
            fast = grouped.iloc[-1]
            if len(grouped) > 1:
                insights.append(f"Observed delivery time is highest for {label} **{slow[category]}** ({slow['Average (min)']:.1f} min; n={int(slow['Records'])}) and lowest for **{fast[category]}** ({fast['Average (min)']:.1f} min; n={int(fast['Records'])}). This is an association, not proof of cause.")
    for category, label in (("Type_of_vehicle", "vehicle"), ("Type_of_order", "order type")):
        if category in frame.columns:
            counts = frame[category].dropna().astype(str).value_counts()
            if not counts.empty:
                insights.append(f"The most common {label} is **{counts.index[0]}** ({counts.iloc[0]:,} records). Use this observed mix when planning coverage.")
    if RATING in frame.columns:
        ratings = numeric_series(frame, RATING)
        if not ratings.empty:
            insights.append(f"Average delivery-person rating is {ratings.mean():.2f}/5 across {len(ratings):,} valid ratings (range {ratings.min():.1f}–{ratings.max():.1f}).")
    return insights
