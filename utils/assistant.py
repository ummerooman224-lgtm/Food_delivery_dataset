"""Local rule-based question answering over the active filtered dataset."""

import re
from typing import Any

import pandas as pd

from utils.analytics import DISTANCE, RATING, TIME, grouped_mean, numeric_series

UNSUPPORTED = "I could not understand this question. Please ask about delivery time, vehicles, traffic, weather, ratings, distance, or order types."


def _bar_result(frame: pd.DataFrame, column: str, title: str) -> dict[str, Any]:
    table = grouped_mean(frame, column)
    return {"answer": title, "chart": {"kind": "bar", "data": table, "x": column, "y": "Average (min)", "title": title, "horizontal": True}}


def answer_question(frame: pd.DataFrame, question: str) -> dict[str, Any]:
    """Answer supported questions using calculations over the supplied DataFrame."""
    text = re.sub(r"[^a-z0-9. ]+", " ", question.casefold()).strip()
    records = len(frame)
    time_values = numeric_series(frame, TIME)
    distance_values = numeric_series(frame, DISTANCE)
    rating_values = numeric_series(frame, RATING)

    if any(term in text for term in ("distribution", "histogram", "show me the delivery time")):
        if time_values.empty:
            return {"answer": "Delivery-time information is unavailable because there are no valid time values.", "chart": None}
        return {"answer": f"The distribution below uses {len(time_values):,} valid delivery-time records.", "chart": {"kind": "histogram", "data": pd.DataFrame({TIME: time_values}), "x": TIME, "title": "Delivery time distribution"}}
    if any(term in text for term in ("main insight", "main finding", "summary", "key finding", "overall")):
        from utils.analytics import build_insights
        insights = build_insights(frame)
        return {"answer": "\n\n".join(f"- {insight}" for insight in insights) if insights else "There are not enough valid fields to calculate dataset insights.", "chart": None}
    if any(term in text for term in ("compare", "versus", " vs ")) and "motorcycle" in text and "scooter" in text:
        if "Type_of_vehicle" not in frame.columns:
            return {"answer": "Vehicle type is not available in this dataset.", "chart": None}
        selected = frame[frame["Type_of_vehicle"].astype("string").str.casefold().isin(["motorcycle", "scooter"])]
        grouped = grouped_mean(selected, "Type_of_vehicle")
        if grouped.empty:
            return {"answer": "There are no valid delivery-time records for motorcycle or scooter in this selection.", "chart": None}
        values = ", ".join(f"{row['Type_of_vehicle']}: {row['Average (min)']:.1f} min (n={int(row['Records'])})" for _, row in grouped.iterrows())
        return {"answer": f"Observed average delivery time comparison: {values}. This comparison is descriptive and does not establish that vehicle type caused the difference.", "chart": {"kind": "bar", "data": grouped, "x": "Type_of_vehicle", "y": "Average (min)", "title": "Motorcycle and scooter average delivery time"}}
    is_fast_count_question = "fast" in text and ("classif" in text or "how many" in text or "fast delivery" in text or "fastest category" in text)
    if is_fast_count_question:
        if "delivery_speed" not in frame.columns:
            return {"answer": "The dataset has no delivery-speed category column.", "chart": None}
        speed = frame["delivery_speed"].astype("string").str.casefold()
        total = int(speed.notna().sum())
        fast_count = int(speed.eq("fast").sum())
        percentage = fast_count / total if total else 0
        return {"answer": f"{fast_count:,} of {total:,} records with a speed category are labelled Fast ({percentage:.1%}). This uses the dataset's existing `delivery_speed` labels.", "chart": None}
    if any(term in text for term in ("record", "how many", "number of deliveries", "total deliveries", "total orders")):
        return {"answer": f"There are {records:,} delivery records in the current filtered selection.", "chart": None}
    if any(term in text for term in ("rating", "rated")):
        if rating_values.empty:
            return {"answer": "Delivery-person ratings are unavailable or have no valid values in this selection.", "chart": None}
        return {"answer": f"Average delivery-person rating is {rating_values.mean():.2f}/5 based on {len(rating_values):,} valid records (median {rating_values.median():.2f}). The dataset has delivery-person ratings, not customer ratings.", "chart": {"kind": "histogram", "data": pd.DataFrame({"Rating": rating_values}), "x": "Rating", "title": "Delivery-person rating distribution"}}
    if any(term in text for term in ("distance", "how far")):
        if distance_values.empty:
            return {"answer": "Distance values are unavailable in this selection.", "chart": None}
        return {"answer": f"Average delivery distance is {distance_values.mean():.2f} km across {len(distance_values):,} valid records (range {distance_values.min():.2f}–{distance_values.max():.2f} km).", "chart": None}
    if any(term in text for term in ("maximum", "longest delivery", "slowest delivery", "max delivery")) and "weather" not in text and "city" not in text:
        if time_values.empty:
            return {"answer": "Delivery-time values are unavailable in this selection.", "chart": None}
        return {"answer": f"Maximum delivery time is {time_values.max():.1f} minutes; minimum is {time_values.min():.1f} minutes across {len(time_values):,} valid records.", "chart": None}
    if any(term in text for term in ("average delivery time", "average time", "mean delivery", "delivery time average")) and not any(term in text for term in ("vehicle", "city", "weather", "traffic", "distance")):
        if time_values.empty:
            return {"answer": "Delivery-time values are unavailable in this selection.", "chart": None}
        return {"answer": f"Average delivery time is {time_values.mean():.2f} minutes across {len(time_values):,} valid records (median {time_values.median():.1f} min).", "chart": None}
    if "city" in text and any(term in text for term in ("highest", "longest", "slowest", "average", "delivery time")):
        if "City" not in frame.columns:
            return {"answer": "City is not available in this dataset.", "chart": None}
        table = grouped_mean(frame, "City")
        if table.empty:
            return {"answer": "No valid city delivery-time values are available.", "chart": None}
        row = table.iloc[0]
        return {"answer": f"{row['City']} has the highest observed average delivery time at {row['Average (min)']:.2f} minutes (n={int(row['Records'])}). This is an observed difference, not a causal conclusion.", "chart": {"kind": "bar", "data": table, "x": "City", "y": "Average (min)", "title": "Average delivery time by city", "horizontal": True}}
    if "vehicle" in text and any(term in text for term in ("lowest", "fastest", "quickest", "performance", "average", "common", "popular", "most used")):
        if "Type_of_vehicle" not in frame.columns:
            return {"answer": "Vehicle type is not available in this dataset.", "chart": None}
        if any(term in text for term in ("common", "popular", "most used")):
            counts = frame["Type_of_vehicle"].dropna().astype(str).value_counts()
            if counts.empty:
                return {"answer": "No vehicle records are available in this selection.", "chart": None}
            return {"answer": f"Most common vehicle is {counts.index[0]} ({counts.iloc[0]:,} records).", "chart": {"kind": "bar", "data": counts.rename_axis("Vehicle").reset_index(name="Records"), "x": "Vehicle", "y": "Records", "title": "Vehicle counts"}}
        table = grouped_mean(frame, "Type_of_vehicle").sort_values("Average (min)")
        if table.empty:
            return {"answer": "No valid vehicle delivery-time values are available.", "chart": None}
        row = table.iloc[0]
        return {"answer": f"{row['Type_of_vehicle']} has the lowest observed average delivery time at {row['Average (min)']:.2f} minutes (n={int(row['Records'])}). This is descriptive, not proof that the vehicle caused faster delivery.", "chart": {"kind": "bar", "data": table, "x": "Type_of_vehicle", "y": "Average (min)", "title": "Average delivery time by vehicle"}}
    if "weather" in text and any(term in text for term in ("longest", "slowest", "average", "delivery time")):
        if "Weather_conditions" not in frame.columns:
            return {"answer": "Weather conditions are not available in this dataset.", "chart": None}
        table = grouped_mean(frame, "Weather_conditions")
        if table.empty:
            return {"answer": "No valid weather and delivery-time pairs are available.", "chart": None}
        row = table.iloc[0]
        return {"answer": f"{row['Weather_conditions']} has the highest observed average delivery time at {row['Average (min)']:.2f} minutes (n={int(row['Records'])}). The data shows association only, not causation.", "chart": {"kind": "bar", "data": table, "x": "Weather_conditions", "y": "Average (min)", "title": "Average delivery time by weather", "horizontal": True}}
    if "traffic" in text:
        if "Road_traffic_density" not in frame.columns:
            return {"answer": "Traffic density is not available in this dataset.", "chart": None}
        return _bar_result(frame, "Road_traffic_density", "Average delivery time by traffic condition. These are observed associations, not causal effects.")
    if any(term in text for term in ("order type", "most common order", "popular order")):
        if "Type_of_order" not in frame.columns:
            return {"answer": "Order type is not available in this dataset.", "chart": None}
        counts = frame["Type_of_order"].dropna().astype(str).value_counts()
        if counts.empty:
            return {"answer": "No order-type values are available in this selection.", "chart": None}
        return {"answer": f"Most common order type is {counts.index[0]} ({counts.iloc[0]:,} records). This field is a category, not an individual menu item.", "chart": {"kind": "bar", "data": counts.rename_axis("Order type").reset_index(name="Records"), "x": "Order type", "y": "Records", "title": "Order type counts"}}
    return {"answer": UNSUPPORTED, "chart": None}
