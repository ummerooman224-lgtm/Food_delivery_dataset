"""Dataset loading, validation and transparent cleaning."""

from pathlib import Path
from io import BytesIO
from typing import Any

import pandas as pd
import streamlit as st

REQUIRED_COLUMNS = ("Order_Date", "Time_taken (min)", "distance_km")
NUMERIC_COLUMNS = (
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "multiple_deliveries",
    "Time_taken (min)",
    "distance_km",
)
DATE_COLUMNS = ("Order_Date",)
CATEGORY_COLUMNS = (
    "Type_of_order",
    "Type_of_vehicle",
    "Festival",
    "City",
    "delivery_speed",
    "Road_traffic_density",
    "Weather_conditions",
)


@st.cache_data(show_spinner=False)
def load_dataset(csv_path: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a CSV, preserve missing numerical values, and report cleaning effects."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    raw = pd.read_csv(path, low_memory=False)
    original_rows = len(raw)
    blank_rows = int(raw.isna().all(axis=1).sum())
    raw = raw.dropna(how="all").copy()
    duplicate_rows = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().copy()

    invalid_values: dict[str, int] = {}
    for column in DATE_COLUMNS:
        if column in raw.columns:
            parsed = pd.to_datetime(raw[column], errors="coerce", format="mixed")
            invalid_values[column] = int((raw[column].notna() & parsed.isna()).sum())
            raw[column] = parsed

    for column in NUMERIC_COLUMNS:
        if column in raw.columns:
            parsed = pd.to_numeric(raw[column], errors="coerce")
            invalid_values[column] = int((raw[column].notna() & parsed.isna()).sum())
            raw[column] = parsed

    for column in CATEGORY_COLUMNS:
        if column in raw.columns:
            values = raw[column].astype("string").str.strip()
            values = values.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "null": pd.NA, "None": pd.NA})
            raw[column] = values

    dataset_note = " ".join(raw.get("Dataset_Note", pd.Series(dtype="string")).dropna().astype(str).unique())
    metadata: dict[str, Any] = {
        "source_path": str(path),
        "original_rows": original_rows,
        "blank_rows_removed": blank_rows,
        "duplicate_rows_removed": duplicate_rows,
        "rows_after_cleaning": len(raw),
        "columns": len(raw.columns),
        "invalid_values": invalid_values,
        "missing_values": {str(column): int(count) for column, count in raw.isna().sum().items()},
        "synthetic_sample": "synthetic sample" in dataset_note.lower(),
        "dataset_note": dataset_note,
        "missing_required_columns": [column for column in REQUIRED_COLUMNS if column not in raw.columns],
    }
    return raw, metadata


@st.cache_data(show_spinner=False)
def load_uploaded_dataset(contents: bytes, filename: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse an uploaded CSV/XLSX in memory and return the same validation metadata."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        raw = pd.read_csv(BytesIO(contents), low_memory=False)
    elif suffix in (".xlsx", ".xls"):
        raw = pd.read_excel(BytesIO(contents))
    else:
        raise ValueError("Please select a CSV or Excel file.")
    if raw.empty:
        raise ValueError("The selected dataset contains no rows.")
    raw = raw.dropna(how="all").copy()
    duplicate_rows = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().copy()
    invalid_values: dict[str, int] = {}
    for column in DATE_COLUMNS:
        if column in raw.columns:
            parsed = pd.to_datetime(raw[column], errors="coerce", format="mixed")
            invalid_values[column] = int((raw[column].notna() & parsed.isna()).sum())
            raw[column] = parsed
    for column in NUMERIC_COLUMNS:
        if column in raw.columns:
            parsed = pd.to_numeric(raw[column], errors="coerce")
            invalid_values[column] = int((raw[column].notna() & parsed.isna()).sum())
            raw[column] = parsed
    for column in CATEGORY_COLUMNS:
        if column in raw.columns:
            values = raw[column].astype("string").str.strip()
            raw[column] = values.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "null": pd.NA, "None": pd.NA})
    note = " ".join(raw.get("Dataset_Note", pd.Series(dtype="string")).dropna().astype(str).unique())
    metadata: dict[str, Any] = {
        "source_path": filename,
        "original_rows": len(raw) + duplicate_rows,
        "blank_rows_removed": 0,
        "duplicate_rows_removed": duplicate_rows,
        "rows_after_cleaning": len(raw),
        "columns": len(raw.columns),
        "invalid_values": invalid_values,
        "missing_values": {str(column): int(count) for column, count in raw.isna().sum().items()},
        "synthetic_sample": "synthetic sample" in note.lower(),
        "dataset_note": note,
        "missing_required_columns": [column for column in REQUIRED_COLUMNS if column not in raw.columns],
    }
    return raw, metadata


def validate_dataset(frame: pd.DataFrame) -> list[str]:
    """Return validation errors for fields required by core delivery analyses."""
    return [f"Required column `{column}` is missing." for column in REQUIRED_COLUMNS if column not in frame.columns]
