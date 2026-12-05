"""Shared Plotly styling and chart factories."""

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = {
    "forest": "#23634F",
    "mint": "#3A9A7B",
    "amber": "#D7943C",
    "coral": "#C96959",
    "ink": "#19372E",
    "muted": "#61776C",
    "grid": "#E6EDE8",
    "sequence": ["#23634F", "#D7943C", "#397D9B", "#C96959", "#6E8A63", "#7B7391"],
}


def style_chart(figure: go.Figure, height: int = 370) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 14, "r": 14, "t": 58, "b": 18},
        font={"family": "Manrope, Segoe UI, sans-serif", "color": PALETTE["ink"], "size": 12},
        title={"font": {"size": 17}, "x": 0.02, "xanchor": "left"},
        legend={"title": {"text": ""}, "orientation": "h", "y": -0.22},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel={"bgcolor": "#19372E", "font": {"color": "#FFFFFF"}},
    )
    figure.update_xaxes(showgrid=False, linecolor=PALETTE["grid"], zeroline=False)
    figure.update_yaxes(showgrid=True, gridcolor=PALETTE["grid"], zeroline=False)
    return figure


def bar_chart(data: pd.DataFrame, x: str, y: str, title: str, horizontal: bool = False, color: str | None = None) -> go.Figure:
    if horizontal:
        figure = px.bar(data, x=x, y=y, orientation="h", color=color, color_discrete_sequence=PALETTE["sequence"], title=title, hover_data=data.columns.tolist())
    else:
        figure = px.bar(data, x=x, y=y, color=color, color_discrete_sequence=PALETTE["sequence"], title=title, hover_data=data.columns.tolist())
    return style_chart(figure)


def histogram(data: pd.DataFrame, column: str, title: str, color: str = "forest") -> go.Figure:
    figure = px.histogram(data, x=column, nbins=28, title=title, color_discrete_sequence=[PALETTE[color]])
    return style_chart(figure)


def scatter_chart(data: pd.DataFrame, x: str, y: str, title: str, color: str | None = None) -> go.Figure:
    figure = px.scatter(data, x=x, y=y, color=color, title=title, opacity=0.68, color_discrete_sequence=PALETTE["sequence"], hover_data=data.columns.tolist())
    return style_chart(figure)


def empty_chart(title: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(title=title, annotations=[{"text": "No valid records for this selection", "xref": "paper", "yref": "paper", "x": 0.5, "y": 0.5, "showarrow": False, "font": {"color": PALETTE["muted"]}}])
    return style_chart(figure)
