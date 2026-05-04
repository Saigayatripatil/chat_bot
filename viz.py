import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional


MAX_CHART_ROWS = 200


def is_datetime_series(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    try:
        pd.to_datetime(series, infer_datetime_format=True)
        return True
    except Exception:
        return False


def auto_chart(df: pd.DataFrame, question: str = "") -> Optional[go.Figure]:
    """
    Automatically pick and build the best Plotly chart for the DataFrame.
    Returns None if no chart is appropriate (e.g. single scalar).
    """
    if df is None or df.empty:
        return None

    # Limit rows
    if len(df) > MAX_CHART_ROWS:
        df = df.head(MAX_CHART_ROWS)

    df = df.copy()

    # Identify column types
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    dt_cols = [c for c in df.columns if is_datetime_series(df[c]) and c not in num_cols]

    # Convert detected date columns
    for c in dt_cols:
        df[c] = pd.to_datetime(df[c], infer_datetime_format=True, errors="coerce")

    total_cols = len(df.columns)
    total_rows = len(df)

    # ── Single scalar ──────────────────────────────────────────────
    if total_rows == 1 and total_cols == 1:
        return None  # Just display the value as text

    # ── Single numeric column → histogram ──────────────────────────
    if len(num_cols) == 1 and len(cat_cols) == 0 and len(dt_cols) == 0:
        fig = px.histogram(
            df, x=num_cols[0],
            title=f"Distribution of {num_cols[0].replace('_', ' ').title()}",
            template="plotly_white",
            color_discrete_sequence=["#6366f1"],
        )
        return fig

    # ── Single categorical → value counts bar ─────────────────────
    if len(cat_cols) == 1 and len(num_cols) == 0:
        vc = df[cat_cols[0]].value_counts().reset_index()
        vc.columns = [cat_cols[0], "count"]
        fig = px.bar(
            vc, x=cat_cols[0], y="count",
            title=f"Count of {cat_cols[0].replace('_', ' ').title()}",
            template="plotly_white",
            color_discrete_sequence=["#6366f1"],
        )
        return fig

    # ── Datetime + numeric → line chart ───────────────────────────
    if len(dt_cols) >= 1 and len(num_cols) >= 1:
        x_col = dt_cols[0]
        y_cols = num_cols
        fig = px.line(
            df.sort_values(x_col),
            x=x_col, y=y_cols,
            title=f"{', '.join(y_cols)} Over Time",
            template="plotly_white",
            markers=True,
        )
        return fig

    # ── 1 categorical + 1 numeric ─────────────────────────────────
    if len(cat_cols) == 1 and len(num_cols) == 1:
        x_col, y_col = cat_cols[0], num_cols[0]
        n_unique = df[x_col].nunique()

        if n_unique <= 8:
            fig = px.pie(
                df, names=x_col, values=y_col,
                title=f"{y_col.replace('_', ' ').title()} by {x_col.replace('_', ' ').title()}",
                template="plotly_white",
                hole=0.35,
            )
        else:
            df_sorted = df.sort_values(y_col, ascending=False)
            fig = px.bar(
                df_sorted, x=x_col, y=y_col,
                title=f"{y_col.replace('_', ' ').title()} by {x_col.replace('_', ' ').title()}",
                template="plotly_white",
                color=y_col,
                color_continuous_scale="Indigo",
            )
        return fig

    # ── 1 categorical + multiple numerics → grouped bar ───────────
    if len(cat_cols) == 1 and len(num_cols) > 1:
        fig = px.bar(
            df, x=cat_cols[0], y=num_cols,
            barmode="group",
            title=f"Comparison by {cat_cols[0].replace('_', ' ').title()}",
            template="plotly_white",
        )
        return fig

    # ── 2 numerics → scatter ──────────────────────────────────────
    if len(num_cols) == 2 and len(cat_cols) == 0:
        fig = px.scatter(
            df, x=num_cols[0], y=num_cols[1],
            trendline="ols",
            title=f"{num_cols[1].replace('_', ' ').title()} vs {num_cols[0].replace('_', ' ').title()}",
            template="plotly_white",
            color_discrete_sequence=["#6366f1"],
        )
        return fig

    # ── 2 numerics + category → scatter coloured ──────────────────
    if len(num_cols) == 2 and len(cat_cols) >= 1:
        fig = px.scatter(
            df, x=num_cols[0], y=num_cols[1],
            color=cat_cols[0],
            title=f"{num_cols[1].replace('_', ' ').title()} vs {num_cols[0].replace('_', ' ').title()}",
            template="plotly_white",
        )
        return fig

    # ── 3+ numerics → correlation heatmap ─────────────────────────
    if len(num_cols) >= 3:
        corr = df[num_cols].corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            title="Correlation Heatmap",
            template="plotly_white",
        )
        return fig

    # ── Fallback: table ───────────────────────────────────────────
    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=[f"<b>{c}</b>" for c in df.columns],
                    fill_color="#6366f1",
                    font_color="white",
                    align="left",
                ),
                cells=dict(
                    values=[df[c].tolist() for c in df.columns],
                    fill_color=[["#f8f9ff", "#eef0ff"] * (len(df) // 2 + 1)],
                    align="left",
                ),
            )
        ]
    )
    fig.update_layout(title="Query Results", template="plotly_white")
    return fig
