import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from plotly.subplots import make_subplots

INDICATOR_PARAMS = {
    "sma_period": 20,
    "ema_period": 20,
    "bb_period": 20,
    "bb_std": 2,
    "rsi_period": 14,
    "adx_period": 14,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "st_period": 10,
    "st_multiplier": 3
}

def plot_renko_dashboard(df: pd.DataFrame, enabled_indicators: list):
    df = df.copy()

    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)

    try:
        timestamps = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M").values
    except (ValueError, TypeError):
        timestamps = df["timestamp"]

    subplots = [ind for ind in ["RSI", "ADX", "MACD"] if ind in enabled_indicators]
    total_rows = 1 + len(subplots)
    row_heights = [0.6] + [0.4 / len(subplots)] * len(subplots) if subplots else [1.0]

    fig = make_subplots(
        rows=total_rows, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=row_heights,
        subplot_titles=["Renko Candlestick Chart (with Overlays)"] + subplots
    )

    x_axis = np.arange(len(df))

    fig.add_trace(go.Candlestick(
        x=x_axis,
        open=df["open"],
        high=df["high"],
        low=df["low"],
        close=df["close"],
        customdata=timestamps,
        hovertemplate=(
            "<b>Time:</b> %{customdata}<br>"
            "<b>Open:</b> %{open:.2f}<br>"
            "<b>High:</b> %{high:.2f}<br>"
            "<b>Low:</b> %{low:.2f}<br>"
            "<b>Close:</b> %{close:.2f}<br>"
            "<extra></extra>"
        ),
        increasing_line_color="#10b981",
        decreasing_line_color="#ef4444",
        increasing_fillcolor="#10b981",
        decreasing_fillcolor="#ef4444",
        name="Renko Bricks"
    ), row=1, col=1)

    if "SMA" in enabled_indicators:
        fig.add_trace(go.Scatter(x=x_axis, y=df["SMA"], line=dict(color="#f59e0b", width=1.5), name=f"SMA ({INDICATOR_PARAMS['sma_period']})"), row=1, col=1)
    if "EMA" in enabled_indicators:
        fig.add_trace(go.Scatter(x=x_axis, y=df["EMA"], line=dict(color="#3b82f6", width=1.5), name=f"EMA ({INDICATOR_PARAMS['ema_period']})"), row=1, col=1)
    if "BOLLINGER" in enabled_indicators:
        fig.add_trace(go.Scatter(x=x_axis, y=df["BB_Upper"], line=dict(color="rgba(168, 85, 247, 0.4)", width=1), name="BB Upper"), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_axis, y=df["BB_Lower"], line=dict(color="rgba(168, 85, 247, 0.4)", width=1), fill="tonexty", fillcolor="rgba(168, 85, 247, 0.05)", name="BB Lower"), row=1, col=1)
    if "SUPER_TREND" in enabled_indicators:
        fig.add_trace(go.Scatter(x=x_axis, y=df["ST_Value"], line=dict(color="#14b8a6", width=1.5), name=f"Super Trend ({INDICATOR_PARAMS['st_period']}, {INDICATOR_PARAMS['st_multiplier']})"), row=1, col=1)

    current_row = 2
    if "RSI" in subplots:
        fig.add_trace(go.Scatter(x=x_axis, y=df["RSI"], line=dict(color="#8b5cf6", width=1.5), name="RSI"), row=current_row, col=1)
        fig.add_hline(y=70, line=dict(color="rgba(239, 68, 68, 0.6)", dash="dash", width=1), row=current_row, col=1)
        fig.add_hline(y=30, line=dict(color="rgba(16, 185, 129, 0.6)", dash="dash", width=1), row=current_row, col=1)
        fig.update_yaxes(range=[0, 100], row=current_row, col=1)
        current_row += 1

    if "ADX" in subplots:
        fig.add_trace(go.Scatter(x=x_axis, y=df["ADX"], line=dict(color="#ec4899", width=2), name="ADX"), row=current_row, col=1)
        fig.add_trace(go.Scatter(x=x_axis, y=df["P_DI"], line=dict(color="#10b981", width=1, dash="dot"), name="+DI"), row=current_row, col=1)
        fig.add_trace(go.Scatter(x=x_axis, y=df["N_DI"], line=dict(color="#ef4444", width=1, dash="dot"), name="-DI"), row=current_row, col=1)
        fig.add_hline(y=25, line=dict(color="rgba(255, 255, 255, 0.4)", dash="dash", width=1), row=current_row, col=1)
        current_row += 1

    if "MACD" in subplots:
        colors = np.where(df["MACD_Hist"] >= 0, "#10b981", "#ef4444")
        fig.add_trace(go.Bar(x=x_axis, y=df["MACD_Hist"], marker_color=colors, name="MACD Hist"), row=current_row, col=1)
        fig.add_trace(go.Scatter(x=x_axis, y=df["MACD"], line=dict(color="#38bdf8", width=1.5), name="MACD"), row=current_row, col=1)
        fig.add_trace(go.Scatter(x=x_axis, y=df["MACD_Signal"], line=dict(color="#f97316", width=1.5), name="Signal"), row=current_row, col=1)
        current_row += 1

    def _y_bounds(lookback: int):
        subset = df.tail(min(lookback, len(df)))
        y_min, y_max = subset["low"].min(), subset["high"].max()
        pad = (y_max - y_min) * 0.05 if y_max != y_min else 1.0
        return [y_min - pad, y_max + pad]

    y_buttons = [
        dict(label="Y: Full", method="relayout", args=[{"yaxis.autorange": True}]),
        dict(label="Y: Last 25", method="relayout", args=[{"yaxis.range": _y_bounds(25)}]),
        dict(label="Y: Last 50", method="relayout", args=[{"yaxis.range": _y_bounds(50)}]),
        dict(label="Y: Last 100", method="relayout", args=[{"yaxis.range": _y_bounds(100)}]),
    ]

    fig.update_yaxes(
        fixedrange=False,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        row=1, col=1
    )

    fig.update_xaxes(rangeslider_visible=False)
    fig.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.04, row=total_rows, col=1)

    fig.update_layout(
        title=f"Renko OHLC Chart with Fixed Dynamic ATR || Total Bricks: {len(df)}",
        template="plotly_dark",
        height=850,
        hovermode="x unified",
        dragmode="zoom",
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.0,
                y=1.08,
                xanchor="left",
                yanchor="top",
                bgcolor="#1e293b",
                bordercolor="#475569",
                font=dict(color="#f8fafc", size=11),
                buttons=y_buttons
            )
        ],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    return fig.to_html(full_html=False, include_plotlyjs=True)


ENABLED_INDICATORS = ["SUPER_TREND","EMA","ADX"]

app = FastAPI()

UPLOAD_FORM = """
<form action="/plot" method="post" enctype="multipart/form-data"
      style="font-family:Arial;padding:12px;background:#1e293b;color:white;margin:0">
  <b>Renko Chart</b> &nbsp;
  <input type="file" name="file" accept=".xlsx,.xls,.csv" required>
  <button type="submit">Upload &amp; Plot</button>
</form>
"""

@app.get("/", response_class=HTMLResponse)
def home():
    return UPLOAD_FORM

@app.post("/plot", response_class=HTMLResponse)
async def plot(file: UploadFile = File(...)):
    data = await file.read()
    try:
        if file.filename.lower().endswith(".csv"):
            dddf = pd.read_csv(io.BytesIO(data))
        else:
            dddf = pd.read_excel(io.BytesIO(data))
        return UPLOAD_FORM + plot_renko_dashboard(dddf, ENABLED_INDICATORS)
    except Exception as e:
        return UPLOAD_FORM + f"<p style='color:red;font-family:Arial'>Error: {e}</p>"

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)