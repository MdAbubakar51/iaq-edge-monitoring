# -*- coding: utf-8 -*-

"""
Post-training real-time IAQ classification and GPIO/relay-interface prototype.

This script acquires measurements from the Raspberry Pi 5 sensor platform,
applies the trained MLP classification pipeline, displays real-time monitoring
results, and drives a GPIO/relay actuation interface.

The 8-day experimental dataset was collected during a separate sensing,
logging, and monitoring phase. The relay interface demonstrated here represents
post-training actuation-interface validation and does not constitute validation
of a closed-loop HVAC or air-purification system.
"""

import time
import datetime
import spidev
import pandas as pd
import numpy as np
import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objs as go
import threading
import board
import busio
from adafruit_pm25.i2c import PM25_I2C
import adafruit_bme680
import adafruit_sgp30
import adafruit_sgp40
import pickle
from gpiozero import DigitalOutputDevice
import logging
import collections
import csv
import json
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("iaq_monitor.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────
SENSOR_WARMUP_S     = 600        # 10-minute MOX warm-up
SAMPLING_INTERVAL_S = 5.0        # acquisition cycle
DASHBOARD_WINDOW    = 720        # rows kept in RAM (1 hour at 5 s)
CSV_FLUSH_INTERVAL  = 60         # seconds between CSV writes
SGP30_SAVE_EVERY    = 60         # readings between baseline saves (~5 min)
SGP30_MAX_AGE_S     = 7 * 86400  # ignore baselines older than 7 days
LOG_CSV             = "iaq_log.csv"
SGP30_BASELINE_FILE = "sgp30_baseline.json"
BME688_GAS_SENTINEL = 102_000_000  # Ω — invalid heater reading
SET_PIN             = 22
RESET_PIN           = 23

# MQ-135 constants (validated deployment values)
RL = 10.0      # Load resistor kΩ
R0 = 76.63     # Deployment-specific calibration constant, kΩ
SMOOTH_WINDOW   = 20

# Frozen feature-capping bounds derived from the training-period preprocessing.
# Applied before scaler.transform() to reproduce the trained pipeline.
MODEL_CAP_BOUNDS = {
    'Gas Resistance (kOhm)': (1059.541, 7571.844),
    'VOC Index':             (-709.0,   1139.0),
    'PPM':                   (-244.62,   902.76),
}

# IAQ label -> relay action
RELAY_TRIGGER_LABEL = "Unhealthy"

# ─────────────────────────────────────────────────────────────
# Hardware Initialisation
# ─────────────────────────────────────────────────────────────
logger.info("Initialising hardware...")

# SPI (MCP3008 ADC for MQ-135)
spi = spidev.SpiDev()
spi.open(0, 0)
spi.max_speed_hz = 1_350_000

# I2C bus
i2c = busio.I2C(board.SCL, board.SDA)

# PMSA003I particulate sensor
pm25_sensor = PM25_I2C(i2c, address=0x12)

# BME688 — full configuration including gas heater
bme688 = adafruit_bme680.Adafruit_BME680_I2C(i2c)
bme688.sea_level_pressure    = 1013.25
bme688.temperature_oversample = 8
bme688.humidity_oversample    = 2
bme688.pressure_oversample    = 4
bme688.filter_size            = 3
bme688.gas_heater_temperature = 320   # °C
bme688.gas_heater_duration    = 150   # ms
bme688.gas_heater_profile     = 0

# SGP30 (TVOC + eCO2)
sgp30 = adafruit_sgp30.Adafruit_SGP30(i2c)
sgp30.iaq_init()

# SGP40 (VOC Index)
sgp40 = adafruit_sgp40.SGP40(i2c)

logger.info("Hardware initialised.")

# ─────────────────────────────────────────────────────────────
# SGP30 Baseline Persistence
# ─────────────────────────────────────────────────────────────
def load_sgp30_baseline():
    try:
        if not Path(SGP30_BASELINE_FILE).exists():
            return
        with open(SGP30_BASELINE_FILE) as f:
            data = json.load(f)
        age = time.time() - data.get("saved_at", 0)
        if age > SGP30_MAX_AGE_S:
            logger.info("SGP30 baseline too old (%.1f days) — ignoring", age / 86400)
            return
        eco2_b = data["eCO2_baseline"]
        tvoc_b = data["TVOC_baseline"]
        if eco2_b <= 400 or tvoc_b < 0:
            logger.warning("SGP30 baseline invalid (eCO2=%d TVOC=%d) — skipping", eco2_b, tvoc_b)
            return
        sgp30.set_iaq_baseline(eco2_b, tvoc_b)
        logger.info("SGP30 baseline restored (age %.1f hr)", age / 3600)
    except Exception as exc:
        logger.warning("Could not load SGP30 baseline: %s", exc)


def save_sgp30_baseline():
    try:
        with open(SGP30_BASELINE_FILE, "w") as f:
            json.dump({
                "eCO2_baseline": sgp30.baseline_eCO2,
                "TVOC_baseline": sgp30.baseline_TVOC,
                "saved_at":      time.time()
            }, f)
    except Exception as exc:
        logger.warning("Could not save SGP30 baseline: %s", exc)


load_sgp30_baseline()

# ─────────────────────────────────────────────────────────────
# Relay Control (latching relay)
# ─────────────────────────────────────────────────────────────
relay_set   = DigitalOutputDevice(SET_PIN)
relay_reset = DigitalOutputDevice(RESET_PIN)
_relay_state = None
_relay_lock  = threading.Lock()


def latch_on():
    global _relay_state
    with _relay_lock:
        if _relay_state == "on":
            return
        logger.info("Relay ON (actuation interface triggered)")
        relay_set.on();  time.sleep(0.1);  relay_set.off()
        _relay_state = "on"


def latch_off():
    global _relay_state
    with _relay_lock:
        if _relay_state == "off":
            return
        logger.info("Relay OFF")
        relay_reset.on();  time.sleep(0.1);  relay_reset.off()
        _relay_state = "off"


# ─────────────────────────────────────────────────────────────
# Load ML Models
# ─────────────────────────────────────────────────────────────
logger.info("Loading ML models...")

with open("mlp_classifier.pkl", "rb") as f:
    mlp_model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    feat_scaler = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# Feature names the scaler was trained on
if hasattr(feat_scaler, "feature_names_in_"):
    SCALER_FEATURES = list(feat_scaler.feature_names_in_)
else:
    # Fallback: explicit order matching training pipeline
    SCALER_FEATURES = [
        "Temperature (C)", "Humidity (%)",
        "Gas Resistance (kOhm)", "VOC Index", "PPM"
    ]

logger.info("Models loaded. Scaler features: %s", SCALER_FEATURES)

# ─────────────────────────────────────────────────────────────
# Data Storage
# ─────────────────────────────────────────────────────────────
_COLUMNS = [
    "Timestamp", "Temperature (C)", "Humidity (%)", "Pressure (hPa)",
    "Gas Resistance (Ohms)", "Gas Resistance (kOhm)",
    "PM2.5", "TVOC (ppb)", "eCO2 (ppm)", "VOC Index",
    "MQ135 Value", "Voltage", "PPM",
    "IAQ Label", "IAQ Confidence (%)"
]

dashboard_buffer = {
    col: collections.deque(maxlen=DASHBOARD_WINDOW) for col in _COLUMNS
}
data_lock    = threading.Lock()
pending_rows = collections.deque()
pending_lock = threading.Lock()

if not Path(LOG_CSV).exists():
    with open(LOG_CSV, "w", newline="") as fh:
        csv.DictWriter(fh, fieldnames=_COLUMNS).writeheader()
    logger.info("Created log: %s", LOG_CSV)
else:
    logger.info("Appending to: %s", LOG_CSV)

# MQ-135 smoothing buffer
_ppm_buf = collections.deque(maxlen=SMOOTH_WINDOW)

# ─────────────────────────────────────────────────────────────
# Sensor Helpers
# ─────────────────────────────────────────────────────────────
def read_mq135():
    adc     = spi.xfer2([1, (8 + 0) << 4, 0])
    value   = ((adc[1] & 3) << 8) + adc[2]
    voltage = (value / 1023.0) * 3.3
    rs      = RL * (3.3 - voltage) / max(voltage, 0.001)
    ratio   = rs / R0
    ppm_raw = max(0.0, 116.6020682 * (ratio ** -2.769034857))
    _ppm_buf.append(ppm_raw)
    return value, voltage, float(np.mean(_ppm_buf))


def read_pm25():
    try:
        return pm25_sensor.read()["pm25 env"]
    except RuntimeError as exc:
        logger.warning("PM2.5 error: %s", exc)
        return None


def read_bme688():
    try:
        gas = bme688.gas
        if gas is None or gas >= BME688_GAS_SENTINEL:
            gas = None
        return {
            "temp":  bme688.temperature,
            "hum":   bme688.humidity,
            "press": bme688.pressure,
            "gas":   gas,
        }
    except Exception as exc:
        logger.error("BME688 error: %s", exc)
        return {"temp": None, "hum": None, "press": None, "gas": None}


def read_sgp30():
    try:
        return sgp30.TVOC, sgp30.eCO2
    except Exception as exc:
        logger.error("SGP30 error: %s", exc)
        return None, None


def read_sgp40(temp, hum):
    try:
        return sgp40.measure_index(
            temperature=temp if temp is not None else 25.0,
            relative_humidity=hum  if hum  is not None else 50.0
        )
    except Exception as exc:
        logger.error("SGP40 error: %s", exc)
        return None


def apply_caps(value, col):
    if col in MODEL_CAP_BOUNDS and value is not None:
        lo, hi = MODEL_CAP_BOUNDS[col]
        return float(np.clip(value, lo, hi))
    return value


def run_inference(temp, hum, gas_kohm, voc_index, ppm):
    try:
        # Apply capping bounds matching training preprocessing
        gas_kohm  = apply_caps(gas_kohm,  "Gas Resistance (kOhm)")
        voc_index = apply_caps(voc_index, "VOC Index")
        ppm       = apply_caps(ppm,       "PPM")

        # Build DataFrame to preserve feature names for scaler
        feat_dict = {
            "Temperature (C)":        temp,
            "Humidity (%)":           hum,
            "Gas Resistance (kOhm)":  gas_kohm,
            "VOC Index":              voc_index,
            "PPM":                    ppm,
        }
        X = pd.DataFrame(
            [[feat_dict.get(f, 0.0) for f in SCALER_FEATURES]],
            columns=SCALER_FEATURES
        )
        X_sc   = feat_scaler.transform(X)
        pred   = mlp_model.predict(X_sc)[0]
        proba  = mlp_model.predict_proba(X_sc)[0]
        label  = label_encoder.inverse_transform([pred])[0]
        conf   = round(float(np.max(proba)) * 100, 1)
        return label, conf
    except Exception as exc:
        logger.error("Inference error: %s", exc)
        return "Unknown", 0.0


# ─────────────────────────────────────────────────────────────
# Thread 1: Sensor Acquisition + ML Inference + Relay
# ─────────────────────────────────────────────────────────────
def acquisition_loop():
    logger.info("Warm-up: %d s — sensors stabilising...", SENSOR_WARMUP_S)
    time.sleep(SENSOR_WARMUP_S)
    logger.info("Warm-up complete — acquisition starting.")

    save_counter = 0

    while True:
        t0 = time.time()
        try:
            mq_value, voltage, ppm = read_mq135()
            pm25_val               = read_pm25()
            bme                    = read_bme688()
            tvoc, eco2             = read_sgp30()
            voc_idx                = read_sgp40(bme["temp"], bme["hum"])
            now                    = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # SGP30 baseline save
            save_counter += 1
            if save_counter >= SGP30_SAVE_EVERY:
                save_sgp30_baseline()
                save_counter = 0

            # Gas resistance in kOhm
            gas_ohm   = bme["gas"]
            gas_kohm  = (gas_ohm / 1000.0) if gas_ohm is not None else None

            # ML inference (requires all core features)
            iaq_label, iaq_conf = "Unknown", 0.0
            if None not in (bme["temp"], bme["hum"], gas_kohm, voc_idx, ppm):
                iaq_label, iaq_conf = run_inference(
                    bme["temp"], bme["hum"], gas_kohm, voc_idx, ppm
                )

            # Relay control
            if iaq_label == RELAY_TRIGGER_LABEL:
                latch_on()
            else:
                latch_off()

            # Build row
            row = {
                "Timestamp":               now,
                "Temperature (C)":         bme["temp"],
                "Humidity (%)":            bme["hum"],
                "Pressure (hPa)":          bme["press"],
                "Gas Resistance (Ohms)":   gas_ohm,
                "Gas Resistance (kOhm)":   gas_kohm,
                "PM2.5":                   pm25_val,
                "TVOC (ppb)":              tvoc,
                "eCO2 (ppm)":              eco2,
                "VOC Index":               voc_idx,
                "MQ135 Value":             mq_value,
                "Voltage":                 round(voltage, 4),
                "PPM":                     round(ppm, 2),
                "IAQ Label":               iaq_label,
                "IAQ Confidence (%)":      iaq_conf,
            }

            with data_lock:
                for col in _COLUMNS:
                    dashboard_buffer[col].append(row[col])

            with pending_lock:
                pending_rows.append(row)

            logger.info(
                "IAQ=%-10s (%.0f%%) | Temp=%.1f Hum=%.1f Gas=%.0f kOhm "
                "TVOC=%s eCO2=%s PM2.5=%s",
                iaq_label, iaq_conf,
                bme["temp"] or 0, bme["hum"] or 0,
                gas_kohm or 0,
                tvoc, eco2, pm25_val
            )

        except Exception as exc:
            logger.error("Acquisition error: %s", exc, exc_info=True)

        time.sleep(max(0.0, SAMPLING_INTERVAL_S - (time.time() - t0)))


# ─────────────────────────────────────────────────────────────
# Thread 2: CSV Flush
# ─────────────────────────────────────────────────────────────
def csv_flush_loop():
    while True:
        time.sleep(CSV_FLUSH_INTERVAL)
        with pending_lock:
            rows = list(pending_rows)
            pending_rows.clear()
        if not rows:
            continue
        try:
            with open(LOG_CSV, "a", newline="") as fh:
                csv.DictWriter(fh, fieldnames=_COLUMNS).writerows(rows)
            logger.info("Flushed %d rows to %s", len(rows), LOG_CSV)
        except Exception as exc:
            with pending_lock:
                pending_rows.extendleft(reversed(rows))
            logger.error("CSV flush failed — rows re-queued: %s", exc)


# ─────────────────────────────────────────────────────────────
# Dashboard helpers
# ─────────────────────────────────────────────────────────────
IAQ_COLORS = {
    "Good":      "#2ecc71",
    "Moderate":  "#f39c12",
    "Unhealthy": "#e74c3c",
    "Unknown":   "#95a5a6",
}

def latest(col):
    with data_lock:
        buf = list(dashboard_buffer[col])
    return buf[-1] if buf else None

def history(col):
    with data_lock:
        return list(dashboard_buffer[col])

def hex_to_rgba(hex_color, alpha=0.15):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f"rgba({r},{g},{b},{alpha})"

def gauge(title, value, lo, hi, unit="", color="#3498db", threshold=None):
    val = value if value is not None else lo
    num_color = "#c0392b" if (threshold is not None and val >= threshold) else "#2c3e50"
    steps = [
        {"range": [lo, lo + (hi - lo) * 0.45], "color": "#f4f6f7"},
        {"range": [lo + (hi - lo) * 0.45, lo + (hi - lo) * 0.75], "color": "#eaecee"},
        {"range": [lo + (hi - lo) * 0.75, hi], "color": "#e5e7e9"},
    ]
    gauge_cfg = {
        "axis": {"range": [lo, hi], "tickfont": {"size": 8}, "nticks": 5,
                 "tickcolor": "#bdc3c7"},
        "bar":  {"color": color, "thickness": 0.28},
        "bgcolor": "#f8f9fa",
        "borderwidth": 0,
        "steps": steps,
    }
    if threshold is not None:
        gauge_cfg["threshold"] = {
            "line": {"color": "#c0392b", "width": 2},
            "thickness": 0.75,
            "value": threshold,
        }
    return go.Figure(go.Indicator(
        mode="gauge+number",
        value=val,
        title={"text": f"<b>{title}</b><br><span style='font-size:0.70em;"
                       f"color:#95a5a6;font-weight:400'>{unit}</span>",
               "font": {"size": 12, "color": "#2c3e50"}},
        number={"font": {"size": 22, "color": num_color, "family": "Segoe UI"},
                "valueformat": ".1f"},
        gauge=gauge_cfg,
    )).update_layout(
        height=180,
        margin=dict(t=55, b=10, l=20, r=20),
        paper_bgcolor="white",
        font={"family": "Segoe UI, Arial, sans-serif"},
        template="none",
    ).update_traces(gauge_axis_tickfont_size=8)

def linechart(col, title, color, unit="", lo=None, hi=None):
    times = history("Timestamp")
    vals  = history(col)
    vals_clean = [v if v is not None else float("nan") for v in vals]
    fig = go.Figure(go.Scatter(
        x=times, y=vals_clean,
        mode="lines",
        line=dict(color=color, width=2, shape="spline", smoothing=0.4),
        fill="tozeroy",
        fillcolor=hex_to_rgba(color, 0.10),
        connectgaps=False,
        hovertemplate=f"%{{y:.1f}} {unit}<extra></extra>",
    ))
    label = f"{title} ({unit})" if unit else title
    fig.update_layout(
        title=dict(text=f"<b>{label}</b>",
                   font=dict(size=11, color="#2c3e50"), x=0.03, y=0.97),
        height=200,
        margin=dict(t=38, b=28, l=50, r=14),
        paper_bgcolor="white",
        plot_bgcolor="#fafbfc",
        font={"family": "Segoe UI, Arial, sans-serif"},
        xaxis=dict(showgrid=False, tickfont=dict(size=8, color="#bdc3c7"),
                   showticklabels=True, tickformat="%H:%M",
                   nticks=6, linecolor="#e8eaed", showline=True),
        yaxis=dict(gridcolor="#e8eaed", gridwidth=0.5,
                   tickfont=dict(size=8, color="#7f8c8d"),
                   range=[lo, hi] if lo is not None else None,
                   showline=False, zeroline=False),
        hoverlabel=dict(bgcolor="white", font_size=11, bordercolor="#e8eaed"),
    )
    return fig

def duoline(col1, title1, col2, title2, color1, color2, unit=""):
    times = history("Timestamp")
    v1 = [v if v is not None else float("nan") for v in history(col1)]
    v2 = [v if v is not None else float("nan") for v in history(col2)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=times, y=v1, mode="lines", name=title1,
        line=dict(color=color1, width=2, shape="spline", smoothing=0.4),
        fill="tozeroy", fillcolor=hex_to_rgba(color1, 0.08),
        hovertemplate=f"{title1}: %{{y:.1f}}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=times, y=v2, mode="lines", name=title2,
        line=dict(color=color2, width=1.8, dash="dot",
                  shape="spline", smoothing=0.4),
        hovertemplate=f"{title2}: %{{y:.1f}}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=f"<b>{title1} & {title2}</b>",
                   font=dict(size=11, color="#2c3e50"), x=0.03, y=0.97),
        height=200,
        margin=dict(t=38, b=28, l=50, r=14),
        paper_bgcolor="white",
        plot_bgcolor="#fafbfc",
        font={"family": "Segoe UI, Arial, sans-serif"},
        xaxis=dict(showgrid=False, tickfont=dict(size=8, color="#bdc3c7"),
                   showticklabels=True, tickformat="%H:%M",
                   nticks=6, linecolor="#e8eaed", showline=True),
        yaxis=dict(gridcolor="#e8eaed", gridwidth=0.5,
                   tickfont=dict(size=8, color="#7f8c8d"),
                   showline=False, zeroline=False),
        legend=dict(font=dict(size=9, color="#555"), orientation="h",
                    y=1.10, x=0, bgcolor="rgba(0,0,0,0)"),
        showlegend=True,
        hoverlabel=dict(bgcolor="white", font_size=11, bordercolor="#e8eaed"),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# Dash App
# ─────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    meta_tags=[
        {"name": "viewport",
         "content": "width=device-width, initial-scale=1, maximum-scale=1"},
    ],
)
app.title = "IAQ Monitor"

CARD = {"backgroundColor": "white", "borderRadius": "10px",
        "padding": "6px", "boxShadow": "0 1px 6px rgba(0,0,0,0.07)",
        "border": "0.5px solid #eaecee"}

GRID4 = {"display": "grid", "gridTemplateColumns": "repeat(4,1fr)",
         "gap": "10px", "marginBottom": "10px"}
GRID3 = {"display": "grid", "gridTemplateColumns": "repeat(3,1fr)",
         "gap": "10px", "marginBottom": "10px"}
GRID2 = {"display": "grid", "gridTemplateColumns": "repeat(2,1fr)",
         "gap": "10px", "marginBottom": "10px"}

app.layout = html.Div(
    style={"fontFamily": "'Segoe UI', Arial, sans-serif",
           "backgroundColor": "#f0f2f5", "padding": "12px 16px",
           "minHeight": "100vh"},
    children=[

        # ── Title ─────────────────────────────────────────────
        html.H2("Indoor Air Quality — Real-Time Monitor",
                style={"textAlign": "center", "color": "#2c3e50",
                       "margin": "0 0 10px 0", "fontSize": "18px",
                       "fontWeight": "600", "letterSpacing": "0.01em"}),

        # ── IAQ banner ────────────────────────────────────────
        html.Div(id="iaq-banner",
                 style={"textAlign": "center", "fontSize": "15px",
                        "fontWeight": "600", "padding": "10px 20px",
                        "borderRadius": "8px", "marginBottom": "10px",
                        "letterSpacing": "0.02em"}),

        dcc.Interval(id="tick", interval=5000, n_intervals=0),

        # ── Row 1: Environmental gauges ───────────────────────
        # Temperature | Humidity | Pressure | Gas Resistance
        html.Div([
            html.Div(dcc.Graph(id="g-temp", config={"displayModeBar": False}),  style=CARD),
            html.Div(dcc.Graph(id="g-hum", config={"displayModeBar": False}),   style=CARD),
            html.Div(dcc.Graph(id="g-press", config={"displayModeBar": False}), style=CARD),
            html.Div(dcc.Graph(id="g-gas", config={"displayModeBar": False}),   style=CARD),
        ], style=GRID4),

        # ── Row 2: Pollutant gauges ───────────────────────────
        # TVOC | eCO2 | VOC Index | MQ-135 Relative PPM
        html.Div([
            html.Div(dcc.Graph(id="g-tvoc", config={"displayModeBar": False}), style=CARD),
            html.Div(dcc.Graph(id="g-eco2", config={"displayModeBar": False}), style=CARD),
            html.Div(dcc.Graph(id="g-voc", config={"displayModeBar": False}),  style=CARD),
            html.Div(dcc.Graph(id="g-ppm", config={"displayModeBar": False}),  style=CARD),
        ], style=GRID4),

        # ── Row 3: Line charts ────────────────────────────────
        # PM2.5 line | Raw ADC line | TVOC+VOC dual-line
        html.Div([
            html.Div(dcc.Graph(id="ts-pm25", config={"displayModeBar": False}),     style=CARD),
            html.Div(dcc.Graph(id="ts-adc", config={"displayModeBar": False}),      style=CARD),
            html.Div(dcc.Graph(id="ts-tvoc-voc", config={"displayModeBar": False}), style=CARD),
        ], style=GRID3),

        # ── Row 4: eCO2 + Gas Resistance history ─────────────
        html.Div([
            html.Div(dcc.Graph(id="ts-eco2", config={"displayModeBar": False}), style=CARD),
            html.Div(dcc.Graph(id="ts-gas", config={"displayModeBar": False}),  style=CARD),
        ], style=GRID2),

        # ── Status bar ────────────────────────────────────────
        html.Div(id="status-bar",
                 style={"textAlign": "center", "fontSize": "11px",
                        "color": "#95a5a6", "marginTop": "8px",
                        "paddingBottom": "8px",
                        "backgroundColor": "white",
                        "borderRadius": "8px", "padding": "7px 12px",
                        "border": "0.5px solid #eaecee"}),
    ]
)


@app.callback(
    [Output("iaq-banner",  "children"),
     Output("iaq-banner",  "style"),
     # Gauges
     Output("g-temp",      "figure"),
     Output("g-hum",       "figure"),
     Output("g-press",     "figure"),
     Output("g-gas",       "figure"),
     Output("g-tvoc",      "figure"),
     Output("g-eco2",      "figure"),
     Output("g-voc",       "figure"),
     Output("g-ppm",       "figure"),
     # Line charts
     Output("ts-pm25",     "figure"),
     Output("ts-adc",      "figure"),
     Output("ts-tvoc-voc", "figure"),
     Output("ts-eco2",     "figure"),
     Output("ts-gas",      "figure"),
     # Status
     Output("status-bar",  "children")],
    Input("tick", "n_intervals")
)
def refresh(_):
    label = latest("IAQ Label") or "Unknown"
    conf  = latest("IAQ Confidence (%)") or 0.0
    color = IAQ_COLORS.get(label, IAQ_COLORS["Unknown"])
    relay  = "ON — Actuation interface active" if label == RELAY_TRIGGER_LABEL else "OFF"

    banner_text  = f"Surrogate IAQ: {label}  |  Confidence: {conf:.0f}%  |  Relay: {relay}"
    banner_style = {
        "textAlign":       "center",
        "fontSize":        "18px",
        "fontWeight":      "bold",
        "padding":         "10px 16px",
        "borderRadius":    "8px",
        "marginBottom":    "10px",
        "backgroundColor": hex_to_rgba(color, 0.12),
        "color":           color,
        "border":          f"2px solid {color}",
    }

    # ── Gauges (ranges tuned to actual deployment values) ──
    g_temp  = gauge("Temperature",    latest("Temperature (C)"),          15,  35,  "°C",   "#e74c3c")
    g_hum   = gauge("Humidity",       latest("Humidity (%)"),             20,  70,  "%",    "#3498db")
    g_press = gauge("Pressure",       latest("Pressure (hPa)"),          880, 915,  "hPa",  "#9b59b6")
    g_gas   = gauge("Gas Resistance", latest("Gas Resistance (kOhm)"),     0, 8000, "kΩ",   "#e67e22")
    g_tvoc  = gauge("TVOC",           latest("TVOC (ppb)"),               0, 1000, "ppb",  "#e74c3c", threshold=660)
    g_eco2  = gauge("eCO₂",           latest("eCO2 (ppm)"),             400, 1100, "ppm",  "#2980b9", threshold=1000)
    g_voc   = gauge("VOC Index",      latest("VOC Index"),                0,  500, "",     "#f39c12", threshold=200)
    g_ppm   = gauge("MQ-135 Relative PPM", latest("PPM"),              100,  700, "relative indicator", "#8e44ad", threshold=450)

    # ── Line charts ────────────────────────────────────────
    # PM2.5 — line chart, range 0-20 µg/m³
    ts_pm25 = linechart("PM2.5", "PM₂.₅", "#7f8c8d", "µg/m³", lo=0, hi=20)

    # Raw ADC value — line chart, range 0-1023
    ts_adc  = linechart("MQ135 Value", "MQ-135 Raw ADC", "#8e44ad", "ADC counts",
                        lo=0, hi=1023)

    # TVOC + VOC Index dual-line temporal response
    ts_tvoc_voc = duoline(
        "TVOC (ppb)", "TVOC",
        "VOC Index",  "VOC Idx",
        "#e74c3c", "#f39c12", "ppb / index"
    )

    # eCO2 history
    ts_eco2 = linechart("eCO2 (ppm)", "eCO₂ History", "#2980b9", "ppm",
                        lo=400, hi=1100)

    # Gas Resistance history (temporal sensor response)
    ts_gas  = linechart("Gas Resistance (kOhm)", "Gas Resistance History",
                        "#e67e22", "kΩ", lo=0, hi=7000)

    # ── Status bar ─────────────────────────────────────────
    n = len(history("Timestamp"))
    t = latest("Timestamp") or "—"
    status = (f"Last update: {t}  |  Buffer: {n}/{DASHBOARD_WINDOW} rows  |  "
              f"Primary model: MLP  |  Log: {LOG_CSV}  |  "
              f"Relay pin: GPIO {SET_PIN}/{RESET_PIN}")

    return (banner_text, banner_style,
            g_temp, g_hum, g_press, g_gas,
            g_tvoc, g_eco2, g_voc, g_ppm,
            ts_pm25, ts_adc, ts_tvoc_voc,
            ts_eco2, ts_gas,
            status)

# ─────────────────────────────────────────────────────────────
# Start threads and server
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    threading.Thread(target=acquisition_loop, daemon=True).start()
    threading.Thread(target=csv_flush_loop,   daemon=True).start()

    logger.info("Dashboard starting at http://0.0.0.0:8050")

    # host="0.0.0.0" exposes the dashboard to other devices on the
    # local network. Use host="127.0.0.1" for local-only access.
    app.run(
        host="0.0.0.0",
        port=8050,
        debug=False,
        use_reloader=False,
        threaded=True,
    )
