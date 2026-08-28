# -*- coding: utf-8 -*-

"""
Raspberry Pi 5 data-acquisition and monitoring script used for the
8-day indoor air-quality sensing deployment.

The script acquires measurements from the BME688, PMSA003I, SGP30,
SGP40, and MQ-135 sensor channels, records observations at approximately
5-second intervals, maintains SGP30 baseline information, and provides
a local real-time monitoring dashboard.

This data-collection phase did not perform machine-learning inference
or GPIO/relay actuation. Those functions were implemented separately
during post-training edge-inference validation.

The MQ-135-derived "PPM" channel is retained to preserve compatibility
with the experimental dataset. It represents a deployment-calibrated
relative gas-loading indicator and is not an absolute concentration of
a specific pollutant.
"""

import time
import datetime
import spidev
import pandas as pd
import numpy as np
import dash
from dash import dcc, html
from dash.dependencies import Input, Output
from pathlib import Path
import plotly.graph_objs as go
import threading
import board
import busio
from adafruit_pm25.i2c import PM25_I2C
import adafruit_bme680
import adafruit_sgp30
import adafruit_sgp40
import logging
import collections
import csv
import json
import smtplib
from email.mime.text import MIMEText

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("air_quality.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

EMAIL_SENDER = None
EMAIL_PASSWORD = None
EMAIL_RECEIVER = None

# Study-defined operational alert threshold used during monitoring.
# This is not an instantaneous regulatory or AQI determination.
PM25_ALERT_THRESHOLD = 35.0  # µg/m³

SENSOR_WARMUP_S = 600
SAMPLING_INTERVAL_S = 5.0
CSV_FLUSH_INTERVAL_S = 60
SGP30_SAVE_EVERY = 60
DASHBOARD_WINDOW = 720       # 1 hour at 5-second sampling
DASHBOARD_PLOT_ROWS = 360    # 30 minutes at 5-second sampling

_email_sent = False

def send_email_alert(subject, body):
    global _email_sent
    if (
        not EMAIL_SENDER
        or not EMAIL_PASSWORD
        or not EMAIL_RECEIVER
        or _email_sent
    ):
        return
    try:
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"]    = EMAIL_SENDER
        msg["To"]      = EMAIL_RECEIVER
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(EMAIL_SENDER, EMAIL_PASSWORD)
            server.send_message(msg)
        _email_sent = True
        logger.info("Email alert sent: %s", subject)
    except Exception as exc:
        logger.error("Email failed: %s", exc)

spi = spidev.SpiDev()
spi.open(0, 0)
spi.max_speed_hz = 1350000

i2c = busio.I2C(board.SCL, board.SDA, frequency=100000)

bme688 = adafruit_bme680.Adafruit_BME680_I2C(i2c)
bme688.sea_level_pressure = 1013.25

BME688_GAS_SENTINEL = 102_000_000

pm25 = PM25_I2C(i2c, address=0x12)

sgp30 = adafruit_sgp30.Adafruit_SGP30(i2c)
sgp30.iaq_init()

sgp40 = adafruit_sgp40.SGP40(i2c)

SGP30_BASELINE_FILE    = "sgp30_baseline.json"
SGP30_BASELINE_MAX_AGE = 7 * 24 * 3600

def load_sgp30_baseline():
    try:
        if not Path(SGP30_BASELINE_FILE).exists():
            return
        with open(SGP30_BASELINE_FILE) as f:
            data = json.load(f)
        age = time.time() - data.get("saved_at", 0)
        if age > SGP30_BASELINE_MAX_AGE:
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

_COLUMNS = [
    "Timestamp", "Temperature (C)", "Humidity (%)", "Pressure (hPa)",
    "Gas Resistance (Ohms)", "PM2.5", "TVOC (ppb)", "eCO2 (ppm)",
    "VOC Index", "MQ135 Value", "Voltage", "PPM"
]

dashboard_buffer = {
    col: collections.deque(maxlen=DASHBOARD_WINDOW)
    for col in _COLUMNS
}
data_lock = threading.Lock()

pending_rows = collections.deque()
pending_lock = threading.Lock()

LOG_CSV = "air_quality_log.csv"
if not Path(LOG_CSV).exists():
    with open(LOG_CSV, "w", newline="") as fh:
        csv.DictWriter(fh, fieldnames=_COLUMNS).writeheader()
    logger.info("Created new log file: %s", LOG_CSV)
else:
    logger.info("Appending to existing log file: %s", LOG_CSV)

# MQ-135 deployment constants
RL = 10.0       # Load resistance, kΩ
R0 = 76.63      # Deployment-specific calibration constant, kΩ

SMOOTH_WINDOW = 20
_ppm_window = collections.deque(maxlen=SMOOTH_WINDOW)

def read_mq135():
    adc     = spi.xfer2([1, (8 + 0) << 4, 0])
    value   = ((adc[1] & 3) << 8) + adc[2]
    voltage = (value / 1023.0) * 3.3
    vcc     = 3.3
    if voltage <= 0:
        voltage = 0.001
    Rs      = RL * (vcc - voltage) / voltage
    ratio   = Rs / R0 if R0 > 0 else 1.0
    ppm_raw = max(0.0, 116.6020682 * (ratio ** -2.769034857))
    _ppm_window.append(ppm_raw)
    smoothed = float(np.mean(_ppm_window))
    return value, voltage, smoothed

def read_bme688():
    try:
        temp  = bme688.temperature
        hum   = bme688.humidity
        press = bme688.pressure
    except Exception as exc:
        logger.error("BME688 T/H/P read error: %s", exc)
        return {"temp": None, "hum": None, "press": None, "gas": None}

    gas = None
    try:
        raw_gas = bme688.gas
        if raw_gas is not None and raw_gas < BME688_GAS_SENTINEL:
            gas = raw_gas
        else:
            logger.info("BME688 gas sentinel (%s) — heater stabilizing", raw_gas)
    except RuntimeError:
        logger.info("BME688 gas timeout — heater still stabilizing")
    except Exception as exc:
        logger.error("BME688 gas read error: %s", exc)

    return {"temp": temp, "hum": hum, "press": press, "gas": gas}

def read_pm25():
    try:
        return pm25.read()["pm25 env"]
    except RuntimeError as exc:
        logger.warning("PM2.5 read error: %s", exc)
        return None

def read_sgp30():
    try:
        return sgp30.TVOC, sgp30.eCO2
    except Exception as exc:
        logger.error("SGP30 read error: %s", exc)
        return None, None

def read_sgp40(temp, hum):
    try:
        t = temp if temp is not None else 25.0
        h = hum  if hum  is not None else 50.0
        return sgp40.measure_index(temperature=t, relative_humidity=h)
    except Exception as exc:
        logger.error("SGP40 read error: %s", exc)
        return None

def update_data():

    logger.info(
        "Sensor warm-up: %d s (10 min)",
        SENSOR_WARMUP_S
    )
    time.sleep(SENSOR_WARMUP_S)
    logger.info("Warm-up complete — starting data collection.")

    baseline_counter = 0

    while True:
        loop_start = time.time()
        try:

            bme  = read_bme688()
            pm   = read_pm25()
            tvoc, eco2 = read_sgp30()
            voc  = read_sgp40(bme["temp"], bme["hum"])
            mq_value, voltage, ppm = read_mq135()
            now  = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            baseline_counter += 1
            if baseline_counter >= SGP30_SAVE_EVERY:
                save_sgp30_baseline()
                baseline_counter = 0

            if pm is not None and pm > PM25_ALERT_THRESHOLD:
                send_email_alert(
                    f"IAQ Alert: PM2.5 = {pm} µg/m³",
                    f"PM2.5 exceeded threshold ({PM25_ALERT_THRESHOLD} µg/m³).\n"
                    f"Current reading: {pm} µg/m³ at {now}"
                )

            row = {
                "Timestamp":             now,
                "Temperature (C)":       bme["temp"],
                "Humidity (%)":          bme["hum"],
                "Pressure (hPa)":        bme["press"],
                "Gas Resistance (Ohms)": bme["gas"],
                "PM2.5":                 pm,
                "TVOC (ppb)":            tvoc,
                "eCO2 (ppm)":            eco2,
                "VOC Index":             voc,
                "MQ135 Value":           mq_value,
                "Voltage":               voltage,
                "PPM":                   ppm,
            }

            with data_lock:
                for col in _COLUMNS:
                    dashboard_buffer[col].append(row[col])

            with pending_lock:
                pending_rows.append(row)

            logger.info(
                "Read OK | Temp=%.1f Hum=%.1f Gas=%s PM2.5=%s TVOC=%s eCO2=%s VOC=%s PPM=%.1f",
                bme["temp"] or 0, bme["hum"] or 0,
                "{:.0f}".format(bme["gas"]) if bme["gas"] else "N/A",
                pm, tvoc, eco2, voc, ppm
            )

        except Exception as exc:
            logger.error("Unexpected error in update_data: %s", exc)

        elapsed = time.time() - loop_start
        time.sleep(max(0.0, SAMPLING_INTERVAL_S - elapsed))

def flush_to_csv():
    while True:
        time.sleep(CSV_FLUSH_INTERVAL_S)

        with pending_lock:
            rows_to_write = list(pending_rows)
            pending_rows.clear()

        if not rows_to_write:
            continue

        try:
            with open(LOG_CSV, "a", newline="") as fh:
                csv.DictWriter(fh, fieldnames=_COLUMNS).writerows(rows_to_write)
            logger.info("Flushed %d rows to %s", len(rows_to_write), LOG_CSV)
        except Exception as exc:
            with pending_lock:
                pending_rows.extendleft(reversed(rows_to_write))
            logger.error("CSV flush failed — rows re-queued: %s", exc)

app       = dash.Dash(__name__)
app.title = "IAQ Data Collection Dashboard"

app.layout = html.Div(
    style={"fontFamily": "Arial, sans-serif", "backgroundColor": "#f4f6f9", "padding": "10px"},
    children=[
        html.H2("Indoor Air Quality — Data Collection Dashboard",
                style={"textAlign": "center", "color": "#2c3e50"}),

        html.Div(id="status-bar",
                 style={"textAlign": "center", "fontSize": "13px",
                        "color": "#7f8c8d", "marginBottom": "8px"}),

        dcc.Interval(id="interval", interval=5000, n_intervals=0),

        html.Div(
            [dcc.Graph(id="temp_gauge"),  dcc.Graph(id="hum_gauge"),
             dcc.Graph(id="press_gauge"), dcc.Graph(id="gas_gauge")],
            style={"display": "grid", "gridTemplateColumns": "repeat(4, 1fr)", "gap": "8px"}
        ),

        html.Div(
            [dcc.Graph(id="pm25_graph"),     dcc.Graph(id="tvoc_gauge"),
             dcc.Graph(id="eco2_gauge"),     dcc.Graph(id="voc_index_gauge")],
            style={"display": "grid", "gridTemplateColumns": "repeat(4, 1fr)", "gap": "8px"}
        ),

        html.Div(
            [dcc.Graph(id="mq135_graph"), dcc.Graph(id="ppm_gauge"),
             dcc.Graph(id="voltage_gauge")],
            style={"display": "grid", "gridTemplateColumns": "repeat(3, 1fr)", "gap": "8px"}
        ),
    ]
)

_GAUGE_LAYOUT = dict(
    height=220,
    margin=dict(l=20, r=20, t=40, b=10),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
)

_SERIES_LAYOUT = dict(
    height=220,
    margin=dict(l=40, r=10, t=40, b=40),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
)

def make_gauge(title, value, unit, min_val, max_val, color, steps=None):
    safe_val = value if (value is not None and not pd.isna(value)) else min_val
    safe_val = max(min_val, min(float(safe_val), max_val))
    gauge_def = {
        "axis":        {"range": [min_val, max_val]},
        "bar":         {"color": color},
        "bgcolor":     "white",
        "bordercolor": "gray",
    }
    if steps:
        gauge_def["steps"] = steps
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=safe_val,
        title={"text": "{} ({})".format(title, unit), "font": {"size": 13}},
        number={"suffix": " {}".format(unit), "font": {"size": 16}},
        gauge=gauge_def
    ))
    fig.update_layout(**_GAUGE_LAYOUT)
    return fig

def make_time_series(title, x_vals, y_vals, y_label, color="#3498db", threshold=None):
    traces = [go.Scatter(
        x=x_vals, y=y_vals, mode="lines+markers",
        line={"color": color, "width": 1.5}, marker={"size": 3}
    )]
    if threshold is not None and len(x_vals) >= 2:
        traces.append(go.Scatter(
            x=[x_vals.iloc[0], x_vals.iloc[-1]],
            y=[threshold, threshold],
            mode="lines",
            line={"color": "red", "dash": "dash", "width": 1},
            name="Threshold"
        ))
    fig = go.Figure(traces)
    fig.update_layout(
        title={"text": title, "font": {"size": 13}},
        xaxis_title="Time", yaxis_title=y_label,
        showlegend=False, **_SERIES_LAYOUT
    )
    return fig

def count_csv_rows():
    try:
        with open(LOG_CSV, "r") as fh:
            return sum(1 for _ in fh) - 1
    except Exception:
        return 0

@app.callback(
    Output("temp_gauge",      "figure"),
    Output("hum_gauge",       "figure"),
    Output("press_gauge",     "figure"),
    Output("gas_gauge",       "figure"),
    Output("pm25_graph",      "figure"),
    Output("tvoc_gauge",      "figure"),
    Output("eco2_gauge",      "figure"),
    Output("voc_index_gauge", "figure"),
    Output("mq135_graph",     "figure"),
    Output("ppm_gauge",       "figure"),
    Output("voltage_gauge",   "figure"),
    Output("status-bar",      "children"),
    Input("interval",         "n_intervals")
)
def update_dashboard(_n):
    with data_lock:
        if not dashboard_buffer["Timestamp"]:
            blank = go.Figure()
            blank.update_layout(**_GAUGE_LAYOUT)
            status = "Warming up — data collection starts after 10 min sensor stabilization..."
            return (blank,) * 11 + (status,)
        snapshot = {col: list(dashboard_buffer[col]) for col in _COLUMNS}

    df   = pd.DataFrame(snapshot)
    last = df.iloc[-1]

    temp_g = make_gauge(
        "Temperature", last["Temperature (C)"], "C", 15, 45, "#e74c3c",
        steps=[{"range": [15, 26], "color": "#d5f5e3"},
               {"range": [26, 35], "color": "#fdebd0"},
               {"range": [35, 45], "color": "#fadbd8"}]
    )

    hum_g = make_gauge(
        "Humidity", last["Humidity (%)"], "%", 0, 100, "#3498db",
        steps=[{"range": [0,   30], "color": "#fdebd0"},
               {"range": [30,  60], "color": "#d5f5e3"},
               {"range": [60, 100], "color": "#d6eaf8"}]
    )

    press_g = make_gauge("Pressure", last["Pressure (hPa)"], "hPa", 850, 910, "#7f8c8d")

    gas_raw = last["Gas Resistance (Ohms)"]
    if gas_raw is None or pd.isna(gas_raw):
        gas_g = go.Figure(go.Indicator(
            mode="gauge+number", value=0,
            title={"text": "Gas Resistance (kΩ)", "font": {"size": 13}},
            number={"suffix": " kOhm", "font": {"size": 16}},
            gauge={"axis": {"range": [0, 8000]}, "bar": {"color": "#bdc3c7"},
                   "bgcolor": "white", "bordercolor": "gray",
                   "steps": [{"range": [0, 8000], "color": "#f2f3f4"}]}
        ))
        gas_g.add_annotation(text="Warming up...", x=0.5, y=0.25,
                              xref="paper", yref="paper", showarrow=False,
                              font={"size": 12, "color": "#e67e22"})
        gas_g.update_layout(**_GAUGE_LAYOUT)
    else:
        gas_val = float(gas_raw) / 1000
        gas_g = make_gauge(
            "Gas Resistance", gas_val, "kOhm", 0, 8000, "#e67e22",
            steps=[{"range": [0,    1000], "color": "#fadbd8"},
                   {"range": [1000, 3000], "color": "#fdebd0"},
                   {"range": [3000, 8000], "color": "#d5f5e3"}]
        )

    tvoc_g = make_gauge(
        "TVOC", last["TVOC (ppb)"], "ppb", 0, 1000, "#e67e22",
        steps=[{"range": [0,   220], "color": "#d5f5e3"},
               {"range": [220, 660], "color": "#fdebd0"},
               {"range": [660,1000], "color": "#fadbd8"}]
    )

    eco2_g = make_gauge(
        "eCO₂", last["eCO2 (ppm)"], "ppm", 400, 2000, "#27ae60",
        steps=[{"range": [400,   600], "color": "#d5f5e3"},
               {"range": [600,  1000], "color": "#fdebd0"},
               {"range": [1000, 2000], "color": "#fadbd8"}]
    )

    voc_g = make_gauge(
        "VOC Index", last["VOC Index"], "", 0, 500, "#e67e22",
        steps=[{"range": [0,   100], "color": "#d5f5e3"},
               {"range": [100, 150], "color": "#fdebd0"},
               {"range": [150, 500], "color": "#fadbd8"}]
    )

    ppm_g = make_gauge(
        "MQ-135 Relative PPM", last["PPM"], "relative indicator",
        0, 700, "#8e44ad",
        steps=[{"range": [0,   300], "color": "#d5f5e3"},
               {"range": [300, 450], "color": "#fdebd0"},
               {"range": [450, 700], "color": "#fadbd8"}]
    )

    volt_g = make_gauge("Voltage", last["Voltage"], "V", 0, 3.3, "#3498db")

    tail     = df.tail(DASHBOARD_PLOT_ROWS)
    pm25_fig = make_time_series(
        "PM2.5 (last 30 min)", tail["Timestamp"], tail["PM2.5"],
        "PM2.5 (µg/m³)", "#e74c3c", threshold=PM25_ALERT_THRESHOLD
    )
    mq_fig = make_time_series(
        "MQ135 Raw ADC (last 30 min)", tail["Timestamp"], tail["MQ135 Value"],
        "Raw ADC Value", "#9b59b6"
    )

    total_rows  = count_csv_rows()
    days_logged = round(total_rows * 5 / 86400, 2)
    gas_status  = "{:.1f} kOhm".format(float(gas_raw)/1000) if (gas_raw and not pd.isna(gas_raw)) else "warming up..."
    status = (
        "Rows on disk: {:,} ({} days)  |  "
        "Gas resistance: {}  |  "
        "Pending flush: {}  |  "
        "Log: {}".format(
            total_rows, days_logged,
            gas_status,
            len(pending_rows),
            LOG_CSV
        )
    )

    return (
        temp_g, hum_g, press_g, gas_g,
        pm25_fig, tvoc_g, eco2_g, voc_g,
        mq_fig, ppm_g, volt_g,
        status
    )

if __name__ == "__main__":
    logger.info("Starting IAQ data collection system...")

    threading.Thread(
        target=update_data,
        daemon=True
    ).start()

    threading.Thread(
        target=flush_to_csv,
        daemon=True
    ).start()

    # host="0.0.0.0" makes the dashboard accessible from other devices
    # on the local network. Use host="127.0.0.1" for local-only access.
    app.run(
        debug=False,
        host="0.0.0.0",
        port=8050
    )
