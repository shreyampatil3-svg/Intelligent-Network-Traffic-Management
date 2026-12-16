"""Chunk 5: Streamlit dashboard.
Needs these files in the same folder: model.keras, scaler.pkl, traffic.csv, rules.py
(results.csv is optional and shows the model comparison table).
Run: python -m streamlit run app.py      (needs: pip install -r requirements.txt)
"""
import os
import time

import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from tensorflow.keras.models import load_model

from rules import decide

WINDOW = 30
FEATURES = ["packets_per_sec", "bandwidth_mbps", "latency_ms", "packet_loss_pct"]
COLORS = {"NORMAL": "success", "ELEVATED": "info", "HIGH": "warning", "CRITICAL": "error"}

st.set_page_config(page_title="Congestion Predictor", layout="wide")
st.title("AI Network Congestion Predictor")
st.caption("1D-CNN predicts congestion 10 seconds ahead, and a rule engine suggests traffic-management actions.")


@st.cache_resource
def load_assets():
    if not os.path.exists("model.keras"):
        raise FileNotFoundError("model.keras not found. Run `python model/train.py` first.")
    if not os.path.exists("scaler.pkl"):
        raise FileNotFoundError("scaler.pkl not found. Run `python preprocessing/preprocess.py` first.")
    return load_model("model.keras"), joblib.load("scaler.pkl")


@st.cache_data
def load_traffic():
    if not os.path.exists("traffic.csv"):
        raise FileNotFoundError("traffic.csv not found. Run `python simulation/simulation.py` first.")
    df = pd.read_csv("traffic.csv")
    return df.iloc[int(len(df) * 0.85):].reset_index(drop=True)  # unseen test period


try:
    model, scaler = load_assets()
    df = load_traffic()
except FileNotFoundError as exc:
    st.error(f"Missing required artifact: {exc}")
    st.stop()


def predict(t):
    window = df[FEATURES].iloc[t - WINDOW:t].values
    x = scaler.transform(window)[None].astype("float32")
    return float(model.predict(x, verbose=0)[0, 0])


# ---------------- Sidebar controls ----------------
st.sidebar.header("Simulation controls")
start = st.sidebar.slider("Start second", WINDOW, len(df) - 1, WINDOW)
steps = st.sidebar.slider("Seconds to simulate", 20, 400, 150)
delay = st.sidebar.slider("Delay per second (s)", 0.0, 1.0, 0.1)
apply_actions = st.sidebar.checkbox("Apply management actions", value=True)
run = st.sidebar.button("Start live simulation")

# ---------------- Model comparison table ----------------
if os.path.exists("results.csv"):
    with st.expander("Model comparison (test set)", expanded=not run):
        st.dataframe(pd.read_csv("results.csv"), hide_index=True)

# ---------------- Quick 4-State Jury Demo ----------------
with st.expander("Quick 4-State Jury Demo (Instant Preview)", expanded=True):
    st.caption("Click any state below to immediately demonstrate how the rule engine and dashboard respond without waiting for a full simulation.")
    demo_presets = {
        "NORMAL":   {"prob": 0.12, "bw": 42.5, "lat": 18.0, "loss": 0.1},
        "ELEVATED": {"prob": 0.45, "bw": 68.0, "lat": 32.0, "loss": 0.4},
        "HIGH":     {"prob": 0.72, "bw": 86.5, "lat": 52.0, "loss": 1.2},
        "CRITICAL": {"prob": 0.93, "bw": 97.8, "lat": 88.0, "loss": 4.5},
    }
    cols = st.columns(4)
    selected_state = None
    for idx, state_name in enumerate(demo_presets):
        if cols[idx].button(f"Show {state_name}", use_container_width=True):
            selected_state = state_name

    if selected_state:
        preset = demo_presets[selected_state]
        res = decide(preset["prob"], preset["lat"], preset["loss"])
        cut = res["load_reduction_pct"] if apply_actions else 0
        reduced_bw = preset["bw"] * (1 - cut / 100)

        banner = getattr(st, COLORS[res["state"]])
        banner(f"**State: {res['state']}**  |  {res['action']}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Congestion probability", f"{preset['prob'] * 100:.0f}%")
        m2.metric("Bandwidth (After Action)", f"{reduced_bw:.1f} Mbps", f"-{cut}% load" if cut else "0% cut")
        m3.metric("Latency", f"{preset['lat']:.0f} ms")
        m4.metric("Packet loss", f"{preset['loss']:.1f} %")

        # Generate a 30-second trend leading into the selected state
        t_axis = np.arange(30)
        bw_without = np.linspace(max(25.0, preset["bw"] - 20.0), preset["bw"], 30) + np.sin(t_axis * 0.6) * 1.5
        # Action kicks in during the last 10 seconds to show mitigation effect
        action_mask = np.where(t_axis >= 18, 1 - cut / 100, 1.0)
        bw_with = bw_without * action_mask
        prob_series = np.clip(np.linspace(max(0.02, preset["prob"] - 0.25), preset["prob"], 30), 0.0, 1.0)

        demo_bw_df = pd.DataFrame({
            "Second": np.concatenate([t_axis, t_axis]),
            "Bandwidth (Mbps)": np.concatenate([bw_without, bw_with]),
            "Series": ["Without action"] * 30 + ["With action"] * 30,
        })
        demo_prob_df = pd.DataFrame({
            "Second": t_axis,
            "Congestion probability": prob_series,
        })

        g1, g2 = st.columns(2)
        with g1:
            st.caption("Bandwidth: Without Action vs With Action (Mbps)")
            bw_chart = (
                alt.Chart(demo_bw_df)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=alt.X("Second:Q", title="Time (s)"),
                    y=alt.Y("Bandwidth (Mbps):Q", scale=alt.Scale(domain=[0, 110])),
                    color=alt.Color("Series:N", scale=alt.Scale(domain=["Without action", "With action"], range=["#EF4444", "#22C55E"])),
                )
                .properties(height=240)
            )
            st.altair_chart(bw_chart, use_container_width=True)
        with g2:
            st.caption("Predicted Congestion Probability")
            prob_chart = (
                alt.Chart(demo_prob_df)
                .mark_line(strokeWidth=2.5, color="#3B82F6")
                .encode(
                    x=alt.X("Second:Q", title="Time (s)"),
                    y=alt.Y("Congestion probability:Q", scale=alt.Scale(domain=[0.0, 1.0])),
                )
                .properties(height=240)
            )
            st.altair_chart(prob_chart, use_container_width=True)

if not run:
    st.info("Press **Start live simulation** in the sidebar. Tip: pick a start second near a traffic burst for a better demo.")
    st.stop()

# ---------------- Live loop ----------------
holder = st.empty()
history = []
for t in range(start, min(start + steps, len(df))):
    prob = predict(t)
    now = df.iloc[t - 1]
    result = decide(prob, now.latency_ms, now.packet_loss_pct)

    cut = result["load_reduction_pct"] if apply_actions else 0
    history.append({
        "Without action (Mbps)": now.bandwidth_mbps,
        "With action (Mbps)": now.bandwidth_mbps * (1 - cut / 100),
        "Congestion probability": prob,
    })
    hist = pd.DataFrame(history).tail(120)

    with holder.container():
        banner = getattr(st, COLORS[result["state"]])
        banner(f"**State: {result['state']}**  |  {result['action']}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Congestion probability", f"{prob * 100:.0f}%")
        c2.metric("Bandwidth", f"{now.bandwidth_mbps:.1f} Mbps")
        c3.metric("Latency", f"{now.latency_ms:.0f} ms")
        c4.metric("Packet loss", f"{now.packet_loss_pct:.1f} %")

        left, right = st.columns(2)
        left.subheader("Traffic load: before vs after action")
        left.line_chart(hist[["Without action (Mbps)", "With action (Mbps)"]])
        right.subheader("Predicted congestion probability")
        right.line_chart(hist[["Congestion probability"]])

    time.sleep(delay)

st.success("Simulation finished. Change the start second in the sidebar and run again.")
