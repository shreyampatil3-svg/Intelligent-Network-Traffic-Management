# Streamlit Simulation Page — Working Guide

This guide explains how the Streamlit dashboard works, from data generation to model prediction and traffic-management decisions.

> **Purpose:** The dashboard is a demonstration and replay tool. It uses synthetic historical traffic and does not control a real network.

---

## 1. End-to-End Workflow

```text
simulation/simulation.py
        |
        v
traffic.csv
        |
        v
preprocessing/preprocess.py
        |
        +--> data.npz
        +--> scaler.pkl
        |
        v
model/train.py
        |
        +--> model.keras
        +--> results.csv
        |
        v
app.py + rules.py
        |
        v
Streamlit live simulation dashboard
```

The workflow has four stages:

1. **Generate traffic** with a synthetic traffic simulator.
2. **Prepare windows** and split the data chronologically.
3. **Train and evaluate** a 1D-CNN and baseline models.
4. **Replay traffic** in Streamlit, predict future congestion, and display suggested actions.

---

## 2. What the Dashboard Displays

The page contains the following elements.

| Component | Source | Purpose |
|---|---|---|
| Page title and caption | `app.py` | Introduces the congestion-prediction dashboard |
| Model comparison expander | `app.py`, `results.csv` | Shows test-set accuracy, precision, recall, and F1 |
| Simulation sidebar | `app.py` | Controls replay position, duration, speed, and actions |
| Live state banner | `app.py`, `rules.py` | Shows the current state and suggested action |
| Metric cards | `app.py` | Shows probability, bandwidth, latency, and packet loss |
| Traffic load chart | `app.py` | Compares load with and without management action |
| Probability chart | `app.py` | Shows the CNN probability over recent replay seconds |

---

## 3. Preparing the System

Run the following commands once from the project root folder.

### Step 1: Generate synthetic traffic

```powershell
python simulation/simulation.py
```

This creates `traffic.csv` with 30,000 seconds of telemetry:

- `packets_per_sec`
- `bandwidth_mbps`
- `latency_ms`
- `packet_loss_pct`
- `congested`

A sample is considered congested when latency is above 60 ms or packet loss is above 2%.

### Step 2: Preprocess and create windows

```powershell
python preprocessing/preprocess.py
```

This creates:

- `data.npz`: training, validation, and test arrays
- `scaler.pkl`: the fitted `MinMaxScaler`

The preprocessing stage:

1. Uses the first 70% of the traffic for training.
2. Uses the next 15% for validation.
3. Reserves the final 15% as the unseen test period.
4. Scales all four features using training data only.
5. Creates 30-second input windows.
6. Labels each window based on whether congestion occurs in the following 10 seconds.

Each CNN input has the shape **30 seconds x 4 features**.

### Step 3: Train the models

```powershell
python model/train.py
```

This creates:

- `model.keras`: the trained 1D-CNN
- `results.csv`: test-set model comparison

The CNN reads the 30-second traffic pattern and returns one congestion probability.

### Step 4: Start Streamlit

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

---

## 4. How the Dashboard Loads Data

When `app.py` starts, it:

1. Loads `model.keras` with TensorFlow.
2. Loads `scaler.pkl` with `joblib`.
3. Reads `traffic.csv`.
4. Keeps only the final 15% of the traffic for simulation.
5. Resets the replay index, creating an unseen test-period timeline.

Streamlit caches both operations:

- `@st.cache_resource` caches the model and scaler.
- `@st.cache_data` caches the replay dataframe.

This avoids reloading the same assets every time the dashboard changes.

---

## 5. How a Prediction Is Made

For replay position `t`, `predict(t)` performs this process:

```text
Get rows t - 30 through t - 1
        |
        v
Select four telemetry features
        |
        v
Apply MinMaxScaler
        |
        v
Add a CNN batch dimension
        |
        v
1D-CNN returns one probability
```

The result is a value between 0 and 1:

- **0.20** means 20% predicted congestion risk
- **0.80** means 80% predicted congestion risk

The CNN is predicting congestion during the next 10 seconds. The dashboard does not use the raw congestion label as its final decision.

---

## 6. How the Rule Engine Makes a Decision

After predicting the probability, the app sends the following values to `decide()` in `rules.py`:

- CNN congestion probability
- Current latency
- Current packet-loss percentage

The function assigns a base state from the probability.

| State | Probability | Suggested action | Estimated load reduction |
|---|---:|---|---:|
| `NORMAL` | Below 0.30 | No action needed | 0% |
| `ELEVATED` | 0.30–0.59 | Raise alert and prioritize real-time traffic | 10% |
| `HIGH` | 0.60–0.84 | Throttle video and download traffic | 20% |
| `CRITICAL` | 0.85 or above | Reroute heavy flows and throttle low-priority traffic | 35% |

### Safety override

The rule engine escalates the state by one level when **latency is above 60 ms** or **packet loss is above 2%**.

For example:

- CNN probability: 0.20 (`NORMAL`)
- Latency: 75 ms
- Result: escalated to `ELEVATED`

The override never escalates a state above `CRITICAL`.

---

## 7. Simulation Sidebar Controls

### Start second

Selects the replay position inside the unseen test period.

- Minimum value: 30, allowing a complete 30-second input window
- Higher values move later in the replay timeline

### Seconds to simulate

Controls how many replay seconds are processed. The range is 20–400 seconds.

### Delay per second

Controls playback speed.

- `0.0`: process as fast as Streamlit allows
- `1.0`: wait one second between updates

### Apply management actions

Controls the second line in the traffic-load chart.

- Checked: applies the rule-engine reduction percentage
- Unchecked: shows the original bandwidth for both chart lines

### Start live simulation

Starts the replay loop. Changing a sidebar control does not immediately restart the simulation; press the button again.

---

## 8. How the Live Loop Works

For each replay position `t`, `app.py` follows this sequence:

1. Take the previous 30 seconds for CNN prediction.
2. Obtain the congestion probability.
3. Read the latest bandwidth, latency, and packet-loss values.
4. Pass the probability and telemetry to `decide()`.
5. Obtain the state, action, and estimated load reduction.
6. Add the probability and bandwidth values to history.
7. Keep only the latest 120 recorded seconds for display.
8. Update the banner, metric cards, and charts.
9. Wait for the configured replay delay.

The loop stops when it reaches the selected duration or the end of the traffic dataset.

---

## 9. Reading the Dashboard

### Live state banner

The banner reports the current state and management recommendation. The action text may include:

```text
(escalated: congestion already happening)
```

This indicates that latency or packet loss triggered the safety override.

### Metric cards

| Metric | Meaning |
|---|---|
| Congestion probability | CNN estimate of congestion in the next 10 seconds |
| Bandwidth | Bandwidth value for the current replay second |
| Latency | Network delay for the current replay second |
| Packet loss | Percentage of packets lost at the current replay second |

### Traffic load chart

The chart contains two lines:

- **Without action:** original replay bandwidth
- **With action:** original bandwidth multiplied by the estimated reduction

For a 20% load reduction:

```text
With action = bandwidth x (1 - 0.20)
```

This is an illustrative response. The dashboard does not actually send traffic-management commands to a network.

### Probability chart

The chart shows the CNN prediction over the latest 120 simulated seconds. Rising values indicate that the CNN is detecting patterns associated with upcoming congestion.

---

## 10. Model Comparison

`results.csv` compares:

- 1D-CNN
- Random Forest
- Logistic Regression

The displayed metrics measure the models on unseen test data:

- **Accuracy:** percentage of all test windows classified correctly
- **Precision:** among predicted congested windows, how many were truly congested
- **Recall:** among all truly congested windows, how many the model found
- **F1-score:** balance between precision and recall

The training script also finds a validation threshold for CNN test classification. This threshold is separate from the dashboard rule tiers, which directly interpret the CNN probability.

---

## 11. Important Project Boundaries

- The telemetry is **synthetic**, not collected from a production network.
- The load-reduction chart is a **calculation**, not a measured network response.
- The rule engine produces **suggested actions**, not executed network changes.
- The dashboard replays **unseen test-period data** from `traffic.csv`.
- The model predicts congestion within the **next 10 seconds**, not for every exact future second.

---

## 12. Complete Rebuild and Run Sequence

```powershell
python simulation/simulation.py
python preprocessing/preprocess.py
python model/train.py
python rules.py
python -m streamlit run app.py
```

Run these commands from the project root folder. For a quick dashboard restart, `traffic.csv`, `model.keras`, `scaler.pkl`, and `results.csv` must already exist.
