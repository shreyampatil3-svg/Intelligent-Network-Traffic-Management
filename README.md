# Intelligent Network Traffic Management & Congestion Prediction

An end-to-end AI-driven system that simulates network telemetry, predicts upcoming congestion events using deep learning (1D-CNN) and machine learning baselines, and dynamically triggers mitigation policies via an automated rule engine and an interactive Streamlit dashboard.

---

## 📌 Table of Contents
1. [Overview](#-overview)
2. [Architecture & Workflow](#-architecture--workflow)
3. [Project Structure](#-project-structure)
4. [Prerequisites & Installation](#-prerequisites--installation)
5. [Step-by-Step Execution Guide](#-step-by-step-execution-guide)
   - [Phase 1: Traffic Simulation](#phase-1-traffic-simulation)
   - [Phase 2: Data Preprocessing](#phase-2-data-preprocessing)
   - [Phase 3: Model Training & Evaluation](#phase-3-model-training--evaluation)
   - [Phase 4: Rule Engine Verification](#phase-4-rule-engine-verification)
   - [Phase 5: Interactive Dashboard](#phase-5-interactive-dashboard)
6. [Machine Learning Models & Performance](#-machine-learning-models--performance)
7. [Traffic Management Rule Engine](#-traffic-management-rule-engine)
8. [Troubleshooting & FAQs](#-troubleshooting--faqs)

---

## 📖 Overview

In modern networking, reactive responses to network congestion lead to dropped packets, increased latency, and degraded Quality of Service (QoS). 

This project demonstrates a **predictive** traffic management approach:
* **Lookback Window:** Monitors 4 core metrics over a **30-second window**.
* **Prediction Horizon:** Predicts whether congestion will occur within the **next 10 seconds**.
* **Proactive Mitigation:** Evaluates the predicted probability alongside current network state to throttle low-priority traffic, reroute flows, and prevent bottlenecking before severe packet loss occurs.

---

## 🏗 Architecture & Workflow

```mermaid
flowchart LR
    A["Simulation<br/>(simulation.py)"] -->|traffic.csv| B["Preprocessing<br/>(preprocess.py)"]
    B -->|data.npz & scaler.pkl| C["Model Training<br/>(train.py)"]
    C -->|model.keras & results.csv| D["Rule Engine & UI<br/>(rules.py & app.py)"]
```

1. **Traffic Generator:** Simulates diurnal baseline traffic, bursty demands, queueing delays, and packet drop dynamics.
2. **Feature Pipeline:** Normalizes features using `MinMaxScaler` fitted solely on historical data (zero leakage) and constructs chronological sliding windows.
3. **Inference & Decision Engine:** Deep learning model assesses time-series patterns. The rule engine translates confidence scores into automated network actions.
4. **Visual Monitoring:** Streamlit dashboard provides live telemetry playback, model comparison metrics, and visualizes bandwidth load before and after mitigation.

---

## 📂 Project Structure

```text
Intelligent-Network-Traffic-Management-main/
│
├── simulation/
│   └── simulation.py         # Generates synthetic network telemetry (traffic.csv)
│
├── preprocessing/
│   └── preprocess.py         # Windowing, scaling, and train/val/test chronological split
│
├── model/
│   └── train.py              # Trains 1D-CNN, Random Forest, Logistic Regression baselines
│
├── rules.py                  # Policy decision engine (maps probability to traffic control actions)
├── app.py                    # Interactive Streamlit dashboard for real-time simulation
├── PROJECT_STATUS.md         # Detailed milestone tracking and technical assessment
├── README.md                 # Project documentation
│
├── traffic.csv               # Generated raw network traffic dataset (30,000 seconds)
├── data.npz                  # Processed sliding window arrays (X_train, y_train, etc.)
├── scaler.pkl                # Serialized MinMaxScaler
├── model.keras               # Trained Keras 1D-CNN model
└── results.csv               # Model evaluation comparison on the test set
```

---

## ⚙ Prerequisites & Installation

### Requirements
- **Python:** 3.9+ (Python 3.10–3.12 recommended)
- **OS:** Windows, macOS, or Linux

### Installation

Clone the repository and install dependencies using `pip`:

```powershell
# From the project root folder
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn joblib tensorflow streamlit
```

---

## 🚀 Step-by-Step Execution Guide

Run all commands from the **project root folder** (`Intelligent-Network-Traffic-Management-main`).

### Phase 1: Traffic Simulation
Generates 30,000 seconds (~8.3 hours) of network telemetry:
```powershell
python simulation/simulation.py
```
* **Metrics Generated:** `packets_per_sec`, `bandwidth_mbps`, `latency_ms`, `packet_loss_pct`.
* **Output:** Creates `traffic.csv`.

---

### Phase 2: Data Preprocessing
Creates 30-second time-series windows and checks whether congestion occurs within the next 10 seconds:
```powershell
python preprocessing/preprocess.py
```
* **Split Strategy:** 70% Train, 15% Validation, 15% Unseen Future Test set.
* **Output:** Creates `data.npz` and `scaler.pkl`.

---

### Phase 3: Model Training & Evaluation
Trains the 1D-CNN model and evaluates it against Random Forest and Logistic Regression baselines:
```powershell
python model/train.py
```
* **Techniques Used:** Early stopping, class weighting (addressing rare congestion events), and validation threshold optimization.
* **Output:** Saves `model.keras` and exports test performance to `results.csv`.

---

### Phase 4: Rule Engine Verification (Optional)
Test the rule engine independently:
```powershell
python rules.py
```
* Tests confidence threshold escalation and safety overrides when current latency or packet loss is elevated.

---

### Phase 5: Interactive Dashboard
Launch the Streamlit monitoring interface:

```powershell
python -m streamlit run app.py
```
*(If `streamlit` is in your system PATH, you can also run `streamlit run app.py` directly).*

#### Using the Dashboard:
1. Open the provided URL (default: `http://localhost:8501`) in your browser.
2. Review the **Model comparison (test set)** expander to inspect benchmark scores.
3. In the sidebar:
   - Adjust **Start second** (slide to test different traffic patterns).
   - Choose **Seconds to simulate** and **Delay per second**.
   - Check or uncheck **Apply management actions** to see the effect of traffic throttling.
4. Click **Start live simulation** to watch real-time predictions and load reduction charts.

---

## 📊 Machine Learning Models & Performance

The models are evaluated on unseen future traffic data (**Test Set**):

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **1D-CNN** | 99.3% | 0.972 | 0.860 | **0.912** |
| **Random Forest** | 99.5% | 0.989 | 0.900 | **0.942** |
| **Logistic Regression** | 99.4% | 0.952 | 0.900 | **0.925** |

* **1D-CNN Architecture:** Input $(30, 4) \to \text{Conv1D}(32) \to \text{MaxPool} \to \text{Conv1D}(64) \to \text{GlobalAvgPool} \to \text{Dense}(32) \to \text{Dropout}(0.3) \to \text{Sigmoid}$.

---

## 🛡 Traffic Management Rule Engine

The decision engine in `rules.py` maps the predicted congestion probability to action tiers:

| State | Predicted Probability ($p$) | Mitigation Action | Load Reduction |
|---|---|---|---|
| **NORMAL** | $p < 0.30$ | No action needed | 0% |
| **ELEVATED** | $0.30 \le p < 0.60$ | Raise alert & prioritize real-time traffic (VoIP, gaming) | 10% |
| **HIGH** | $0.60 \le p < 0.85$ | Throttle low-priority traffic (video streaming, bulk downloads) | 20% |
| **CRITICAL** | $p \ge 0.85$ | Reroute heavy flows to backup link + throttle low-priority traffic | 35% |

> **Safety Override:** If current $\text{latency} > 60\text{ ms}$ or $\text{packet loss} > 2\%$, the system automatically escalates the alert state by one level immediately.

---

## ❓ Troubleshooting & FAQs

#### 1. `'streamlit' is not recognized as an internal or external command`
* **Cause:** The Python scripts directory is not added to your Windows environment `PATH`.
* **Fix:** Run with the Python module flag:
  ```powershell
  python -m streamlit run app.py
  ```

#### 2. `FileNotFoundError: [Errno 2] No such file or directory: 'traffic.csv'`
* **Cause:** The script was executed from a subfolder or before running the generator.
* **Fix:** Always navigate to the repository root directory before running the scripts:
  ```powershell
  cd Intelligent-Network-Traffic-Management-main
  python simulation/simulation.py
  ```

#### 3. Model training is taking too long
* `model/train.py` utilizes Early Stopping (`patience=5`). On standard CPU hardware, training typically converges within 1–2 minutes.
