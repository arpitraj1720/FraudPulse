<div align="center">

# FraudPulse

**Real-Time FinTech Fraud Detection, Sequence & Graph Topology Engine, and Gemma 4 AI Copilot**  
*Catch the Pattern, Not Just the Transaction — Sub-2ms Tier-1 Scoring + Async LLM Investigation*

<p>
  <a href="https://fraudpulse-mld6.onrender.com/">
    <img src="https://img.shields.io/badge/LIVE_DEMO-RENDER-46E3B7?style=for-the-badge&logo=render&logoColor=black" alt="Live Demo" />
  </a>
  <a href="https://fraudpulse-mld6.onrender.com/stream">
    <img src="https://img.shields.io/badge/LIVE_RADAR-SSE_STREAM-10B981?style=for-the-badge&logo=radar&logoColor=white" alt="Live Stream Radar" />
  </a>
  <a href="https://fraudpulse-mld6.onrender.com/docs">
    <img src="https://img.shields.io/badge/API_DOCS-SWAGGER_UI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="Swagger API Docs" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python_3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LightGBM-02569B?style=flat-square&logo=lightning&logoColor=white" alt="LightGBM" />
  <img src="https://img.shields.io/badge/Tree_SHAP-FF6F00?style=flat-square" alt="Tree SHAP" />
  <img src="https://img.shields.io/badge/NetworkX-2C5F2D?style=flat-square" alt="NetworkX" />
  <img src="https://img.shields.io/badge/Gemma_4--26B-4285F4?style=flat-square&logo=google&logoColor=white" alt="Gemma 4-26B" />
  <img src="https://img.shields.io/badge/Three.js-000000?style=flat-square&logo=threedotjs&logoColor=white" alt="Three.js" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker" />
</p>

</div>

---

## Live Links

* **Interactive Dashboard & Scenario Replay:** [https://fraudpulse-mld6.onrender.com/](https://fraudpulse-mld6.onrender.com/)
* **Live Transaction Stream Radar (SSE):** [https://fraudpulse-mld6.onrender.com/stream](https://fraudpulse-mld6.onrender.com/stream)
* **Interactive API Docs (Swagger):** [https://fraudpulse-mld6.onrender.com/docs](https://fraudpulse-mld6.onrender.com/docs)
* **Health & Telemetry Endpoint:** [https://fraudpulse-mld6.onrender.com/api/health](https://fraudpulse-mld6.onrender.com/api/health)

---

## Problem Statement & Differentiation

Traditional fraud systems evaluate transactions **in isolation**. If an adversary sends a small trial transfer (`$12.00`), it clears without friction. Moments later, a massive exfiltration (`$42,500.00`) drains the account to an unverified offshore wallet. Meanwhile, legitimate high-value payments to established payees often trigger false-positive blocks.

**FraudPulse** solves this with a **Dual-Tier Hybrid Architecture**:
* **Tier-1 Hot Path (< 2 ms):** Combines a calibrated **LightGBM GBDT** classifier (with native Tree SHAP attributions), a **Stateful Behavioral Sequence Engine** (sliding-window velocity, micro-probing, payee novelty), and an **In-Memory NetworkX Graph Risk Engine** (mule fan-in, smurfing fan-out, circular wash cycles, and blacklist proximity).
* **Tier-2 Async Intelligence:** Escalates flagged transactions (`final_risk_score >= 0.45`) to **Google Gemma 4 (`gemma-4-26b-a4b-it`)** to synthesize a structured, human-readable investigation brief with supporting evidence, mitigating counter-evidence, and recommended step-up actions (with a deterministic failsafe fallback).

```mermaid
flowchart LR
    TX["Incoming Transaction"] --> ML["1. LightGBM + Tree SHAP\n(Static Risk + Top 5 Drivers)"]
    TX --> SEQ["2. Stateful Sequence Engine\n(Micro-Probing, Velocity, Payee Trust)"]
    TX --> GRAPH["3. NetworkX Graph Engine\n(Mule Fan-In, Smurfing, Wash Cycles)"]

    ML --> AGG["Hybrid Risk Aggregator\n(0.0 – 1.0 | LOW / MEDIUM / HIGH / CRITICAL)"]
    SEQ --> AGG
    GRAPH --> AGG

    AGG -- "Score < 0.45" --> CLEAR["Auto-Approve / Monitor"]
    AGG -- "Score >= 0.45" --> GEMMA["Tier-2: Gemma 4-26B Copilot\n(Threat Summary, Counter-Evidence, Action)"]
```

---

## Architecture & Components

| Component | File | Responsibility | Technology |
| :--- | :--- | :--- | :--- |
| **API & Orchestrator** | [`backend/main.py`](backend/main.py) | FastAPI server, Tier-1 scoring, scenario replay, SSE streaming, static SPA hosting. | FastAPI, Uvicorn |
| **ML Classifier** | [`train_model.py`](train_model.py) | 14 pre-authorization features (`log_amount`, `balance_drain_ratio`, `is_exact_wipeout`, cyclical hour, types). Excludes post-tx balances to prevent target leakage. | LightGBM, Joblib, NumPy |
| **Sequence Engine** | [`backend/sequence_engine.py`](backend/sequence_engine.py) | Per-account sliding window (`window_size=12`, `3600s`), micro-probing detection, velocity spikes, established-payee discount, hybrid risk blending. | Python (`collections.deque`) |
| **Graph Risk Engine** | [`backend/graph_engine.py`](backend/graph_engine.py) | Directed transaction graph (`nx.DiGraph`) detecting mule fan-in hubs, smurfing fan-out, circular wash loops, and N-hop proximity to blacklisted entities. | NetworkX |
| **Gemma Investigator** | [`backend/gemma_investigator.py`](backend/gemma_investigator.py) | Prompts `gemma-4-26b-a4b-it` with behavioral, Tree SHAP, and graph telemetry; includes retry logic and deterministic fallback. | Google GenAI SDK |
| **Stream Simulator** | [`backend/stream_simulator.py`](backend/stream_simulator.py) | Streams PaySim or synthetic transactions with live attack injection (`micro_probing`, `mule_fan_in`, `wash_circle`) and real-time precision/recall/F1 tracking. | Pandas / Python |
| **Frontend Dashboards** | [`frontend/static/`](frontend/static/) | Interactive Scenario Replay & Manual Scoring UI (`/`) + Live Transaction Radar (`/stream`). | HTML, CSS, Vanilla JS, Three.js |

---

## Project Structure

```text
FraudPulse/
├── .github/workflows/
│   └── keep-alive.yml          # Optional 10-min health ping for Render Free tier
├── backend/
│   ├── main.py                 # FastAPI app, API routes, SSE stream, static serving
│   ├── sequence_engine.py      # Stateful behavioral sequence & hybrid risk scorer
│   ├── graph_engine.py         # NetworkX in-memory graph topology & contagion engine
│   ├── gemma_investigator.py   # Gemma 4-26B AI investigation client + fallback
│   ├── stream_simulator.py     # Real-time transaction stream & attack injector
│   └── scenarios.py            # 5 pre-built interactive demo scenarios
├── frontend/
│   └── static/
│       ├── index.html          # Main dashboard (3D hero, scenario replay, manual scorer)
│       ├── stream.html         # Live Transaction Radar (SSE stream + attack injection)
│       ├── app.js              # Dashboard client logic
│       └── style.css           # Dark FinTech lab theme
├── train_model.py              # LightGBM training pipeline (PaySim CSV or synthetic)
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Single-container build (auto-trains model during build)
├── render.yaml                 # Render Blueprint configuration
├── railway.json                # Railway deployment configuration
├── .env.example                # Environment variable template
└── training_metrics.json       # Saved evaluation & threshold metrics
```

---

## Quick Start (Local Development)

### Prerequisites
* **Python 3.10+** (Python 3.11 recommended)
* **Google AI Studio API Key** *(optional — deterministic fallback activates automatically if unset)*

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/arpitraj1720/FraudPulse.git
cd FraudPulse

python3.11 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 3. Train the Classifier
`train_model.py` supports both the full [Kaggle PaySim1](https://www.kaggle.com/datasets/ealaxi/paysim1) dataset and an instant built-in synthetic mode:
```bash
# Instant synthetic PaySim-aligned mode (trains in ~1s, no download needed)
python train_model.py

# Or train on the full 6.36M-row Kaggle PaySim CSV
python train_model.py data/PS_20174392719_1491204439457_log.csv
```
This outputs `fraudpulse_model.joblib` and `training_metrics.json`.

### 4. Run the Server
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1
```
Open:
* **Main Dashboard:** [http://localhost:8000](http://localhost:8000)
* **Live Stream Radar:** [http://localhost:8000/stream](http://localhost:8000/stream)
* **Swagger API Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Cloud Deployment (Docker / Render / Railway)

The repository includes [`Dockerfile`](Dockerfile), [`render.yaml`](render.yaml), and [`railway.json`](railway.json). During the Docker build, `python train_model.py` runs automatically in synthetic mode so `fraudpulse_model.joblib` is baked into the image.

> **Note:** Run with `--workers 1` (already configured in `Dockerfile`) because `SequenceEngine`, `GraphRiskEngine`, and `StreamSimulator` maintain in-memory state.

* **Render:** Create a **Web Service** (`Docker` runtime) pointing to `arpitraj1720/FraudPulse`, add `GEMINI_API_KEY`, set Health Check Path to `/api/health`, and deploy.
* **Railway:** **New Project → Deploy from GitHub repo**, add `GEMINI_API_KEY` under **Variables**, and generate a public domain under **Settings → Networking**.
* **Docker Local:**
  ```bash
  docker build -t fraudpulse .
  docker run -p 8000:8000 -e GEMINI_API_KEY="your_key_here" fraudpulse
  ```

---

## Model Evaluation Metrics

Evaluated on the full Kaggle PaySim dataset (`6,362,620` rows; stratified 20% held-out test split of `1,272,524` rows with `1,643` fraud cases, never downsampled):

| Metric | Value |
| :--- | :--- |
| **Model Architecture** | LightGBM GBDT (Native C++ Booster + Vectorized NumPy Pipeline) |
| **Inference Latency** | `0.28 ms` |
| **PR-AUC (Average Precision)** | `0.9976` |
| **ROC-AUC** | `0.9997` |
| **Brier Score Loss** | `0.000683` |
| **Threshold 0.50** | Recall `99.76%` \| Precision `87.00%` \| F1 `0.9294` \| FPR `0.019%` |

*Full threshold trade-offs and feature importances are stored in [`training_metrics.json`](training_metrics.json).*

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Main FraudPulse dashboard SPA. |
| `GET` | `/stream` | Live Transaction Stream Radar UI. |
| `GET` | `/api/health` | Service health, model status, Gemma availability, active accounts, graph stats. |
| `GET` | `/api/metrics` | Training & evaluation metrics from `training_metrics.json`. |
| `GET` | `/api/graph/stats` | NetworkX graph node/edge counts and flagged entity list. |
| `POST` | `/api/score` | Score a single transaction (LightGBM + Tree SHAP + Sequence + Graph). |
| `POST` | `/api/investigate` | Run Tier-2 Gemma 4 investigation on an escalated transaction payload. |
| `GET` | `/api/scenarios` | List the 5 pre-built demo scenarios. |
| `POST` | `/api/scenarios/replay/{id}` | Replay a scenario step-by-step and return Tier-1 telemetry. |
| `POST` | `/api/reset` | Reset sequence and graph state (all accounts or a specific `account_id`). |
| `GET` | `/api/stream/live` | Server-Sent Events (SSE) live stream of scored transactions & telemetry. |
| `GET` | `/api/stream/stats` | Stream throughput (TPS), latency, and ground-truth precision/recall/F1. |
| `GET` | `/api/stream/recent` | Fetch the most recent scored stream transactions. |
| `GET` | `/api/stream/batch` | Score and return a batch of transactions on demand. |
| `POST` | `/api/stream/step` | Advance the stream simulator by `1–50` transactions. |
| `POST` | `/api/stream/toggle` | Start/pause the stream and optionally set target TPS. |
| `POST` | `/api/stream/inject` | Inject a coordinated attack (`micro_probing`, `mule_fan_in`, `wash_circle`, `random`). |
| `POST` | `/api/stream/reset` | Reset stream counters, confusion matrix, sequence, and graph state. |

---

## Limitations & Safety Notice

1. **Prototype / Demo Only:** Trained on synthetic PaySim mobile-money data; not calibrated or certified for real-world payment gateways (UPI, ACH, card networks).
2. **Advisory AI Role:** Gemma 4 serves strictly as an investigative copilot; deterministic policy rules govern transaction holds.
3. **In-Memory State:** Sequence history, graph topology, and stream metrics reside in RAM and reset on container restart.
