# Argus Eyes — Complete System Documentation
**AI-Based Detection of Money-Mule & Layered Transaction Networks**

*Version 1.0.0 · Project Workspace: `d:\Argus Eyes\`*

---

## 1. Executive Summary & Problem Statement

Traditional Anti-Money Laundering (AML) transaction monitoring evaluates individual transfers in isolation using static dollar-amount rules (e.g., flagging single transfers above `$10,000`). Modern illicit finance networks defeat isolated rules through **smurfing** (splitting funds below reporting thresholds), **money-mule funnels**, **rapid multi-hop layering**, and **circular wash loops** across dozens of coordinated accounts.

**Argus Eyes** is an end-to-end network AML intelligence prototype that analyzes the **entire transaction graph holistically**. It constructs temporal transaction networks, isolates tightly knit communities, detects time-respecting circular loops and multi-hop layering cascades, scores accounts using an unsupervised AI anomaly detector fused with structural indicators, propagates counterparty risk across money flows, and presents the results in an interactive investigation interface (**Argus Eyes — The Underground**).

---

## 2. Complete Technology Stack

### 2.1 Backend & API Layer
| Component | Technology | Version / Role |
|---|---|---|
| Language | Python | `3.13.5` — Core analytics, graph algorithms, ML inference, and web server |
| Web Framework | FastAPI | `0.116.1` — REST API endpoints, CSV multipart upload, static asset serving |
| ASGI Server | Uvicorn | `0.58.0` — Local HTTP server (`run.py`) |
| Schema & Validation | Pydantic | `2.14.1` — Request/response validation (`SeedRequest`, `GenerateRequest`) |
| Data Engineering | Pandas & NumPy | `2.3.0` / `2.2.6` — Chronological normalization, vectorized feature engineering |

### 2.2 Graph Analytics & AI/ML Models
| Component | Technology | Role |
|---|---|---|
| Graph Engine | NetworkX | `3.5` — Directed (`DiGraph`) & undirected (`Graph`) construction, PageRank, Betweenness Centrality, Strongly Connected Components (SCC), Clustering Coefficient |
| Community Detection | Louvain Modularity (`nx.community.louvain_communities`) | Unsupervised graph clustering over log-volume & frequency weights |
| Unsupervised AI Model | Scikit-Learn (`IsolationForest`, `RobustScaler`) | `1.7.0` — Unsupervised 15-feature anomaly detection (180 trees, contamination `0.10`, zero label leakage) |
| Risk Propagation | Custom NumPy Fixed-Point Solver | Bidirectional damped inflow-share & outflow-share graph propagation |

### 2.3 Frontend & Interactive Visualization Layer
| Component | Technology | Role |
|---|---|---|
| UI Framework | React 18 + HTM | Client-side component rendering without a build step (`static/index.html`) |
| Layout & Styling | Tailwind CSS (CDN) + Custom Dewdrop Glass CSS | Dark subterranean aesthetic (`#07090A` soil, `#2EE6C8` mycelium, `#F2A93B` amber, `#FF4B3E` ember, `#EDE6D3` cream) |
| Graph Physics & Layout | D3.js (`d3-force` v7) | Constellation Islands force layout + collision avoidance + radial clustering |
| Cinema & Camera Motion | GSAP (`3.12.5`) | 4-scene *"The Watcher"* intro timeline, smooth camera glides, semantic zoom transitions |
| Rendering Engine | HTML5 Canvas 2D | 60fps supersampled `96×96` person sprites, comet-tail directional spores, circular/layering/blight visualizations |
| Typography | Cormorant Garamond & JetBrains Mono | Editorial serif + monospace forensic telemetry |

### 2.4 Quality Assurance
| Component | Technology | Role |
|---|---|---|
| Automated Testing | Pytest (`9.0.2`) | `tests/test_pipeline.py` — 7 unit & API integration tests |

---

## 3. Data Specification & Synthetic Benchmark Dataset

### 3.1 Input Schema
Argus Eyes ingests two CSV tables (transactions required; account metadata optional):

- **Transactions CSV (`source_account`, `target_account`, `amount`, `timestamp` required)**:
  - Optional enrichment columns: `tx_id`, `currency`, `channel` (`ACH`, `WIRE`, `INSTANT`, `CARD`, `WALLET`, `CRYPTO_RAMP`), `device_id`, `ip_prefix`.
- **Accounts Metadata CSV (optional)**:
  - `account_id`, `account_name`, `account_type` (`Personal`, `Merchant`, `Business`, `Corporate`), `country`, `kyc_tier` (`Tier-1`, `Tier-2`, `Tier-3`), `account_age_days`, `declared_monthly_income`.

### 3.2 Benchmark Dataset (`data/sample_transactions.csv`)
Generated via `argus_eyes/data_generator.py` (`seed=42`, 30-day simulation window):
- **Total Accounts**: `436` (`390` normal background accounts + `46` embedded AML typology accounts)
- **Total Transactions**: `4,157` directed transfers (`2,321` unique aggregated edges)
- **Total Volume**: `$6,095,434.12`

#### Background Legitimate Economy (`390` accounts)
- **12 Corporate Payroll Employers** paying bi-weekly salaries to retail accounts
- **28 Retail Merchants** receiving card/ACH/wallet purchases
- **20 B2B Suppliers** receiving weekly commercial invoices from merchants
- **330 Personal Retail Accounts** organized into 8 social P2P clusters

#### Five Embedded Money-Laundering & Mule Typologies (`46` accounts)
1. **Hydra Funnel (`17` accounts: `10` Compromised Sources, `5` Rapid Mules, `2` Offshore Exits)**:
   - Sources fan-in `$2,100–$4,600` per wave into 5 young `Tier-1` mules sharing `DEV-RING-901`/`902` and `185.220.101/102`, which forward `92–97%` within `12–45` minutes to offshore exits (`CY`, `AE`, `PA`).
2. **Cascade Network (`11` accounts: `2` Sources, `7` Layering Intermediaries, `2` Exits)**:
   - Three overlapping 5-hop rapid layering cascades moving `$18k–$34k` with `9–42` minute inter-hop dwell times, `1.5–4.5%` per-hop skim, and channel switching (`ACH → INSTANT → WALLET → CRYPTO_RAMP → WIRE`).
3. **Ouroboros Loop (`6` accounts — Circular Wash Ring)**:
   - Interlocking 4-hop directed cycles (`ACC-OUR-01 → 02 → 03 → 04 → 01` and `02 → 05 → 06 → 03 → 02`) with `96–99.5%` amount conservation inside tight multi-hour windows.
4. **Siphon Hub (`9` accounts: `1` Coordinator, `7` Micro-Mules, `1` Offshore Vault)**:
   - Coordinator splits inflows into `$920–$1,440` micro-transfers (structured below `$1,500`) across 7 young `Tier-1` micro-mules that reconverge on `ACC-SIP-EXIT` within an hour.
5. **Sleeper Bridge (`3` accounts: `ACC-SLP-01..03`)**:
   - Low-activity downstream shell accounts receiving funds from Hydra and Siphon exits—specifically designed to test **Risk Propagation** rather than intrinsic velocity heuristics.

> **Zero Label Leakage Guarantee**: `sample_ground_truth.csv` is never read by `argus_eyes/pipeline.py` and is used exclusively for external evaluation and automated testing.

---

## 4. Models & Algorithms Used

### 4.1 Transaction Graph & Temporal Feature Engineering (`argus_eyes/graph_engine.py`)
- Constructs `nx.DiGraph` (aggregated edges storing `tx_count`, `total_amount`, `avg_amount`, `min_ts`, `max_ts`, `time_span_hours`, `channels`, and `weight = log1p(total_amount) * (1 + 0.15 * tx_count)`) alongside chronological event lists per `(u, v)` edge.
- Computes 20+ structural & behavioral features per account:
  - **Pass-Through Ratio**: `min(total_in, total_out) / max(total_in, total_out)` (near `1.0` for pure mule pass-throughs)
  - **Chronological Turnaround Dwell Time**: Linear two-pointer scan matching each inflow to the earliest subsequent outflow within 72h (`min_dwell_mins`, `median_dwell_mins`, `rapid_turnaround_count <= 120m`)
  - **Infrastructure Overlap**: `shared_device_peers` and `shared_ip_peers`
  - **Structuring & Income Mismatch**: `sub_threshold_ratio` (`$850–$1,500` band) and `volume_income_ratio`
  - **Graph Centralities**: `pagerank`, sampled `betweenness`, `clustering_coeff`, `reciprocity`, `burstiness` (inter-event CV), and `fan_asymmetry`

### 4.2 Community Detection (`argus_eyes/community.py`)
- Runs **Louvain Modularity Optimization** (`resolution = 1.15`, `seed = 42`) on the weighted undirected projection.
- Enriches each cluster with `insularity_ratio`, `internal_density`, `cycle_count`, `multihop_count`, `shared_device_nodes`, and assigns a `community_risk_score` and `suspected_typology`.

### 4.3 Circular & Multi-Hop Path Analyzers (`argus_eyes/cycle_multihop.py`)
- **Circular Transaction Detection**:
  1. Decomposes the graph into **Strongly Connected Components (SCCs)** of size `>= 3` (pruning acyclic nodes).
  2. Runs canonical DFS (`min_len = 3`, `max_len = 6`) per SCC.
  3. Validates **temporal causality** across cyclic rotations within `cycle_time_window_hours = 96h` and `conservation_ratio >= 0.35`.
- **Multi-Hop Layering Analysis**:
  1. Seeds chronological DFS (`3–6` hops) from top outflow/pass-through candidates (`amount >= $500`).
  2. Uses binary search (`bisect_left`) on sorted outgoing timestamps to enforce causal hop delay `0 <= dt <= 18h` and realistic per-hop amount attenuation (`0.55 <= amt_next / amt_curr <= 1.10`).
  3. Scores chains by depth, median hop dwell speed, retention ratio, channel diversity, and USD/hour velocity.

### 4.4 AI Suspicious-Account Scoring (`argus_eyes/risk_model.py`)
- **Unsupervised Isolation Forest**: `RobustScaler` + `IsolationForest(n_estimators=180, contamination=0.10, random_state=42)` trained across 15 engineered structural, temporal, and motif features (`pass_through_ratio`, inverse min/median dwell signals, log rapid turnarounds, infrastructure sharing, young account signal, burstiness, velocity, reciprocity, structuring ratio, log volume/income ratio, betweenness, PageRank, cycle participation, multi-hop participation). Raw decision scores are percentile-clipped (`2nd–99.5th`) to `[0, 1]`.
- **Fused Intrinsic Risk Score**:
  `intrinsic_risk = clip(0.32 * anomaly_score + 0.42 * min(1.0, 1.45 * typology_score) + 0.26 * motif_peak, 0, 1)`
- Assigns an interpretable **Predicted Role** (`Wash Node`, `Layering Intermediary`, `Ring Coordinator`, `Exit / Aggregator`, `Mule`, `Compromised Source`, `Propagated Risk Associate`, or `Normal`) and ranked human-readable **AI Risk Drivers**.

### 4.5 Bidirectional Attenuated Risk Propagation (`argus_eyes/propagation.py`)
- Constructs two normalized transition operators damped for tiny incidental edges (`reliability = 1 - exp(-amount / 600)`):
  - **Forward Taint (`M_in[v, u]`)**: Share of `v`'s total inflow originating from `u`.
  - **Backward Culpability (`M_out[u, v]`)**: Share of `u`'s total outflow directed to `v`.
- Iteratively solves the contraction fixed point (`lambda = 0.68`, `max_iter = 35`, `tol = 1e-5`):
  `R^(t+1) = max(R_base, (1 - lambda) * R_base + lambda * (Op @ R^(t)))`
- Ensures high-turnover merchants receiving one small payment from a criminal have negligible `M_in` share, while sleeper/bridge shells funded primarily by high-risk exits inherit strong propagated uplift. Supports interactive **What-If Fraud Seeding** (`POST /api/propagate/seed`).

---

## 5. Step-by-Step End-to-End Execution Procedure

1. **Step 1 — Input Validation & Chronological Normalization**: Load CSVs via `api.py` or `data_generator.py`, validate required columns, drop invalid/self-loop rows, parse timestamps to Unix epoch seconds, and sort chronologically.
2. **Step 2 — Graph Construction & Feature Extraction**: `build_transaction_graph()` populates `nx.DiGraph`, undirected projection `nx.Graph`, chronological `edge_tx_map`, shared device/IP maps, and computes node features.
3. **Step 3 — Community Clustering**: `detect_communities()` partitions the graph into Louvain clusters and computes baseline structural insularity and infrastructure overlap.
4. **Step 4 — Temporal Cycle & Multi-Hop Enumeration**: `detect_circular_transactions()` and `detect_multihop_chains()` extract causal round-trip loops and rapid layering trails.
5. **Step 5 — Unsupervised AI Scoring**: `score_suspicious_accounts()` scales the 15-feature matrix, fits `IsolationForest`, computes typology & motif components, emits `intrinsic_risk_score`, roles, and explainable risk drivers.
6. **Step 6 — Bidirectional Risk Propagation**: `propagate_risk()` runs fixed-point propagation (incorporating any analyst fraud seeds), records `network_uplift` and `propagation_sources`, and classifies `risk_tier` (`Low`, `Moderate`, `High`, `Critical`).
7. **Step 7 — Community Ring Enrichment**: `enrich_communities()` fuses propagated risk scores, cycle counts, and multi-hop counts into `community_risk_score` and `suspected_typology`.
8. **Step 8 — Interactive Investigation UI**: FastAPI serves `/api/underground`, `/api/accounts/{id}`, `/api/propagate/seed`, and `/api/dataset/upload` to the 7-depth **Argus Eyes — The Underground** dashboard (`static/index.html`).

---

## 6. Observed Model Accuracy & Benchmark Results

Measured directly on `data/sample_transactions.csv` (`436` accounts, `4,157` transactions, `46` embedded typology accounts, `390` normal accounts) with zero ground-truth labels exposed to the pipeline:

- **End-to-End Runtime**: `0.981 seconds`
- **ROC-AUC (Ranking Separation)**: **`1.0000`**
- **Separation Margin**: Highest Normal account = `0.2566` · Lowest Typology account = `0.4097` (`+0.1531` clean gap)
- **At Default Alert Threshold (`final_risk_score >= 0.55`)**:
  - **Precision**: **`1.0000`** (`0` false positives out of `390` normal accounts)
  - **Recall**: **`0.7174`** (`33 / 46` overall; **`100%` recall (`33 / 33`)** on active laundering roles—mules, layering intermediaries, wash nodes, coordinators, and exits)
  - **F1-Score**: **`0.8354`**
- **At Elevated Watchlist Threshold (`final_risk_score >= 0.40`)**:
  - **Precision**: **`1.0000`** · **Recall**: **`1.0000`** (`46 / 46`) · **F1-Score**: **`1.0000`**

### Per-Typology Breakdown (Observed Output)
| Typology Group | Accounts | Flagged (`>=0.55`) | Mean Intrinsic | Mean Final | Mean Uplift |
|---|---:|---:|---:|---:|---:|
| `Circular-Wash` | 6 | 6 (100%) | 0.9008 | 0.9386 | +0.0378 |
| `Cascade-Layer` | 7 | 7 (100%) | 0.8306 | 0.8350 | +0.0044 |
| `Cascade-Exit` | 2 | 2 (100%) | 0.5384 | 0.7308 | +0.1924 |
| `Hydra-Mule` | 5 | 5 (100%) | 0.7237 | 0.7237 | +0.0000 |
| `Siphon-Mule` | 7 | 7 (100%) | 0.7144 | 0.7144 | +0.0000 |
| `Siphon-Coord` | 1 | 1 (100%) | 0.5391 | 0.6574 | +0.1183 |
| `Siphon-Exit` | 1 | 1 (100%) | 0.6461 | 0.6461 | +0.0000 |
| `Cascade-Source` | 2 | 2 (100%) | 0.1804 | 0.6232 | +0.4427 |
| `Hydra-Exit` | 2 | 2 (100%) | 0.4872 | 0.5966 | +0.1094 |
| `Hydra-Source` | 10 | 0 (Watchlist) | 0.0373 | 0.5040 | +0.4667 |
| `Sleeper-Bridge` | 3 | 0 (Watchlist) | 0.1701 | 0.4386 | +0.2685 |
| `Normal` | 390 | 0 (0% FP) | 0.0693 | 0.1144 | +0.0451 |

### Network Pattern & Test Verification
- **Communities**: `10` Louvain clusters detected (`3` suspicious rings isolated: *Multi-Hop Layering Cascade*, *Circular Wash Ring*, *Mule Funnel & Smurfing Ring*; `0` normal clusters misclassified)
- **Circular Wash Loops**: `2` interlocking temporal cycles detected
- **Multi-Hop Layering Chains**: `17` rapid 3–6 hop cascades detected
- **Automated Test Suite (`python -m pytest -v`)**: `7 / 7` tests passing (`test_pipeline.py`)

---

## 7. Investigation Dashboard Capabilities (`static/index.html`)

1. **Surface (`Dusk Forest`)**: GSAP 4-scene *"The Watcher"* observatory intro, parallax dusk forest with sweeping searchlight, fireflies, and warp-streak dive transition.
2. **Mycelium (`Living Roots`)**: Constellation Islands + collapsible Canopy Cluster Orbs, cursor-anchored semantic zoom (`0.35x–6.5x`), comet-tail directional flow spores, role-distinct halos, *Root Echo* hover spotlight with `$amount` pills, Lens Bar (`ALL`, `MULE RINGS`, `WASH LOOPS`, `LAYERING`, `PROPAGATED`), and live Root Dossier drawer.
3. **Roots (`Communities`)**: Side-by-side Louvain cluster selector with an open right-hand graph stage that expands and GSAP-zooms onto the selected community.
4. **Deep Soil (`Layering`)**: Animated multi-hop cascade canvas tracing `ORIGIN → HOP 1..k → EXIT` with traveling ember spores and dwell intervals.
5. **The Knot (`Circular Loops`)**: Animated orbital loop visualizer showing conserved volume percentage and hop sequence.
6. **The Blight (`Risk Wave`)**: Interactive propagation shockwave canvas allowing analysts to seed `1.0` confirmed fraud on any node and inspect real-time risk spillover.
7. **Herbarium (`Case Files`)**: Searchable/filterable account queue, custom CSV upload, CSV template download, synthetic benchmark regeneration, and Assumptions & Limitations modal.

---

## 8. Key Assumptions, Limitations & Production Roadmap

### Key Assumptions
- Input records provide consistent account identifiers, positive numeric amounts, and parseable timestamps (self-transfers `u == v` are filtered out).
- Money-mules exhibit higher inflow/outflow symmetry and shorter turnaround dwell times than normal personal or commercial accounts.
- Shared `device_id` or `ip_prefix` values across rapidly transacting accounts signal coordinated control.
- Commercial hubs (merchants) are distinguished from illicit aggregators using `account_type`, KYC tier, account age, and lower pass-through velocity.
- Risk propagates proportionally to inflow/outflow share, damped for tiny incidental transactions.

### Limitations
- **Off-Ledger Blind Spots**: Cash-outs or external cross-bank hops outside the dataset truncate multi-hop trails.
- **Unsupervised Calibration**: Without real historical SAR disposition labels, thresholds (`0.55` alert, `0.35` watchlist) must be calibrated per institution before production deployment.
- **Bounded Path Search**: Cycle and multi-hop enumeration is bounded to `3–6` hops (`96h` cycle window, `18h` max hop delay) to maintain sub-second interactive latency.
- **Prototype In-Memory Scale**: NetworkX + dense NumPy propagation targets prototype scale (thousands to tens of thousands of transactions); enterprise scale (`>10M` txns/day) would transition to sparse SciPy/PyTorch Geometric GNNs and distributed graph storage.

---

## 9. Project Structure & How to Run

```text
d:\Argus Eyes\
├── argus_eyes/
│   ├── config.py           # Thresholds & propagation hyperparameters
│   ├── data_generator.py   # Synthetic multi-typology AML generator
│   ├── graph_engine.py     # DiGraph & temporal/structural features
│   ├── community.py        # Louvain clustering & ring classification
│   ├── cycle_multihop.py   # Temporal cycle & multi-hop layering tracer
│   ├── risk_model.py       # Isolation Forest + explainable role scorer
│   ├── propagation.py      # Bidirectional risk propagation solver
│   ├── pipeline.py         # End-to-end orchestrator
│   └── api.py              # FastAPI endpoints & static server
├── static/
│   └── index.html          # Argus Eyes — The Underground UI
├── data/
│   ├── sample_transactions.csv
│   ├── sample_accounts.csv
│   └── sample_ground_truth.csv
├── docs/
│   ├── ASSUMPTIONS_AND_LIMITATIONS.md
│   ├── ARGUS_EYES_COMPLETE_DOCUMENTATION.md
│   └── ARGUS_EYES_COMPLETE_DOCUMENTATION.pdf
├── tests/
│   └── test_pipeline.py
├── run.py
└── README.md
```

**Run Locally:**
```powershell
cd "d:\Argus Eyes"
python -m pytest -v
python run.py
# Open http://127.0.0.1:8000
```
