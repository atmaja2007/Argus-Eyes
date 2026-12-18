# Argus Eyes — AI-Based Detection of Money-Mule & Layered Transaction Networks

**Argus Eyes** is an end-to-end network AML intelligence prototype that detects organized money-mule rings, multi-hop layering cascades, circular wash loops, and propagated counterparty risk across transaction graphs.

## Functional Capabilities

1. **Transaction Graph Construction** (`argus_eyes/graph_engine.py`): Builds directed aggregated and chronological transaction graphs with pass-through ratios, dwell times, shared device/IP peers, burstiness, and centrality metrics.
2. **Community Detection** (`argus_eyes/community.py`): Louvain modularity clustering with ring insularity, density, and automated typology classification.
3. **Circular Transaction Detection** (`argus_eyes/cycle_multihop.py`): SCC-decomposed bounded (3–6 hop) time-respecting cycle detection with amount conservation scoring.
4. **Multi-Hop Transaction Analysis** (`argus_eyes/cycle_multihop.py`): Chronological DFS tracing rapid 3–6 hop layering trails, dwell intervals, retention ratios, and channel switching.
5. **Suspicious-Account Identification** (`argus_eyes/risk_model.py`): Unsupervised Isolation Forest + structural AML typology scoring with explainable risk drivers and predicted network roles.
6. **Risk Propagation** (`argus_eyes/propagation.py`): Bidirectional inflow-share & outflow-share damped fixed-point propagation plus interactive fraud seeding.
7. **Investigation Dashboard** (`argus_eyes/api.py`, `static/`): Interactive FastAPI + HTML5 Canvas network explorer, account dossier drawer, ring/cycle/multi-hop tracers, live seed simulation, and custom CSV upload.

## Quickstart

```powershell
# 1. Start the Argus Eyes server
python run.py

# 2. Open the Investigation Dashboard in your browser
# http://127.0.0.1:8000
```

To regenerate the sample dataset (`data/sample_transactions.csv` & `data/sample_accounts.csv`):

```powershell
python -m argus_eyes.data_generator
```

To run the automated test suite:

```powershell
pytest -v
```

## Documentation

See [ASSUMPTIONS_AND_LIMITATIONS.md](docs/ASSUMPTIONS_AND_LIMITATIONS.md) for detailed methodology, key assumptions, and prototype limitations.
