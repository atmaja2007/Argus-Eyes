# Argus Eyes — Key Assumptions, Methodology & Limitations

## 1. End-to-End Architecture

**Argus Eyes** shifts anti-money-laundering (AML) analysis from isolated single-transaction threshold alerts to network-level structural and temporal intelligence:

1. **Input Layer (`argus_eyes/data_generator.py`, CSV Ingestion)**:
   - Accepts timestamped directed transfers (`source_account`, `target_account`, `amount`, `timestamp`, plus optional `channel`, `device_id`, `ip_prefix`) and optional account profile metadata (`account_type`, `kyc_tier`, `account_age_days`, `declared_monthly_income`).
   - Ships with a pre-generated 436-account / 4,157-transaction benchmark dataset (`data/sample_transactions.csv`) containing legitimate retail, payroll, merchant, and B2B communities alongside five embedded laundering typologies.

2. **Graph Construction (`argus_eyes/graph_engine.py`)**:
   - Builds a directed aggregated transaction graph (`networkx.DiGraph`) preserving exact chronological edge event lists for causal path tracing.
   - Extracts account-level features including pass-through symmetry (`min(in, out) / max(in, out)`), chronological turnaround dwell times (`min_dwell_mins`, `median_dwell_mins`), shared device/IP peer counts, structuring/near-threshold ratio, volume-to-declared-income ratio, PageRank, betweenness centrality, and reciprocity.

3. **Community Detection (`argus_eyes/community.py`)**:
   - Applies **Louvain modularity clustering** over a log-volume/frequency weighted undirected projection.
   - Profiles each cluster by insularity ratio, internal density, shared infrastructure concentration, cycle count, and multi-hop layering density to classify rings (*Circular Wash Ring*, *Multi-Hop Layering Cascade*, *Mule Funnel & Smurfing Ring*, *Structuring Hub Network*, or *Normal Economic Cluster*).

4. **Circular & Multi-Hop Analysis (`argus_eyes/cycle_multihop.py`)**:
   - **Circular Loops**: Decomposes Strongly Connected Components (SCCs) and searches bounded 3–6 hop elementary cycles validated for chronological edge ordering within a 96-hour window and amount conservation (`>= 35%`).
   - **Multi-Hop Layering**: Executes time-respecting chronological DFS (3–6 hops) enforcing forward timestamp causality (`<= 18h` per hop) and realistic fee/split retention (`0.55x–1.10x` per hop).

5. **AI Suspicious-Account Scoring (`argus_eyes/risk_model.py`)**:
   - Trains an unsupervised **Isolation Forest** (`RobustScaler` + 180 trees) across 15 structural, temporal, and motif features—requiring **zero ground-truth labels** during inference.
   - Fuses anomaly scores with explainable AML typology indicators to emit `[0, 1]` intrinsic risk scores, operational roles (*Mule*, *Layering Intermediary*, *Wash Node*, *Ring Coordinator*, *Exit / Aggregator*), and human-readable risk drivers.

6. **Bidirectional Risk Propagation (`argus_eyes/propagation.py`)**:
   - Iteratively solves a contraction fixed-point propagation over **inflow-share** (forward taint) and **outflow-share** (backward culpability) transition matrices.
   - Ensures dormant/low-activity bridge accounts funded predominantly by high-risk exits inherit propagated risk, while high-turnover legitimate merchants receiving incidental small transfers remain shielded by tiny inflow shares.
   - Supports live **What-If Fraud Seeding** from the Investigation Dashboard.

---

## 2. Key Assumptions

1. **Consistent Account & Timestamp Schema**: Input records contain valid `source_account`, `target_account`, positive numeric `amount`, and parseable `timestamp` values. Self-transfers (`u == v`) are excluded from inter-account flow graphs.
2. **Pass-Through & Velocity Signal**: Money-mule and layering intermediaries forward a high fraction of received funds (`pass_through_ratio`) within short turnaround windows compared to typical personal or commercial accounts.
3. **Shared Infrastructure Correlation**: Repeated use of identical `device_id` or `ip_prefix` across multiple accounts moving rapid funds reflects coordinated ring control rather than coincidental public NAT/Wi-Fi sharing.
4. **Legitimate Hub Differentiation**: High fan-in commercial merchants are differentiated from illicit aggregators via `account_type`, KYC tier, account age, and lower rapid pass-through behavior.
5. **Proportional Flow Taint**: The likelihood that risk transfers across an edge `(u -> v)` scales with the proportion of `v`'s total inflow originating from `u` (forward) and the proportion of `u`'s total outflow directed to `v` (backward), damped for tiny incidental amounts.

---

## 3. Known Limitations

1. **Off-Platform Blind Spots**: Cash withdrawals, cross-bank wires outside the observed ledger, or unmonitored crypto off-ramps break multi-hop continuity and reduce observed pass-through ratios.
2. **Unsupervised Calibration vs. Real SAR Labels**: Because the Isolation Forest operates unsupervised without institution-specific SAR history, production deployment requires threshold and weight calibration against historical investigator dispositions.
3. **Bounded Search Horizons**: Cycle and multi-hop searches are bounded to 3–6 hops and configurable time windows (`96h` cycle window, `18h` inter-hop delay) to keep interactive latency low (`< 2s`). Slow-drip laundering spanning weeks or >6 hops may be missed by path enumeration and rely instead on community/propagation scoring.
4. **Entity Resolution Not Included**: Distinct account IDs belonging to the same beneficial owner without shared `device_id` / `ip_prefix` are treated as separate nodes unless linked via an upstream KYC graph.
5. **Prototype Memory Footprint**: The current in-memory NetworkX + NumPy engine targets prototype datasets up to tens of thousands of transactions; enterprise workloads (`> 10M` transactions/day) would require sparse matrix/GPU graph backends or distributed graph databases.
