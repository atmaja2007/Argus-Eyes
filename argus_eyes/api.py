"""FastAPI backend for the Argus Eyes Investigation Dashboard."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __app_name__, __version__
from .config import ArgusConfig
from .data_generator import generate_synthetic_dataset
from .pipeline import AnalysisBundle, re_propagate_bundle, run_analysis


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Argus Eyes — Network AML & Money-Mule Detection API",
    version=__version__,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class StateStore:
    """In-memory state holding the active dataset and analysis results."""

    bundle: Optional[AnalysisBundle] = None
    dataset_name: str = "Synthetic AML Benchmark (436 Accounts)"
    config: ArgusConfig = ArgusConfig()


state = StateStore()


def _ensure_loaded() -> AnalysisBundle:
    if state.bundle is None:
        tx_path = DATA_DIR / "sample_transactions.csv"
        acc_path = DATA_DIR / "sample_accounts.csv"
        if tx_path.exists():
            tx_df = pd.read_csv(tx_path)
            acc_df = pd.read_csv(acc_path) if acc_path.exists() else None
            state.dataset_name = "Sample AML Benchmark Dataset"
        else:
            ds = generate_synthetic_dataset(seed=42)
            tx_df, acc_df = ds.transactions, ds.accounts
            state.dataset_name = "Generated AML Benchmark (Seed 42)"
        state.bundle = run_analysis(tx_df, accounts_df=acc_df, config=state.config)
    return state.bundle


class SeedRequest(BaseModel):
    account_id: Optional[str] = None
    seed_risk: float = Field(default=1.0, ge=0.0, le=1.0)
    action: str = Field(default="set")  # "set", "remove", "clear"


class GenerateRequest(BaseModel):
    seed: int = Field(default=42, ge=1, le=999999)
    num_normal_accounts: int = Field(default=390, ge=120, le=1200)


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health() -> Dict:
    bundle = _ensure_loaded()
    return {
        "status": "ok",
        "system": __app_name__,
        "version": __version__,
        "dataset_name": state.dataset_name,
        "accounts_loaded": len(bundle.accounts_scored),
    }


@app.get("/api/overview")
def get_overview() -> Dict:
    bundle = _ensure_loaded()
    kpis = bundle.summary_kpis(state.config)
    top_accounts = bundle.accounts_scored.head(25).to_dict(orient="records")
    return {
        "system": __app_name__,
        "version": __version__,
        "dataset_name": state.dataset_name,
        "kpis": kpis,
        "manual_seeds": bundle.manual_seeds,
        "top_accounts": top_accounts,
        "communities": bundle.communities,
        "cycles": bundle.cycles[:30],
        "multihop_chains": bundle.multihop_chains[:30],
    }


@app.get("/api/underground")
def get_underground_payload(max_nodes: int = Query(default=480, ge=50, le=800)) -> Dict:
    """Return full real-time dataset payload tailored for the Argus Eye Underground UI."""
    bundle = _ensure_loaded()
    df = bundle.accounts_scored.head(max_nodes)
    g = bundle.artifacts.graph
    node_set = set(df["account_id"].tolist())
    comm_typology = {c["community_id"]: c["suspected_typology"] for c in bundle.communities}

    accounts_out: List[Dict] = []
    tier_lookup: Dict[str, str] = {}
    for row in df.to_dict(orient="records"):
        score = float(row["final_risk_score"])
        if score >= state.config.suspicious_score_threshold:
            tier = "mule"
        elif score >= 0.35:
            tier = "suspicious"
        else:
            tier = "safe"
        aid = row["account_id"]
        tier_lookup[aid] = tier
        cid = int(row["community_id"])
        accounts_out.append(
            {
                "id": aid,
                "alias": row["account_name"],
                "tier": tier,
                "riskScore": int(round(score * 100)),
                "finalRisk": round(score, 4),
                "intrinsicRisk": round(float(row["intrinsic_risk_score"]), 4),
                "networkUplift": round(float(row["network_uplift"]), 4),
                "communityId": cid,
                "ringId": f"C{cid} · {comm_typology.get(cid, 'Cluster')}",
                "predictedRole": row["predicted_role"],
                "riskDrivers": row.get("risk_drivers", []),
                "propagationSources": row.get("propagation_sources", []),
                "totalFlow": int(round(float(row["total_volume"]))),
                "totalIn": round(float(row["total_in"]), 2),
                "totalOut": round(float(row["total_out"]), 2),
                "passThroughRatio": round(float(row["pass_through_ratio"]), 4),
                "minDwellMins": round(float(row["min_dwell_mins"]), 2),
                "accountType": row["account_type"],
                "country": row["country"],
                "kycTier": row["kyc_tier"],
                "accountAgeDays": int(row["account_age_days"]),
                "sharedDevicePeers": int(row["shared_device_peers"]),
                "cycleParticipation": int(row["cycle_participation"]),
                "multihopParticipation": int(row["multihop_participation"]),
                "isSeeded": aid in bundle.manual_seeds,
            }
        )

    # Include all suspicious/rapid links plus sampled background links so 60fps stays smooth
    susp_links: List[Dict] = []
    normal_links: List[Dict] = []
    for idx, (u, v, d) in enumerate(g.edges(data=True), start=1):
        if u not in node_set or v not in node_set:
            continue
        is_rapid = (
            tier_lookup.get(u) == "mule"
            or tier_lookup.get(v) == "mule"
            or float(d.get("time_span_hours", 99.0)) <= 4.0
        )
        link_obj = {
            "id": f"EDG-{idx:05d}",
            "source": u,
            "target": v,
            "amount": round(float(d["total_amount"]), 2),
            "txCount": int(d["tx_count"]),
            "channels": d.get("channels", []),
            "timeSpanHours": float(d.get("time_span_hours", 0.0)),
            "isRapid": is_rapid,
        }
        if is_rapid or tier_lookup.get(u) == "suspicious" or tier_lookup.get(v) == "suspicious":
            susp_links.append(link_obj)
        else:
            normal_links.append(link_obj)

    normal_links.sort(key=lambda x: -x["amount"])
    transactions_out = susp_links + normal_links[:450]

    return {
        "system": __app_name__,
        "version": __version__,
        "dataset_name": state.dataset_name,
        "kpis": bundle.summary_kpis(state.config),
        "manual_seeds": bundle.manual_seeds,
        "accounts": accounts_out,
        "transactions": transactions_out,
        "communities": bundle.communities,
        "cycles": bundle.cycles[:35],
        "multihop_chains": bundle.multihop_chains[:40],
    }


@app.get("/api/graph")
def get_graph_view(
    mode: str = Query(default="suspicious", pattern="^(suspicious|all|community|ego)$"),
    community_id: Optional[int] = Query(default=None),
    account_id: Optional[str] = Query(default=None),
    max_nodes: int = Query(default=180, ge=20, le=600),
) -> Dict:
    """Return nodes and aggregated edges for the interactive network graph explorer."""
    bundle = _ensure_loaded()
    df = bundle.accounts_scored
    g = bundle.artifacts.graph
    score_lookup = df.set_index("account_id").to_dict(orient="index")

    selected_nodes: List[str] = []
    if mode == "community" and community_id is not None:
        selected_nodes = [
            row["account_id"]
            for row in df.to_dict(orient="records")
            if int(row["community_id"]) == int(community_id)
        ]
    elif mode == "ego" and account_id and account_id in g:
        ego_set = {account_id}
        ego_set.update(g.predecessors(account_id))
        ego_set.update(g.successors(account_id))
        # Include 2nd-hop high-risk neighbors up to cap
        for nb in list(ego_set):
            for n2 in list(g.predecessors(nb)) + list(g.successors(nb)):
                if len(ego_set) < max_nodes:
                    if score_lookup.get(n2, {}).get("final_risk_score", 0.0) >= 0.35 or nb == account_id:
                        ego_set.add(n2)
        selected_nodes = sorted(ego_set)
    elif mode == "all":
        selected_nodes = df.head(max_nodes)["account_id"].tolist()
    else:
        # Default "suspicious": all elevated/suspicious nodes + immediate 1-hop context up to max_nodes
        core = set(df[df["final_risk_score"] >= 0.38]["account_id"].tolist())
        # Ensure all cycle and multihop participants are included
        for cyc in bundle.cycles[:20]:
            core.update(cyc["nodes"])
        for ch in bundle.multihop_chains[:20]:
            core.update(ch["nodes"])
        expanded = set(core)
        for n in sorted(core):
            if len(expanded) >= max_nodes:
                break
            for nb in list(g.successors(n))[:2] + list(g.predecessors(n))[:2]:
                expanded.add(nb)
                if len(expanded) >= max_nodes:
                    break
        if len(expanded) < min(60, len(df)):
            for aid in df["account_id"].tolist():
                expanded.add(aid)
                if len(expanded) >= min(80, max_nodes):
                    break
        selected_nodes = sorted(expanded)

    node_set = set(selected_nodes[:max_nodes])
    nodes_out: List[Dict] = []
    for nid in node_set:
        row = score_lookup.get(nid)
        if not row:
            continue
        nodes_out.append(
            {
                "id": nid,
                "label": row["account_name"],
                "account_type": row["account_type"],
                "country": row["country"],
                "kyc_tier": row["kyc_tier"],
                "community_id": int(row["community_id"]),
                "intrinsic_risk": float(row["intrinsic_risk_score"]),
                "final_risk": float(row["final_risk_score"]),
                "network_uplift": float(row["network_uplift"]),
                "risk_tier": row["risk_tier"],
                "predicted_role": row["predicted_role"],
                "total_in": float(row["total_in"]),
                "total_out": float(row["total_out"]),
                "pass_through_ratio": float(row["pass_through_ratio"]),
                "min_dwell_mins": float(row["min_dwell_mins"]),
                "is_seeded": nid in bundle.manual_seeds,
            }
        )

    edges_out: List[Dict] = []
    for u, v, d in g.edges(data=True):
        if u in node_set and v in node_set:
            edges_out.append(
                {
                    "source": u,
                    "target": v,
                    "total_amount": float(d["total_amount"]),
                    "tx_count": int(d["tx_count"]),
                    "channels": d.get("channels", []),
                    "time_span_hours": float(d.get("time_span_hours", 0.0)),
                }
            )

    return {
        "mode": mode,
        "node_count": len(nodes_out),
        "edge_count": len(edges_out),
        "nodes": nodes_out,
        "edges": edges_out,
    }


@app.get("/api/accounts")
def list_accounts(
    search: str = Query(default=""),
    tier: str = Query(default="ALL"),
    community_id: Optional[int] = Query(default=None),
    only_suspicious: bool = Query(default=False),
    limit: int = Query(default=150, ge=1, le=1000),
) -> Dict:
    bundle = _ensure_loaded()
    df = bundle.accounts_scored.copy()

    if search.strip():
        q = search.strip().lower()
        mask = (
            df["account_id"].str.lower().str.contains(q, na=False)
            | df["account_name"].str.lower().str.contains(q, na=False)
            | df["predicted_role"].str.lower().str.contains(q, na=False)
        )
        df = df[mask]

    if tier != "ALL":
        df = df[df["risk_tier"] == tier]

    if community_id is not None:
        df = df[df["community_id"] == int(community_id)]

    if only_suspicious:
        df = df[df["is_suspicious"]]

    return {
        "total": int(len(df)),
        "accounts": df.head(limit).to_dict(orient="records"),
    }


@app.get("/api/accounts/{account_id}")
def get_account_detail(account_id: str) -> Dict:
    bundle = _ensure_loaded()
    df = bundle.accounts_scored
    match = df[df["account_id"] == account_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Account '{account_id}' not found")

    profile = match.iloc[0].to_dict()
    g = bundle.artifacts.graph
    tx_df = bundle.artifacts.tx_df

    recent_tx = tx_df[
        (tx_df["source_account"] == account_id) | (tx_df["target_account"] == account_id)
    ].sort_values("ts_epoch", ascending=False).head(40)

    # Neighbor summary
    score_lookup = df.set_index("account_id")["final_risk_score"].to_dict()
    neighbors = []
    if account_id in g:
        for p in g.predecessors(account_id):
            d = g[p][account_id]
            neighbors.append(
                {
                    "account_id": p,
                    "direction": "inbound",
                    "total_amount": float(d["total_amount"]),
                    "tx_count": int(d["tx_count"]),
                    "risk_score": float(score_lookup.get(p, 0.0)),
                }
            )
        for s in g.successors(account_id):
            d = g[account_id][s]
            neighbors.append(
                {
                    "account_id": s,
                    "direction": "outbound",
                    "total_amount": float(d["total_amount"]),
                    "tx_count": int(d["tx_count"]),
                    "risk_score": float(score_lookup.get(s, 0.0)),
                }
            )
    neighbors.sort(key=lambda x: (-x["risk_score"], -x["total_amount"]))

    related_cycles = [c for c in bundle.cycles if account_id in c["nodes"]][:8]
    related_chains = [c for c in bundle.multihop_chains if account_id in c["nodes"]][:8]

    return {
        "profile": profile,
        "is_seeded": account_id in bundle.manual_seeds,
        "seed_value": bundle.manual_seeds.get(account_id),
        "neighbors": neighbors[:30],
        "related_cycles": related_cycles,
        "related_chains": related_chains,
        "recent_transactions": recent_tx[
            ["tx_id", "timestamp", "source_account", "target_account", "amount", "channel", "device_id", "ip_prefix"]
        ].to_dict(orient="records"),
    }


@app.get("/api/cycles")
def get_cycles() -> Dict:
    bundle = _ensure_loaded()
    return {"total": len(bundle.cycles), "cycles": bundle.cycles}


@app.get("/api/multihop")
def get_multihop() -> Dict:
    bundle = _ensure_loaded()
    return {"total": len(bundle.multihop_chains), "chains": bundle.multihop_chains}


@app.get("/api/communities")
def get_communities() -> Dict:
    bundle = _ensure_loaded()
    return {"total": len(bundle.communities), "communities": bundle.communities}


@app.post("/api/propagate/seed")
def update_risk_seed(req: SeedRequest) -> Dict:
    """Interactively seed or clear confirmed risk on an account and re-propagate."""
    bundle = _ensure_loaded()
    seeds = dict(bundle.manual_seeds)

    if req.action == "clear":
        seeds.clear()
    elif req.action == "remove":
        if req.account_id:
            seeds.pop(req.account_id, None)
    else:
        if not req.account_id:
            raise HTTPException(status_code=400, detail="account_id is required when setting a seed")
        if req.account_id not in bundle.artifacts.graph:
            raise HTTPException(status_code=404, detail=f"Account '{req.account_id}' not found")
        seeds[req.account_id] = float(req.seed_risk)

    before_map = bundle.accounts_scored.set_index("account_id")["final_risk_score"].to_dict()
    updated = re_propagate_bundle(bundle, manual_seeds=seeds, config=state.config)
    state.bundle = updated

    after_df = updated.accounts_scored
    deltas = []
    for row in after_df.to_dict(orient="records"):
        aid = row["account_id"]
        delta = round(float(row["final_risk_score"]) - float(before_map.get(aid, 0.0)), 4)
        if abs(delta) >= 0.01:
            deltas.append(
                {
                    "account_id": aid,
                    "account_name": row["account_name"],
                    "new_risk": float(row["final_risk_score"]),
                    "delta": delta,
                    "predicted_role": row["predicted_role"],
                }
            )
    deltas.sort(key=lambda x: -abs(x["delta"]))

    return {
        "kpis": updated.summary_kpis(state.config),
        "manual_seeds": updated.manual_seeds,
        "impacted_accounts": deltas[:20],
    }


@app.post("/api/dataset/generate")
def regenerate_dataset(req: GenerateRequest) -> Dict:
    """Generate a fresh synthetic dataset and run full Argus Eyes analysis."""
    ds = generate_synthetic_dataset(seed=req.seed, num_normal_accounts=req.num_normal_accounts)
    state.bundle = run_analysis(ds.transactions, accounts_df=ds.accounts, config=state.config)
    state.dataset_name = f"Synthetic AML Dataset (Seed {req.seed}, {len(ds.accounts)} Accounts)"
    return {
        "dataset_name": state.dataset_name,
        "kpis": state.bundle.summary_kpis(state.config),
    }


@app.post("/api/dataset/upload")
def upload_csv_dataset(
    transactions_file: UploadFile = File(...),
    accounts_file: Optional[UploadFile] = File(default=None),
) -> Dict:
    """Upload custom transaction (and optional account metadata) CSV files for analysis."""
    try:
        tx_bytes = transactions_file.file.read()
        tx_df = pd.read_csv(io.BytesIO(tx_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse transactions CSV: {exc}")

    acc_df = None
    if accounts_file is not None and accounts_file.filename:
        try:
            acc_bytes = accounts_file.file.read()
            acc_df = pd.read_csv(io.BytesIO(acc_bytes))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse accounts CSV: {exc}")

    try:
        bundle = run_analysis(tx_df, accounts_df=acc_df, config=state.config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    state.bundle = bundle
    state.dataset_name = f"Uploaded: {transactions_file.filename}"
    return {
        "dataset_name": state.dataset_name,
        "kpis": bundle.summary_kpis(state.config),
    }


@app.get("/api/dataset/template", response_class=PlainTextResponse)
def download_csv_template() -> PlainTextResponse:
    """Provide a sample CSV template matching the expected input schema."""
    sample = (
        "tx_id,timestamp,source_account,target_account,amount,currency,channel,device_id,ip_prefix\n"
        "TX-100001,2026-11-01 09:05:00,ACC-SRC-01,ACC-MULE-01,3400.00,USD,INSTANT,DEV-A1,185.220.10\n"
        "TX-100002,2026-11-01 09:22:00,ACC-MULE-01,ACC-MULE-02,3290.00,USD,WALLET,DEV-SHARED,185.220.10\n"
        "TX-100003,2026-11-01 09:44:00,ACC-MULE-02,ACC-EXIT-01,3180.00,USD,WIRE,DEV-SHARED,185.220.10\n"
        "TX-100004,2026-11-01 10:15:00,ACC-EXIT-01,ACC-SRC-01,3100.00,USD,CRYPTO_RAMP,DEV-B9,91.204.14\n"
    )
    return PlainTextResponse(
        content=sample,
        headers={"Content-Disposition": "attachment; filename=argus_eyes_template.csv"},
    )


@app.get("/api/methodology")
def get_methodology() -> Dict:
    """Return structured assumptions, architecture notes, and limitations."""
    return {
        "system": __app_name__,
        "pipeline_stages": [
            {
                "stage": "1. Transaction Graph Construction",
                "summary": "Aggregates chronological transactions into a directed multi-attribute graph plus temporal turnaround (dwell-time), shared device/IP peer counts, pass-through ratio, and centrality metrics.",
            },
            {
                "stage": "2. Community Detection (Louvain)",
                "summary": "Projects log-volume and frequency weights onto an undirected graph and applies Louvain modularity clustering to isolate tight operational rings from normal retail/B2B clusters.",
            },
            {
                "stage": "3. Circular & Multi-Hop Analysis",
                "summary": "Decomposes Strongly Connected Components for bounded (3-6 hop) time-respecting cycles and executes chronological DFS for rapid multi-hop layering cascades (3-6 hops).",
            },
            {
                "stage": "4. AI Suspicious-Account Scoring",
                "summary": "Fuses an unsupervised Isolation Forest trained on 15 structural/temporal features with interpretable AML typology indicators and assigns an operational network role.",
            },
            {
                "stage": "5. Bidirectional Risk Propagation",
                "summary": "Solves a damped fixed-point equation over inflow-share (forward taint) and outflow-share (backward culpability) operators so sleeper/bridge accounts inherit risk from flagged neighbors.",
            },
        ],
        "assumptions": [
            "Transactions carry consistent account identifiers, positive numeric amounts, and parseable timestamps.",
            "Money-mule pass-through behavior exhibits higher inflow/outflow symmetry and shorter dwell times than typical personal or commercial accounts.",
            "Shared device IDs or IP prefixes across distinct accounts indicate potential coordinated control when paired with rapid fund transfers.",
            "Legitimate merchants with high fan-in are distinguished from illicit aggregators via account metadata (account_type, KYC tier, account age) and lower pass-through velocity.",
            "Risk propagation assumes larger inflow/outflow share from high-risk counterparties transfers proportionally higher guilt/taint.",
        ],
        "limitations": [
            "Off-platform cash-outs, external bank hops not present in the dataset, or cross-institution legs create blind spots in multi-hop tracing.",
            "Unlabeled / synthetic evaluation: the Isolation Forest operates unsupervised, so real-world deployment requires calibration against institution-specific SAR labels.",
            "Cycle and multi-hop searches are bounded to 3-6 hops and configurable time windows to prevent combinatorial blowup on ultra-dense hubs.",
            "Accounts using completely clean, unshared devices with long (>72h) multi-week dwell times may evade rapid-layering heuristics and rely on community/propagation signals.",
            "In-memory graph representation is tuned for prototype scale (thousands to tens of thousands of transactions); production scale (>10M txns/day) requires distributed graph storage.",
        ],
    }
