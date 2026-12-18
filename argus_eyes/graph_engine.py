"""Transaction graph construction and structural/temporal feature extraction."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from .config import ArgusConfig


REQUIRED_TX_COLUMNS = {"source_account", "target_account", "amount", "timestamp"}


@dataclass
class GraphArtifacts:
    """Holds the constructed directed graph, chronological edge records, and node features."""

    graph: nx.DiGraph
    undirected_graph: nx.Graph
    tx_df: pd.DataFrame
    node_features: pd.DataFrame
    edge_tx_map: Dict[Tuple[str, str], List[Dict]]
    shared_device_accounts: Dict[str, int]
    shared_ip_accounts: Dict[str, int]


def validate_and_normalize_transactions(tx_df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and normalize types/timestamps."""
    df = tx_df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = REQUIRED_TX_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required transaction columns: {sorted(missing)}")

    if "tx_id" not in df.columns:
        df["tx_id"] = [f"TX-{i+1:06d}" for i in range(len(df))]
    if "currency" not in df.columns:
        df["currency"] = "USD"
    if "channel" not in df.columns:
        df["channel"] = "TRANSFER"
    if "device_id" not in df.columns:
        df["device_id"] = ""
    if "ip_prefix" not in df.columns:
        df["ip_prefix"] = ""

    df["source_account"] = df["source_account"].astype(str).str.strip()
    df["target_account"] = df["target_account"].astype(str).str.strip()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["ts_dt"] = pd.to_datetime(df["timestamp"], errors="coerce")

    df = df.dropna(subset=["source_account", "target_account", "amount", "ts_dt"]).copy()
    df = df[(df["amount"] > 0) & (df["source_account"] != df["target_account"])].copy()
    df["ts_epoch"] = df["ts_dt"].astype("int64") // 10**9
    df["timestamp"] = df["ts_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["device_id"] = df["device_id"].fillna("").astype(str)
    df["ip_prefix"] = df["ip_prefix"].fillna("").astype(str)
    df["channel"] = df["channel"].fillna("TRANSFER").astype(str)

    return df.sort_values("ts_epoch").reset_index(drop=True)


def _compute_dwell_times(
    in_events: List[Tuple[int, float]],
    out_events: List[Tuple[int, float]],
) -> Tuple[float, float, int]:
    """Compute chronological turnaround times (minutes) between inflows and outflows.

    For each incoming transaction, finds the earliest subsequent outgoing transaction
    within 72 hours (4320 minutes) as a proxy for rapid pass-through forwarding.
    """
    if not in_events or not out_events:
        return 9999.0, 9999.0, 0

    in_sorted = sorted(in_events, key=lambda x: x[0])
    out_sorted = sorted(out_events, key=lambda x: x[0])

    dwells: List[float] = []
    rapid_count = 0
    j = 0
    n_out = len(out_sorted)

    for t_in, _ in in_sorted:
        while j < n_out and out_sorted[j][0] < t_in:
            j += 1
        if j < n_out:
            gap_mins = (out_sorted[j][0] - t_in) / 60.0
            if gap_mins <= 4320.0:
                dwells.append(gap_mins)
                if gap_mins <= 120.0:
                    rapid_count += 1

    if not dwells:
        return 9999.0, 9999.0, 0

    return float(np.min(dwells)), float(np.median(dwells)), rapid_count


def build_transaction_graph(
    tx_df: pd.DataFrame,
    accounts_df: Optional[pd.DataFrame] = None,
    config: Optional[ArgusConfig] = None,
) -> GraphArtifacts:
    """Construct aggregated directed & undirected graphs plus node behavioral features."""
    cfg = config or ArgusConfig()
    df = validate_and_normalize_transactions(tx_df)

    all_nodes = sorted(set(df["source_account"]).union(set(df["target_account"])))

    acc_meta: Dict[str, Dict] = {}
    if accounts_df is not None and not accounts_df.empty:
        acc_clean = accounts_df.copy()
        acc_clean.columns = [str(c).strip().lower() for c in acc_clean.columns]
        for row in acc_clean.to_dict(orient="records"):
            aid = str(row.get("account_id", "")).strip()
            if aid:
                acc_meta[aid] = row
                if aid not in all_nodes:
                    all_nodes.append(aid)
        all_nodes = sorted(set(all_nodes))

    g = nx.DiGraph()
    for node in all_nodes:
        meta = acc_meta.get(node, {})
        g.add_node(
            node,
            account_name=str(meta.get("account_name", node)),
            account_type=str(meta.get("account_type", "Unknown")),
            country=str(meta.get("country", "UNK")),
            kyc_tier=str(meta.get("kyc_tier", "Tier-2")),
            account_age_days=float(meta.get("account_age_days", 365.0) or 365.0),
            declared_monthly_income=float(meta.get("declared_monthly_income", 5000.0) or 5000.0),
        )

    edge_tx_map: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    node_in_events: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    node_out_events: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    node_all_ts: Dict[str, List[int]] = defaultdict(list)
    node_channels: Dict[str, set] = defaultdict(set)
    device_to_accounts: Dict[str, set] = defaultdict(set)
    ip_to_accounts: Dict[str, set] = defaultdict(set)
    account_devices: Dict[str, set] = defaultdict(set)
    account_ips: Dict[str, set] = defaultdict(set)

    for row in df.to_dict(orient="records"):
        u = row["source_account"]
        v = row["target_account"]
        amt = float(row["amount"])
        ts_e = int(row["ts_epoch"])
        ch = row["channel"]
        dev = row["device_id"]
        ip = row["ip_prefix"]

        edge_tx_map[(u, v)].append(
            {
                "tx_id": row["tx_id"],
                "timestamp": row["timestamp"],
                "ts_epoch": ts_e,
                "source_account": u,
                "target_account": v,
                "amount": amt,
                "channel": ch,
                "device_id": dev,
                "ip_prefix": ip,
            }
        )
        node_out_events[u].append((ts_e, amt))
        node_in_events[v].append((ts_e, amt))
        node_all_ts[u].append(ts_e)
        node_all_ts[v].append(ts_e)
        node_channels[u].add(ch)
        node_channels[v].add(ch)

        if dev:
            device_to_accounts[dev].add(u)
            account_devices[u].add(dev)
        if ip:
            ip_to_accounts[ip].add(u)
            account_ips[u].add(ip)

    # Populate aggregated directed edges
    for (u, v), events in edge_tx_map.items():
        amounts = [e["amount"] for e in events]
        times = [e["ts_epoch"] for e in events]
        span_hours = (max(times) - min(times)) / 3600.0 if len(times) > 1 else 0.0
        channels = sorted({e["channel"] for e in events})
        total_amt = float(sum(amounts))

        g.add_edge(
            u,
            v,
            tx_count=len(events),
            total_amount=round(total_amt, 2),
            avg_amount=round(float(np.mean(amounts)), 2),
            max_amount=round(float(np.max(amounts)), 2),
            min_ts=int(min(times)),
            max_ts=int(max(times)),
            time_span_hours=round(span_hours, 2),
            channels=channels,
            weight=float(np.log1p(total_amt) * (1.0 + 0.15 * len(events))),
        )

    # Undirected projection for community detection & clustering metrics
    ug = nx.Graph()
    ug.add_nodes_from(g.nodes(data=True))
    for u, v, data in g.edges(data=True):
        w = float(data["weight"])
        if ug.has_edge(u, v):
            ug[u][v]["weight"] += w
            ug[u][v]["total_amount"] += data["total_amount"]
            ug[u][v]["tx_count"] += data["tx_count"]
        else:
            ug.add_edge(
                u,
                v,
                weight=w,
                total_amount=data["total_amount"],
                tx_count=data["tx_count"],
            )

    # Centrality metrics
    pagerank = nx.pagerank(g, weight="total_amount") if g.number_of_edges() > 0 else {n: 0.0 for n in g.nodes()}
    k_sample = min(len(g.nodes()), 120)
    betweenness = (
        nx.betweenness_centrality(g, k=k_sample, seed=cfg.random_seed, normalized=True)
        if g.number_of_edges() > 0
        else {n: 0.0 for n in g.nodes()}
    )
    clustering = nx.clustering(ug)

    shared_device_accounts: Dict[str, int] = {}
    shared_ip_accounts: Dict[str, int] = {}
    global_t_min = int(df["ts_epoch"].min()) if len(df) else 0
    global_t_max = int(df["ts_epoch"].max()) if len(df) else 1
    total_days = max(1.0, (global_t_max - global_t_min) / 86400.0)

    feature_rows: List[Dict] = []
    for node in all_nodes:
        in_deg = g.in_degree(node)
        out_deg = g.out_degree(node)
        total_in = sum(g[u][node]["total_amount"] for u in g.predecessors(node))
        total_out = sum(g[node][v]["total_amount"] for v in g.successors(node))
        in_tx_cnt = sum(g[u][node]["tx_count"] for u in g.predecessors(node))
        out_tx_cnt = sum(g[node][v]["tx_count"] for v in g.successors(node))

        total_vol = total_in + total_out
        if total_in > 0 and total_out > 0:
            pass_through = min(total_in, total_out) / max(total_in, total_out)
            net_flow_ratio = abs(total_in - total_out) / total_vol
        else:
            pass_through = 0.0
            net_flow_ratio = 1.0

        min_dwell, med_dwell, rapid_hops = _compute_dwell_times(
            node_in_events.get(node, []),
            node_out_events.get(node, []),
        )

        # Shared device/IP peers (other accounts using same device or IP prefix)
        dev_peers = set()
        for dev in account_devices.get(node, set()):
            dev_peers.update(device_to_accounts[dev])
        dev_peers.discard(node)
        shared_dev_cnt = len(dev_peers)
        shared_device_accounts[node] = shared_dev_cnt

        ip_peers = set()
        for ip in account_ips.get(node, set()):
            ip_peers.update(ip_to_accounts[ip])
        ip_peers.discard(node)
        shared_ip_cnt = len(ip_peers)
        shared_ip_accounts[node] = shared_ip_cnt

        # Temporal burstiness (CV of inter-transaction intervals)
        ts_list = sorted(node_all_ts.get(node, []))
        if len(ts_list) >= 3:
            diffs = np.diff(ts_list) / 3600.0
            mean_diff = float(np.mean(diffs))
            burstiness = float(np.std(diffs) / (mean_diff + 1e-6))
            active_span_days = max(0.05, (ts_list[-1] - ts_list[0]) / 86400.0)
        else:
            burstiness = 0.0
            active_span_days = total_days

        tx_velocity = (in_tx_cnt + out_tx_cnt) / max(1.0, active_span_days)

        # Reciprocity: fraction of neighbors with bidirectional edges
        nbrs = set(g.predecessors(node)).union(set(g.successors(node)))
        bi_nbrs = sum(1 for nb in nbrs if g.has_edge(node, nb) and g.has_edge(nb, node))
        reciprocity = bi_nbrs / max(1, len(nbrs))

        # Structuring / smurfing indicator: inbound/outbound clustered in $800-$1500 or $1500-$5000
        node_amts = [a for _, a in node_in_events.get(node, [])] + [a for _, a in node_out_events.get(node, [])]
        sub_threshold_ratio = (
            sum(1 for a in node_amts if 850.0 <= a <= 1500.0) / len(node_amts)
            if node_amts
            else 0.0
        )

        # Volume vs declared monthly income mismatch
        n_attrs = g.nodes[node]
        decl_income = max(500.0, float(n_attrs["declared_monthly_income"]))
        volume_income_ratio = (total_vol / max(1.0, total_days / 30.0)) / decl_income

        # Fan-in vs fan-out asymmetry
        fan_asymmetry = (in_deg - out_deg) / max(1, in_deg + out_deg)

        feature_rows.append(
            {
                "account_id": node,
                "account_name": n_attrs["account_name"],
                "account_type": n_attrs["account_type"],
                "country": n_attrs["country"],
                "kyc_tier": n_attrs["kyc_tier"],
                "account_age_days": n_attrs["account_age_days"],
                "declared_monthly_income": decl_income,
                "in_degree": in_deg,
                "out_degree": out_deg,
                "in_tx_count": in_tx_cnt,
                "out_tx_count": out_tx_cnt,
                "total_in": round(total_in, 2),
                "total_out": round(total_out, 2),
                "total_volume": round(total_vol, 2),
                "pass_through_ratio": round(pass_through, 4),
                "net_flow_ratio": round(net_flow_ratio, 4),
                "min_dwell_mins": round(min_dwell, 2),
                "median_dwell_mins": round(med_dwell, 2),
                "rapid_turnaround_count": rapid_hops,
                "shared_device_peers": shared_dev_cnt,
                "shared_ip_peers": shared_ip_cnt,
                "channel_diversity": len(node_channels.get(node, set())),
                "burstiness": round(burstiness, 4),
                "tx_velocity_per_day": round(tx_velocity, 4),
                "reciprocity": round(reciprocity, 4),
                "sub_threshold_ratio": round(sub_threshold_ratio, 4),
                "volume_income_ratio": round(volume_income_ratio, 4),
                "fan_asymmetry": round(fan_asymmetry, 4),
                "pagerank": round(float(pagerank.get(node, 0.0)), 6),
                "betweenness": round(float(betweenness.get(node, 0.0)), 6),
                "clustering_coeff": round(float(clustering.get(node, 0.0)), 4),
            }
        )

    feat_df = pd.DataFrame(feature_rows)
    return GraphArtifacts(
        graph=g,
        undirected_graph=ug,
        tx_df=df,
        node_features=feat_df,
        edge_tx_map=dict(edge_tx_map),
        shared_device_accounts=shared_device_accounts,
        shared_ip_accounts=shared_ip_accounts,
    )
