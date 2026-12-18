"""Circular transaction detection and multi-hop rapid layering analysis."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np

from .config import ArgusConfig
from .graph_engine import GraphArtifacts


def _find_bounded_cycles_in_scc(
    sub_g: nx.DiGraph,
    min_len: int,
    max_len: int,
    max_raw_cycles: int = 400,
) -> List[List[str]]:
    """Find unique canonical elementary cycles of length [min_len, max_len] in an SCC."""
    nodes = sorted(sub_g.nodes())
    adj = {u: sorted(sub_g.successors(u)) for u in nodes}
    cycles: List[List[str]] = []
    seen_canonical: Set[Tuple[str, ...]] = set()

    for start in nodes:
        if len(cycles) >= max_raw_cycles:
            break
        # Restrict DFS to nodes >= start to guarantee canonical minimum start node
        allowed = {n for n in nodes if n >= start}
        stack: List[str] = [start]
        visited: Set[str] = {start}

        def dfs(curr: str) -> None:
            if len(cycles) >= max_raw_cycles:
                return
            for nxt in adj.get(curr, []):
                if nxt not in allowed:
                    continue
                if nxt == start:
                    if len(stack) >= min_len:
                        tup = tuple(stack)
                        if tup not in seen_canonical:
                            seen_canonical.add(tup)
                            cycles.append(list(stack))
                elif nxt not in visited and len(stack) < max_len:
                    visited.add(nxt)
                    stack.append(nxt)
                    dfs(nxt)
                    stack.pop()
                    visited.remove(nxt)

        dfs(start)

    return cycles


def _match_temporal_cycle(
    cycle_nodes: List[str],
    edge_tx_map: Dict[Tuple[str, str], List[Dict]],
    window_secs: float,
) -> Optional[Dict]:
    """Check if a cycle of nodes has a time-respecting (or tightly clustered) transaction sequence."""
    k = len(cycle_nodes)
    edge_lists = [sorted(edge_tx_map.get((cycle_nodes[i], cycle_nodes[(i + 1) % k]), []), key=lambda x: x["ts_epoch"]) for i in range(k)]
    if any(not el for el in edge_lists):
        return None

    best_match: Optional[Dict] = None

    # Try rotating start index to find the tightest chronological loop
    for rot in range(k):
        rotated_edges = edge_lists[rot:] + edge_lists[:rot]
        rotated_nodes = cycle_nodes[rot:] + cycle_nodes[:rot]
        first_events = rotated_edges[0]

        for start_ev in first_events:
            chosen = [start_ev]
            curr_t = start_ev["ts_epoch"]
            valid = True
            for step in range(1, k):
                cand_list = rotated_edges[step]
                # Find earliest event on this edge at or after curr_t within window
                found = None
                for ev in cand_list:
                    if ev["ts_epoch"] >= curr_t and (ev["ts_epoch"] - start_ev["ts_epoch"]) <= window_secs:
                        found = ev
                        break
                if found is None:
                    valid = False
                    break
                chosen.append(found)
                curr_t = found["ts_epoch"]

            if not valid:
                continue

            amts = [e["amount"] for e in chosen]
            min_amt, max_amt = min(amts), max(amts)
            conservation = min_amt / max(1e-6, max_amt)
            if conservation < 0.35:
                continue

            duration_hours = max(0.05, (chosen[-1]["ts_epoch"] - chosen[0]["ts_epoch"]) / 3600.0)
            total_vol = float(sum(amts))
            score = float(
                np.clip(
                    0.42 * conservation
                    + 0.28 * (1.0 - min(1.0, duration_hours / (window_secs / 3600.0)))
                    + 0.15 * min(1.0, k / 5.0)
                    + 0.15 * min(1.0, np.log1p(total_vol) / 13.0),
                    0.0,
                    1.0,
                )
            )
            if best_match is None or score > best_match["suspicion_score"]:
                best_match = {
                    "nodes": rotated_nodes,
                    "length": k,
                    "is_chronological": True,
                    "duration_hours": round(duration_hours, 2),
                    "total_volume": round(total_vol, 2),
                    "avg_amount": round(float(np.mean(amts)), 2),
                    "conservation_ratio": round(float(conservation), 4),
                    "suspicion_score": round(score, 4),
                    "hops": [
                        {
                            "tx_id": e["tx_id"],
                            "source_account": e["source_account"],
                            "target_account": e["target_account"],
                            "amount": e["amount"],
                            "timestamp": e["timestamp"],
                            "channel": e["channel"],
                        }
                        for e in chosen
                    ],
                }

    return best_match


def detect_circular_transactions(
    artifacts: GraphArtifacts,
    config: Optional[ArgusConfig] = None,
) -> List[Dict]:
    """Identify time-respecting circular fund loops (wash trading / round-tripping)."""
    cfg = config or ArgusConfig()
    g = artifacts.graph
    window_secs = cfg.cycle_time_window_hours * 3600.0

    # Only nodes inside non-trivial SCCs can form directed cycles
    sccs = [c for c in nx.strongly_connected_components(g) if len(c) >= cfg.min_cycle_length]
    detected: List[Dict] = []
    seen_node_sets: Set[Tuple[str, ...]] = set()

    for scc in sccs:
        sub_g = g.subgraph(scc)
        if sub_g.number_of_nodes() > cfg.cycle_candidate_top_k_nodes:
            # Focus on nodes with highest pass-through / volume in huge SCCs
            ranked = sorted(
                sub_g.nodes(),
                key=lambda n: sum(sub_g[u][n]["total_amount"] for u in sub_g.predecessors(n)),
                reverse=True,
            )[: cfg.cycle_candidate_top_k_nodes]
            sub_g = sub_g.subgraph(ranked)

        raw_cycles = _find_bounded_cycles_in_scc(
            sub_g,
            min_len=cfg.min_cycle_length,
            max_len=cfg.max_cycle_length,
        )
        for cyc_nodes in raw_cycles:
            match = _match_temporal_cycle(cyc_nodes, artifacts.edge_tx_map, window_secs)
            if match is None:
                continue
            key = tuple(sorted(match["nodes"])) + (match["length"],)
            if key in seen_node_sets:
                continue
            seen_node_sets.add(key)
            detected.append(match)

    detected.sort(key=lambda c: (-c["suspicion_score"], -c["total_volume"]))
    for idx, cyc in enumerate(detected[: cfg.max_cycles_reported], start=1):
        cyc["cycle_id"] = f"CYC-{idx:03d}"

    return detected[: cfg.max_cycles_reported]


def detect_multihop_chains(
    artifacts: GraphArtifacts,
    config: Optional[ArgusConfig] = None,
) -> List[Dict]:
    """Trace time-respecting rapid multi-hop layering paths (3 to 6 hops)."""
    cfg = config or ArgusConfig()
    df = artifacts.tx_df
    if df.empty:
        return []

    max_delay_secs = int(cfg.multihop_max_hop_delay_hours * 3600)

    # Build chronological outgoing adjacency per node for binary search
    out_adj: Dict[str, List[Dict]] = defaultdict(list)
    out_times: Dict[str, List[int]] = defaultdict(list)
    for row in df.to_dict(orient="records"):
        u = row["source_account"]
        out_adj[u].append(
            {
                "tx_id": row["tx_id"],
                "source_account": u,
                "target_account": row["target_account"],
                "amount": float(row["amount"]),
                "ts_epoch": int(row["ts_epoch"]),
                "timestamp": row["timestamp"],
                "channel": row["channel"],
            }
        )
    for u, evs in out_adj.items():
        evs.sort(key=lambda x: x["ts_epoch"])
        out_times[u] = [e["ts_epoch"] for e in evs]

    # Select candidate seed accounts likely to originate or relay layering chains
    feat = artifacts.node_features.copy()
    feat["seed_priority"] = (
        feat["out_degree"] * 0.2
        + feat["rapid_turnaround_count"] * 1.5
        + feat["pass_through_ratio"] * 2.0
        + np.log1p(feat["total_out"]) * 0.4
    )
    seed_nodes = (
        feat[feat["out_tx_count"] > 0]
        .sort_values("seed_priority", ascending=False)["account_id"]
        .head(cfg.multihop_seed_top_k_nodes)
        .tolist()
    )

    raw_chains: List[Dict] = []

    def dfs_chain(
        curr_node: str,
        curr_time: int,
        curr_amt: float,
        path_nodes: List[str],
        path_edges: List[Dict],
        visited: Set[str],
    ) -> None:
        if len(raw_chains) >= 1200:
            return
        hop_count = len(path_edges)
        if hop_count >= cfg.min_multihop_length:
            t_start = path_edges[0]["ts_epoch"]
            t_end = path_edges[-1]["ts_epoch"]
            elapsed_hours = max(0.05, (t_end - t_start) / 3600.0)
            init_amt = path_edges[0]["amount"]
            final_amt = path_edges[-1]["amount"]
            retention = final_amt / max(1e-6, init_amt)
            dwells = [
                (path_edges[i + 1]["ts_epoch"] - path_edges[i]["ts_epoch"]) / 60.0
                for i in range(len(path_edges) - 1)
            ]
            med_dwell = float(np.median(dwells)) if dwells else 0.0
            channels = {e["channel"] for e in path_edges}
            velocity = init_amt / max(0.25, elapsed_hours)

            score = float(
                np.clip(
                    0.30 * min(1.0, hop_count / 5.0)
                    + 0.25 * (1.0 - min(1.0, med_dwell / (cfg.multihop_max_hop_delay_hours * 60.0)))
                    + 0.22 * min(1.0, retention)
                    + 0.13 * min(1.0, len(channels) / 3.0)
                    + 0.10 * min(1.0, np.log1p(velocity) / 10.0),
                    0.0,
                    1.0,
                )
            )
            raw_chains.append(
                {
                    "nodes": list(path_nodes),
                    "hop_count": hop_count,
                    "source_account": path_nodes[0],
                    "exit_account": path_nodes[-1],
                    "initial_amount": round(init_amt, 2),
                    "final_amount": round(final_amt, 2),
                    "retention_ratio": round(float(retention), 4),
                    "elapsed_hours": round(elapsed_hours, 2),
                    "median_hop_dwell_mins": round(med_dwell, 2),
                    "channel_switches": len(channels),
                    "layering_score": round(score, 4),
                    "hops": [
                        {
                            "hop_index": idx + 1,
                            "tx_id": e["tx_id"],
                            "source_account": e["source_account"],
                            "target_account": e["target_account"],
                            "amount": e["amount"],
                            "timestamp": e["timestamp"],
                            "channel": e["channel"],
                            "dwell_from_prev_mins": round(dwells[idx - 1], 2) if idx > 0 else 0.0,
                        }
                        for idx, e in enumerate(path_edges)
                    ],
                }
            )

        if hop_count >= cfg.max_multihop_length:
            return

        cand_list = out_adj.get(curr_node, [])
        if not cand_list:
            return
        times_list = out_times[curr_node]
        idx = bisect_left(times_list, curr_time)

        checked = 0
        while idx < len(cand_list) and cand_list[idx]["ts_epoch"] <= curr_time + max_delay_secs:
            ev = cand_list[idx]
            idx += 1
            nxt = ev["target_account"]
            if nxt in visited:
                continue
            ratio = ev["amount"] / max(1e-6, curr_amt)
            if cfg.multihop_min_amount_ratio <= ratio <= cfg.multihop_max_amount_ratio:
                visited.add(nxt)
                path_nodes.append(nxt)
                path_edges.append(ev)
                dfs_chain(nxt, ev["ts_epoch"], ev["amount"], path_nodes, path_edges, visited)
                path_edges.pop()
                path_nodes.pop()
                visited.remove(nxt)
                checked += 1
                if checked >= 6:
                    break

    for seed in seed_nodes:
        # Start from significant outflows (>= $500) to avoid noise micro-retail chains
        for ev in out_adj.get(seed, []):
            if ev["amount"] < 500.0:
                continue
            nxt = ev["target_account"]
            dfs_chain(
                nxt,
                ev["ts_epoch"],
                ev["amount"],
                [seed, nxt],
                [ev],
                {seed, nxt},
            )

    # Deduplicate overlapping chains: keep highest-scoring chain per (node_tuple) and limit per (src, exit)
    raw_chains.sort(key=lambda c: (-c["layering_score"], -c["hop_count"], -c["initial_amount"]))
    unique_chains: List[Dict] = []
    seen_paths: Set[Tuple[str, ...]] = set()
    pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)

    for ch in raw_chains:
        p_key = tuple(ch["nodes"])
        pair_key = (ch["source_account"], ch["exit_account"])
        if p_key in seen_paths or pair_counts[pair_key] >= 2:
            continue
        seen_paths.add(p_key)
        pair_counts[pair_key] += 1
        unique_chains.append(ch)
        if len(unique_chains) >= cfg.max_multihop_chains_reported:
            break

    for idx, ch in enumerate(unique_chains, start=1):
        ch["chain_id"] = f"CHN-{idx:03d}"

    return unique_chains
