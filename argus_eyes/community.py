"""Community detection and network ring characterization for Argus Eyes."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from .config import ArgusConfig
from .graph_engine import GraphArtifacts


def detect_communities(
    artifacts: GraphArtifacts,
    config: Optional[ArgusConfig] = None,
) -> Tuple[Dict[str, int], List[Dict]]:
    """Run Louvain modularity clustering on the weighted transaction graph."""
    cfg = config or ArgusConfig()
    ug = artifacts.undirected_graph

    if ug.number_of_nodes() == 0:
        return {}, []

    if ug.number_of_edges() == 0:
        raw_comms = [{n} for n in ug.nodes()]
    else:
        raw_comms = list(
            nx.community.louvain_communities(
                ug,
                weight="weight",
                resolution=cfg.louvain_resolution,
                seed=cfg.random_seed,
            )
        )

    # Sort deterministically by size descending then lexicographically
    raw_comms.sort(key=lambda c: (-len(c), min(c)))

    node_to_comm: Dict[str, int] = {}
    for cid, members in enumerate(raw_comms, start=1):
        for m in members:
            node_to_comm[m] = cid

    feat_idx = artifacts.node_features.set_index("account_id")
    g = artifacts.graph

    summaries: List[Dict] = []
    for cid, members in enumerate(raw_comms, start=1):
        member_list = sorted(members)
        sub_g = g.subgraph(member_list)
        internal_edges = sub_g.number_of_edges()
        possible_edges = max(1, len(member_list) * (len(member_list) - 1))
        internal_density = internal_edges / possible_edges

        internal_vol = sum(d["total_amount"] for _, _, d in sub_g.edges(data=True))
        total_comm_vol = 0.0
        external_vol = 0.0
        for u in member_list:
            for _, v, d in g.out_edges(u, data=True):
                total_comm_vol += d["total_amount"]
                if v not in members:
                    external_vol += d["total_amount"]
            for p, _, d in g.in_edges(u, data=True):
                if p not in members:
                    total_comm_vol += d["total_amount"]
                    external_vol += d["total_amount"]

        insularity = internal_vol / max(1.0, internal_vol + external_vol)

        sub_feats = feat_idx.loc[feat_idx.index.intersection(member_list)]
        avg_pass_through = float(sub_feats["pass_through_ratio"].mean()) if len(sub_feats) else 0.0
        rapid_nodes = int((sub_feats["min_dwell_mins"] <= cfg.rapid_dwell_minutes).sum()) if len(sub_feats) else 0
        shared_dev_nodes = int((sub_feats["shared_device_peers"] > 0).sum()) if len(sub_feats) else 0
        young_accounts = int((sub_feats["account_age_days"] <= 90).sum()) if len(sub_feats) else 0

        summaries.append(
            {
                "community_id": cid,
                "size": len(member_list),
                "members": member_list,
                "internal_edges": internal_edges,
                "internal_density": round(float(internal_density), 4),
                "internal_volume": round(float(internal_vol), 2),
                "external_volume": round(float(external_vol), 2),
                "insularity_ratio": round(float(insularity), 4),
                "avg_pass_through": round(avg_pass_through, 4),
                "rapid_turnaround_nodes": rapid_nodes,
                "shared_device_nodes": shared_dev_nodes,
                "young_account_count": young_accounts,
                # Enriched after cycle/multihop/propagation steps
                "cycle_count": 0,
                "multihop_count": 0,
                "mean_risk_score": 0.0,
                "max_risk_score": 0.0,
                "suspicious_member_count": 0,
                "community_risk_score": 0.0,
                "suspected_typology": "Normal Cluster",
            }
        )

    return node_to_comm, summaries


def enrich_communities(
    summaries: List[Dict],
    node_to_comm: Dict[str, int],
    scored_df: pd.DataFrame,
    cycles: List[Dict],
    multihop_chains: List[Dict],
    config: Optional[ArgusConfig] = None,
) -> List[Dict]:
    """Attach risk, cycle, and layering metrics to each community and classify ring typology."""
    cfg = config or ArgusConfig()
    score_map = scored_df.set_index("account_id").to_dict(orient="index")

    comm_cycle_counts: Dict[int, int] = {}
    for cyc in cycles:
        cids = {node_to_comm.get(n) for n in cyc["nodes"]}
        for cid in cids:
            if cid is not None:
                comm_cycle_counts[cid] = comm_cycle_counts.get(cid, 0) + 1

    comm_chain_counts: Dict[int, int] = {}
    for ch in multihop_chains:
        cids = {node_to_comm.get(n) for n in ch["nodes"]}
        for cid in cids:
            if cid is not None:
                comm_chain_counts[cid] = comm_chain_counts.get(cid, 0) + 1

    for comm in summaries:
        cid = comm["community_id"]
        members = comm["members"]
        risks = [float(score_map[m]["final_risk_score"]) for m in members if m in score_map]
        roles = [str(score_map[m].get("predicted_role", "Normal")) for m in members if m in score_map]

        mean_risk = float(np.mean(risks)) if risks else 0.0
        max_risk = float(np.max(risks)) if risks else 0.0
        susp_cnt = sum(1 for r in risks if r >= cfg.suspicious_score_threshold)
        cyc_cnt = comm_cycle_counts.get(cid, 0)
        chain_cnt = comm_chain_counts.get(cid, 0)

        # Community risk score combines mean risk, suspicious density, cycle & chain activity
        susp_ratio = susp_cnt / max(1, len(members))
        structural_boost = min(0.28, 0.06 * cyc_cnt + 0.04 * chain_cnt + 0.12 * (comm["shared_device_nodes"] / max(1, len(members))))
        comm_risk = float(np.clip(0.50 * mean_risk + 0.30 * max_risk * susp_ratio + structural_boost + 0.15 * comm["avg_pass_through"] * susp_ratio, 0.0, 1.0))

        # Typology classification
        if susp_cnt == 0 and comm_risk < 0.35:
            typology = "Normal Economic Cluster"
        elif cyc_cnt >= 2 or (cyc_cnt >= 1 and comm["insularity_ratio"] > 0.55):
            typology = "Circular Wash Ring"
        elif chain_cnt >= 2 and any(r == "Layering Intermediary" for r in roles):
            typology = "Multi-Hop Layering Cascade"
        elif comm["shared_device_nodes"] >= 2 and comm["rapid_turnaround_nodes"] >= 3:
            typology = "Mule Funnel & Smurfing Ring"
        elif susp_cnt >= 2 and any(r == "Ring Coordinator" for r in roles):
            typology = "Structuring Hub Network"
        elif susp_cnt >= 1 or comm_risk >= 0.42:
            typology = "Elevated-Risk Subnetwork"
        else:
            typology = "Normal Economic Cluster"

        comm["cycle_count"] = cyc_cnt
        comm["multihop_count"] = chain_cnt
        comm["mean_risk_score"] = round(mean_risk, 4)
        comm["max_risk_score"] = round(max_risk, 4)
        comm["suspicious_member_count"] = susp_cnt
        comm["community_risk_score"] = round(comm_risk, 4)
        comm["suspected_typology"] = typology

    summaries.sort(key=lambda c: (-c["community_risk_score"], -c["suspicious_member_count"], -c["size"]))
    return summaries
