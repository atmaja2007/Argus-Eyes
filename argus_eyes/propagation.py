"""Bidirectional attenuated graph risk propagation for Argus Eyes."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import ArgusConfig
from .graph_engine import GraphArtifacts


def propagate_risk(
    artifacts: GraphArtifacts,
    scored_df: pd.DataFrame,
    manual_seeds: Optional[Dict[str, float]] = None,
    config: Optional[ArgusConfig] = None,
) -> pd.DataFrame:
    """Propagate risk across directed money flows using inflow-share & outflow-share operators.

    Forward taint: if a large fraction of node v's incoming funds came from high-risk u,
    v inherits propagated risk.
    Backward taint: if a large fraction of node u's outgoing funds went to high-risk v,
    u inherits upstream culpability/compromise risk.
    """
    cfg = config or ArgusConfig()
    df = scored_df.copy()
    if df.empty:
        return df

    g = artifacts.graph
    nodes = df["account_id"].tolist()
    n = len(nodes)
    node_idx = {aid: i for i, aid in enumerate(nodes)}

    base_risk = df["intrinsic_risk_score"].to_numpy(dtype=float).copy()
    if manual_seeds:
        for aid, seed_val in manual_seeds.items():
            if aid in node_idx:
                idx = node_idx[aid]
                base_risk[idx] = max(base_risk[idx], float(np.clip(seed_val, 0.0, 1.0)))

    # Build dense/sparse transition weights (n ~ hundreds to low thousands; fast numpy iteration)
    m_in = np.zeros((n, n), dtype=float)   # M_in[v, u] = share of v's inflow from u
    m_out = np.zeros((n, n), dtype=float)  # M_out[u, v] = share of u's outflow to v

    total_in_map = {aid: sum(g[p][aid]["total_amount"] for p in g.predecessors(aid)) for aid in nodes}
    total_out_map = {aid: sum(g[aid][s]["total_amount"] for s in g.successors(aid)) for aid in nodes}

    for u, v, data in g.edges(data=True):
        if u not in node_idx or v not in node_idx:
            continue
        iu, iv = node_idx[u], node_idx[v]
        amt = float(data["total_amount"])
        # Dampen tiny edges (< $250) so incidental small transfers don't cause noisy taint
        amt_reliability = 1.0 - np.exp(-amt / 600.0)

        v_in = total_in_map.get(v, 0.0)
        if v_in > 0:
            m_in[iv, iu] = (amt / v_in) * amt_reliability

        u_out = total_out_map.get(u, 0.0)
        if u_out > 0:
            m_out[iu, iv] = (amt / u_out) * amt_reliability

    w_fwd = cfg.propagation_forward_weight
    w_bwd = cfg.propagation_backward_weight
    op = np.zeros((n, n), dtype=float)
    for i, aid in enumerate(nodes):
        has_in = total_in_map.get(aid, 0.0) > 0
        has_out = total_out_map.get(aid, 0.0) > 0
        if has_in and has_out:
            w_norm = max(1e-9, w_fwd + w_bwd)
            op[i] = (w_fwd / w_norm) * m_in[i] + (w_bwd / w_norm) * m_out[i]
        elif has_in:
            op[i] = m_in[i]
        elif has_out:
            op[i] = m_out[i]

    lam = cfg.propagation_damping
    r_curr = base_risk.copy()

    for _ in range(cfg.propagation_max_iter):
        r_nbr = op @ r_curr
        r_next = np.maximum(base_risk, (1.0 - lam) * base_risk + lam * r_nbr)
        r_next = np.clip(r_next, 0.0, 1.0)
        if np.max(np.abs(r_next - r_curr)) < cfg.propagation_tol:
            r_curr = r_next
            break
        r_curr = r_next

    # Compute explainable top propagation contributors for every node
    contribs_list: List[List[Dict]] = []
    for i, aid in enumerate(nodes):
        row_weights = op[i]
        nz = np.where(row_weights > 0.01)[0]
        contribs: List[Dict] = []
        for j in nz:
            if i == j:
                continue
            impact = float(lam * row_weights[j] * r_curr[j])
            if impact >= 0.03:
                nb_id = nodes[j]
                direction = "inflow_from" if m_in[i, j] >= m_out[i, j] else "outflow_to"
                share = float(m_in[i, j] if direction == "inflow_from" else m_out[i, j])
                contribs.append(
                    {
                        "neighbor_id": nb_id,
                        "direction": direction,
                        "flow_share": round(share, 3),
                        "neighbor_risk": round(float(r_curr[j]), 4),
                        "risk_contribution": round(impact, 4),
                    }
                )
        contribs.sort(key=lambda c: -c["risk_contribution"])
        contribs_list.append(contribs[:4])

    df["seeded_risk_score"] = np.round(base_risk, 4)
    df["final_risk_score"] = np.round(r_curr, 4)
    df["network_uplift"] = np.round(np.maximum(0.0, r_curr - base_risk), 4)
    df["propagation_sources"] = contribs_list
    df["is_suspicious"] = df["final_risk_score"] >= cfg.suspicious_score_threshold
    df["risk_tier"] = pd.cut(
        df["final_risk_score"],
        bins=[-0.01, 0.35, cfg.suspicious_score_threshold, cfg.high_risk_threshold, 1.01],
        labels=["Low", "Moderate", "High", "Critical"],
    ).astype(str)

    # Upgrade role if dormant/quiet node got flagged purely via propagation
    updated_roles: List[str] = []
    for row in df.to_dict(orient="records"):
        role = row["predicted_role"]
        if role == "Normal" and row["final_risk_score"] >= cfg.suspicious_score_threshold:
            role = "Propagated Risk Associate"
        updated_roles.append(role)
    df["predicted_role"] = updated_roles

    return df.sort_values("final_risk_score", ascending=False).reset_index(drop=True)
