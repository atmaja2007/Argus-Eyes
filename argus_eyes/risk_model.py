"""AI-based suspicious account identification and explainable role classification."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from .config import ArgusConfig
from .graph_engine import GraphArtifacts


def score_suspicious_accounts(
    artifacts: GraphArtifacts,
    cycles: List[Dict],
    multihop_chains: List[Dict],
    node_to_comm: Dict[str, int],
    config: Optional[ArgusConfig] = None,
) -> pd.DataFrame:
    """Score every account using Isolation Forest + structural AML indicators."""
    cfg = config or ArgusConfig()
    df = artifacts.node_features.copy()

    if df.empty:
        return df

    # Count cycle & multi-hop participation per node
    cycle_counts: Counter = Counter()
    for cyc in cycles:
        for n in cyc["nodes"]:
            cycle_counts[n] += 1

    chain_counts: Counter = Counter()
    chain_intermediary_counts: Counter = Counter()
    chain_source_counts: Counter = Counter()
    chain_exit_counts: Counter = Counter()

    for ch in multihop_chains:
        nodes = ch["nodes"]
        for idx, n in enumerate(nodes):
            chain_counts[n] += 1
            if idx == 0:
                chain_source_counts[n] += 1
            elif idx == len(nodes) - 1:
                chain_exit_counts[n] += 1
            else:
                chain_intermediary_counts[n] += 1

    df["community_id"] = df["account_id"].map(lambda x: node_to_comm.get(x, 0))
    df["cycle_participation"] = df["account_id"].map(lambda x: cycle_counts.get(x, 0))
    df["multihop_participation"] = df["account_id"].map(lambda x: chain_counts.get(x, 0))
    df["multihop_intermediary_hits"] = df["account_id"].map(lambda x: chain_intermediary_counts.get(x, 0))
    df["multihop_source_hits"] = df["account_id"].map(lambda x: chain_source_counts.get(x, 0))
    df["multihop_exit_hits"] = df["account_id"].map(lambda x: chain_exit_counts.get(x, 0))

    # Engineered continuous features for Isolation Forest
    df["inv_dwell_signal"] = np.where(
        df["min_dwell_mins"] < 9000,
        1.0 / (1.0 + df["min_dwell_mins"] / 35.0),
        0.0,
    )
    df["med_dwell_signal"] = np.where(
        df["median_dwell_mins"] < 9000,
        1.0 / (1.0 + df["median_dwell_mins"] / 60.0),
        0.0,
    )
    df["young_account_signal"] = np.clip((120.0 - df["account_age_days"]) / 120.0, 0.0, 1.0)
    df["log_vol_income_ratio"] = np.log1p(np.clip(df["volume_income_ratio"], 0.0, 200.0))
    df["log_rapid_turnarounds"] = np.log1p(df["rapid_turnaround_count"])
    df["infra_sharing_signal"] = np.log1p(df["shared_device_peers"] + df["shared_ip_peers"])

    model_cols = [
        "pass_through_ratio",
        "inv_dwell_signal",
        "med_dwell_signal",
        "log_rapid_turnarounds",
        "infra_sharing_signal",
        "young_account_signal",
        "burstiness",
        "tx_velocity_per_day",
        "reciprocity",
        "sub_threshold_ratio",
        "log_vol_income_ratio",
        "betweenness",
        "pagerank",
        "cycle_participation",
        "multihop_participation",
    ]

    x_mat = df[model_cols].fillna(0.0).to_numpy(dtype=float)
    if len(df) >= 10:
        scaler = RobustScaler()
        x_scaled = scaler.fit_transform(x_mat)
        iso = IsolationForest(
            n_estimators=180,
            contamination=cfg.isolation_forest_contamination,
            random_state=cfg.random_seed,
        )
        iso.fit(x_scaled)
        raw_scores = -iso.decision_function(x_scaled)  # higher => more anomalous
        lo, hi = float(np.percentile(raw_scores, 2)), float(np.percentile(raw_scores, 99.5))
        if hi - lo > 1e-9:
            anomaly_scores = np.clip((raw_scores - lo) / (hi - lo), 0.0, 1.0)
        else:
            anomaly_scores = np.zeros(len(df))
    else:
        anomaly_scores = np.zeros(len(df))

    df["anomaly_score"] = np.round(anomaly_scores, 4)

    # Structural & behavioral typology risk indicators + explainable drivers
    intrinsic_scores: List[float] = []
    predicted_roles: List[str] = []
    risk_reasons_list: List[List[str]] = []

    for row in df.to_dict(orient="records"):
        reasons: List[Tuple[float, str]] = []

        # 1. Rapid pass-through behavior (mule signature)
        pt = float(row["pass_through_ratio"])
        dwell_sig = float(row["med_dwell_signal"])
        pass_through_comp = pt * (0.45 + 0.55 * dwell_sig)
        if pt >= 0.78 and row["min_dwell_mins"] <= cfg.rapid_dwell_minutes:
            reasons.append((pass_through_comp, f"Rapid pass-through ({pt:.0%} matched, min dwell {row['min_dwell_mins']:.0f} min)"))
        elif pt >= 0.85 and row["total_in"] >= 3000:
            reasons.append((0.35 * pt, f"High flow-through ratio ({pt:.0%}) across ${row['total_volume']:,.0f}"))

        # 2. Shared device / IP infrastructure
        dev_peers = int(row["shared_device_peers"])
        ip_peers = int(row["shared_ip_peers"])
        infra_comp = float(np.clip(0.28 * min(1.0, dev_peers / 3.0) + 0.22 * min(1.0, ip_peers / 3.0), 0.0, 1.0))
        if dev_peers > 0 or ip_peers > 0:
            reasons.append((infra_comp + 0.25, f"Shared infrastructure ({dev_peers} device peers, {ip_peers} IP peers)"))

        # 3. Circular transaction participation
        cyc_hits = int(row["cycle_participation"])
        cyc_comp = float(min(1.0, cyc_hits / 2.0))
        if cyc_hits > 0:
            reasons.append((0.75 * cyc_comp, f"Participates in {cyc_hits} temporal circular fund loop(s)"))

        # 4. Multi-hop layering chain participation
        chain_hits = int(row["multihop_participation"])
        inter_hits = int(row["multihop_intermediary_hits"])
        exit_hits = int(row["multihop_exit_hits"])
        chain_comp = float(
            min(
                1.0,
                0.55 * min(2, chain_hits) / 2.0
                + 0.45 * min(2, inter_hits) / 2.0
                + 0.35 * min(1, exit_hits),
            )
        )
        if chain_hits > 0:
            reasons.append((0.72 * chain_comp, f"Embedded in {chain_hits} rapid multi-hop layering chain(s)"))

        # 5. Young account + income velocity mismatch + Tier-1 KYC
        young_sig = float(row["young_account_signal"])
        vol_inc = float(row["volume_income_ratio"])
        kyc_pen = 0.28 if row["kyc_tier"] == "Tier-1" else 0.0
        profile_comp = float(np.clip(0.45 * young_sig + 0.35 * min(1.0, vol_inc / 10.0) + kyc_pen, 0.0, 1.0))
        if young_sig > 0.5 and vol_inc > 2.5:
            reasons.append((profile_comp, f"New account ({int(row['account_age_days'])}d old) moving {vol_inc:.1f}x declared monthly income"))
        elif vol_inc > 8.0 and row["account_type"] == "Personal":
            reasons.append((0.45, f"Volume-to-income spike ({vol_inc:.1f}x declared income)"))

        # 6. Structuring / smurfing or extreme fan asymmetry
        sub_ratio = float(row["sub_threshold_ratio"])
        fan_in_hub = (row["in_degree"] >= 4 and row["out_degree"] <= 2 and row["total_in"] > 8000)
        fan_out_hub = (row["out_degree"] >= 5 and sub_ratio >= 0.5)
        is_offshore_or_new_exit = fan_in_hub and row["account_type"] != "Merchant" and (
            row["kyc_tier"] == "Tier-1" or row["account_age_days"] < 120 or row["country"] in {"CY", "PA", "AE"}
        )
        struct_comp = float(np.clip(0.55 * sub_ratio + (0.50 if (is_offshore_or_new_exit or fan_out_hub) else 0.0), 0.0, 1.0))
        if fan_out_hub:
            reasons.append((0.72, f"Structuring fan-out to {row['out_degree']} accounts ({sub_ratio:.0%} near-threshold amounts)"))
        elif is_offshore_or_new_exit:
            reasons.append((0.68, f"High-risk aggregator fan-in from {row['in_degree']} sources (${row['total_in']:,.0f}, {row['kyc_tier']} / {row['country']})"))
        elif fan_in_hub and row["account_type"] != "Merchant":
            reasons.append((0.52, f"Aggregator fan-in from {row['in_degree']} sources (${row['total_in']:,.0f} inflow)"))

        # 7. Anomaly score contribution
        anom = float(row["anomaly_score"])
        if anom >= 0.65:
            reasons.append((0.55 * anom, f"High Isolation Forest structural anomaly ({anom:.2f})"))

        typology_score = (
            0.25 * pass_through_comp
            + 0.17 * infra_comp
            + 0.21 * cyc_comp
            + 0.18 * chain_comp
            + 0.10 * profile_comp
            + 0.09 * struct_comp
        )
        # Boost clearly active layering/cycle/mule/coordinator/exit motifs
        motif_peak = max(
            pass_through_comp * (0.95 if (dev_peers > 0 or row["min_dwell_mins"] <= 60) else 0.65),
            0.90 * cyc_comp,
            0.88 * chain_comp,
            0.86 if (fan_out_hub and row["account_age_days"] < 120) else 0.0,
            0.84 if is_offshore_or_new_exit else 0.0,
        )

        intrinsic = float(np.clip(0.32 * anom + 0.42 * min(1.0, typology_score * 1.45) + 0.26 * motif_peak, 0.0, 1.0))
        intrinsic_scores.append(round(intrinsic, 4))

        # Assign interpretable network role
        if intrinsic < 0.38:
            role = "Normal"
        elif cyc_hits >= 1 and pt >= 0.65:
            role = "Wash Node"
        elif inter_hits >= 1 and row["min_dwell_mins"] <= cfg.rapid_dwell_minutes:
            role = "Layering Intermediary"
        elif fan_out_hub and row["total_out"] > row["total_in"] * 0.7:
            role = "Ring Coordinator"
        elif (row["in_degree"] >= 3 and row["total_in"] > row["total_out"] * 1.6) or row["multihop_exit_hits"] >= 1:
            role = "Exit / Aggregator"
        elif pt >= 0.70 and (row["min_dwell_mins"] <= cfg.rapid_dwell_minutes or dev_peers > 0):
            role = "Mule"
        elif row["out_degree"] >= 1 and row["total_out"] > row["total_in"] * 1.5 and row["multihop_source_hits"] >= 1:
            role = "Compromised Source"
        else:
            role = "Elevated Network Node"

        predicted_roles.append(role)
        reasons.sort(key=lambda x: -x[0])
        risk_reasons_list.append([r[1] for r in reasons[:4]] if reasons else ["Baseline network activity"])

    df["intrinsic_risk_score"] = intrinsic_scores
    df["predicted_role"] = predicted_roles
    df["risk_drivers"] = risk_reasons_list
    return df
