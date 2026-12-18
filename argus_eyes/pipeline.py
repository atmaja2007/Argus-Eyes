"""End-to-end detection pipeline orchestrator for Argus Eyes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from .community import detect_communities, enrich_communities
from .config import ArgusConfig
from .cycle_multihop import detect_circular_transactions, detect_multihop_chains
from .graph_engine import GraphArtifacts, build_transaction_graph
from .propagation import propagate_risk
from .risk_model import score_suspicious_accounts


@dataclass
class AnalysisBundle:
    """Complete output of an Argus Eyes network analysis run."""

    artifacts: GraphArtifacts
    node_to_comm: Dict[str, int]
    communities: List[Dict]
    cycles: List[Dict]
    multihop_chains: List[Dict]
    accounts_scored: pd.DataFrame
    manual_seeds: Dict[str, float]

    def summary_kpis(self, config: Optional[ArgusConfig] = None) -> Dict:
        """Compute high-level dashboard metrics."""
        cfg = config or ArgusConfig()
        df = self.accounts_scored
        susp_df = df[df["final_risk_score"] >= cfg.suspicious_score_threshold]
        crit_df = df[df["final_risk_score"] >= cfg.high_risk_threshold]
        susp_rings = [c for c in self.communities if c["community_risk_score"] >= 0.42 or c["suspicious_member_count"] >= 2]
        susp_ids = set(susp_df["account_id"].tolist())
        tx_df = self.artifacts.tx_df
        susp_tx = tx_df[tx_df["source_account"].isin(susp_ids) | tx_df["target_account"].isin(susp_ids)]

        return {
            "total_accounts": int(len(df)),
            "total_transactions": int(len(tx_df)),
            "total_edges": int(self.artifacts.graph.number_of_edges()),
            "total_volume_usd": round(float(tx_df["amount"].sum()), 2) if len(tx_df) else 0.0,
            "suspicious_accounts": int(len(susp_df)),
            "critical_accounts": int(len(crit_df)),
            "propagated_only_flags": int(
                ((df["final_risk_score"] >= cfg.suspicious_score_threshold) & (df["intrinsic_risk_score"] < cfg.suspicious_score_threshold)).sum()
            ),
            "communities_total": int(len(self.communities)),
            "suspicious_rings": int(len(susp_rings)),
            "circular_loops_detected": int(len(self.cycles)),
            "multihop_chains_detected": int(len(self.multihop_chains)),
            "suspicious_volume_usd": round(float(susp_tx["amount"].sum()), 2) if len(susp_tx) else 0.0,
            "active_seed_count": int(len(self.manual_seeds)),
        }


def run_analysis(
    tx_df: pd.DataFrame,
    accounts_df: Optional[pd.DataFrame] = None,
    manual_seeds: Optional[Dict[str, float]] = None,
    config: Optional[ArgusConfig] = None,
) -> AnalysisBundle:
    """Execute the full Argus Eyes pipeline from raw transactions to propagated risk."""
    cfg = config or ArgusConfig()
    seeds = dict(manual_seeds or {})

    artifacts = build_transaction_graph(tx_df, accounts_df=accounts_df, config=cfg)
    node_to_comm, comm_summaries = detect_communities(artifacts, config=cfg)
    cycles = detect_circular_transactions(artifacts, config=cfg)
    multihop_chains = detect_multihop_chains(artifacts, config=cfg)
    intrinsic_scored = score_suspicious_accounts(
        artifacts=artifacts,
        cycles=cycles,
        multihop_chains=multihop_chains,
        node_to_comm=node_to_comm,
        config=cfg,
    )
    propagated_df = propagate_risk(
        artifacts=artifacts,
        scored_df=intrinsic_scored,
        manual_seeds=seeds,
        config=cfg,
    )
    enriched_comms = enrich_communities(
        summaries=comm_summaries,
        node_to_comm=node_to_comm,
        scored_df=propagated_df,
        cycles=cycles,
        multihop_chains=multihop_chains,
        config=cfg,
    )

    return AnalysisBundle(
        artifacts=artifacts,
        node_to_comm=node_to_comm,
        communities=enriched_comms,
        cycles=cycles,
        multihop_chains=multihop_chains,
        accounts_scored=propagated_df,
        manual_seeds=seeds,
    )


def re_propagate_bundle(
    bundle: AnalysisBundle,
    manual_seeds: Dict[str, float],
    config: Optional[ArgusConfig] = None,
) -> AnalysisBundle:
    """Fast re-run of risk propagation & community scoring when analyst updates risk seeds."""
    cfg = config or ArgusConfig()
    propagated_df = propagate_risk(
        artifacts=bundle.artifacts,
        scored_df=bundle.accounts_scored.drop(
            columns=["seeded_risk_score", "final_risk_score", "network_uplift", "propagation_sources", "is_suspicious", "risk_tier"],
            errors="ignore",
        ),
        manual_seeds=manual_seeds,
        config=cfg,
    )
    enriched_comms = enrich_communities(
        summaries=[dict(c) for c in bundle.communities],
        node_to_comm=bundle.node_to_comm,
        scored_df=propagated_df,
        cycles=bundle.cycles,
        multihop_chains=bundle.multihop_chains,
        config=cfg,
    )
    return AnalysisBundle(
        artifacts=bundle.artifacts,
        node_to_comm=bundle.node_to_comm,
        communities=enriched_comms,
        cycles=bundle.cycles,
        multihop_chains=bundle.multihop_chains,
        accounts_scored=propagated_df,
        manual_seeds=dict(manual_seeds),
    )
