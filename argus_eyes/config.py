"""Configuration constants and tunable detection thresholds for Argus Eyes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ArgusConfig:
    """Centralized thresholds and model hyperparameters for the detection pipeline."""

    # Graph & temporal feature thresholds
    rapid_dwell_minutes: float = 120.0
    ultra_rapid_dwell_minutes: float = 30.0
    high_pass_through_threshold: float = 0.80

    # Community detection
    louvain_resolution: float = 1.15
    random_seed: int = 42
    min_community_size: int = 3

    # Circular transaction detection
    min_cycle_length: int = 3
    max_cycle_length: int = 6
    cycle_time_window_hours: float = 96.0
    max_cycles_reported: int = 60
    cycle_candidate_top_k_nodes: int = 120

    # Multi-hop layering path detection
    min_multihop_length: int = 3
    max_multihop_length: int = 6
    multihop_max_hop_delay_hours: float = 18.0
    multihop_min_amount_ratio: float = 0.55
    multihop_max_amount_ratio: float = 1.10
    max_multihop_chains_reported: int = 75
    multihop_seed_top_k_nodes: int = 90

    # AI scoring & anomaly detection
    isolation_forest_contamination: float = 0.10
    suspicious_score_threshold: float = 0.55
    high_risk_threshold: float = 0.72

    # Risk propagation
    propagation_damping: float = 0.68
    propagation_forward_weight: float = 0.72
    propagation_backward_weight: float = 0.28
    propagation_max_iter: int = 35
    propagation_tol: float = 1e-5
