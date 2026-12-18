"""End-to-end automated tests for Argus Eyes detection pipeline and FastAPI backend."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from starlette.datastructures import UploadFile

from argus_eyes import api
from argus_eyes.data_generator import generate_synthetic_dataset
from argus_eyes.pipeline import re_propagate_bundle, run_analysis


@pytest.fixture(scope="module")
def sample_bundle():
    ds = generate_synthetic_dataset(seed=42, num_normal_accounts=220)
    bundle = run_analysis(ds.transactions, accounts_df=ds.accounts)
    return ds, bundle


def test_graph_construction_and_features(sample_bundle):
    ds, bundle = sample_bundle
    g = bundle.artifacts.graph
    assert g.number_of_nodes() == len(ds.accounts)
    assert g.number_of_edges() > 400
    feats = bundle.artifacts.node_features
    for col in ("pass_through_ratio", "min_dwell_mins", "shared_device_peers", "pagerank"):
        assert col in feats.columns


def test_community_detection_isolates_suspicious_rings(sample_bundle):
    _, bundle = sample_bundle
    assert len(bundle.communities) >= 4
    top_comm = bundle.communities[0]
    assert top_comm["community_risk_score"] >= 0.70
    assert top_comm["suspicious_member_count"] >= 3
    assert top_comm["suspected_typology"] != "Normal Economic Cluster"


def test_circular_transaction_detection(sample_bundle):
    _, bundle = sample_bundle
    assert len(bundle.cycles) >= 2
    cyc = bundle.cycles[0]
    assert 3 <= cyc["length"] <= 6
    assert cyc["conservation_ratio"] >= 0.70
    assert cyc["is_chronological"] is True
    assert len(cyc["hops"]) == cyc["length"]


def test_multihop_layering_detection(sample_bundle):
    _, bundle = sample_bundle
    assert len(bundle.multihop_chains) >= 3
    ch = bundle.multihop_chains[0]
    assert ch["hop_count"] >= 3
    assert ch["retention_ratio"] >= 0.55
    assert len(ch["hops"]) == ch["hop_count"]


def test_suspicious_account_identification_and_separation(sample_bundle):
    ds, bundle = sample_bundle
    merged = bundle.accounts_scored.merge(ds.ground_truth, on="account_id")
    flagged = merged[merged["is_suspicious"]]
    assert len(flagged) >= 25
    # Verify zero false positives among normal accounts in the synthetic benchmark
    false_positives = flagged[flagged["ground_truth_typology"] == "Normal"]
    assert len(false_positives) == 0


def test_risk_propagation_and_interactive_seeding(sample_bundle):
    _, bundle = sample_bundle
    df = bundle.accounts_scored
    # Natural propagation already uplifts sleeper/exit/source accounts
    uplifted = df[df["network_uplift"] > 0.05]
    assert len(uplifted) >= 5

    # Interactive seed on Hydra Exit should further elevate Sleeper Bridge ACC-SLP-01
    before_slp = float(df.loc[df["account_id"] == "ACC-SLP-01", "final_risk_score"].iloc[0])
    seeded_bundle = re_propagate_bundle(bundle, manual_seeds={"ACC-HYD-EXT-01": 1.0})
    after_slp = float(
        seeded_bundle.accounts_scored.loc[
            seeded_bundle.accounts_scored["account_id"] == "ACC-SLP-01", "final_risk_score"
        ].iloc[0]
    )
    assert after_slp > before_slp


def test_api_endpoints_end_to_end(tmp_path: Path):
    # Reset global state and exercise all backend endpoint handlers directly
    api.state.bundle = None

    index_resp = api.serve_index()
    assert Path(index_resp.path).exists()

    h = api.health()
    assert h["status"] == "ok"
    assert h["system"] == "Argus Eyes"

    ov = api.get_overview()
    assert ov["kpis"]["suspicious_accounts"] >= 20
    assert len(ov["cycles"]) >= 1
    assert len(ov["multihop_chains"]) >= 1

    graph = api.get_graph_view(mode="suspicious", community_id=None, account_id=None, max_nodes=180)
    assert graph["node_count"] >= 15
    assert graph["edge_count"] >= 15

    acc_list = api.list_accounts(search="", tier="ALL", community_id=None, only_suspicious=True, limit=150)
    assert acc_list["total"] >= 20

    ug = api.get_underground_payload(max_nodes=480)
    assert len(ug["accounts"]) >= 400
    assert len(ug["transactions"]) >= 200
    assert "predictedRole" in ug["accounts"][0]

    acc_detail = api.get_account_detail("ACC-OUR-02")
    assert acc_detail["profile"]["final_risk_score"] >= 0.70

    seed_res = api.update_risk_seed(api.SeedRequest(account_id="ACC-HYD-EXT-01", seed_risk=1.0, action="set"))
    assert "ACC-HYD-EXT-01" in seed_res["manual_seeds"]

    clear_res = api.update_risk_seed(api.SeedRequest(action="clear"))
    assert clear_res["manual_seeds"] == {}

    docs = api.get_methodology()
    assert len(docs["assumptions"]) >= 4
    assert len(docs["limitations"]) >= 4

    tmpl = api.download_csv_template()
    tmpl_text = tmpl.body.decode()
    for col in ("source_account", "target_account", "amount", "timestamp"):
        assert col in tmpl_text

    # Test custom CSV upload handler
    csv_bytes = (
        pd.DataFrame(
            [
                {"source_account": "A1", "target_account": "A2", "amount": 5000, "timestamp": "2026-11-01 10:00:00"},
                {"source_account": "A2", "target_account": "A3", "amount": 4900, "timestamp": "2026-11-01 10:15:00"},
                {"source_account": "A3", "target_account": "A4", "amount": 4800, "timestamp": "2026-11-01 10:30:00"},
                {"source_account": "A4", "target_account": "A1", "amount": 4700, "timestamp": "2026-11-01 10:45:00"},
            ]
        )
        .to_csv(index=False)
        .encode("utf-8")
    )
    upload = UploadFile(filename="custom.csv", file=io.BytesIO(csv_bytes))
    up_res = api.upload_csv_dataset(transactions_file=upload, accounts_file=None)
    assert up_res["kpis"]["circular_loops_detected"] >= 1
    assert up_res["kpis"]["multihop_chains_detected"] >= 1
