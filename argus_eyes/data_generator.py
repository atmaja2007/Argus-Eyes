"""Synthetic AML transaction dataset generator for Argus Eyes.

Generates realistic background retail/B2B/P2P financial activity alongside five
distinct money-mule and layered laundering typologies for end-to-end demonstration
and benchmarking without exposing ground-truth labels to the detection pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


FIRST_NAMES = [
    "Aarav", "Elena", "Marcus", "Priya", "Liam", "Sofia", "Noah", "Zara",
    "Kenji", "Amara", "Lucas", "Maya", "Devon", "Nadia", "Omar", "Chloe",
    "Vikram", "Hannah", "Mateo", "Leila", "Julian", "Sana", "Owen", "Iris",
]
LAST_NAMES = [
    "Patel", "Vance", "Kowalski", "Chen", "Alvarez", "Okafor", "Lindqvist",
    "Sharma", "Moreau", "Takahashi", "Haddad", "Reyes", "Mercer", "Novak",
    "Sterling", "Gupta", "Fischer", "Rossi", "Brooks", "Kim",
]
MERCHANT_NAMES = [
    "Northstar Retail", "Metro Grocery", "Apex Cloud Hosting", "Greenleaf Energy",
    "Harbor Logistics", "Civic Transit", "Summit Telecom", "Solstice Pharmacy",
    "Vanguard Freight", "Bluewater Coffee", "Atlas Hardware", "Keystone Utilities",
]
COUNTRIES = ["US", "GB", "SG", "DE", "CA", "AE", "CY", "PA", "NL", "AU"]
CHANNELS = ["ACH", "WIRE", "INSTANT", "CARD", "WALLET", "CRYPTO_RAMP"]


@dataclass
class GeneratedDataset:
    """Container for generated transactions, account metadata, and eval ground truth."""

    transactions: pd.DataFrame
    accounts: pd.DataFrame
    ground_truth: pd.DataFrame


def generate_synthetic_dataset(
    seed: int = 42,
    num_normal_accounts: int = 390,
    days: int = 30,
) -> GeneratedDataset:
    """Generate a realistic multi-community transaction dataset with embedded AML rings."""
    rng = np.random.default_rng(seed)
    base_time = datetime(2026, 11, 1, 8, 0, 0)

    accounts: List[Dict] = []
    ground_truth: Dict[str, str] = {}

    def add_account(
        acc_id: str,
        name: str,
        acc_type: str,
        country: str,
        kyc_tier: str,
        age_days: int,
        income: float,
        gt_label: str = "Normal",
    ) -> None:
        accounts.append(
            {
                "account_id": acc_id,
                "account_name": name,
                "account_type": acc_type,
                "country": country,
                "kyc_tier": kyc_tier,
                "account_age_days": int(age_days),
                "declared_monthly_income": round(float(income), 2),
            }
        )
        ground_truth[acc_id] = gt_label

    # 1. Create background normal population organized in realistic economic clusters
    n_employers = 12
    n_merchants = 28
    n_b2b = 20
    n_retail = max(120, num_normal_accounts - n_employers - n_merchants - n_b2b)

    employer_ids: List[str] = []
    for i in range(n_employers):
        aid = f"ACC-EMP-{i+1:03d}"
        employer_ids.append(aid)
        add_account(
            aid,
            f"{MERCHANT_NAMES[i % len(MERCHANT_NAMES)]} Payroll",
            "Corporate",
            rng.choice(["US", "GB", "DE", "CA", "SG"]),
            "Tier-3",
            int(rng.integers(700, 3200)),
            float(rng.uniform(120000, 850000)),
        )

    merchant_ids: List[str] = []
    for i in range(n_merchants):
        aid = f"ACC-MER-{i+1:03d}"
        merchant_ids.append(aid)
        add_account(
            aid,
            f"{MERCHANT_NAMES[i % len(MERCHANT_NAMES)]} #{i+1}",
            "Merchant",
            rng.choice(["US", "GB", "DE", "CA", "AU"]),
            "Tier-3",
            int(rng.integers(450, 2600)),
            float(rng.uniform(35000, 240000)),
        )

    b2b_ids: List[str] = []
    for i in range(n_b2b):
        aid = f"ACC-B2B-{i+1:03d}"
        b2b_ids.append(aid)
        add_account(
            aid,
            f"Vendor {LAST_NAMES[i % len(LAST_NAMES)]} Supply LLC",
            "Business",
            rng.choice(["US", "GB", "NL", "DE", "SG"]),
            "Tier-3",
            int(rng.integers(500, 2400)),
            float(rng.uniform(60000, 420000)),
        )

    retail_ids: List[str] = []
    retail_clusters: List[List[str]] = [[] for _ in range(8)]
    for i in range(n_retail):
        aid = f"ACC-RET-{i+1:04d}"
        retail_ids.append(aid)
        retail_clusters[i % len(retail_clusters)].append(aid)
        fname = FIRST_NAMES[i % len(FIRST_NAMES)]
        lname = LAST_NAMES[(i // len(FIRST_NAMES) + i) % len(LAST_NAMES)]
        add_account(
            aid,
            f"{fname} {lname}",
            "Personal",
            rng.choice(["US", "GB", "CA", "DE", "AU"]),
            rng.choice(["Tier-2", "Tier-3"], p=[0.35, 0.65]),
            int(rng.integers(180, 2800)),
            float(rng.uniform(2800, 14500)),
        )

    tx_rows: List[Dict] = []
    tx_counter = 1

    def add_tx(
        ts: datetime,
        src: str,
        dst: str,
        amount: float,
        channel: str,
        device_id: str,
        ip_prefix: str,
    ) -> None:
        nonlocal tx_counter
        tx_rows.append(
            {
                "tx_id": f"TX-{tx_counter:06d}",
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "source_account": src,
                "target_account": dst,
                "amount": round(float(amount), 2),
                "currency": "USD",
                "channel": channel,
                "device_id": device_id,
                "ip_prefix": ip_prefix,
            }
        )
        tx_counter += 1

    def acc_device(acc_id: str) -> Tuple[str, str]:
        h = abs(hash(acc_id)) % 10000
        return f"DEV-{h:04d}", f"10.{h % 200}.{(h // 17) % 240}"

    # 2. Generate legitimate background transactions
    # 2a. Bi-weekly payroll from employers to assigned retail accounts
    for idx, emp_acc in enumerate(retail_ids):
        employer = employer_ids[idx % len(employer_ids)]
        dev, ip = acc_device(employer)
        salary = float(rng.uniform(1800, 5200))
        for pay_day in (2, 16):
            ts = base_time + timedelta(days=pay_day, hours=int(rng.integers(1, 5)), minutes=int(rng.integers(0, 59)))
            add_tx(ts, employer, emp_acc, salary * rng.uniform(0.98, 1.02), "ACH", dev, ip)

    # 2b. Retail spending to merchants (clustered preferences)
    for r_acc in retail_ids:
        dev, ip = acc_device(r_acc)
        fav_merchants = rng.choice(merchant_ids, size=int(rng.integers(3, 7)), replace=False)
        n_spends = int(rng.integers(5, 11))
        for _ in range(n_spends):
            dst = str(rng.choice(fav_merchants))
            ts = base_time + timedelta(
                days=int(rng.integers(0, days)),
                hours=int(rng.integers(0, 23)),
                minutes=int(rng.integers(0, 59)),
            )
            amt = float(rng.lognormal(mean=4.2, sigma=0.75))
            amt = float(np.clip(amt, 12.0, 1850.0))
            add_tx(ts, r_acc, dst, amt, rng.choice(["CARD", "ACH", "WALLET"], p=[0.6, 0.25, 0.15]), dev, ip)

    # 2c. Legitimate P2P transfers within social/family retail clusters
    for cluster in retail_clusters:
        for _ in range(len(cluster) * 2):
            u, v = rng.choice(cluster, size=2, replace=False)
            dev, ip = acc_device(str(u))
            ts = base_time + timedelta(
                days=int(rng.integers(0, days)),
                hours=int(rng.integers(8, 22)),
                minutes=int(rng.integers(0, 59)),
            )
            amt = float(rng.uniform(25, 480))
            add_tx(ts, str(u), str(v), amt, rng.choice(["INSTANT", "WALLET"]), dev, ip)

    # 2d. B2B and merchant-to-supplier invoices
    for m_acc in merchant_ids:
        suppliers = rng.choice(b2b_ids, size=2, replace=False)
        dev, ip = acc_device(m_acc)
        for sup in suppliers:
            for week in range(4):
                ts = base_time + timedelta(days=week * 7 + int(rng.integers(1, 5)), hours=int(rng.integers(9, 17)))
                add_tx(ts, m_acc, str(sup), float(rng.uniform(2200, 14000)), "ACH", dev, ip)

    # ------------------------------------------------------------------
    # 3. Embed Typology 1: Mule Funnel & Smurfing Ring ("Hydra Funnel")
    #    10 compromised/originator accounts -> 5 rapid mules (shared devices) -> 2 aggregators
    # ------------------------------------------------------------------
    hydra_sources = [f"ACC-HYD-SRC-{i+1:02d}" for i in range(10)]
    hydra_mules = [f"ACC-HYD-MUL-{i+1:02d}" for i in range(5)]
    hydra_exits = ["ACC-HYD-EXT-01", "ACC-HYD-EXT-02"]

    for i, aid in enumerate(hydra_sources):
        add_account(aid, f"Compromised Origin {i+1}", "Personal", "US", "Tier-2", int(rng.integers(240, 1200)), 4800.0, "Hydra-Source")
    for i, aid in enumerate(hydra_mules):
        add_account(aid, f"Hydra Mule {i+1}", "Personal", rng.choice(["US", "GB"]), "Tier-1", int(rng.integers(7, 38)), 1900.0, "Hydra-Mule")
    for i, aid in enumerate(hydra_exits):
        add_account(aid, f"Hydra Offshore Exit {i+1}", "Business", rng.choice(["CY", "AE", "PA"]), "Tier-1", int(rng.integers(25, 90)), 18000.0, "Hydra-Exit")

    shared_mule_devs = ["DEV-RING-901", "DEV-RING-902"]
    shared_mule_ips = ["185.220.101", "185.220.102"]

    for wave in range(3):
        wave_start = base_time + timedelta(days=4 + wave * 6, hours=11)
        for s_idx, src in enumerate(hydra_sources):
            mule = hydra_mules[s_idx % len(hydra_mules)]
            s_dev, s_ip = acc_device(src)
            t_in = wave_start + timedelta(minutes=int(rng.integers(5, 90)) + s_idx * 4)
            amt_in = float(rng.uniform(2100, 4600))
            add_tx(t_in, src, mule, amt_in, "INSTANT", s_dev, s_ip)

            # Mule rapidly consolidates and forwards 92-97% within 12-45 mins
            t_out = t_in + timedelta(minutes=int(rng.integers(12, 46)))
            exit_acc = hydra_exits[(s_idx + wave) % len(hydra_exits)]
            m_dev = shared_mule_devs[s_idx % len(shared_mule_devs)]
            m_ip = shared_mule_ips[s_idx % len(shared_mule_ips)]
            add_tx(t_out, mule, exit_acc, amt_in * float(rng.uniform(0.92, 0.97)), "WIRE", m_dev, m_ip)

    # Extra cross-mule coordination transfers inside Hydra
    for i in range(len(hydra_mules) - 1):
        t_cross = base_time + timedelta(days=11, hours=14, minutes=i * 18)
        add_tx(t_cross, hydra_mules[i], hydra_mules[i + 1], float(rng.uniform(1400, 2200)), "WALLET", shared_mule_devs[0], shared_mule_ips[0])

    # ------------------------------------------------------------------
    # 4. Embed Typology 2: Deep Multi-Hop Layering Cascade ("Cascade Network")
    #    3 overlapping 5-hop rapid chains with short dwell times & channel hopping
    # ------------------------------------------------------------------
    cascade_nodes = [f"ACC-CAS-{i+1:02d}" for i in range(11)]
    for i, aid in enumerate(cascade_nodes):
        role = "Cascade-Source" if i < 2 else ("Cascade-Exit" if i >= 9 else "Cascade-Layer")
        add_account(
            aid,
            f"Cascade Node {i+1}",
            "Business" if i in (0, 1, 9, 10) else "Personal",
            rng.choice(["US", "SG", "CY", "PA", "NL"]),
            "Tier-1" if 2 <= i <= 8 else "Tier-2",
            int(rng.integers(10, 85)),
            6500.0 if i < 9 else 25000.0,
            role,
        )

    cascade_paths = [
        [cascade_nodes[0], cascade_nodes[2], cascade_nodes[3], cascade_nodes[4], cascade_nodes[5], cascade_nodes[9]],
        [cascade_nodes[1], cascade_nodes[3], cascade_nodes[6], cascade_nodes[7], cascade_nodes[8], cascade_nodes[10]],
        [cascade_nodes[0], cascade_nodes[2], cascade_nodes[6], cascade_nodes[4], cascade_nodes[8], cascade_nodes[9]],
    ]
    cascade_channels = ["ACH", "INSTANT", "WALLET", "CRYPTO_RAMP", "WIRE"]

    for p_idx, path in enumerate(cascade_paths):
        for burst in range(2):
            t_cur = base_time + timedelta(days=6 + p_idx * 4 + burst * 8, hours=15, minutes=10)
            amt_cur = float(rng.uniform(18000, 34000))
            for hop in range(len(path) - 1):
                u, v = path[hop], path[hop + 1]
                dev = f"DEV-CAS-{(hop % 3) + 1:02d}" if 1 <= hop <= 3 else acc_device(u)[0]
                ip = f"193.45.{80 + (hop % 2)}" if 1 <= hop <= 3 else acc_device(u)[1]
                add_tx(t_cur, u, v, amt_cur, cascade_channels[hop % len(cascade_channels)], dev, ip)
                t_cur = t_cur + timedelta(minutes=int(rng.integers(9, 42)))
                amt_cur = amt_cur * float(rng.uniform(0.955, 0.985))

    # ------------------------------------------------------------------
    # 5. Embed Typology 3: Circular Wash / Round-Tripping Ring ("Ouroboros Loop")
    #    Interlocking 4-hop and 5-hop cycles with conserved volume inside 36 hours
    # ------------------------------------------------------------------
    ouro_nodes = [f"ACC-OUR-{i+1:02d}" for i in range(6)]
    for i, aid in enumerate(ouro_nodes):
        add_account(
            aid,
            f"Ouroboros Shell {i+1}",
            "Business",
            rng.choice(["CY", "PA", "AE", "SG"]),
            "Tier-1",
            int(rng.integers(20, 140)),
            14000.0,
            "Circular-Wash",
        )

    cycle_1 = [ouro_nodes[0], ouro_nodes[1], ouro_nodes[2], ouro_nodes[3], ouro_nodes[0]]
    cycle_2 = [ouro_nodes[1], ouro_nodes[4], ouro_nodes[5], ouro_nodes[2], ouro_nodes[1]]

    for round_idx in range(3):
        t_c = base_time + timedelta(days=3 + round_idx * 7, hours=10)
        amt = float(rng.uniform(22000, 31000))
        for hop in range(len(cycle_1) - 1):
            add_tx(t_c, cycle_1[hop], cycle_1[hop + 1], amt, "WIRE", "DEV-OUR-01", "91.204.14")
            t_c += timedelta(hours=int(rng.integers(2, 8)))
            amt *= float(rng.uniform(0.97, 0.995))

        t_c2 = base_time + timedelta(days=5 + round_idx * 7, hours=13)
        amt2 = float(rng.uniform(14000, 21000))
        for hop in range(len(cycle_2) - 1):
            add_tx(t_c2, cycle_2[hop], cycle_2[hop + 1], amt2, "CRYPTO_RAMP", "DEV-OUR-02", "91.204.15")
            t_c2 += timedelta(hours=int(rng.integers(1, 6)))
            amt2 *= float(rng.uniform(0.96, 0.99))

    # ------------------------------------------------------------------
    # 6. Embed Typology 4: Diamond Structuring Hub ("Siphon Hub")
    #    1 coordinator -> 7 micro-mules (just below $1,500) -> 1 offshore exit
    # ------------------------------------------------------------------
    siphon_coord = "ACC-SIP-COORD"
    siphon_exit = "ACC-SIP-EXIT"
    siphon_mules = [f"ACC-SIP-MUL-{i+1:02d}" for i in range(7)]

    add_account(siphon_coord, "Siphon Coordinator", "Business", "US", "Tier-2", 65, 11000.0, "Siphon-Coord")
    add_account(siphon_exit, "Siphon Offshore Vault", "Business", "PA", "Tier-1", 40, 22000.0, "Siphon-Exit")
    for i, aid in enumerate(siphon_mules):
        add_account(aid, f"Siphon MicroMule {i+1}", "Personal", "US", "Tier-1", int(rng.integers(5, 25)), 2100.0, "Siphon-Mule")

    for wave in range(3):
        t0 = base_time + timedelta(days=8 + wave * 6, hours=9)
        for idx, m_acc in enumerate(siphon_mules):
            split_amt = float(rng.uniform(920, 1440))
            t_split = t0 + timedelta(minutes=idx * 7)
            add_tx(t_split, siphon_coord, m_acc, split_amt, "INSTANT", "DEV-SIP-00", "172.88.12")
            t_fwd = t_split + timedelta(minutes=int(rng.integers(18, 55)))
            add_tx(t_fwd, m_acc, siphon_exit, split_amt * float(rng.uniform(0.93, 0.98)), "CRYPTO_RAMP", f"DEV-SIP-{idx % 2 + 1:02d}", "172.88.13")

    # ------------------------------------------------------------------
    # 7. Embed Typology 5: Sleeper Bridge (Tests Risk Propagation!)
    #    Low-volume accounts linked downstream of Hydra Exits & Siphon Exit
    # ------------------------------------------------------------------
    sleeper_nodes = ["ACC-SLP-01", "ACC-SLP-02", "ACC-SLP-03"]
    for i, aid in enumerate(sleeper_nodes):
        add_account(aid, f"Sleeper Shell {i+1}", "Personal", "GB", "Tier-2", 410 + i * 30, 5200.0, "Sleeper-Bridge")

    # Connect exits -> sleepers (quiet downstream hops so propagation flags them!)
    add_tx(base_time + timedelta(days=17, hours=16), hydra_exits[0], sleeper_nodes[0], 9800.0, "WIRE", "DEV-SLP-1", "45.88.20")
    add_tx(base_time + timedelta(days=18, hours=11), hydra_exits[1], sleeper_nodes[1], 8400.0, "WIRE", "DEV-SLP-1", "45.88.20")
    add_tx(base_time + timedelta(days=20, hours=14), sleeper_nodes[0], sleeper_nodes[2], 7900.0, "ACH", "DEV-SLP-2", "45.88.21")
    add_tx(base_time + timedelta(days=21, hours=10), siphon_exit, sleeper_nodes[2], 6500.0, "WIRE", "DEV-SLP-2", "45.88.21")

    tx_df = pd.DataFrame(tx_rows).sort_values("timestamp").reset_index(drop=True)
    acc_df = pd.DataFrame(accounts)
    gt_df = pd.DataFrame(
        [{"account_id": k, "ground_truth_typology": v} for k, v in ground_truth.items()]
    )

    return GeneratedDataset(transactions=tx_df, accounts=acc_df, ground_truth=gt_df)


def save_sample_dataset(output_dir: str | Path, seed: int = 42) -> Tuple[Path, Path, Path]:
    """Generate and persist sample CSV files into the target directory."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = generate_synthetic_dataset(seed=seed)

    tx_path = out / "sample_transactions.csv"
    acc_path = out / "sample_accounts.csv"
    gt_path = out / "sample_ground_truth.csv"

    ds.transactions.to_csv(tx_path, index=False)
    ds.accounts.to_csv(acc_path, index=False)
    ds.ground_truth.to_csv(gt_path, index=False)
    return tx_path, acc_path, gt_path


if __name__ == "__main__":
    p_tx, p_acc, p_gt = save_sample_dataset(Path(__file__).resolve().parent.parent / "data")
    print(f"Generated sample dataset: {p_tx}, {p_acc}, {p_gt}")
