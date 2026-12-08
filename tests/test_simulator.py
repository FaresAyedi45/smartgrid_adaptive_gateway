"""Tests physiques réseau A/B et cohérence en boucle fermée du simulateur."""

import numpy as np
import pandas as pd

import config
from simulator import SCENARIOS, run_full_benchmark


def test_benchmark_outputs_exist_and_valid() -> None:
    report_df = run_full_benchmark(ticks_per_scenario=100, seed=config.RANDOM_SEED)
    assert config.SCENARIO_REPORT_PATH.exists()
    assert config.AVANT_APRES_PNG.exists()
    assert config.AVANT_APRES_PNG.stat().st_size > 30 * 1024

    assert len(report_df) == 4
    assert list(report_df["scenario_key"]) == list(SCENARIOS.keys())
    assert not report_df.isna().any().any()

    numeric_cols = report_df.select_dtypes(include=[np.number]).columns
    assert np.isfinite(report_df[numeric_cols].to_numpy(dtype=float)).all()
    assert (report_df["ai_c1_latency_ms"] >= 0.0).all()
    assert (report_df["classic_c1_latency_ms"] >= 0.0).all()
    assert ((report_df["classic_c1_pdr_pct"] >= 0.0) & (report_df["classic_c1_pdr_pct"] <= 100.0)).all()
    assert ((report_df["ai_c1_pdr_pct"] >= 0.0) & (report_df["ai_c1_pdr_pct"] <= 100.0)).all()


def test_normal_scenario_healthy() -> None:
    df = pd.read_csv(config.SCENARIO_REPORT_PATH).set_index("scenario_key")
    s1 = df.loc["S1_Normal"]
    assert s1["classic_c1_pdr_pct"] >= 95.0
    assert s1["ai_c1_pdr_pct"] >= 96.0
    assert s1["ai_c1_latency_ms"] < config.IEC61850_CRITICAL_LATENCY_MS
    assert s1["ai_detection_accuracy_pct"] >= 85.0


def test_crisis_scenarios_protection_and_gains() -> None:
    df = pd.read_csv(config.SCENARIO_REPORT_PATH).set_index("scenario_key")

    for crisis_key in ("S2_Congestion", "S3_Degradation_Lien", "S4_Attaque_DoS"):
        row = df.loc[crisis_key]
        assert row["ai_c1_latency_ms"] < config.IEC61850_CRITICAL_LATENCY_MS, (
            f"{crisis_key}: latence IA >= 50 ms ({row['ai_c1_latency_ms']})"
        )
        assert row["ai_c1_latency_ms"] < row["classic_c1_latency_ms"] * 0.5, (
            f"{crisis_key}: latence IA pas au moins 2x plus rapide ({row['ai_c1_latency_ms']} vs {row['classic_c1_latency_ms']})"
        )
        assert row["ai_c1_pdr_pct"] >= 96.0, (
            f"{crisis_key}: PDR IA < 96 % ({row['ai_c1_pdr_pct']})"
        )
        assert row["ai_c1_pdr_pct"] > row["classic_c1_pdr_pct"] + 5.0, (
            f"{crisis_key}: gain PDR insuffisant ({row['ai_c1_pdr_pct']} vs {row['classic_c1_pdr_pct']})"
        )
        assert row["ai_detection_accuracy_pct"] >= 85.0, (
            f"{crisis_key}: précision détection IA < 85 % ({row['ai_detection_accuracy_pct']})"
        )


def test_edge_filtering_and_selective_failover_economics() -> None:
    df = pd.read_csv(config.SCENARIO_REPORT_PATH).set_index("scenario_key")
    assert df.loc["S2_Congestion", "bandwidth_saved_pct"] >= 40.0
    assert df.loc["S4_Attaque_DoS", "bandwidth_saved_pct"] >= 40.0
    assert df.loc["S3_Degradation_Lien", "mobile_cost_saved_pct"] >= 50.0
