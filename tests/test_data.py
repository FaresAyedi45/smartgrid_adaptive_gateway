"""Tests de validation statistique et physique du dataset Smart Grid."""

import numpy as np
import pandas as pd

import config


def _load_dataset() -> pd.DataFrame:
    assert config.DATASET_PATH.exists(), f"Dataset introuvable : {config.DATASET_PATH}"
    return pd.read_csv(config.DATASET_PATH)


def test_dataset_exists_and_shape() -> None:
    df = _load_dataset()
    assert df.shape == (8000, 7)
    assert list(df.columns) == config.FEATURES + ["label"]


def test_no_nan_or_infinite() -> None:
    df = _load_dataset()
    assert not df.isna().any().any(), "Des valeurs NaN ont été détectées."
    assert np.isfinite(df.to_numpy(dtype=float)).all(), "Des valeurs infinies ont été détectées."


def test_perfect_class_balance() -> None:
    df = _load_dataset()
    counts = df["label"].value_counts().to_dict()
    assert set(counts.keys()) == {0, 1, 2, 3}
    for cls_id in (0, 1, 2, 3):
        assert counts[cls_id] == 2000, f"Classe {cls_id} a {counts[cls_id]} lignes au lieu de 2000."


def test_physical_bounds() -> None:
    df = _load_dataset()
    assert (df["buffer_occupancy_pct"] >= 0.0).all()
    assert (df["buffer_occupancy_pct"] <= 100.0).all()
    assert (df["packet_loss_pct"] >= 0.0).all()
    assert (df["packet_loss_pct"] <= 100.0).all()
    assert (df["current_latency_ms"] >= 5.0).all()
    assert (df["snr_db"] >= 0.5).all()
    assert (df["incoming_rate_pps"] >= 10.0).all()
    assert (df["burst_factor"] >= 0.1).all()


def test_physical_class_hierarchy() -> None:
    df = _load_dataset()
    means = df.groupby("label")[config.FEATURES].mean()

    # Débit entrant : DoS > Congestion > Normal
    assert means.loc[3, "incoming_rate_pps"] > means.loc[1, "incoming_rate_pps"]
    assert means.loc[1, "incoming_rate_pps"] > means.loc[0, "incoming_rate_pps"]

    # SNR : Dégradation_Lien fortement dégradé
    assert means.loc[2, "snr_db"] < 12.0
    assert means.loc[2, "snr_db"] < means.loc[0, "snr_db"] - 10.0

    # Latence : Normal < 50 ms, Congestion > 100 ms, DoS > 200 ms
    assert means.loc[0, "current_latency_ms"] < 50.0
    assert means.loc[1, "current_latency_ms"] > 100.0
    assert means.loc[3, "current_latency_ms"] > 200.0

    # Facteur de rafale : DoS > Congestion > Normal
    assert means.loc[3, "burst_factor"] > means.loc[1, "burst_factor"]
    assert means.loc[1, "burst_factor"] > means.loc[0, "burst_factor"]
