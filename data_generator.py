"""Générateur causal de dataset réseau Smart Grid (NAN -> WAN) sans fuite de données."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

SAMPLES_PER_CLASS = 2000

# Voisinages plausibles pour les zones de transition réalistes (anti-overfitting)
TRANSITION_NEIGHBORS: dict[int, list[int]] = {
    0: [1, 2],      # Normal <-> Congestion / Dégradation Lien
    1: [0, 2, 3],   # Congestion <-> Normal / Dégradation Lien / Attaque DoS
    2: [0, 1],      # Dégradation Lien <-> Normal / Congestion
    3: [1],         # Attaque DoS <-> Congestion
}


def _generate_class_samples(
    class_id: int,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Génère n_samples vecteurs (n_samples, 6) via des relations causales propres à la classe."""
    nominal_rate = config.NOMINAL_RATE_PPS

    if class_id == 0:  # Normal
        rate = np.clip(rng.normal(80.0, 22.0, n_samples), 30.0, 145.0)
        snr = np.clip(rng.normal(27.0, 5.2, n_samples), 14.0, 38.0)
        burst = rate / nominal_rate + rng.normal(0.0, 0.16, n_samples)
        buffer_occ = np.clip(
            12.0 + 0.25 * (rate - 40.0) + rng.normal(0.0, 9.0, n_samples),
            2.0,
            62.0,
        )
        pkt_loss = np.clip(
            0.3 + 0.04 * np.maximum(0.0, 22.0 - snr) + rng.normal(0.0, 1.2, n_samples),
            0.0,
            8.0,
        )
        latency = np.clip(
            16.0 + 0.55 * buffer_occ + 1.8 * pkt_loss + rng.normal(0.0, 8.5, n_samples),
            8.0,
            85.0,
        )
    elif class_id == 1:  # Congestion
        rate = np.clip(rng.normal(195.0, 42.0, n_samples), 105.0, 305.0)
        snr = np.clip(rng.normal(21.0, 5.5, n_samples), 10.0, 33.0)
        burst = rate / nominal_rate + rng.normal(0.0, 0.28, n_samples)
        buffer_occ = np.clip(
            58.0 + 0.28 * (rate - 125.0) + rng.normal(0.0, 11.5, n_samples),
            30.0,
            99.0,
        )
        pkt_loss = np.clip(
            2.5 + 0.14 * np.maximum(0.0, buffer_occ - 50.0) + rng.normal(0.0, 3.2, n_samples),
            0.5,
            28.0,
        )
        latency = np.clip(
            70.0 + 1.65 * buffer_occ + 2.5 * pkt_loss + rng.normal(0.0, 26.0, n_samples),
            45.0,
            340.0,
        )
    elif class_id == 2:  # Degradation_Lien
        rate = np.clip(rng.normal(92.0, 30.0, n_samples), 35.0, 175.0)
        snr = np.clip(rng.normal(7.0, 4.2, n_samples), 0.8, 18.0)
        burst = rate / nominal_rate + rng.normal(0.0, 0.20, n_samples)
        buffer_occ = np.clip(
            25.0
            + 2.8 * np.maximum(0.0, 14.0 - snr)
            + 0.12 * (rate - 60.0)
            + rng.normal(0.0, 12.0, n_samples),
            8.0,
            88.0,
        )
        pkt_loss = np.clip(
            6.5 + 1.9 * np.maximum(0.0, 14.0 - snr) + rng.normal(0.0, 5.2, n_samples),
            2.0,
            48.0,
        )
        latency = np.clip(
            55.0 + 1.1 * buffer_occ + 3.4 * pkt_loss + rng.normal(0.0, 25.0, n_samples),
            35.0,
            310.0,
        )
    elif class_id == 3:  # Attaque_DoS
        rate = np.clip(rng.normal(350.0, 78.0, n_samples), 185.0, 540.0)
        snr = np.clip(rng.normal(20.5, 5.5, n_samples), 8.0, 33.0)
        burst = rate / nominal_rate + rng.normal(0.0, 0.45, n_samples)
        buffer_occ = np.clip(
            82.0 + 0.08 * (rate - 220.0) + rng.normal(0.0, 10.0, n_samples),
            55.0,
            100.0,
        )
        pkt_loss = np.clip(
            12.0 + 0.10 * (rate - 200.0) + rng.normal(0.0, 6.8, n_samples),
            4.0,
            68.0,
        )
        latency = np.clip(
            155.0 + 1.9 * buffer_occ + 3.0 * pkt_loss + rng.normal(0.0, 42.0, n_samples),
            100.0,
            680.0,
        )
    else:
        raise ValueError(f"Classe inconnue : {class_id}")

    # Ordre strictement aligné sur config.FEATURES
    return np.column_stack([rate, buffer_occ, snr, pkt_loss, latency, burst])


def generate_dataset(
    samples_per_class: int = SAMPLES_PER_CLASS,
    transition_ratio: float = 0.08,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Construit le dataset équilibré, injecte transitions & bruit capteur, puis mélange."""
    rng = np.random.default_rng(seed)

    # 1. Génération causale pure par classe
    raw_pools: dict[int, np.ndarray] = {
        cls_id: _generate_class_samples(cls_id, samples_per_class, rng)
        for cls_id in sorted(config.CLASSES.keys())
    }

    # 2. Injection contrôlée de zones de transition (mélange linéaire avec classe voisine)
    blended_blocks: list[np.ndarray] = []
    labels_blocks: list[np.ndarray] = []

    n_transition = max(1, int(round(samples_per_class * transition_ratio)))
    for cls_id in sorted(config.CLASSES.keys()):
        X_cls = raw_pools[cls_id].copy()
        selected_idx = rng.choice(samples_per_class, size=n_transition, replace=False)
        neighbors = TRANSITION_NEIGHBORS[cls_id]

        for idx in selected_idx:
            nb_cls = int(rng.choice(neighbors))
            nb_row = raw_pools[nb_cls][int(rng.integers(0, samples_per_class))]
            alpha = float(rng.uniform(0.30, 0.58))
            X_cls[idx] = (1.0 - alpha) * X_cls[idx] + alpha * nb_row

        blended_blocks.append(X_cls)
        labels_blocks.append(np.full(samples_per_class, cls_id, dtype=int))

    X_all = np.vstack(blended_blocks)
    y_all = np.concatenate(labels_blocks)

    # 3. Bruit capteur supplémentaire (±5.5 % multiplicatif)
    sensor_noise = rng.uniform(0.945, 1.055, size=X_all.shape)
    X_all = X_all * sensor_noise

    # 4. Re-clipping aux bornes physiques valides (alignées sur config.FEATURES)
    # 0: incoming_rate_pps, 1: buffer_occupancy_pct, 2: snr_db,
    # 3: packet_loss_pct, 4: current_latency_ms, 5: burst_factor
    X_all[:, 0] = np.clip(X_all[:, 0], 10.0, None)
    X_all[:, 1] = np.clip(X_all[:, 1], 0.0, 100.0)
    X_all[:, 2] = np.clip(X_all[:, 2], 0.5, None)
    X_all[:, 3] = np.clip(X_all[:, 3], 0.0, 100.0)
    X_all[:, 4] = np.clip(X_all[:, 4], 5.0, None)
    X_all[:, 5] = np.clip(X_all[:, 5], 0.1, None)

    df = pd.DataFrame(X_all, columns=config.FEATURES)
    df["label"] = y_all

    # 5. Mélange reproductible
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    """Génère le dataset Smart Grid, le sauvegarde et affiche les statistiques par classe."""
    df = generate_dataset()
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DATASET_PATH, index=False)

    print(f"Dataset sauvegardé : {config.DATASET_PATH} (shape={df.shape})")
    print("\nRépartition des classes :")
    print(df["label"].value_counts().sort_index().rename(index=config.CLASS_LABELS_FR))

    print("\nMoyennes et écarts-types par classe :")
    stats = df.groupby("label")[config.FEATURES].agg(["mean", "std"]).round(2)
    stats.index = [config.CLASS_LABELS_FR[i] for i in stats.index]
    print(stats.to_string())


if __name__ == "__main__":
    main()
