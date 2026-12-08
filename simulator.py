"""Moteur de simulation réseau Smart Grid A/B temps réel (Classique FIFO vs Passerelle IA)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
import time
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CCCCCC",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)

TRAFFIC_CLASSES = ("C1_CRITIQUE", "C2_CONTROLE", "C3_ROUTINIER")

PACKET_SIZES_KB = {
    "C1_CRITIQUE": 0.5,
    "C2_CONTROLE": 1.0,
    "C3_ROUTINIER": 1.5,
}

SCENARIOS: dict[str, dict[str, Any]] = {
    "S1_Normal": {
        "expected_label": 0,
        "label_fr": "S1 : Normal",
        "short_fr": "S1 Normal",
        "rate_mean": 80.0,
        "rate_std": 10.0,
        "rate_min": 40,
        "rate_max": 125,
        "snr_mean": 27.0,
        "snr_std": 2.0,
        "snr_min": 19.0,
        "snr_max": 36.0,
        "shares": (0.10, 0.18, 0.72),
        "c3_redundant_prob": 0.72,
    },
    "S2_Congestion": {
        "expected_label": 1,
        "label_fr": "S2 : Congestion",
        "short_fr": "S2 Congestion",
        "rate_mean": 200.0,
        "rate_std": 18.0,
        "rate_min": 145,
        "rate_max": 265,
        "snr_mean": 21.0,
        "snr_std": 2.0,
        "snr_min": 14.0,
        "snr_max": 29.0,
        "shares": (0.10, 0.15, 0.75),
        "c3_redundant_prob": 0.76,
    },
    "S3_Degradation_Lien": {
        "expected_label": 2,
        "label_fr": "S3 : Dégradation CPL",
        "short_fr": "S3 Dégrad. CPL",
        "rate_mean": 92.0,
        "rate_std": 12.0,
        "rate_min": 50,
        "rate_max": 145,
        "snr_mean": 6.5,
        "snr_std": 1.8,
        "snr_min": 1.5,
        "snr_max": 12.5,
        "shares": (0.12, 0.18, 0.70),
        "c3_redundant_prob": 0.70,
    },
    "S4_Attaque_DoS": {
        "expected_label": 3,
        "label_fr": "S4 : Attaque DoS",
        "short_fr": "S4 Attaque DoS",
        "rate_mean": 355.0,
        "rate_std": 30.0,
        "rate_min": 260,
        "rate_max": 480,
        "snr_mean": 20.5,
        "snr_std": 2.2,
        "snr_min": 13.0,
        "snr_max": 29.0,
        "shares": (0.10, 0.18, 0.72),
        "c3_redundant_prob": 0.88,
    },
}


@dataclass
class Packet:
    """Paquet circulant sur la passerelle Smart Grid (NAN -> WAN)."""

    packet_id: int
    traffic_class: str
    size_kb: float
    is_redundant: bool
    created_tick: int


def primary_link_loss_prob(snr_db: float) -> float:
    """Probabilité physique de perte sur le lien principal CPL/RF selon le SNR."""
    if snr_db >= 18.0:
        return float(0.005 + 0.0015 * max(0.0, 24.0 - snr_db))
    return float(min(0.45, 0.005 + 0.34 / (1.0 + math.exp(0.45 * (snr_db - 7.5)))))


def compute_probe_features(
    incoming_rate_pps: float,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sonde passive mesurant les 6 variables réseau avant toute adaptation IA."""
    burst_factor = float(max(0.1, incoming_rate_pps / config.NOMINAL_RATE_PPS + rng.normal(0.0, 0.05)))
    chan_loss_pct = 100.0 * primary_link_loss_prob(snr_db)
    eff_cap = config.PRIMARY_LINK_CAPACITY_PPS * max(0.35, 1.0 - 1.8 * (chan_loss_pct / 100.0))
    overload = max(0.0, incoming_rate_pps - eff_cap)

    buffer_occ_pct = float(
        np.clip(
            12.0
            + 0.25 * max(0.0, incoming_rate_pps - 40.0)
            + 2.8 * max(0.0, 14.0 - snr_db)
            + 0.34 * overload
            + rng.normal(0.0, 3.0),
            2.0,
            100.0,
        )
    )
    packet_loss_pct = float(
        np.clip(
            chan_loss_pct
            + 0.08 * max(0.0, buffer_occ_pct - 45.0)
            + 0.085 * overload
            + rng.normal(0.0, 0.6),
            0.0,
            100.0,
        )
    )
    current_latency_ms = float(
        np.clip(
            16.0
            + 0.65 * buffer_occ_pct
            + 2.8 * packet_loss_pct
            + 1.65 * max(0.0, buffer_occ_pct - 45.0)
            + 0.90 * overload
            + rng.normal(0.0, 4.0),
            8.0,
            650.0,
        )
    )

    # Ordre strictement conforme à config.FEATURES
    return np.array(
        [
            [
                float(incoming_rate_pps),
                buffer_occ_pct,
                float(snr_db),
                packet_loss_pct,
                current_latency_ms,
                burst_factor,
            ]
        ],
        dtype=np.float64,
    )


class ClassicGateway:
    """Passerelle classique mono-file FIFO sans priorisation ni filtrage IA."""

    def __init__(self, seed: int = config.RANDOM_SEED) -> None:
        self.rng = np.random.default_rng(seed + 101)
        self.queue: deque[Packet] = deque()
        self.c1_sent_total = 0
        self.c1_delivered_total = 0
        self.c1_dropped_total = 0
        self.total_dropped_total = 0
        self.last_latency_ms = 24.0

    def process_tick(self, packets: list[Packet], snr_db: float, tick: int) -> dict[str, Any]:
        """Traite un tick de trafic en mode FIFO pur."""
        c1_arrived = sum(1 for p in packets if p.traffic_class == "C1_CRITIQUE")
        c1_dropped_tick = 0
        overflow_dropped_tick = 0

        # 1. Insertion FIFO avec rejet par débordement (> 250 paquets)
        backlog_before = len(self.queue)
        for pkt in packets:
            if len(self.queue) < config.BUFFER_MAX_PACKETS:
                self.queue.append(pkt)
            else:
                overflow_dropped_tick += 1
                if pkt.traffic_class == "C1_CRITIQUE":
                    c1_dropped_tick += 1

        # 2. Transmission sur lien principal CPL/RF
        loss_prob = primary_link_loss_prob(snr_db)
        eff_capacity = int(round(config.PRIMARY_LINK_CAPACITY_PPS * max(0.55, 1.0 - 1.2 * loss_prob)))
        n_to_tx = min(len(self.queue), eff_capacity)
        is_saturated = (backlog_before > 0) or (len(self.queue) > eff_capacity)

        c1_delivered_tick = 0
        c1_wire_dropped_tick = 0
        non_c1_tx_count = 0
        c1_positions: list[int] = []
        queue_len_before_tx = len(self.queue)

        for pos in range(n_to_tx):
            pkt = self.queue.popleft()
            if pkt.traffic_class == "C1_CRITIQUE":
                lost_on_wire = bool(self.rng.random() < loss_prob)
                if lost_on_wire:
                    c1_dropped_tick += 1
                    c1_wire_dropped_tick += 1
                else:
                    c1_delivered_tick += 1
                    # En régime saturé, attente derrière le backlog FIFO ; sinon micro-file M/D/1
                    if is_saturated:
                        c1_positions.append(max(pos, int(0.65 * queue_len_before_tx)))
                    else:
                        c1_positions.append(int(0.14 * queue_len_before_tx))
            else:
                non_c1_tx_count += 1

        non_c1_wire_dropped = int(round(non_c1_tx_count * loss_prob))
        total_dropped_tick = overflow_dropped_tick + c1_wire_dropped_tick + non_c1_wire_dropped
        self.total_dropped_total += total_dropped_tick

        # 3. Calcul physique de latence C1 et PDR C1
        retrans_penalty_ms = (loss_prob * 100.0) * 4.2
        if c1_positions:
            avg_pos = float(np.mean(c1_positions))
            c1_latency_ms = float(16.0 + 1.35 * avg_pos + retrans_penalty_ms)
            self.last_latency_ms = c1_latency_ms
        elif queue_len_before_tx > 0:
            rep_pos = 0.65 * queue_len_before_tx if is_saturated else 0.14 * queue_len_before_tx
            c1_latency_ms = float(16.0 + 1.35 * rep_pos + retrans_penalty_ms)
            self.last_latency_ms = c1_latency_ms
        else:
            c1_latency_ms = self.last_latency_ms

        self.c1_sent_total += c1_arrived
        self.c1_delivered_total += c1_delivered_tick
        self.c1_dropped_total += c1_dropped_tick

        if c1_arrived > 0:
            c1_pdr_tick_pct = float(100.0 * min(c1_delivered_tick, c1_arrived) / c1_arrived)
            # En cas de file retardée mais avec livraison cumulée, borner proprement
            if c1_delivered_tick > c1_arrived:
                c1_pdr_tick_pct = 100.0
        else:
            c1_pdr_tick_pct = 100.0

        c1_pdr_cumul_pct = (
            float(100.0 * self.c1_delivered_total / self.c1_sent_total)
            if self.c1_sent_total > 0
            else 100.0
        )

        buffer_pct = float(100.0 * len(self.queue) / config.BUFFER_MAX_PACKETS)

        return {
            "c1_arrived": c1_arrived,
            "c1_delivered_tick": c1_delivered_tick,
            "c1_dropped_tick": c1_dropped_tick,
            "c1_dropped_cumul": self.c1_dropped_total,
            "total_dropped_tick": total_dropped_tick,
            "total_dropped_cumul": self.total_dropped_total,
            "c1_latency_ms": round(c1_latency_ms, 2),
            "c1_pdr_tick_pct": round(c1_pdr_tick_pct, 2),
            "c1_pdr_cumul_pct": round(c1_pdr_cumul_pct, 2),
            "buffer_pct": round(buffer_pct, 1),
        }


class AdaptiveAIGateway:
    """Passerelle adaptative pilotée par le modèle unique best_model.pkl."""

    def __init__(
        self,
        model_artifact: dict[str, Any] | None = None,
        seed: int = config.RANDOM_SEED,
    ) -> None:
        self.rng = np.random.default_rng(seed + 202)
        if model_artifact is None:
            model_artifact = joblib.load(config.BEST_MODEL_PATH)
        self.artifact = model_artifact
        self.model = model_artifact["model"]
        self.model_name = str(model_artifact["model_name"])

        self.q_c1: deque[Packet] = deque()
        self.q_c2: deque[Packet] = deque()
        self.q_c3: deque[Packet] = deque()

        self.c1_sent_total = 0
        self.c1_delivered_total = 0
        self.c1_dropped_total = 0
        self.filtered_cumul = 0
        self.c1_routed_4g_cumul = 0
        self.total_in_kb_cumul = 0.0
        self.filtered_kb_cumul = 0.0
        self.routed_4g_kb_cumul = 0.0
        self.last_latency_ms = 20.0

    def _total_queued(self) -> int:
        return len(self.q_c1) + len(self.q_c2) + len(self.q_c3)

    def process_tick(
        self,
        packets: list[Packet],
        probe_vector: np.ndarray,
        snr_db: float,
        tick: int,
    ) -> dict[str, Any]:
        """Prédit l'état réseau puis applique QoS, filtrage Edge et secours 4G sélectif."""
        # 1. Inférence temps réel chronométrée
        t0 = time.perf_counter()
        pred_class = int(self.model.predict(probe_vector)[0])
        proba = self.model.predict_proba(probe_vector)[0]
        inference_ms = float((time.perf_counter() - t0) * 1000.0)
        confidence_pct = float(np.max(proba) * 100.0)

        # 2. Activation des 3 réflexes automatiques
        qos_active = pred_class in config.CRITICAL_CLASS_IDS
        edge_filter_active = pred_class in (1, 3)  # Congestion ou Attaque_DoS

        total_in_kb = sum(p.size_kb for p in packets)
        c1_arrived = sum(1 for p in packets if p.traffic_class == "C1_CRITIQUE")

        # Réflexe 2 : Filtrage Edge Send-on-Delta avant entrée en file
        filtered_tick = 0
        filtered_kb = 0.0
        kept_packets: list[Packet] = []

        for pkt in packets:
            if edge_filter_active and pkt.traffic_class == "C3_ROUTINIER" and pkt.is_redundant:
                filtered_tick += 1
                filtered_kb += pkt.size_kb
            else:
                kept_packets.append(pkt)

        # Insertion en files (séparées si QoS actif, sinon insertion ordonnée)
        c1_dropped_tick = 0
        for pkt in kept_packets:
            if pkt.traffic_class == "C1_CRITIQUE":
                # Réserve prioritaire : évince C3 si plein pour ne jamais perdre une alerte critique
                if self._total_queued() >= config.BUFFER_MAX_PACKETS and len(self.q_c3) > 0:
                    self.q_c3.pop()
                if self._total_queued() < config.BUFFER_MAX_PACKETS:
                    self.q_c1.append(pkt)
                else:
                    c1_dropped_tick += 1
            elif pkt.traffic_class == "C2_CONTROLE":
                if self._total_queued() >= config.BUFFER_MAX_PACKETS and len(self.q_c3) > 0:
                    self.q_c3.pop()
                if self._total_queued() < config.BUFFER_MAX_PACKETS:
                    self.q_c2.append(pkt)
            else:
                if self._total_queued() < config.BUFFER_MAX_PACKETS:
                    self.q_c3.append(pkt)

        buffer_pct_pre_tx = 100.0 * self._total_queued() / config.BUFFER_MAX_PACKETS
        # Réflexe 3 : Secours sélectif 4G/5G si dégradation lien OU saturation > 75 %
        failover_active = (pred_class == 2) or (buffer_pct_pre_tx > 75.0) or (snr_db < 13.0)

        loss_primary = primary_link_loss_prob(snr_db)
        loss_backup_4g = 0.002  # 0.2 % sur réseau cellulaire 4G/5G

        c1_delivered_tick = 0
        c1_latencies: list[float] = []
        c1_routed_4g_tick = 0
        routed_4g_kb_tick = 0.0

        # A. Traitement prioritaire du secours 4G/5G sélectif (C1 + C2 critique uniquement)
        backup_budget = int(config.BACKUP_LINK_CAPACITY_PPS)
        if failover_active:
            while self.q_c1 and backup_budget > 0:
                pkt = self.q_c1.popleft()
                backup_budget -= 1
                c1_routed_4g_tick += 1
                routed_4g_kb_tick += pkt.size_kb
                if self.rng.random() < loss_backup_4g:
                    c1_dropped_tick += 1
                else:
                    c1_delivered_tick += 1
                    c1_latencies.append(float(18.5 + self.rng.uniform(0.5, 6.5) + inference_ms))

            if pred_class == 2 or snr_db < 12.0:
                while self.q_c2 and backup_budget > 0:
                    pkt = self.q_c2.popleft()
                    backup_budget -= 1
                    routed_4g_kb_tick += pkt.size_kb

        # B. Traitement sur le lien principal CPL/RF gratuit
        primary_budget = int(round(config.PRIMARY_LINK_CAPACITY_PPS * max(0.55, 1.0 - 1.2 * loss_primary)))
        tx_index = 0

        if qos_active:
            # Strict Priority Queuing : C1 -> C2 -> C3
            while self.q_c1 and primary_budget > 0:
                pkt = self.q_c1.popleft()
                primary_budget -= 1
                tx_index += 1
                if self.rng.random() < loss_primary:
                    c1_dropped_tick += 1
                else:
                    c1_delivered_tick += 1
                    c1_latencies.append(float(16.0 + 0.14 * tx_index + inference_ms))

            while self.q_c2 and primary_budget > 0:
                self.q_c2.popleft()
                primary_budget -= 1
                tx_index += 1

            while self.q_c3 and primary_budget > 0:
                self.q_c3.popleft()
                primary_budget -= 1
                tx_index += 1
        else:
            # Régime normal sain : drain équilibré des paquets sur lien principal
            for q in (self.q_c1, self.q_c2, self.q_c3):
                while q and primary_budget > 0:
                    pkt = q.popleft()
                    primary_budget -= 1
                    tx_index += 1
                    if pkt.traffic_class == "C1_CRITIQUE":
                        if self.rng.random() < loss_primary:
                            c1_dropped_tick += 1
                        else:
                            c1_delivered_tick += 1
                            c1_latencies.append(
                                float(16.0 + 0.25 * tx_index + (loss_primary * 100.0) * 2.0 + inference_ms)
                            )

        # 3. Consolidation des métriques
        if c1_latencies:
            c1_latency_ms = float(np.mean(c1_latencies))
            self.last_latency_ms = c1_latency_ms
        else:
            c1_latency_ms = self.last_latency_ms

        self.c1_sent_total += c1_arrived
        self.c1_delivered_total += c1_delivered_tick
        self.c1_dropped_total += c1_dropped_tick
        self.filtered_cumul += filtered_tick
        self.c1_routed_4g_cumul += c1_routed_4g_tick
        self.total_in_kb_cumul += total_in_kb
        self.filtered_kb_cumul += filtered_kb
        self.routed_4g_kb_cumul += routed_4g_kb_tick

        bandwidth_saved_pct = float(100.0 * filtered_kb / total_in_kb) if total_in_kb > 0 else 0.0
        routed_4g_mb = routed_4g_kb_tick / 1024.0
        total_in_mb = total_in_kb / 1024.0
        mobile_cost_eur = float(routed_4g_mb * config.BACKUP_COST_PER_MB)
        naive_4g_cost_eur = float(total_in_mb * config.BACKUP_COST_PER_MB)
        mobile_cost_saved_pct = (
            float(100.0 * (1.0 - mobile_cost_eur / naive_4g_cost_eur))
            if naive_4g_cost_eur > 0
            else 100.0
        )

        c1_pdr_tick_pct = (
            float(100.0 * min(c1_delivered_tick, c1_arrived) / c1_arrived)
            if c1_arrived > 0
            else 100.0
        )
        c1_pdr_cumul_pct = (
            float(100.0 * self.c1_delivered_total / self.c1_sent_total)
            if self.c1_sent_total > 0
            else 100.0
        )
        buffer_pct = float(100.0 * self._total_queued() / config.BUFFER_MAX_PACKETS)

        return {
            "pred_class": pred_class,
            "pred_label_fr": config.CLASS_LABELS_FR[pred_class],
            "ai_confidence_pct": round(confidence_pct, 1),
            "ai_inference_ms": round(inference_ms, 3),
            "qos_active": qos_active,
            "edge_filter_active": edge_filter_active,
            "failover_active": failover_active,
            "c1_arrived": c1_arrived,
            "c1_delivered_tick": c1_delivered_tick,
            "c1_dropped_tick": c1_dropped_tick,
            "c1_dropped_cumul": self.c1_dropped_total,
            "c1_latency_ms": round(c1_latency_ms, 2),
            "c1_pdr_tick_pct": round(c1_pdr_tick_pct, 2),
            "c1_pdr_cumul_pct": round(c1_pdr_cumul_pct, 2),
            "buffer_pct": round(buffer_pct, 1),
            "packets_filtered_tick": filtered_tick,
            "packets_filtered_cumul": self.filtered_cumul,
            "bandwidth_saved_pct": round(bandwidth_saved_pct, 1),
            "c1_routed_4g_tick": c1_routed_4g_tick,
            "c1_routed_4g_cumul": self.c1_routed_4g_cumul,
            "mobile_cost_eur": round(mobile_cost_eur, 5),
            "naive_4g_cost_eur": round(naive_4g_cost_eur, 5),
            "mobile_cost_saved_pct": round(mobile_cost_saved_pct, 1),
        }


class SmartGridSimulator:
    """Orchestrateur A/B exécutant ClassicGateway et AdaptiveAIGateway sur un flux identique."""

    def __init__(
        self,
        model_artifact: dict[str, Any] | None = None,
        seed: int = config.RANDOM_SEED,
    ) -> None:
        self.model_artifact = model_artifact or joblib.load(config.BEST_MODEL_PATH)
        self.reset(seed=seed)

    def reset(self, seed: int = config.RANDOM_SEED) -> None:
        """Réinitialise complètement les deux passerelles et l'historique."""
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.tick_count = 0
        self.next_packet_id = 1
        self.classic = ClassicGateway(seed=seed)
        self.ai = AdaptiveAIGateway(model_artifact=self.model_artifact, seed=seed)
        self.history: list[dict[str, Any]] = []

    def _generate_tick_traffic(self, scenario_key: str, tick: int) -> tuple[list[Packet], float]:
        """Génère le flux de paquets et le SNR physique pour un tick du scénario."""
        spec = SCENARIOS[scenario_key]
        snr_db = float(
            np.clip(
                self.rng.normal(spec["snr_mean"], spec["snr_std"]),
                spec["snr_min"],
                spec["snr_max"],
            )
        )
        n_packets = int(
            np.clip(
                round(self.rng.normal(spec["rate_mean"], spec["rate_std"])),
                spec["rate_min"],
                spec["rate_max"],
            )
        )

        packets: list[Packet] = []
        if scenario_key == "S4_Attaque_DoS":
            # Fond légitime (~80 pps) + rafale malveillante C3 répétitive
            n_legit = int(np.clip(round(self.rng.normal(80.0, 8.0)), 50, 110))
            n_flood = max(40, n_packets - n_legit)
            shares = spec["shares"]

            for _ in range(n_legit):
                cls = str(self.rng.choice(TRAFFIC_CLASSES, p=shares))
                is_red = bool(cls == "C3_ROUTINIER" and self.rng.random() < 0.72)
                packets.append(
                    Packet(
                        packet_id=self.next_packet_id,
                        traffic_class=cls,
                        size_kb=PACKET_SIZES_KB[cls],
                        is_redundant=is_red,
                        created_tick=tick,
                    )
                )
                self.next_packet_id += 1

            for _ in range(n_flood):
                is_red = bool(self.rng.random() < spec["c3_redundant_prob"])
                packets.append(
                    Packet(
                        packet_id=self.next_packet_id,
                        traffic_class="C3_ROUTINIER",
                        size_kb=PACKET_SIZES_KB["C3_ROUTINIER"],
                        is_redundant=is_red,
                        created_tick=tick,
                    )
                )
                self.next_packet_id += 1

            self.rng.shuffle(packets)
        else:
            shares = spec["shares"]
            for _ in range(n_packets):
                cls = str(self.rng.choice(TRAFFIC_CLASSES, p=shares))
                is_red = bool(cls == "C3_ROUTINIER" and self.rng.random() < spec["c3_redundant_prob"])
                packets.append(
                    Packet(
                        packet_id=self.next_packet_id,
                        traffic_class=cls,
                        size_kb=PACKET_SIZES_KB[cls],
                        is_redundant=is_red,
                        created_tick=tick,
                    )
                )
                self.next_packet_id += 1

        return packets, snr_db

    @staticmethod
    def _build_explanation(
        pred_class: int,
        snr_db: float,
        classic_res: dict[str, Any],
        ai_res: dict[str, Any],
    ) -> str:
        """Génère une explication claire, dynamique et chiffrée en français."""
        conf = ai_res["ai_confidence_pct"]
        inf_ms = ai_res["ai_inference_ms"]
        ai_lat = ai_res["c1_latency_ms"]
        cl_lat = classic_res["c1_latency_ms"]

        if pred_class == 0:
            return (
                f"Réseau sain (confiance {conf:.1f} %). Aucune contrainte : le trafic circule "
                f"normalement sur le lien principal CPL/RF gratuit (latence critique : {ai_lat:.1f} ms)."
            )
        if pred_class == 2:
            return (
                f"Alerte IA : Dégradation CPL/RF détectée (SNR {snr_db:.1f} dB, confiance {conf:.1f} %). "
                f"Bascule sélective 4G/5G activée uniquement pour les {ai_res['c1_routed_4g_tick']} alertes critiques "
                f"(PDR {ai_res['c1_pdr_tick_pct']:.1f} % vs {classic_res['c1_pdr_tick_pct']:.1f} % en classique, "
                f"tout en évitant {ai_res['mobile_cost_saved_pct']:.1f} % de coût mobile)."
            )
        state_name = "Congestion" if pred_class == 1 else "Attaque DoS"
        return (
            f"Alerte IA : {state_name} détectée en {inf_ms:.2f} ms (confiance {conf:.1f} %). "
            f"Réflexes activés : Voie Prioritaire QoS + Filtrage Edge "
            f"({ai_res['packets_filtered_tick']} relevés inutiles bloqués, "
            f"-{ai_res['bandwidth_saved_pct']:.1f} % de trafic). "
            f"Latence critique maintenue à {ai_lat:.1f} ms contre {cl_lat:.1f} ms en réseau classique."
        )

    def step(self, scenario_key: str) -> dict[str, Any]:
        """Avance la simulation A/B d'un tick (1 seconde simulée)."""
        if scenario_key not in SCENARIOS:
            raise ValueError(f"Scénario inconnu : {scenario_key}")

        self.tick_count += 1
        tick = self.tick_count
        spec = SCENARIOS[scenario_key]

        packets, snr_db = self._generate_tick_traffic(scenario_key, tick)
        c1_packets_in = sum(1 for p in packets if p.traffic_class == "C1_CRITIQUE")
        c2_packets_in = sum(1 for p in packets if p.traffic_class == "C2_CONTROLE")
        c3_packets_in = sum(1 for p in packets if p.traffic_class == "C3_ROUTINIER")
        probe_vector = compute_probe_features(float(len(packets)), snr_db, self.rng)

        # Copie exacte du flux pour comparaison A/B parfaitement équitable
        packets_classic = [replace(p) for p in packets]
        packets_ai = [replace(p) for p in packets]

        classic_res = self.classic.process_tick(packets_classic, snr_db, tick)
        ai_res = self.ai.process_tick(packets_ai, probe_vector, snr_db, tick)

        explanation = self._build_explanation(ai_res["pred_class"], snr_db, classic_res, ai_res)

        record = {
            "tick": tick,
            "scenario_key": scenario_key,
            "scenario_label_fr": spec["label_fr"],
            "expected_label": spec["expected_label"],
            "incoming_rate_pps": len(packets),
            "c1_packets_in": c1_packets_in,
            "c2_packets_in": c2_packets_in,
            "c3_packets_in": c3_packets_in,
            "snr_db": round(snr_db, 2),
            "pred_class": ai_res["pred_class"],
            "pred_label_fr": ai_res["pred_label_fr"],
            "ai_correct": int(ai_res["pred_class"] == spec["expected_label"]),
            "ai_confidence_pct": ai_res["ai_confidence_pct"],
            "ai_inference_ms": ai_res["ai_inference_ms"],
            "qos_active": ai_res["qos_active"],
            "edge_filter_active": ai_res["edge_filter_active"],
            "failover_active": ai_res["failover_active"],
            "classic_c1_latency_ms": classic_res["c1_latency_ms"],
            "classic_c1_pdr_tick_pct": classic_res["c1_pdr_tick_pct"],
            "classic_c1_pdr_cumul_pct": classic_res["c1_pdr_cumul_pct"],
            "classic_c1_dropped_tick": classic_res["c1_dropped_tick"],
            "classic_c1_dropped_cumul": classic_res["c1_dropped_cumul"],
            "classic_total_dropped_tick": classic_res["total_dropped_tick"],
            "classic_total_dropped": classic_res["total_dropped_cumul"],
            "classic_buffer_pct": classic_res["buffer_pct"],
            "ai_c1_latency_ms": ai_res["c1_latency_ms"],
            "ai_c1_pdr_tick_pct": ai_res["c1_pdr_tick_pct"],
            "ai_c1_pdr_cumul_pct": ai_res["c1_pdr_cumul_pct"],
            "ai_c1_dropped_tick": ai_res["c1_dropped_tick"],
            "ai_c1_dropped_cumul": ai_res["c1_dropped_cumul"],
            "ai_buffer_pct": ai_res["buffer_pct"],
            "packets_filtered_edge": ai_res["packets_filtered_tick"],
            "packets_filtered_tick": ai_res["packets_filtered_tick"],
            "packets_filtered_cumul": ai_res["packets_filtered_cumul"],
            "bandwidth_saved_pct": ai_res["bandwidth_saved_pct"],
            "c1_routed_4g": ai_res["c1_routed_4g_tick"],
            "c1_routed_4g_tick": ai_res["c1_routed_4g_tick"],
            "c1_routed_4g_cumul": ai_res["c1_routed_4g_cumul"],
            "mobile_cost_eur": ai_res["mobile_cost_eur"],
            "naive_4g_cost_eur": ai_res["naive_4g_cost_eur"],
            "mobile_cost_saved_pct": ai_res["mobile_cost_saved_pct"],
            "live_explanation": explanation,
        }
        self.history.append(record)
        return record


def run_full_benchmark(
    ticks_per_scenario: int = 100,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Exécute les 4 scénarios S1-S4 avec reset complet et exporte scenario_report.csv."""
    artifact = joblib.load(config.BEST_MODEL_PATH)
    sim = SmartGridSimulator(model_artifact=artifact, seed=seed)

    rows: list[dict[str, Any]] = []
    for idx, scenario_key in enumerate(SCENARIOS.keys()):
        sim.reset(seed=seed + idx * 1000)
        steps = [sim.step(scenario_key) for _ in range(ticks_per_scenario)]
        df_sc = pd.DataFrame(steps)

        classic_lat = float(df_sc["classic_c1_latency_ms"].mean())
        ai_lat = float(df_sc["ai_c1_latency_ms"].mean())
        lat_reduction = (
            float(100.0 * (classic_lat - ai_lat) / classic_lat)
            if classic_lat > 0
            else 0.0
        )

        # PDR réel cumulé sur l'ensemble des paquets C1 émis durant le scénario
        classic_pdr = float(df_sc["classic_c1_pdr_cumul_pct"].iloc[-1])
        ai_pdr = float(df_sc["ai_c1_pdr_cumul_pct"].iloc[-1])
        pdr_gain = float(ai_pdr - classic_pdr)

        classic_dropped = int(df_sc["classic_c1_dropped_cumul"].iloc[-1])
        ai_dropped = int(df_sc["ai_c1_dropped_cumul"].iloc[-1])

        bw_saved = float(
            100.0 * sim.ai.filtered_kb_cumul / sim.ai.total_in_kb_cumul
            if sim.ai.total_in_kb_cumul > 0
            else 0.0
        )
        cost_saved = float(
            100.0 * (1.0 - sim.ai.routed_4g_kb_cumul / sim.ai.total_in_kb_cumul)
            if sim.ai.total_in_kb_cumul > 0
            else 100.0
        )
        ai_acc = float(df_sc["ai_correct"].mean() * 100.0)
        ai_inf_ms = float(df_sc["ai_inference_ms"].mean())

        rows.append(
            {
                "scenario_key": scenario_key,
                "scenario_label_fr": SCENARIOS[scenario_key]["label_fr"],
                "classic_c1_latency_ms": round(classic_lat, 2),
                "ai_c1_latency_ms": round(ai_lat, 2),
                "latency_reduction_pct": round(lat_reduction, 1),
                "classic_c1_pdr_pct": round(classic_pdr, 2),
                "ai_c1_pdr_pct": round(ai_pdr, 2),
                "pdr_gain_pts": round(pdr_gain, 2),
                "classic_c1_dropped_total": classic_dropped,
                "ai_c1_dropped_total": ai_dropped,
                "bandwidth_saved_pct": round(bw_saved, 1),
                "mobile_cost_saved_pct": round(cost_saved, 1),
                "ai_detection_accuracy_pct": round(ai_acc, 1),
                "ai_avg_inference_ms": round(ai_inf_ms, 3),
            }
        )

    report_df = pd.DataFrame(rows)
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(config.SCENARIO_REPORT_PATH, index=False)
    return report_df


def generate_executive_chart(report_df: pd.DataFrame) -> None:
    """Génère artifacts/avant_apres_comparison.png (300 DPI, 3 panneaux PowerPoint)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.5), facecolor="white")

    short_labels = [SCENARIOS[k]["short_fr"] for k in report_df["scenario_key"]]
    x = np.arange(len(short_labels))
    w = 0.36

    # Panneau 1 : Latence Alertes Critiques (ms)
    b1_c = ax1.bar(
        x - w / 2,
        report_df["classic_c1_latency_ms"],
        w,
        label="Couche Classique (FIFO)",
        color=config.COLOR_CLASSIC,
    )
    b1_a = ax1.bar(
        x + w / 2,
        report_df["ai_c1_latency_ms"],
        w,
        label="Passerelle Adaptative IA",
        color=config.COLOR_AI,
    )
    ax1.axhline(
        config.IEC61850_CRITICAL_LATENCY_MS,
        color=config.COLOR_CLASSIC,
        linestyle="--",
        lw=1.6,
        label="Seuil IEC 61850 (50 ms)",
    )
    max_lat = float(max(report_df["classic_c1_latency_ms"].max(), 65.0))
    ax1.set_ylim(0, max_lat * 1.32)
    for bars in (b1_c, b1_a):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + max_lat * 0.018,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, rotation=12, fontweight="bold")
    ax1.set_ylabel("Latence Moyenne C1 (ms)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax1.set_title("1. Latence Alertes Critiques (ms)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", fontsize=7.6)

    # Panneau 2 : Fiabilité Alertes Critiques (PDR %)
    b2_c = ax2.bar(
        x - w / 2,
        report_df["classic_c1_pdr_pct"],
        w,
        label="Couche Classique (FIFO)",
        color=config.COLOR_CLASSIC,
    )
    b2_a = ax2.bar(
        x + w / 2,
        report_df["ai_c1_pdr_pct"],
        w,
        label="Passerelle Adaptative IA",
        color=config.COLOR_AI,
    )
    ax2.set_ylim(0, 122)
    for bars in (b2_c, b2_a):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.5,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, rotation=12, fontweight="bold")
    ax2.set_ylabel("Taux de Livraison PDR (%)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax2.set_title("2. Fiabilité Alertes Critiques (PDR %)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", fontsize=7.6)

    # Panneau 3 : Efficacité Réseau & Économique (S2, S3, S4)
    crises = report_df[report_df["scenario_key"] != "S1_Normal"].reset_index(drop=True)
    crisis_labels = [SCENARIOS[k]["short_fr"] for k in crises["scenario_key"]]
    xc = np.arange(len(crisis_labels))

    b3_bw = ax3.bar(
        xc - w / 2,
        crises["bandwidth_saved_pct"],
        w,
        label="Trafic inutile filtré (%)",
        color=config.COLOR_PRIMARY,
    )
    b3_cost = ax3.bar(
        xc + w / 2,
        crises["mobile_cost_saved_pct"],
        w,
        label="Coût 4G/5G évité (%)",
        color=config.COLOR_ACCENT,
    )
    ax3.set_ylim(0, 122)
    for bars in (b3_bw, b3_cost):
        for bar in bars:
            h = bar.get_height()
            ax3.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.5,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )
    ax3.set_xticks(xc)
    ax3.set_xticklabels(crisis_labels, rotation=12, fontweight="bold")
    ax3.set_ylabel("Économie réalisée (%)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax3.set_title("3. Efficacité Réseau & Coût (Crises)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax3.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", fontsize=7.6)

    fig.suptitle(
        "SmartGrid Adaptive Gateway — Impact Réel Avant / Après (Simulation A/B 400 secondes)",
        fontsize=13,
        fontweight="bold",
        color=config.COLOR_PRIMARY,
        y=1.02,
    )
    fig.tight_layout(pad=1.8)
    fig.savefig(config.AVANT_APRES_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    report = run_full_benchmark(ticks_per_scenario=100, seed=config.RANDOM_SEED)
    generate_executive_chart(report)
    print("\n=== BENCHMARK RÉSEAU A/B COMPLET (S1 À S4 — 100 TICKS/SCÉNARIO) ===")
    print(report.to_string(index=False))
    print(f"\nRapport CSV sauvegardé : {config.SCENARIO_REPORT_PATH}")
    print(f"Planche PNG sauvegardée : {config.AVANT_APRES_PNG}")
