"""Contrat unique de configuration pour le projet SmartGrid Adaptive Gateway."""

from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Reproductibilité
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# 2. Chemins (pathlib.Path)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = ARTIFACTS_DIR / "dataset_smartgrid.csv"
BEST_MODEL_PATH = ARTIFACTS_DIR / "best_model.pkl"
BENCHMARK_CSV_PATH = ARTIFACTS_DIR / "benchmark_results.csv"
SCENARIO_REPORT_PATH = ARTIFACTS_DIR / "scenario_report.csv"

CONFUSION_MATRIX_PNG = ARTIFACTS_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PNG = ARTIFACTS_DIR / "feature_importance.png"
ROC_METRICS_PNG = ARTIFACTS_DIR / "roc_and_metrics.png"
MODEL_COMPARISON_PNG = ARTIFACTS_DIR / "model_comparison.png"
AVANT_APRES_PNG = ARTIFACTS_DIR / "avant_apres_comparison.png"

# ---------------------------------------------------------------------------
# 3. Les 6 Variables Réseau (Features strictement ordonnées)
# ---------------------------------------------------------------------------
FEATURES = [
    "incoming_rate_pps",
    "buffer_occupancy_pct",
    "snr_db",
    "packet_loss_pct",
    "current_latency_ms",
    "burst_factor",
]

FEATURE_LABELS_FR = {
    "incoming_rate_pps": "Débit entrant (paquets/s)",
    "buffer_occupancy_pct": "Occupation du buffer (%)",
    "snr_db": "Qualité du signal SNR (dB)",
    "packet_loss_pct": "Taux de perte de paquets (%)",
    "current_latency_ms": "Latence courante (ms)",
    "burst_factor": "Facteur de rafale (Burst)",
}

# ---------------------------------------------------------------------------
# 4. Les 4 Classes d'État Réseau
# ---------------------------------------------------------------------------
CLASSES = {
    0: "Normal",
    1: "Congestion",
    2: "Degradation_Lien",
    3: "Attaque_DoS",
}

CLASS_LABELS_FR = {
    0: "Normal",
    1: "Congestion",
    2: "Dégradation Lien",
    3: "Attaque DoS",
}

CRITICAL_CLASS_IDS = [1, 2, 3]

# ---------------------------------------------------------------------------
# 5. Constantes Physiques de la Passerelle Smart Grid (NAN -> WAN)
# ---------------------------------------------------------------------------
NOMINAL_RATE_PPS = 80.0
PRIMARY_LINK_CAPACITY_PPS = 130.0
BACKUP_LINK_CAPACITY_PPS = 300.0
BUFFER_MAX_PACKETS = 250
PRIMARY_COST_PER_MB = 0.0
BACKUP_COST_PER_MB = 0.05
IEC61850_CRITICAL_LATENCY_MS = 50.0
CONTROL_LATENCY_LIMIT_MS = 200.0
EDGE_LATENCY_BUDGET_MS = 5.0

# ---------------------------------------------------------------------------
# 6. Palette Visuelle Invariable
# ---------------------------------------------------------------------------
COLOR_CLASSIC = "#E63946"
COLOR_AI = "#2A9D8F"
COLOR_PRIMARY = "#1D3557"
COLOR_ACCENT = "#F4A261"
COLOR_NEUTRAL = "#6C757D"
COLOR_BG_LIGHT = "#F8F9FA"
