"""Tests de validation ML, réalisme scientifique, latence Edge et figures PNG."""

import joblib
import numpy as np
import pandas as pd

import config


def test_benchmark_csv_valid() -> None:
    assert config.BENCHMARK_CSV_PATH.exists(), "benchmark_results.csv introuvable."
    df = pd.read_csv(config.BENCHMARK_CSV_PATH)
    assert len(df) == 10, f"Attendu 10 modèles, trouvé {len(df)}."
    assert not df.isna().any().any(), "NaN détecté dans benchmark_results.csv."


def test_best_model_artifact_structure() -> None:
    assert config.BEST_MODEL_PATH.exists(), "best_model.pkl introuvable."
    artifact = joblib.load(config.BEST_MODEL_PATH)
    for key in ("model", "model_name", "tuned", "best_params", "features", "classes", "metrics"):
        assert key in artifact, f"Clé manquante dans best_model.pkl : {key}"
    assert artifact["features"] == config.FEATURES
    assert artifact["classes"] == config.CLASSES


def test_ml_realism_and_edge_latency_bounds() -> None:
    artifact = joblib.load(config.BEST_MODEL_PATH)
    m = artifact["metrics"]
    assert 0.91 <= m["accuracy"] <= 0.985, f"Accuracy hors bornes [0.91, 0.985] : {m['accuracy']}"
    assert 0.91 <= m["f1_macro"] <= 0.985, f"F1 Macro hors bornes [0.91, 0.985] : {m['f1_macro']}"
    assert m["critical_recall"] >= 0.92, f"Critical Recall insuffisant : {m['critical_recall']}"
    assert m["roc_auc_macro"] >= 0.96, f"ROC-AUC insuffisant : {m['roc_auc_macro']}"
    assert m["inference_latency_ms"] < 5.0, f"Latence Edge >= 5.0 ms : {m['inference_latency_ms']}"


def test_confusion_matrix_consistency() -> None:
    artifact = joblib.load(config.BEST_MODEL_PATH)
    cm = np.asarray(artifact["metrics"]["confusion_matrix"], dtype=int)
    assert cm.shape == (4, 4)
    assert int(np.sum(cm)) == 1600
    for row_idx in range(4):
        row_recall = cm[row_idx, row_idx] / np.sum(cm[row_idx, :])
        assert row_recall > 0.88, f"Recall ligne {row_idx} trop faible : {row_recall:.3f}"


def test_live_unit_inference() -> None:
    artifact = joblib.load(config.BEST_MODEL_PATH)
    model = artifact["model"]
    # Vecteur réaliste correspondant à un état Normal
    x_sample = np.array([[80.0, 22.0, 27.0, 0.5, 29.0, 1.0]], dtype=np.float64)
    pred = int(model.predict(x_sample)[0])
    proba = model.predict_proba(x_sample)[0]
    assert pred in {0, 1, 2, 3}
    assert len(proba) == 4
    assert abs(float(np.sum(proba)) - 1.0) < 1e-5


def test_visual_png_artifacts_exist() -> None:
    png_paths = [
        config.CONFUSION_MATRIX_PNG,
        config.FEATURE_IMPORTANCE_PNG,
        config.ROC_METRICS_PNG,
        config.MODEL_COMPARISON_PNG,
    ]
    for p in png_paths:
        assert p.exists(), f"Visuel PNG manquant : {p}"
        assert p.stat().st_size > 20 * 1024, f"Fichier PNG trop petit (< 20 Ko) : {p}"
