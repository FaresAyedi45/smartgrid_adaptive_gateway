"""Laboratoire ML/DL (Top 10), sélection Edge, tuning et export du modèle unique."""

from __future__ import annotations

import datetime as dt
import os
import time
import warnings
from typing import Any

os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402

# Palette graphique propre pour les courbes et figures
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CCCCCC",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
    }
)


def build_candidate_models() -> dict[str, Any]:
    """Retourne les 10 estimateurs ML & Deep Learning diversifiés du benchmark."""
    seed = config.RANDOM_SEED
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=seed),
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=7),
        "SVM (RBF Kernel)": SVC(kernel="rbf", probability=True, random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=120, max_depth=14, random_state=seed, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=120, max_depth=14, random_state=seed, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150, max_depth=8, random_state=seed
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        ),
        "Deep Neural Network (MLP 128-64-32)": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            early_stopping=True,
            max_iter=300,
            random_state=seed,
        ),
    }


def get_param_distributions() -> dict[str, dict[str, list[Any]]]:
    """Grilles d'hyperparamètres adaptées à chacun des 10 algorithmes."""
    return {
        "Logistic Regression": {
            "clf__C": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
        },
        "Gaussian Naive Bayes": {
            "clf__var_smoothing": [1e-10, 1e-9, 1e-8, 1e-7, 1e-6],
        },
        "Decision Tree": {
            "clf__max_depth": [6, 8, 10, 12, 15],
            "clf__min_samples_split": [2, 5, 10, 20],
            "clf__min_samples_leaf": [1, 2, 5, 8],
            "clf__criterion": ["gini", "entropy"],
        },
        "K-Nearest Neighbors (KNN)": {
            "clf__n_neighbors": [3, 5, 7, 9, 11, 15],
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2],
        },
        "SVM (RBF Kernel)": {
            "clf__C": [0.5, 1.0, 2.0, 5.0, 10.0],
            "clf__gamma": ["scale", "auto", 0.05, 0.1, 0.25],
        },
        "Random Forest": {
            "clf__n_estimators": [80, 100, 120, 150],
            "clf__max_depth": [10, 12, 14, 18],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
        },
        "Extra Trees": {
            "clf__n_estimators": [80, 100, 120, 150],
            "clf__max_depth": [10, 12, 14, 18],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
        },
        "HistGradientBoosting": {
            "clf__max_iter": [100, 150, 200, 250],
            "clf__max_depth": [6, 8, 10, None],
            "clf__learning_rate": [0.05, 0.08, 0.1, 0.15],
            "clf__min_samples_leaf": [15, 20, 30, 40],
            "clf__l2_regularization": [0.0, 0.1, 1.0],
        },
        "XGBoost": {
            "clf__n_estimators": [80, 120, 150, 200],
            "clf__max_depth": [4, 5, 6, 8],
            "clf__learning_rate": [0.05, 0.08, 0.1, 0.15],
            "clf__subsample": [0.8, 0.9, 1.0],
            "clf__colsample_bytree": [0.8, 0.9, 1.0],
        },
        "Deep Neural Network (MLP 128-64-32)": {
            "clf__hidden_layer_sizes": [(128, 64, 32), (128, 64), (64, 32)],
            "clf__alpha": [1e-4, 5e-4, 1e-3, 5e-3],
            "clf__learning_rate_init": [5e-4, 1e-3, 2e-3],
        },
    }


def make_pipeline(estimator: Any) -> Pipeline:
    """Encapsule un estimateur dans un Pipeline avec StandardScaler (anti-fuite)."""
    return Pipeline([("scaler", StandardScaler()), ("clf", estimator)])


def measure_unit_inference_latency_ms(
    pipeline: Pipeline,
    X_samples: np.ndarray,
    n_calls: int = 500,
    n_warmup: int = 20,
) -> float:
    """Mesure le temps moyen d'inférence unitaire (en ms) sur des vecteurs NumPy (1, 6)."""
    n_total = len(X_samples)
    for i in range(n_warmup):
        pipeline.predict(X_samples[i % n_total : (i % n_total) + 1])

    start = time.perf_counter()
    for i in range(n_calls):
        idx = i % n_total
        pipeline.predict(X_samples[idx : idx + 1])
    elapsed = time.perf_counter() - start
    return float((elapsed / n_calls) * 1000.0)


def compute_edge_score(
    f1_macro: float,
    critical_recall: float,
    inference_latency_ms: float,
) -> float:
    """Calcule le score composite Edge (précision + rappel critique + latence < 5 ms)."""
    speed_score = max(0.0, 1.0 - inference_latency_ms / config.EDGE_LATENCY_BUDGET_MS)
    score = 0.55 * f1_macro + 0.30 * critical_recall + 0.15 * speed_score
    if inference_latency_ms > config.EDGE_LATENCY_BUDGET_MS:
        score -= 0.25
    return float(score)


def evaluate_pipeline(
    pipeline: Pipeline,
    X_test_np: np.ndarray,
    y_test_np: np.ndarray,
    cv_f1_macro: float,
) -> dict[str, Any]:
    """Évalue un pipeline déjà entraîné sur le jeu de test."""
    y_pred = pipeline.predict(X_test_np)
    y_proba = pipeline.predict_proba(X_test_np)

    test_acc = float(accuracy_score(y_test_np, y_pred))
    test_f1 = float(f1_score(y_test_np, y_pred, average="macro"))
    test_prec = float(precision_score(y_test_np, y_pred, average="macro"))
    recalls_crit = recall_score(
        y_test_np, y_pred, labels=config.CRITICAL_CLASS_IDS, average=None
    )
    crit_recall = float(np.mean(recalls_crit))
    roc_auc = float(roc_auc_score(y_test_np, y_proba, multi_class="ovr", average="macro"))
    latency_ms = measure_unit_inference_latency_ms(pipeline, X_test_np)
    edge_score = compute_edge_score(test_f1, crit_recall, latency_ms)

    return {
        "cv_f1_macro": float(cv_f1_macro),
        "test_accuracy": test_acc,
        "test_f1_macro": test_f1,
        "test_precision_macro": test_prec,
        "critical_recall": crit_recall,
        "roc_auc_macro": roc_auc,
        "inference_latency_ms": latency_ms,
        "edge_score": edge_score,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def _plot_confusion_matrix(
    y_test_np: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    accuracy: float,
    critical_recall: float,
) -> None:
    """Exporte artifacts/confusion_matrix.png (300 DPI, français)."""
    cm = confusion_matrix(y_test_np, y_pred, labels=[0, 1, 2, 3])
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, where=row_sums > 0) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    labels_fr = [config.CLASS_LABELS_FR[i] for i in range(4)]
    fig, ax = plt.subplots(figsize=(7.6, 6.2), facecolor="white")
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        cbar_kws={"label": "Taux par classe réelle (%)"},
        xticklabels=labels_fr,
        yticklabels=labels_fr,
        linewidths=0.8,
        linecolor="#E0E0E0",
        ax=ax,
        vmin=0,
        vmax=100,
    )
    ax.set_xlabel("Classe Prédite par l'IA", fontweight="bold", color=config.COLOR_PRIMARY, labelpad=10)
    ax.set_ylabel("Classe Réelle du Réseau", fontweight="bold", color=config.COLOR_PRIMARY, labelpad=10)
    ax.set_title(
        f"Matrice de Confusion — {model_name}\n"
        f"Accuracy : {accuracy * 100:.2f}% | Recall Critique : {critical_recall * 100:.2f}%",
        fontweight="bold",
        color=config.COLOR_PRIMARY,
        pad=14,
    )
    plt.xticks(rotation=15, ha="right")
    plt.yticks(rotation=0)
    fig.savefig(config.CONFUSION_MATRIX_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_feature_importance(
    pipeline: Pipeline,
    X_test_np: np.ndarray,
    y_test_np: np.ndarray,
    model_name: str,
) -> None:
    """Exporte artifacts/feature_importance.png via Permutation Importance."""
    perm = permutation_importance(
        pipeline,
        X_test_np,
        y_test_np,
        n_repeats=15,
        random_state=config.RANDOM_SEED,
        scoring="f1_macro",
        n_jobs=-1,
    )
    means = perm.importances_mean
    stds = perm.importances_std
    order = np.argsort(means)

    sorted_labels = [config.FEATURE_LABELS_FR[config.FEATURES[i]] for i in order]
    sorted_means = means[order]
    sorted_stds = stds[order]

    fig, ax = plt.subplots(figsize=(8.6, 5.2), facecolor="white")
    y_pos = np.arange(len(sorted_labels))
    bars = ax.barh(
        y_pos,
        sorted_means,
        xerr=sorted_stds,
        color=config.COLOR_PRIMARY,
        alpha=0.9,
        capsize=4,
        ecolor="#495057",
        height=0.6,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_labels, fontweight="bold", color="#222222")
    ax.set_xlabel("Baisse moyenne du F1-Score Macro après permutation", fontweight="bold", color=config.COLOR_PRIMARY)
    ax.set_title(
        f"Explicabilité IA (Permutation Importance) — {model_name}",
        fontweight="bold",
        color=config.COLOR_PRIMARY,
        pad=12,
    )

    max_val = max(float(np.max(sorted_means + sorted_stds)), 0.05)
    ax.set_xlim(0, max_val * 1.24)
    for bar, mean_v, std_v in zip(bars, sorted_means, sorted_stds):
        ax.text(
            mean_v + std_v + max_val * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{mean_v:.3f}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=config.COLOR_PRIMARY,
        )

    fig.savefig(config.FEATURE_IMPORTANCE_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_roc_and_metrics(
    y_test_np: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
) -> None:
    """Exporte artifacts/roc_and_metrics.png (2 panneaux côte à côte)."""
    fig, (ax_roc, ax_bar) = plt.subplots(1, 2, figsize=(13.2, 5.2), facecolor="white")

    # Panneau gauche : Courbes ROC OvR
    y_bin = label_binarize(y_test_np, classes=[0, 1, 2, 3])
    class_colors = [config.COLOR_AI, config.COLOR_ACCENT, config.COLOR_PRIMARY, config.COLOR_CLASSIC]
    for cls_id in range(4):
        fpr, tpr, _ = roc_curve(y_bin[:, cls_id], y_proba[:, cls_id])
        cls_auc = auc(fpr, tpr)
        ax_roc.plot(
            fpr,
            tpr,
            color=class_colors[cls_id],
            lw=2.2,
            label=f"{config.CLASS_LABELS_FR[cls_id]} (AUC = {cls_auc:.3f})",
        )
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#888888", lw=1.2, label="Aléatoire (AUC = 0.500)")
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.04)
    ax_roc.set_xlabel("Taux de Faux Positifs (FPR)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax_roc.set_ylabel("Taux de Vrais Positifs (TPR)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax_roc.set_title("Courbes ROC Multi-Classes (One-vs-Rest)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax_roc.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=9)

    # Panneau droit : Précision, Recall, F1 par classe
    report = classification_report(y_test_np, y_pred, labels=[0, 1, 2, 3], output_dict=True)
    classes_fr = [config.CLASS_LABELS_FR[i] for i in range(4)]
    precisions = [report[str(i)]["precision"] * 100.0 for i in range(4)]
    recalls = [report[str(i)]["recall"] * 100.0 for i in range(4)]
    f1s = [report[str(i)]["f1-score"] * 100.0 for i in range(4)]

    x = np.arange(len(classes_fr))
    width = 0.25
    b1 = ax_bar.bar(x - width, precisions, width, label="Précision (%)", color=config.COLOR_PRIMARY)
    b2 = ax_bar.bar(x, recalls, width, label="Recall (%)", color=config.COLOR_AI)
    b3 = ax_bar.bar(x + width, f1s, width, label="F1-Score (%)", color=config.COLOR_ACCENT)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.0,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#222222",
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(classes_fr, fontweight="bold")
    ax_bar.set_ylim(0, 118)
    ax_bar.set_ylabel("Score (%)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax_bar.set_title(f"Métriques par Classe — {model_name}", fontweight="bold", color=config.COLOR_PRIMARY)
    ax_bar.legend(
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.5,
    )

    fig.tight_layout(pad=2.0)
    fig.savefig(config.ROC_METRICS_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_model_comparison(bench_df: pd.DataFrame, winner_name: str) -> None:
    """Exporte artifacts/model_comparison.png (Annexe R&D Benchmark Top 10)."""
    fig, (ax_f1, ax_scatter) = plt.subplots(1, 2, figsize=(14.5, 5.8), facecolor="white")

    # Panneau gauche : F1-Score Macro trié
    df_f1 = bench_df.sort_values("Test_F1_Macro", ascending=True).reset_index(drop=True)
    colors = [
        config.COLOR_AI if name == winner_name else "#90A4AE"
        for name in df_f1["Model"]
    ]
    bars = ax_f1.barh(df_f1["Model"], df_f1["Test_F1_Macro"] * 100.0, color=colors, height=0.62)
    ax_f1.set_xlim(max(60.0, df_f1["Test_F1_Macro"].min() * 100.0 - 8.0), 103.5)
    ax_f1.set_xlabel("F1-Score Macro sur Jeu de Test (%)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax_f1.set_title("Benchmark Top 10 — Qualité de Classification", fontweight="bold", color=config.COLOR_PRIMARY)

    for bar, name in zip(bars, df_f1["Model"]):
        w = bar.get_width()
        suffix = " ★ Retenu" if name == winner_name else ""
        ax_f1.text(
            w + 0.4,
            bar.get_y() + bar.get_height() / 2.0,
            f"{w:.2f}%{suffix}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold" if name == winner_name else "normal",
            color=config.COLOR_AI if name == winner_name else "#333333",
        )

    # Panneau droit : Latence Edge vs F1-Score
    max_lat = max(float(bench_df["Inference_Latency_ms"].max()), 6.5)
    ax_scatter.axvspan(
        0.0,
        config.EDGE_LATENCY_BUDGET_MS,
        color=config.COLOR_AI,
        alpha=0.10,
        label="Zone Temps Réel Edge (< 5 ms)",
    )
    ax_scatter.axvline(
        config.EDGE_LATENCY_BUDGET_MS,
        color=config.COLOR_CLASSIC,
        linestyle="--",
        lw=1.6,
        label="Budget Max Edge (5.0 ms)",
    )

    for _, row in bench_df.iterrows():
        is_winner = row["Model"] == winner_name
        ax_scatter.scatter(
            row["Inference_Latency_ms"],
            row["Test_F1_Macro"] * 100.0,
            s=190 if is_winner else 85,
            color=config.COLOR_AI if is_winner else config.COLOR_PRIMARY,
            edgecolors="black" if is_winner else "white",
            linewidths=1.4 if is_winner else 0.8,
            zorder=5 if is_winner else 3,
        )

    # Placement anti-chevauchement des étiquettes avec lignes de rappel propres
    short_names = {
        "Deep Neural Network (MLP 128-64-32)": "MLP (128-64-32)",
        "K-Nearest Neighbors (KNN)": "KNN (k=7)",
        "Gaussian Naive Bayes": "Naive Bayes",
        "Logistic Regression": "Logistic Reg.",
        "HistGradientBoosting": "HistGradBoost",
    }
    y_min = max(89.5, bench_df["Test_F1_Macro"].min() * 100.0 - 3.5)
    y_max = 100.5
    x_span = max_lat * 1.12

    fast_rows = bench_df[bench_df["Inference_Latency_ms"] < config.EDGE_LATENCY_BUDGET_MS].sort_values(
        "Test_F1_Macro", ascending=False
    )
    slow_rows = bench_df[bench_df["Inference_Latency_ms"] >= config.EDGE_LATENCY_BUDGET_MS].sort_values(
        "Test_F1_Macro", ascending=False
    )

    # Répartition verticale régulière dans la zone Edge pour éviter tout chevauchement
    if len(fast_rows) > 0:
        slot_ys = np.linspace(99.3, y_min + 0.8, len(fast_rows))
        for idx, (_, row) in enumerate(fast_rows.iterrows()):
            x_val = float(row["Inference_Latency_ms"])
            y_val = float(row["Test_F1_Macro"] * 100.0)
            label_txt = short_names.get(row["Model"], row["Model"])
            is_winner = row["Model"] == winner_name
            if is_winner:
                label_txt = f"{label_txt} ★ Retenu"
            x_text = 1.65 + (idx % 2) * 0.35
            ax_scatter.annotate(
                label_txt,
                xy=(x_val, y_val),
                xytext=(x_text, float(slot_ys[idx])),
                fontsize=8.3,
                fontweight="bold" if is_winner else "normal",
                color=config.COLOR_AI if is_winner else "#222222",
                ha="left",
                va="center",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.75, shrinkA=2, shrinkB=4),
            )

    for idx, (_, row) in enumerate(slow_rows.iterrows()):
        x_val = float(row["Inference_Latency_ms"])
        y_val = float(row["Test_F1_Macro"] * 100.0)
        label_txt = short_names.get(row["Model"], row["Model"])
        dy = 1.1 if idx % 2 == 0 else -1.25
        ha = "right" if x_val > max_lat * 0.78 else "left"
        dx = -0.35 if ha == "right" else 0.35
        ax_scatter.annotate(
            label_txt,
            xy=(x_val, y_val),
            xytext=(x_val + dx, y_val + dy),
            fontsize=8.3,
            color="#222222",
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.75, shrinkA=2, shrinkB=4),
        )

    ax_scatter.set_xlim(-0.15, x_span)
    ax_scatter.set_ylim(y_min, y_max)
    ax_scatter.set_xlabel("Temps d'inférence unitaire (ms)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax_scatter.set_ylabel("F1-Score Macro (%)", fontweight="bold", color=config.COLOR_PRIMARY)
    ax_scatter.set_title("Compromis Performance vs Latence Edge", fontweight="bold", color=config.COLOR_PRIMARY)
    ax_scatter.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.5)

    fig.tight_layout(pad=2.0)
    fig.savefig(config.MODEL_COMPARISON_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def train_and_select() -> dict[str, Any]:
    """Exécute le benchmark Top 10, le tuning du champion et sauvegarde les livrables."""
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    df = pd.read_csv(config.DATASET_PATH)
    X = df[config.FEATURES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=config.RANDOM_SEED
    )

    X_train_np = X_train.to_numpy(dtype=np.float64)
    X_test_np = X_test.to_numpy(dtype=np.float64)
    y_train_np = y_train.to_numpy(dtype=int)
    y_test_np = y_test.to_numpy(dtype=int)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
    candidates = build_candidate_models()

    records: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    eval_cache: dict[str, dict[str, Any]] = {}

    print("=== PHASE A : BENCHMARK LABORATOIRE TOP 10 (ML & DEEP LEARNING) ===")
    for name, estimator in candidates.items():
        pipe = make_pipeline(estimator)
        cv_scores = cross_val_score(
            pipe, X_train_np, y_train_np, cv=cv, scoring="f1_macro", n_jobs=-1
        )
        cv_f1 = float(np.mean(cv_scores))

        pipe.fit(X_train_np, y_train_np)
        metrics = evaluate_pipeline(pipe, X_test_np, y_test_np, cv_f1)

        fitted_pipelines[name] = pipe
        eval_cache[name] = metrics

        records.append(
            {
                "Model": name,
                "CV_F1_Macro": round(metrics["cv_f1_macro"], 5),
                "Test_Accuracy": round(metrics["test_accuracy"], 5),
                "Test_F1_Macro": round(metrics["test_f1_macro"], 5),
                "Test_Precision_Macro": round(metrics["test_precision_macro"], 5),
                "Critical_Recall": round(metrics["critical_recall"], 5),
                "ROC_AUC_Macro": round(metrics["roc_auc_macro"], 5),
                "Inference_Latency_ms": round(metrics["inference_latency_ms"], 4),
                "Edge_Score": round(metrics["edge_score"], 5),
            }
        )
        print(
            f"- {name:36s} | Acc={metrics['test_accuracy']*100:5.2f}% | "
            f"F1={metrics['test_f1_macro']*100:5.2f}% | "
            f"CritRec={metrics['critical_recall']*100:5.2f}% | "
            f"Lat={metrics['inference_latency_ms']:5.3f} ms | "
            f"EdgeScore={metrics['edge_score']:.4f}"
        )

    bench_df = pd.DataFrame(records).sort_values("Edge_Score", ascending=False).reset_index(drop=True)
    bench_df.to_csv(config.BENCHMARK_CSV_PATH, index=False)
    print(f"\nTableau benchmark exporté : {config.BENCHMARK_CSV_PATH}")

    # Phase B : Sélection du meilleur modèle éligible Edge (< 5 ms)
    eligible = bench_df[bench_df["Inference_Latency_ms"] < config.EDGE_LATENCY_BUDGET_MS]
    if eligible.empty:
        eligible = bench_df.sort_values("Inference_Latency_ms", ascending=True)
    winner_name = str(eligible.iloc[0]["Model"])
    base_pipeline = fitted_pipelines[winner_name]
    base_metrics = eval_cache[winner_name]

    print(f"\n=== PHASE B : OPTIMISATION FINE DU MODÈLE UNIQUE ({winner_name}) ===")
    param_grids = get_param_distributions()
    grid = param_grids[winner_name]
    total_combos = int(np.prod([len(v) for v in grid.values()]))
    n_iter = min(15, total_combos)

    fresh_pipe = make_pipeline(clone(candidates[winner_name]))
    search = RandomizedSearchCV(
        estimator=fresh_pipe,
        param_distributions=grid,
        n_iter=n_iter,
        cv=cv,
        scoring="f1_macro",
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    )
    search.fit(X_train_np, y_train_np)

    tuned_pipeline: Pipeline = search.best_estimator_
    tuned_metrics = evaluate_pipeline(
        tuned_pipeline, X_test_np, y_test_np, float(search.best_score_)
    )

    use_tuned = (
        tuned_metrics["inference_latency_ms"] < config.EDGE_LATENCY_BUDGET_MS
        and tuned_metrics["edge_score"] >= base_metrics["edge_score"]
    )

    if use_tuned:
        final_pipeline = tuned_pipeline
        final_metrics = tuned_metrics
        best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
        was_tuned = True
        print(f"Version optimisée retenue (Edge_Score {tuned_metrics['edge_score']:.4f} vs base {base_metrics['edge_score']:.4f})")
    else:
        final_pipeline = base_pipeline
        final_metrics = base_metrics
        best_params = candidates[winner_name].get_params()
        was_tuned = False
        print(f"Version de base retenue (Edge_Score {base_metrics['edge_score']:.4f} vs tunée {tuned_metrics['edge_score']:.4f})")

    y_pred_final = final_metrics["y_pred"]
    y_proba_final = final_metrics["y_proba"]
    cm_final = confusion_matrix(y_test_np, y_pred_final, labels=[0, 1, 2, 3])
    report_final = classification_report(
        y_test_np, y_pred_final, labels=[0, 1, 2, 3], output_dict=True
    )

    artifact = {
        "model": final_pipeline,
        "model_name": winner_name,
        "tuned": was_tuned,
        "best_params": best_params,
        "features": list(config.FEATURES),
        "classes": dict(config.CLASSES),
        "class_labels_fr": dict(config.CLASS_LABELS_FR),
        "metrics": {
            "accuracy": final_metrics["test_accuracy"],
            "f1_macro": final_metrics["test_f1_macro"],
            "precision_macro": final_metrics["test_precision_macro"],
            "critical_recall": final_metrics["critical_recall"],
            "roc_auc_macro": final_metrics["roc_auc_macro"],
            "inference_latency_ms": final_metrics["inference_latency_ms"],
            "edge_score": final_metrics["edge_score"],
            "cv_f1_macro": final_metrics["cv_f1_macro"],
            "classification_report": report_final,
            "confusion_matrix": cm_final.tolist(),
            "test_size": int(len(y_test_np)),
        },
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    joblib.dump(artifact, config.BEST_MODEL_PATH)
    print(f"\nModèle unique sauvegardé : {config.BEST_MODEL_PATH}")

    # Génération des 4 visuels 300 DPI
    _plot_confusion_matrix(
        y_test_np,
        y_pred_final,
        winner_name,
        final_metrics["test_accuracy"],
        final_metrics["critical_recall"],
    )
    _plot_feature_importance(final_pipeline, X_test_np, y_test_np, winner_name)
    _plot_roc_and_metrics(y_test_np, y_pred_final, y_proba_final, winner_name)
    _plot_model_comparison(bench_df, winner_name)
    print("4 figures PNG haute résolution (300 DPI) générées dans artifacts/.")

    return artifact


if __name__ == "__main__":
    train_and_select()
