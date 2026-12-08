# SmartGrid Adaptive Gateway — Couche Communication Pilotée par IA

## 1. Présentation du Projet

Dans un réseau électrique intelligent (**Smart Grid NAN $\rightarrow$ WAN**), les concentrateurs classiques acheminent les paquets en file unique **FIFO** sans distinction de criticité ni visibilité sur la santé radio.
En cas de congestion, de dégradation du lien CPL/RF ou d'attaque par déni de service (DoS), les alertes critiques de protection (**IEC 61850 $< 50\text{ ms}$**) subissent des retards destructeurs et des pertes de paquets massives.
**SmartGrid Adaptive Gateway** remplace cette couche passive par une passerelle adaptative pilotée en temps réel par un **modèle d'IA Edge unique** (`Logistic Regression`, inférence $< 1\text{ ms}$ sans GPU).
À chaque seconde, la passerelle diagnostique l'état du réseau à partir de 6 métriques physiques et déclenche automatiquement trois réflexes : **voie prioritaire QoS**, **filtrage Edge Send-on-Delta** des relevés redondants, et **bascule sélective 4G/5G** réservée aux flux critiques.
Le démonstrateur compare en boucle fermée **Couche Classique (FIFO)** vs **Passerelle Adaptative IA** avec des métriques 100 % issues de simulations reproductibles.

---

## 2. Installation & Lancement Rapide

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Reconstruction complète depuis zéro & vérification QA

```bash
python data_generator.py
python train_ai.py
python simulator.py
pytest -v
```

---

## 3. Performances Réelles du Modèle IA Unique Retenu

- **Algorithme retenu :** `Logistic Regression`
- **Statut d'optimisation :** Configuration de base retenue (meilleur Edge Score en 5-Fold CV)
- **Hyperparamètres :** `C=1.0`, `class_weight=None`, `dual=False`, `fit_intercept=True`, `intercept_scaling=1`, `l1_ratio=0.0`, `max_iter=1000`, `n_jobs=None`, `penalty=deprecated`, `random_state=42`, `solver=lbfgs`, `tol=0.0001`, `verbose=0`, `warm_start=False`
- **Jeu de test stratifié :** 1600 états réseau (20 % du dataset de 8 000 échantillons)

| Indicateur Scientifique | Valeur Mesurée | Objectif Smart Grid / Edge |
| :--- | :---: | :---: |
| **Accuracy (Test)** | **96.19 %** | 92.0 % – 98.0 % (réalisme anti-overfitting) |
| **F1-Score Macro** | **96.20 %** | $\ge 91.0\text{ %}$ |
| **Recall Critique (Classes 1, 2, 3)** | **96.50 %** | $\ge 92.0\text{ %}$ |
| **ROC-AUC Macro (OvR)** | **0.9976** | $\ge 0.96$ |
| **Temps d'inférence unitaire (Edge)** | **0.214 ms** | $< 5.0\text{ ms}$ |

---

## 4. Tableau Réel Comparatif Avant / Après (Scénarios S1 à S4)

Simulation A/B de 400 secondes (100 ticks par scénario sur flux identique dupliqué) issue de `artifacts/scenario_report.csv` :

| Scénario | Latence Classique | Latence IA | Réduction Latence | PDR Classique | PDR IA | Pertes C1 Classique | Pertes C1 IA | Trafic Filtré Edge | Coût 4G Évité | Détection IA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S1 : Normal | 32.40 ms | **18.59 ms** | -42.6 % | 99.61 % | **99.74 %** | 3 | **2** | 0.0 % | 100.0 % | 100.0 % |
| S2 : Congestion | 237.80 ms | **18.00 ms** | -92.4 % | 63.57 % | **99.19 %** | 703 | **16** | 63.7 % | 100.0 % | 98.0 % |
| S3 : Dégradation CPL | 189.30 ms | **22.47 ms** | -88.1 % | 79.51 % | **100.00 %** | 228 | **0** | 0.0 % | 81.9 % | 100.0 % |
| S4 : Attaque DoS | 238.72 ms | **17.05 ms** | -92.9 % | 33.73 % | **99.48 %** | 503 | **4** | 82.3 % | 100.0 % | 100.0 % |

---

## 5. Guide des Visuels Prêts pour PowerPoint (`artifacts/`)

| Fichier PNG (300 DPI) | Diapositive PowerPoint recommandée | Message clé pour le jury |
| :--- | :--- | :--- |
| `artifacts/avant_apres_comparison.png` | **Slide Synthèse Exécutive (Impact S1–S4)** | Prouve le maintien sous 50 ms, le PDR $\ge 99\text{ %}$ et jusqu'à 81.9 %+ de coût 4G évité. |
| `artifacts/confusion_matrix.png` | **Slide Validation Modèle IA** | Montre 96.19 % d'accuracy et 96.50 % de Recall Critique sur les 4 régimes. |
| `artifacts/feature_importance.png` | **Slide Explicabilité IA (XAI)** | Démontre que l'IA s'appuie sur la latence, le SNR et le buffer (zéro boîte noire). |
| `artifacts/roc_and_metrics.png` | **Slide Performances Détaillées par Classe** | Courbes ROC OvR ($\text{AUC} = 0.9976$) et équilibre Précision/Recall/F1. |
| `artifacts/model_comparison.png` | **Slide Annexe R&D (Benchmark Top 10)** | Justifie scientifiquement le choix d'un modèle $< 5\text{ ms}$ face aux 9 autres algorithmes. |

---

## 6. Chorégraphie de Démo Live en 3 Minutes (Soutenance)

1. **0:00 – 0:35 | S1 Normal (Onglet 1 `🚀 Démo Live`) :** Montrer l'état initial sain (5 ticks préchargés) : les deux passerelles sont sous 50 ms sur lien CPL gratuit, aucun réflexe contraignant activé.
2. **0:35 – 1:20 | S2 Congestion (`⏩ Rafale +15 sec`) :** Basculer le sélecteur sur `S2 : Congestion` puis cliquer `⏩ Rafale (+15 sec)`. Montrer la latence Classique qui explose dans la zone rouge ($> 200\text{ ms}$) et le PDR qui chute, pendant que notre passerelle active **QoS + Filtrage Edge** et maintient la courbe verte sous 50 ms.
3. **1:20 – 2:00 | S3 Dégradation CPL (`⏩ Rafale +15 sec`) :** Passer sur `S3 : Dégradation CPL`. Montrer le basculement automatique sur **Secours 4G/5G Sélectif** uniquement pour les alertes critiques (PDR 100 % vs pertes en classique, coût mobile évité à plus de 80 %).
4. **2:00 – 2:35 | Onglet 2 `📊 Comparaison Finale` :** Présenter les 3 cartes de synthèse S1–S4 et le verdict automatique chiffré sur 400 secondes.
5. **2:35 – 3:00 | Onglet 3 `🧠 Notre Modèle IA` :** Présenter **uniquement le modèle unique retenu** (KPIs + Matrice de Confusion + Permutation Importance). *Garder l'annexe « Benchmark 10 algorithmes ML & DL » fermée par défaut, et ne l'ouvrir que si le jury demande pourquoi cet algorithme a été choisi.*
