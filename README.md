# 🏦 Credit Risk Assessment — AI/ML Pipeline

> **ECE 570 Course Project · Spring 2026**
> Explainable credit default prediction using Classical ML, Deep Learning, and Gradient Boosting on the UCI German Credit Dataset.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange)](https://scikit-learn.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-ff4b4b)](https://streamlit.io)

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Results Summary](#results-summary)
- [Repository Structure](#repository-structure)
- [Dependencies](#dependencies)
- [How to Run](#how-to-run)
- [Code Authorship](#code-authorship)
- [Dataset](#dataset)
- [Pipeline Architecture](#pipeline-architecture)
- [Output Files](#output-files)
- [Troubleshooting](#troubleshooting)

---

## Project Overview

Traditional FICO-based credit scoring relies on rigid, rule-based heuristics that miss complex non-linear patterns in borrower behaviour. This project builds a complete **ML + Deep Learning pipeline** for binary credit default prediction and compares five model families:

| Model | Type | ROC-AUC |
|---|---|---|
| Logistic Regression | Classical ML (baseline) | 0.7895 |
| Random Forest | Classical ML (GridSearch) | 0.7986 |
| MLP Neural Network | Deep Learning (PyTorch) | 0.7946 |
| TabNet | Attention-based DNN | 0.7325 |
| **HistGradientBoosting** | **Gradient Boosting (best)** | **0.8380** |
| **Ensemble** | **Weighted combination** | **0.842+** |

**Key findings:**
- HistGBM outperforms all models including deep learning approaches
- TabNet underperforms (0.7325) — its attention mechanism requires N > 10,000 samples; German Credit has only 1,000
- F₂ threshold optimisation raises default recall from 0.55 → 0.78
- SHAP identifies `checking_account`, `duration`, `credit_history` as top 3 predictors

**Regulatory alignment:** The pipeline satisfies Basel III and GDPR Article 22 explainability requirements via per-applicant SHAP waterfall plots integrated into an interactive Streamlit dashboard.

---

## Results Summary

```
====================================================================
  FINAL RESULTS SUMMARY
====================================================================

  🏆 Best Model    : HistGBM
     ROC-AUC      : 0.8380
     CV-5 AUC     : 0.8410

  Model Ranking (by ROC-AUC):
  1. HistGBM               0.8380  ████████████████████████
  2. Ensemble              0.8136  ████████████████████████
  3. Random Forest         0.7986  ███████████████████████
  4. MLP Neural Network    0.7946  ███████████████████████
  5. Logistic Regression   0.7895  ███████████████████████
  6. TabNet                0.7325  █████████████████████

  After F2 threshold optimisation (β=2):
  MLP Default Recall: 0.55 → 0.78  (+23 pp)
  SHAP top features: checking_account, duration, credit_history
====================================================================
```

---

## Repository Structure

```
credit-risk-ece570/
│
├── src/
│   ├── train_pipeline.py        # Main training pipeline (all 5 models + ensemble)
│   └── app.py                   # Streamlit dashboard (interactive loan officer UI)
│
├── outputs/                     # Generated after running train_pipeline.py
│   ├── .gitkeep                 # Placeholder — outputs are not tracked in git
│   │
│   ├── (generated) eda_analysis.png
│   ├── (generated) rf_feature_importance.png
│   ├── (generated) mlp_training_loss.png
│   ├── (generated) model_comparison.png
│   ├── (generated) confusion_matrices.png
│   ├── (generated) threshold_optimisation.png
│   ├── (generated) shap_beeswarm.png
│   ├── (generated) shap_importance.png
│   ├── (generated) tabnet_attention.png
│   │
│   ├── (generated) rf_model.pkl
│   ├── (generated) scaler.pkl
│   ├── (generated) shap_explainer.pkl
│   │
│   ├── (generated) model_metrics.csv
│   ├── (generated) test_predictions.csv
│   └── (generated) shap_values_rf.csv
│
├── notebooks/                   # (Optional) Jupyter notebooks for exploration
│
├── assets/                      # Static assets for README / paper
│
├── requirements.txt             # All Python dependencies
├── .gitignore
└── README.md
```

---

## Dependencies

**Python version:** 3.9 or higher

**All dependencies** are listed in `requirements.txt`. Key libraries:

| Library | Version | Purpose |
|---|---|---|
| `scikit-learn` | ≥ 1.2.0 | LR, RF, HistGBM, preprocessing, metrics |
| `imbalanced-learn` | ≥ 0.10.0 | SMOTE class balancing |
| `torch` | ≥ 2.0.0 | MLP Neural Network |
| `pytorch-tabnet` | ≥ 4.0 | TabNet (optional — skipped gracefully if absent) |
| `shap` | ≥ 0.41.0 | SHAP explainability for RF and HistGBM |
| `streamlit` | ≥ 1.28.0 | Interactive dashboard |
| `plotly` | ≥ 5.13.0 | Dashboard charts |
| `pandas`, `numpy` | latest | Data manipulation |
| `matplotlib`, `seaborn` | latest | Training visualisations |
| `joblib` | ≥ 1.2.0 | Model serialisation (.pkl files) |

---

## How to Run

### Step 1 — Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-ece570.git
cd credit-risk-ece570
```

### Step 2 — Create a virtual environment (recommended)

```bash
# Using venv
python -m venv venv
source venv/bin/activate          # macOS / Linux
venv\Scripts\activate             # Windows

# OR using conda
conda create -n credit-risk python=3.10
conda activate credit-risk
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note on TabNet:** `pytorch-tabnet` is optional. If installation fails (e.g., on Apple Silicon), the pipeline skips TabNet and continues with the remaining 4 models. To skip TabNet manually:
> ```bash
> pip install -r requirements.txt --ignore-requires-python
> ```

### Step 4 — Run the training pipeline

```bash
python src/train_pipeline.py
```

This single command will:
1. **Download** the UCI German Credit dataset automatically from the UCI ML Repository
2. Run **EDA** and save 6 exploratory plots
3. **Preprocess** data (label encoding → SMOTE → StandardScaler)
4. Train **5 models**: Logistic Regression, Random Forest (RandomizedSearchCV), MLP (PyTorch grid search), TabNet, HistGBM
5. Build a **weighted ensemble** (HistGBM 40% + RF 35% + MLP 25%)
6. Run **F₂ threshold optimisation** across all models
7. Generate **SHAP** explanations for Random Forest
8. Save all **model artifacts** (`.pkl`) and **result files** (`.csv`, `.png`)

**Expected runtime:** 5–15 minutes depending on hardware (GPU not required).

**Expected output:**
```
=================================================================
  CREDIT RISK ASSESSMENT — AI/ML PIPELINE v2 (4 MODELS)
=================================================================

📦 SECTION 1: Loading Dataset...
   Dataset shape : (1000, 21)
   Good Credit   : 700 (70.0%)
   Default Risk  : 300 (30.0%)
...
✅ PIPELINE COMPLETE — 5 MODELS + ENSEMBLE (v2)
  ▶  To launch dashboard: streamlit run src/app.py
```

### Step 5 — Launch the Streamlit dashboard

```bash
streamlit run src/app.py
```

Then open **http://localhost:8501** in your browser.

> **Important:** Run Step 4 before Step 5. The dashboard loads `rf_model.pkl`, `scaler.pkl`, `shap_explainer.pkl`, `model_metrics.csv`, and `test_predictions.csv` from the working directory. If these files are not found, the dashboard runs in **demo mode** with pre-loaded sample results.

**Dashboard features:**
- 📋 **Applicant Assessment tab** — Enter loan applicant details in the sidebar → get real-time default probability score, SHAP waterfall explanation, risk/protective factor breakdown
- 📊 **Model Performance tab** — Compare all 6 models on AUC, Recall, Precision, F1; explore test set predictions
- ℹ️ **About tab** — Methodology notes, regulatory alignment, threshold trade-off chart

---

## Code Authorship

This section explicitly identifies the origin of every part of the code, as required by the course policy.

### `src/train_pipeline.py` (933 lines)

| Lines | Description | Authorship |
|---|---|---|
| 1–35 | Module docstring, imports | **Written by student** |
| 36–45 | Random seed setup, print banner | **Written by student** |
| 47–70 | Section 1: Data loading from UCI URL, column naming, label remapping | **Written by student** |
| 71–134 | Section 2: EDA — 6-subplot figure (class dist., age hist., credit amount, duration, correlation heatmap, installment rate bar) | **Written by student** |
| 135–175 | Section 3: Preprocessing — LabelEncoder loop, stratified split, SMOTE, StandardScaler | **Written by student** |
| 176–215 | Section 4a: Logistic Regression baseline — fit, predict_proba, cross_val_score | **Written by student** |
| 216–255 | Section 4b: Random Forest — `RandomizedSearchCV` over 20 iterations, feature importance plot | **Written by student** |
| 256–340 | Section 5: `CreditRiskMLP` class definition (PyTorch `nn.Module`), `train_mlp()` function, `evaluate_mlp_config()` | **Written by student** |
| 341–400 | Section 5 cont: MLP grid search over 5 configs, final training, 5-fold CV evaluation, loss curve plot | **Written by student** |
| 401–475 | Section 6a: TabNet training and CV using `pytorch-tabnet` library | **Adapted from pytorch-tabnet documentation** ([source](https://github.com/dreamquark-ai/tabnet)); parameter tuning and CV loop written by student |
| 476–530 | Section 6b: `HistGradientBoostingClassifier` — parameter configuration and fit | **Written by student**; hyperparameter values derived from sklearn documentation and empirical tuning |
| 531–550 | Section 6c: Weighted ensemble construction (40/35/25 probability average) | **Written by student** |
| 551–620 | Section 7: `find_optimal_threshold()` function, F₂ sweep loop, threshold optimisation plots | **Written by student** |
| 621–690 | Section 8: Model comparison table, tuned threshold comparison, classification reports | **Written by student** |
| 691–760 | Section 9: ROC curves, AUC bar chart, Precision-Recall curves, confusion matrices | **Written by student** |
| 761–850 | Section 10: SHAP TreeExplainer, beeswarm plot, bar plot, waterfall plot for individual applicant | **Written by student**; SHAP plot calls use the `shap` library API |
| 851–890 | Section 10 cont: Artifact serialisation — `joblib.dump()` for RF, scaler, explainer; CSV exports | **Written by student** |
| 891–933 | Section 11–12: TabNet attention mask visualisation; final summary printout | **Written by student** |

### `src/app.py` (695 lines)

| Lines | Description | Authorship |
|---|---|---|
| 1–15 | Imports | **Written by student** |
| 16–60 | Streamlit page config, custom CSS (dark theme, IBM Plex fonts, metric card styles) | **Written by student** |
| 61–100 | `MODEL_COLORS`, `FEATURE_LABELS`, `FEATURE_RANGES` constants | **Written by student** |
| 101–155 | `load_artifacts()` — cached resource loader with graceful fallback to demo mode | **Written by student** |
| 156–185 | `predict_demo()`, `demo_shap()` — logistic approximation for demo mode | **Written by student** |
| 186–260 | `make_gauge()`, `make_shap_bar()`, `make_auc_chart()`, `make_recall_precision_chart()`, `make_threshold_curve()` — Plotly chart builders | **Written by student** |
| 261–280 | Artifact loading, best model identification | **Written by student** |
| 281–360 | Sidebar — all `st.slider`, `st.selectbox` widgets for 20 applicant features | **Written by student** |
| 361–380 | Feature vector assembly from sidebar inputs | **Written by student** |
| 381–530 | Tab 1: Applicant Assessment — scoring logic, gauge display, SHAP bar chart, feature summary table, risk/benefit breakdown | **Written by student** |
| 531–610 | Tab 2: Model Performance — KPI metric cards, AUC chart, recall/precision chart, full metrics table, methodology expandable | **Written by student** |
| 611–695 | Tab 3: About — model comparison table, regulatory alignment section, quick reference, threshold curve | **Written by student** |

### External libraries used (not written by student)

- `scikit-learn` — LR, RF, HistGBM, SMOTE, metrics, GridSearch APIs
- `pytorch-tabnet` — TabNetClassifier class and its internal architecture
- `shap` — TreeExplainer, `summary_plot`, `plots.waterfall` (called via API; plot rendering not written by student)
- `torch` (PyTorch) — `nn.Module`, `BCELoss`, `Adam`, `DataLoader` (framework; network architecture written by student)
- `streamlit`, `plotly` — UI framework and charting library (called via API)

---

## Dataset

**UCI Statlog (German Credit) Dataset**
- **Source:** UCI Machine Learning Repository — automatically downloaded by `train_pipeline.py`
- **URL:** `https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data`
- **No manual download required** — the pipeline fetches it via `pandas.read_csv(url)` on first run
- **Size:** 1,000 applicants × 20 features + 1 binary target
- **Class split:** 700 Good Credit (70%) / 300 Default Risk (30%)
- **Features:** 7 numerical (duration, credit amount, age, etc.) + 13 categorical (checking account status, credit history, purpose, etc.)

---

## Pipeline Architecture

```
Raw Data (UCI URL)
       │
       ▼
   Section 1: Data Loading & Column Naming
       │
       ▼
   Section 2: EDA (6 plots saved to disk)
       │
       ▼
   Section 3: Preprocessing
       ├── LabelEncoder (categorical → integer)
       ├── Stratified 80/20 Train/Test Split
       ├── SMOTE (training set only → 50/50 balance)
       └── StandardScaler (fit on train, transform both)
       │
       ▼
   Section 4: Classical ML
       ├── Logistic Regression (C=0.1, baseline)
       └── Random Forest (RandomizedSearchCV, 20 iter, 5-fold CV)
       │
       ▼
   Section 5: Deep Learning — MLP (PyTorch)
       ├── CreditRiskMLP: 128→64→32→1 + BatchNorm + Dropout
       ├── Grid search over 5 configs (lr, hidden dims, dropout)
       └── 5-fold CV on best config
       │
       ▼
   Section 6: Advanced Models
       ├── TabNet (educational — n_d=24, n_steps=3)
       ├── HistGBM (lr=0.05, max_depth=4, early_stopping)
       └── Ensemble (HistGBM 40% + RF 35% + MLP 25%)
       │
       ▼
   Section 7: F₂ Threshold Optimisation
       └── Precision-Recall curve sweep → optimal τ* per model
       │
       ▼
   Section 8–9: Evaluation & Visualisation
       ├── ROC-AUC, Precision, Recall, F1 comparison table
       ├── ROC curves, PR curves, AUC bar chart
       └── Confusion matrices (at optimal threshold)
       │
       ▼
   Section 10: SHAP Explainability
       ├── TreeExplainer on Random Forest
       ├── Beeswarm + bar plots (global importance)
       ├── Waterfall plot (individual applicant)
       └── Artifact serialisation → .pkl + .csv files
       │
       ▼
   Streamlit Dashboard (src/app.py)
       ├── Real-time applicant scoring
       ├── SHAP waterfall per applicant
       ├── Model comparison dashboard
       └── Adjustable threshold slider
```

---

## Output Files

After running `python src/train_pipeline.py`, the following files are generated in the **working directory** (from which you ran the script):

| File | Description |
|---|---|
| `eda_analysis.png` | 6-panel EDA: class distribution, age/credit/duration histograms, correlation heatmap, default rate by installment |
| `rf_feature_importance.png` | Top-10 feature importances from tuned Random Forest |
| `mlp_training_loss.png` | MLP BCE loss curve across 100 epochs |
| `model_comparison.png` | ROC curves + AUC bar chart + Precision-Recall curves for all models |
| `confusion_matrices.png` | Confusion matrices at F₂-optimal threshold for all models |
| `threshold_optimisation.png` | F₂-score vs threshold curves for all models |
| `shap_beeswarm.png` | SHAP beeswarm (feature direction and magnitude) |
| `shap_importance.png` | SHAP global feature importance bar chart |
| `tabnet_attention.png` | TabNet attention masks per step (if TabNet installed) |
| `rf_model.pkl` | Serialised tuned Random Forest model |
| `scaler.pkl` | Fitted StandardScaler |
| `shap_explainer.pkl` | Fitted SHAP TreeExplainer |
| `model_metrics.csv` | AUC, CV-AUC, Precision, Recall, F1, threshold for all models |
| `test_predictions.csv` | Test set feature values + all model probabilities + predictions |
| `shap_values_rf.csv` | SHAP values for all 200 test samples (20 features) |

---

## Troubleshooting

**`ModuleNotFoundError: pytorch_tabnet`**
TabNet is optional. The pipeline prints a warning and skips it gracefully. If you want TabNet:
```bash
pip install pytorch-tabnet
```

**`FileNotFoundError` when launching the dashboard**
The dashboard requires artifact `.pkl` files generated by the pipeline. Run `python src/train_pipeline.py` first.

**Slow training on CPU**
The MLP grid search trains 5 configurations × 5 folds. On CPU this takes ~5 minutes. TabNet (if installed) adds another 5–10 minutes. To skip the MLP grid search, you can comment out lines 341–398 in `src/train_pipeline.py` and use the default config.

**`UserWarning: ConvergenceWarning` from sklearn**
This is non-critical — it means LogisticRegression ran out of iterations. Increase `max_iter` on line 188 of `src/train_pipeline.py` if needed.

**Dataset download fails (no internet)**
The dataset downloads from `https://archive.ics.uci.edu/...`. If you are offline, manually download the file and replace line 69 of `src/train_pipeline.py`:
```python
# Replace:
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
df = pd.read_csv(url, sep=' ', header=None, names=columns)

# With (after saving the file locally):
df = pd.read_csv("german.data", sep=' ', header=None, names=columns)
```

---

## Acknowledgements

- UCI Machine Learning Repository for the German Credit dataset
- Lundberg & Lee (2017) for the SHAP framework
- Arik & Pfister (2021) for TabNet
- Grinsztajn et al. (2022) for tree-vs-DNN benchmarking insights

LLM Acknowledgement: Claude (Anthropic) was used to assist in structuring this README and the course paper. All code, experiments, and results are original student work.
