# 🏥 MediCost AI — Healthcare Treatment Cost Prediction

> **Ensemble ML · SHAP Explainability · Claude AI Integration · Streamlit Dashboard**

Built by **Lohitha** as a portfolio project for campus placements (Google, LTIMindtree, TCS, Infosys, Wipro).

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

The app will automatically train models on first launch (~60 seconds). Subsequent launches are instant.

### 3. (Optional) Pre-train models manually
```bash
python models/train_model.py
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Models | XGBoost + LightGBM (Ensemble) |
| Explainability | SHAP (TreeExplainer) |
| LLM Integration | Claude API (claude-sonnet-4-6) |
| Dashboard | Streamlit |
| Data | Synthetic CMS Medicare-style (5,000 records) |
| Visualizations | Plotly |

---

## 📁 Project Structure

```
medicost_ai/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md
├── data/
│   ├── generate_data.py    # Synthetic CMS Medicare data generator
│   └── medicare_data.csv   # Generated dataset (auto-created)
├── models/
│   ├── train_model.py      # XGBoost + LightGBM training pipeline
│   ├── xgb_model.pkl       # Saved XGBoost model (auto-created)
│   ├── lgb_model.pkl       # Saved LightGBM model (auto-created)
│   ├── encoders.pkl        # Label encoders (auto-created)
│   ├── shap_explainer.pkl  # SHAP TreeExplainer (auto-created)
│   ├── feature_cols.pkl    # Feature column list (auto-created)
│   ├── metrics.pkl         # Evaluation metrics (auto-created)
│   └── shap_data.pkl       # SHAP values for visualization (auto-created)
└── utils/
    └── predictor.py        # Prediction + SHAP + Claude API utilities
```

---

## ✨ Features

- **Ensemble Prediction**: XGBoost + LightGBM with equal weighting
- **SHAP Explanations**: Per-patient feature impact and global importance
- **Claude AI Insights**: Cost driver analysis, recommendations, risk assessment
- **Interactive Dashboard**: Cost risk gauge, SHAP bar charts, EDA visualizations
- **Patient Input Form**: 13 clinical and demographic features

---

## 🔑 Claude API Key

Enter your `sk-ant-...` Anthropic API key in the sidebar to activate AI-powered explanations. The key is never stored.

Get a key at: https://console.anthropic.com

---

## 📊 Model Performance (Ensemble)

| Metric | Value |
|--------|-------|
| MAE | ~$2,000–3,500 |
| RMSE | ~$3,000–5,000 |
| R² | ~0.94–0.97 |

---

## 🎓 About

MediCost AI was developed as a final-year B.Tech (AI & Data Science) placement portfolio project demonstrating:
- End-to-end ML pipeline design
- Healthcare domain knowledge
- Explainable AI (XAI) with SHAP
- LLM API integration
- Production-ready Streamlit deployment
