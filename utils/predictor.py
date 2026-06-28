"""
Prediction utilities for MediCost AI — wraps ensemble model inference,
SHAP explanation, and Claude API integration.
"""
import os
import numpy as np
import pandas as pd
import joblib
import shap
import anthropic

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


def load_artifacts():
    xgb_model   = joblib.load(os.path.join(MODEL_DIR, 'xgb_model.pkl'))
    lgb_model   = joblib.load(os.path.join(MODEL_DIR, 'lgb_model.pkl'))
    encoders    = joblib.load(os.path.join(MODEL_DIR, 'encoders.pkl'))
    explainer   = joblib.load(os.path.join(MODEL_DIR, 'shap_explainer.pkl'))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, 'feature_cols.pkl'))
    metrics     = joblib.load(os.path.join(MODEL_DIR, 'metrics.pkl'))
    shap_data   = joblib.load(os.path.join(MODEL_DIR, 'shap_data.pkl'))
    return xgb_model, lgb_model, encoders, explainer, feature_cols, metrics, shap_data


def encode_input(user_input: dict, encoders: dict, feature_cols: list) -> pd.DataFrame:
    """Encode a single patient input dict into a model-ready DataFrame."""
    row = user_input.copy()
    cat_cols = ['gender', 'condition', 'procedure', 'region', 'provider_type', 'insurance_type']
    for col in cat_cols:
        le = encoders[col]
        val = row[col]
        if val in le.classes_:
            row[col] = le.transform([val])[0]
        else:
            row[col] = 0
    return pd.DataFrame([row])[feature_cols]


def predict(user_input: dict, xgb_model, lgb_model, encoders, feature_cols):
    X = encode_input(user_input, encoders, feature_cols)
    xgb_pred = xgb_model.predict(X)[0]
    lgb_pred = lgb_model.predict(X)[0]
    ensemble = 0.5 * xgb_pred + 0.5 * lgb_pred
    return {
        'xgb': round(float(xgb_pred), 2),
        'lgb': round(float(lgb_pred), 2),
        'ensemble': round(float(ensemble), 2)
    }


def get_shap_explanation(user_input: dict, explainer, encoders, feature_cols):
    X = encode_input(user_input, encoders, feature_cols)
    shap_vals = explainer.shap_values(X)[0]
    feature_impact = sorted(
        zip(feature_cols, shap_vals),
        key=lambda x: abs(x[1]), reverse=True
    )
    return feature_impact


def get_claude_explanation(user_input: dict, prediction: dict, shap_impact: list, api_key: str) -> str:
    """Call Claude API to generate a plain-language cost explanation."""
    top_factors = shap_impact[:5]
    factors_text = "\n".join(
        f"  - {feat}: {'increases' if val > 0 else 'decreases'} cost by ${abs(val):,.0f}"
        for feat, val in top_factors
    )

    prompt = f"""You are MediCost AI, a healthcare cost prediction assistant.

A patient profile has been analyzed:
- Age: {user_input.get('age')}
- Gender: {user_input.get('gender')}
- BMI: {user_input.get('bmi')}
- Primary Condition: {user_input.get('condition')}
- Procedure: {user_input.get('procedure')}
- Provider Type: {user_input.get('provider_type')}
- Length of Stay: {user_input.get('length_of_stay')} days
- Number of Diagnoses: {user_input.get('num_diagnoses')}
- Readmission: {'Yes' if user_input.get('readmission') else 'No'}
- Smoker: {'Yes' if user_input.get('smoker') else 'No'}
- Insurance: {user_input.get('insurance_type')}
- Region: {user_input.get('region')}

Predicted Treatment Cost: ${prediction['ensemble']:,.2f}
  (XGBoost: ${prediction['xgb']:,.2f} | LightGBM: ${prediction['lgb']:,.2f})

Top SHAP-based cost drivers:
{factors_text}

Please provide:
1. A plain-language explanation of why this cost was predicted (2-3 sentences).
2. The top 3 factors driving the cost and why they matter clinically.
3. Two actionable recommendations that could potentially reduce treatment costs for this patient.
4. A risk assessment: Low / Medium / High cost risk and a brief justification.

Keep the response concise, empathetic, and clinically accurate."""

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text
