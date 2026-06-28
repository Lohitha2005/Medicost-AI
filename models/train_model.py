"""
Train XGBoost + LightGBM ensemble model with SHAP explainability.
Saves model artifacts for use in the Streamlit dashboard.
"""
import os
import sys
import numpy as np
import pandas as pd
import joblib
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import xgboost as xgb
import lightgbm as lgb

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.generate_data import generate_medicare_data


def preprocess(df):
    df = df.copy()
    cat_cols = ['gender', 'condition', 'procedure', 'region', 'provider_type', 'insurance_type']
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    return df, encoders


def train():
    print("Generating / loading data...")
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'medicare_data.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        df = generate_medicare_data(5000)
        df.to_csv(data_path, index=False)

    df_enc, encoders = preprocess(df)

    feature_cols = [c for c in df_enc.columns if c != 'treatment_cost']
    X = df_enc[feature_cols]
    y = df_enc['treatment_cost']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training XGBoost...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        tree_method='hist', verbosity=0
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    print("Training LightGBM...")
    lgb_model = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
    )
    lgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)],
                  callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)])

    # Ensemble prediction (equal weights)
    xgb_pred = xgb_model.predict(X_test)
    lgb_pred = lgb_model.predict(X_test)
    ensemble_pred = 0.5 * xgb_pred + 0.5 * lgb_pred

    mae = mean_absolute_error(y_test, ensemble_pred)
    rmse = np.sqrt(mean_squared_error(y_test, ensemble_pred))
    r2 = r2_score(y_test, ensemble_pred)
    print(f"\nEnsemble Metrics → MAE: ${mae:,.0f} | RMSE: ${rmse:,.0f} | R²: {r2:.4f}")

    # SHAP on XGBoost (faster explainer)
    print("Computing SHAP values...")
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test[:200])

    # Save artifacts
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    joblib.dump(xgb_model, os.path.join(out_dir, 'xgb_model.pkl'))
    joblib.dump(lgb_model, os.path.join(out_dir, 'lgb_model.pkl'))
    joblib.dump(encoders, os.path.join(out_dir, 'encoders.pkl'))
    joblib.dump(explainer, os.path.join(out_dir, 'shap_explainer.pkl'))
    joblib.dump(feature_cols, os.path.join(out_dir, 'feature_cols.pkl'))
    joblib.dump({'mae': mae, 'rmse': rmse, 'r2': r2}, os.path.join(out_dir, 'metrics.pkl'))
    joblib.dump({
        'shap_values': shap_values,
        'X_test_sample': X_test[:200].values,
        'feature_names': feature_cols
    }, os.path.join(out_dir, 'shap_data.pkl'))

    print("All model artifacts saved to models/")
    return xgb_model, lgb_model, encoders, feature_cols


if __name__ == '__main__':
    train()
