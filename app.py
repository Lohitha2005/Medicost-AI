"""
MediCost AI — Healthcare Treatment Cost Prediction Platform
Main Streamlit Application
"""
import os
import sys
import importlib.util
import joblib

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# ── Ensure project root is always on path ───────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediCost AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background: #0f1117; }
    .metric-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #16213e 100%);
        border: 1px solid #2d3561; border-radius: 12px;
        padding: 20px; text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #4fc3f7; }
    .metric-label { font-size: 0.85rem; color: #90a4ae; margin-top: 4px; }
    .prediction-box {
        background: linear-gradient(135deg, #0d47a1 0%, #1565c0 100%);
        border-radius: 16px; padding: 28px; text-align: center;
        box-shadow: 0 8px 32px rgba(13,71,161,0.4);
    }
    .prediction-amount { font-size: 3rem; font-weight: 700; color: #ffffff; }
    .prediction-label { font-size: 1rem; color: #90caf9; margin-top: 6px; }
    .insight-box {
        background: #1a1f2e; border-left: 4px solid #4fc3f7;
        border-radius: 8px; padding: 16px 20px; margin: 12px 0;
        color: #cfd8dc; font-size: 0.93rem; line-height: 1.6;
    }
    .risk-low    { border-left-color: #66bb6a !important; }
    .risk-medium { border-left-color: #ffa726 !important; }
    .risk-high   { border-left-color: #ef5350 !important; }
    .stButton > button {
        background: linear-gradient(135deg, #1565c0, #0d47a1);
        color: white; border: none; border-radius: 8px;
        padding: 0.6rem 2rem; font-weight: 600; font-size: 1rem;
        width: 100%; transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1976d2, #1565c0);
        transform: translateY(-1px); box-shadow: 0 4px 16px rgba(21,101,192,0.5);
    }
    .header-title { font-size: 2.2rem; font-weight: 700; color: #e3f2fd; margin-bottom: 4px; }
    .header-sub   { color: #78909c; font-size: 0.95rem; }
    div[data-testid="stSidebar"] { background: #0d1117; border-right: 1px solid #1e2d40; }
</style>
""", unsafe_allow_html=True)


# ── Helpers: load artifacts directly (no submodule import) ──────────────────
def _load_artifacts():
    model_dir = os.path.join(ROOT, 'models')
    return (
        joblib.load(os.path.join(model_dir, 'xgb_model.pkl')),
        joblib.load(os.path.join(model_dir, 'lgb_model.pkl')),
        joblib.load(os.path.join(model_dir, 'encoders.pkl')),
        joblib.load(os.path.join(model_dir, 'shap_explainer.pkl')),
        joblib.load(os.path.join(model_dir, 'feature_cols.pkl')),
        joblib.load(os.path.join(model_dir, 'metrics.pkl')),
        joblib.load(os.path.join(model_dir, 'shap_data.pkl')),
    )


def _run_training():
    spec = importlib.util.spec_from_file_location(
        "train_model", os.path.join(ROOT, 'models', 'train_model.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.train()


@st.cache_resource(show_spinner=False)
def load_models():
    model_dir = os.path.join(ROOT, 'models')
    required = ['xgb_model.pkl', 'lgb_model.pkl', 'encoders.pkl',
                'shap_explainer.pkl', 'feature_cols.pkl', 'metrics.pkl', 'shap_data.pkl']
    if not all(os.path.exists(os.path.join(model_dir, f)) for f in required):
        with st.spinner("🔧 Training models for first launch (~60s)…"):
            _run_training()
    return _load_artifacts()


# ── Prediction helpers (inlined — no submodule import needed) ────────────────
def encode_input(user_input, encoders, feature_cols):
    row = user_input.copy()
    for col in ['gender', 'condition', 'procedure', 'region', 'provider_type', 'insurance_type']:
        le = encoders[col]
        val = row[col]
        row[col] = le.transform([val])[0] if val in le.classes_ else 0
    return pd.DataFrame([row])[feature_cols]


def predict(user_input, xgb_model, lgb_model, encoders, feature_cols):
    X = encode_input(user_input, encoders, feature_cols)
    xp = float(xgb_model.predict(X)[0])
    lp = float(lgb_model.predict(X)[0])
    return {'xgb': round(xp, 2), 'lgb': round(lp, 2), 'ensemble': round(0.5*xp + 0.5*lp, 2)}


def get_shap_explanation(user_input, explainer, encoders, feature_cols):
    X = encode_input(user_input, encoders, feature_cols)
    shap_vals = explainer.shap_values(X)[0]
    return sorted(zip(feature_cols, shap_vals), key=lambda x: abs(x[1]), reverse=True)


def get_claude_explanation(user_input, prediction, shap_impact, api_key):
    import anthropic
    top = shap_impact[:5]
    factors_text = "\n".join(
        f"  - {f}: {'increases' if v>0 else 'decreases'} cost by ${abs(v):,.0f}"
        for f, v in top
    )
    prompt = f"""You are MediCost AI, a healthcare cost prediction assistant.

Patient profile:
- Age: {user_input['age']}, Gender: {user_input['gender']}, BMI: {user_input['bmi']}
- Condition: {user_input['condition']}, Procedure: {user_input['procedure']}
- Provider: {user_input['provider_type']}, Region: {user_input['region']}
- Length of Stay: {user_input['length_of_stay']} days
- Diagnoses: {user_input['num_diagnoses']}, Procedures: {user_input['num_procedures']}
- Readmission: {'Yes' if user_input['readmission'] else 'No'}, Smoker: {'Yes' if user_input['smoker'] else 'No'}
- Insurance: {user_input['insurance_type']}

Predicted Cost: ${prediction['ensemble']:,.2f} (XGBoost: ${prediction['xgb']:,.0f} | LightGBM: ${prediction['lgb']:,.0f})

Top SHAP cost drivers:
{factors_text}

Provide:
1. Plain-language explanation of cost prediction (2-3 sentences).
2. Top 3 cost factors and clinical significance.
3. Two actionable cost-reduction recommendations.
4. Risk level: Low / Medium / High with brief justification."""

    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model="claude-sonnet-4-6", max_tokens=800,
        messages=[{"role": "user", "content": prompt}]
    )
    return msg.content[0].text


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 MediCost AI")
    st.markdown("---")
    api_key = st.text_input("Anthropic API Key", type="password",
                            placeholder="sk-ant-...",
                            help="Enter your Claude API key for AI explanations.")
    st.markdown("---")
    st.markdown("### 📋 Patient Information")
    age       = st.slider("Age", 18, 90, 55)
    gender    = st.selectbox("Gender", ["Male", "Female"])
    bmi       = st.slider("BMI", 15.0, 55.0, 27.0, step=0.1)
    condition = st.selectbox("Primary Condition", [
        'Diabetes','Heart Disease','COPD','Hypertension','Cancer',
        'Stroke','Kidney Disease','Alzheimer','Arthritis','Depression'])
    procedure = st.selectbox("Procedure Type", [
        'Surgery','Physical Therapy','Chemotherapy','Dialysis',
        'Imaging','Lab Tests','Medication Management','Rehabilitation'])
    provider  = st.selectbox("Provider Type", [
        'Hospital','Outpatient Clinic','Physician Office','Home Health'])
    region    = st.selectbox("Region", [
        'Northeast','Southeast','Midwest','Southwest','West'])
    insurance = st.selectbox("Insurance Type", [
        'Medicare A','Medicare B','Medicare Advantage','Dual Eligible'])
    st.markdown("---")
    st.markdown("### 🏨 Clinical Details")
    num_diag  = st.slider("Number of Diagnoses", 1, 10, 3)
    num_proc  = st.slider("Number of Procedures", 1, 8, 2)
    los       = st.slider("Length of Stay (days)", 0, 30, 3)
    readmit   = st.checkbox("Readmission?", value=False)
    smoker    = st.checkbox("Smoker?", value=False)
    predict_btn = st.button("🔮 Predict Cost")


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-title">MediCost AI</div>
<div class="header-sub">Healthcare Treatment Cost Prediction · XGBoost + LightGBM Ensemble · SHAP Explainability · Claude AI Insights</div>
""", unsafe_allow_html=True)
st.markdown("---")

# Load models
xgb_model, lgb_model, encoders, explainer, feature_cols, metrics, shap_data = load_models()

# ── Metric cards ──────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
for col, val, label in [
    (c1, f"${metrics['mae']:,.0f}", "Mean Absolute Error"),
    (c2, f"${metrics['rmse']:,.0f}", "RMSE"),
    (c3, f"{metrics['r2']:.3f}", "R² Score"),
    (c4, "5,000", "Training Records"),
]:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Prediction ────────────────────────────────────────────────────────────────
if predict_btn:
    user_input = {
        'age': age, 'gender': gender, 'bmi': bmi,
        'condition': condition, 'procedure': procedure,
        'region': region, 'provider_type': provider,
        'num_diagnoses': num_diag, 'num_procedures': num_proc,
        'length_of_stay': los, 'readmission': int(readmit),
        'smoker': int(smoker), 'insurance_type': insurance
    }

    with st.spinner("Computing prediction…"):
        pred = predict(user_input, xgb_model, lgb_model, encoders, feature_cols)
        shap_impact = get_shap_explanation(user_input, explainer, encoders, feature_cols)

    # Cost display
    col_pred, col_gauge = st.columns([1.2, 1])
    with col_pred:
        st.markdown(f"""
        <div class="prediction-box">
            <div class="prediction-label">Estimated Treatment Cost</div>
            <div class="prediction-amount">${pred['ensemble']:,.2f}</div>
            <div class="prediction-label" style="margin-top:12px">
                XGBoost: ${pred['xgb']:,.0f} &nbsp;|&nbsp; LightGBM: ${pred['lgb']:,.0f}
            </div>
        </div>""", unsafe_allow_html=True)

    with col_gauge:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=pred['ensemble'],
            number={'prefix': '$', 'valueformat': ',.0f'},
            gauge={
                'axis': {'range': [0, 80000], 'tickformat': '$,.0f'},
                'bar': {'color': '#1565c0'},
                'steps': [
                    {'range': [0, 20000], 'color': '#1b5e20'},
                    {'range': [20000, 50000], 'color': '#e65100'},
                    {'range': [50000, 80000], 'color': '#b71c1c'},
                ],
                'threshold': {'line': {'color': '#4fc3f7', 'width': 3},
                              'thickness': 0.75, 'value': pred['ensemble']}
            },
            title={'text': "Cost Risk Meter", 'font': {'color': '#90a4ae'}}
        ))
        fig_gauge.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='white', height=230, margin=dict(t=40, b=10, l=20, r=20)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # SHAP charts
    st.markdown("### 🔍 SHAP Feature Impact")
    col_shap, col_imp = st.columns(2)

    with col_shap:
        top_n = 8
        feats = [f for f, _ in shap_impact[:top_n]]
        vals  = [v for _, v in shap_impact[:top_n]]
        fig_shap = go.Figure(go.Bar(
            x=vals[::-1], y=feats[::-1], orientation='h',
            marker_color=['#ef5350' if v > 0 else '#66bb6a' for v in vals[::-1]],
            text=[f"${v:+,.0f}" for v in vals[::-1]], textposition='auto'
        ))
        fig_shap.update_layout(
            title="Top Cost Drivers (SHAP)",
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='white', height=320, xaxis_title="SHAP Value ($)",
            margin=dict(t=40, b=10, l=20, r=10)
        )
        st.plotly_chart(fig_shap, use_container_width=True)

    with col_imp:
        import numpy as np
        mean_abs = np.abs(shap_data['shap_values']).mean(axis=0)
        feat_names = shap_data['feature_names']
        top_idx = np.argsort(mean_abs)[-8:]
        fig_imp = go.Figure(go.Bar(
            x=mean_abs[top_idx], y=[feat_names[i] for i in top_idx],
            orientation='h', marker_color='#4fc3f7'
        ))
        fig_imp.update_layout(
            title="Global Feature Importance",
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='white', height=320, xaxis_title="Mean |SHAP|",
            margin=dict(t=40, b=10, l=20, r=10)
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Claude AI explanation
    st.markdown("### 🤖 Claude AI Explanation")
    if api_key:
        with st.spinner("Generating AI-powered insight via Claude…"):
            try:
                explanation = get_claude_explanation(user_input, pred, shap_impact, api_key)
                risk_class = "risk-high" if pred['ensemble'] > 50000 else \
                             "risk-medium" if pred['ensemble'] > 20000 else "risk-low"
                st.markdown(f"""
                <div class="insight-box {risk_class}">
                    {explanation.replace(chr(10), '<br>')}
                </div>""", unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Claude API error: {e}")
    else:
        st.info("💡 Enter your **Anthropic API key** in the sidebar to unlock Claude-powered explanations.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📊 Patient Summary")
    st.dataframe(pd.DataFrame({'Feature': list(user_input.keys()),
                               'Value': list(user_input.values())}),
                 use_container_width=True, hide_index=True)

else:
    # EDA section
    st.markdown("### 📈 Dataset Overview")
    data_path = os.path.join(ROOT, 'data', 'medicare_data.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        ca, cb = st.columns(2)
        with ca:
            fig1 = px.histogram(df, x='treatment_cost', nbins=60,
                                title='Treatment Cost Distribution',
                                color_discrete_sequence=['#4fc3f7'])
            fig1.update_layout(paper_bgcolor='rgba(0,0,0,0)',
                               plot_bgcolor='rgba(0,0,0,0)',
                               font_color='white', height=300)
            st.plotly_chart(fig1, use_container_width=True)
        with cb:
            avg = df.groupby('condition')['treatment_cost'].mean().sort_values()
            fig2 = go.Figure(go.Bar(x=avg.values, y=avg.index,
                                   orientation='h', marker_color='#1565c0'))
            fig2.update_layout(title='Avg Cost by Condition',
                               paper_bgcolor='rgba(0,0,0,0)',
                               plot_bgcolor='rgba(0,0,0,0)',
                               font_color='white', height=300)
            st.plotly_chart(fig2, use_container_width=True)

        cc, cd = st.columns(2)
        with cc:
            fig3 = px.scatter(df.sample(500), x='age', y='treatment_cost',
                              color='condition', title='Age vs Treatment Cost',
                              color_discrete_sequence=px.colors.qualitative.Set2)
            fig3.update_layout(paper_bgcolor='rgba(0,0,0,0)',
                               plot_bgcolor='rgba(0,0,0,0)',
                               font_color='white', height=300)
            st.plotly_chart(fig3, use_container_width=True)
        with cd:
            rc = df.groupby('region')['treatment_cost'].mean().reset_index()
            fig4 = px.bar(rc, x='region', y='treatment_cost',
                          title='Avg Cost by Region', color='treatment_cost',
                          color_continuous_scale='Blues')
            fig4.update_layout(paper_bgcolor='rgba(0,0,0,0)',
                               plot_bgcolor='rgba(0,0,0,0)',
                               font_color='white', height=300)
            st.plotly_chart(fig4, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
        👈 <strong>Fill in the patient details</strong> in the sidebar and click
        <strong>Predict Cost</strong> to get an ensemble ML prediction with SHAP
        explanations and Claude AI-powered clinical insights.
    </div>""", unsafe_allow_html=True)
