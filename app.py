# ======================================================
# SMART CREDIT AI - ENTERPRISE EDITION
# ======================================================
import plotly.graph_objects as go
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sqlite3
import random

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

# ================= PAGE CONFIG =================

st.set_page_config(page_title="SmartCredit AI", layout="wide")

# ================= ANIMATION CSS =================

st.markdown("""
<style>
.fade-in {
    animation: fadeIn 1.2s ease-in;
}

@keyframes fadeIn {
    0% {opacity: 0; transform: translateY(10px);}
    100% {opacity: 1; transform: translateY(0);}
}

.guide-box {
    background-color: #111;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #00FFCC;
}
</style>
""", unsafe_allow_html=True)

# ================= SESSION =====================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.generated_otp = None

# ================= OTP =========================


def generate_otp():
    return str(random.randint(100000, 999999))


# ================= LOGIN PAGE ==================

if not st.session_state.logged_in:

    st.markdown(
        """
    <style>
    .title {text-align:center;font-size:42px;font-weight:bold;}
    .subtitle {text-align:center;color:#00FFCC;font-size:18px;margin-bottom:30px;}
    </style>
    """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="title">SMART CREDIT AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">SMART AND SWIFT CREDIT</div>', unsafe_allow_html=True
    )

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    phone = st.text_input("Phone Number")

    if st.button("Generate OTP"):
        st.session_state.generated_otp = generate_otp()
        st.success(f"Demo OTP: {st.session_state.generated_otp}")

    otp_input = st.text_input("Enter OTP")

    if st.button("Login Securely"):

        if (
            username == "admin"
            and password == "admin123"
            and otp_input == st.session_state.generated_otp
        ):
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("Invalid Credentials or OTP")

    st.stop()

# ================= LOGOUT ======================

st.sidebar.success("Logged in as Admin")
if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()

# ================= LOAD MODELS =================


@st.cache_resource
def load_models():
    log_model = joblib.load("model/logistic_model.pkl")
    rf_model = joblib.load("model/rf_model.pkl")
    best_model = joblib.load("model/credit_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    X_test = joblib.load("model/X_test.pkl")
    y_test = joblib.load("model/y_test.pkl")
    metrics = joblib.load("model/model_metrics.pkl")

    return log_model, rf_model, best_model, scaler, X_test, y_test, metrics


log_model, rf_model, best_model, scaler, X_test, y_test, metrics = load_models()
# ================= DATABASE ====================

conn = sqlite3.connect("prediction_history.db")
cursor = conn.cursor()
cursor.execute("""
CREATE TABLE IF NOT EXISTS history (
income REAL,
age REAL,
loan REAL,
score REAL,
model TEXT,
prediction INTEGER,
prob REAL
)
""")
conn.commit()

# ================= SMART AI GUIDE FUNCTION =================

def smart_ai_guide(title, points):
    with st.expander(f"📘 {title} - Smart AI Explanation"):
        st.markdown('<div class="guide-box fade-in">', unsafe_allow_html=True)
        for point in points:
            st.markdown(f"<div class='fade-in'>• {point}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ================= GLOBAL KPI HEADER =================

def global_kpi_header():

    total_predictions = cursor.execute("SELECT COUNT(*) FROM history").fetchone()[0]

    high_risk = cursor.execute(
        "SELECT COUNT(*) FROM history WHERE prediction = 1"
    ).fetchone()[0]

    high_risk_rate = (high_risk / total_predictions) if total_predictions > 0 else 0

    best_accuracy = max(metrics["log_acc"], metrics["rf_acc"])
    best_cv = max(metrics["cv_log"], metrics["cv_rf"])

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Best Accuracy", f"{best_accuracy:.2%}")
    col2.metric("Best CV Score", f"{best_cv:.2%}")
    col3.metric("Total Predictions", total_predictions)
    col4.metric("High Risk Rate", f"{high_risk_rate:.2%}")

# ================= NAVIGATION ==================

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Prediction", "Model Comparison", "Performance", "Risk Insights", "History"],
)
global_kpi_header()
st.markdown("---")

# =====================================================
# ================= PREDICTION ========================
# =====================================================

if page == "Prediction":

    st.title("SmartCredit AI - Credit Risk Analyzer")

    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input("Income", min_value=0.0)
        age = st.number_input("Age", min_value=18.0)
        loan = st.number_input("Loan Amount", min_value=0.0)
        score = st.number_input("Credit Score", min_value=300.0, max_value=900.0)

        model_choice = st.selectbox(
            "Choose Model", ["Best Model", "Logistic Regression", "Random Forest"]
        )

        threshold = st.slider("Risk Threshold", 0.0, 1.0, 0.5)

    with col2:

        if st.button("Analyze Risk"):

            features = np.array([[income, age, loan, score]])
            scaled = scaler.transform(features)

            if model_choice == "Logistic Regression":
                model = log_model
            elif model_choice == "Random Forest":
                model = rf_model
            else:
                model = best_model

            prob = model.predict_proba(scaled)[0][1]
            prediction = 1 if prob >= threshold else 0
            # ================= ADVANCED RISK GAUGE =================

st.subheader("🎯 Advanced Risk Meter")

risk_percent = prob * 100

# Risk Category Logic
if risk_percent < threshold * 100:
    risk_label = "LOW RISK"
    risk_color = "#2ECC71"
elif risk_percent < 75:
    risk_label = "MEDIUM RISK"
    risk_color = "#F39C12"
else:
    risk_label = "HIGH RISK"
    risk_color = "#E74C3C"

fig = go.Figure(go.Indicator(
    mode="gauge+number",
    value=risk_percent,
    number={'suffix': "%"},
    title={'text': "Default Probability"},
    gauge={
        'axis': {'range': [0, 100]},
        'bar': {'color': risk_color},
        'steps': [
            {'range': [0, threshold*100], 'color': '#D5F5E3'},
            {'range': [threshold*100, 75], 'color': '#FCF3CF'},
            {'range': [75, 100], 'color': '#FADBD8'},
        ],
        'threshold': {
            'line': {'color': "black", 'width': 4},
            'thickness': 0.75,
            'value': threshold * 100
        }
    }
))

st.plotly_chart(fig, use_container_width=True)

st.markdown(
    f"<h3 style='text-align:center; color:{risk_color};'>{risk_label}</h3>",
    unsafe_allow_html=True
)



            if prediction == 1:
                st.error(f"High Risk | Probability: {prob:.2f}")
            else:
                st.success(f"Low Risk | Probability: {prob:.2f}")

            cursor.execute(
                "INSERT INTO history VALUES (?,?,?,?,?,?,?)",
                (income, age, loan, score, model_choice, prediction, prob),
            )
            conn.commit()

# =====================================================
# ================= MODEL COMPARISON ==================
# =====================================================

elif page == "Model Comparison":

    st.title("Live Model Comparison")

    data = pd.DataFrame(
        {
            "Model": ["Logistic", "Random Forest"],
            "Accuracy": [metrics["log_acc"], metrics["rf_acc"]],
            "CV Score": [metrics["cv_log"], metrics["cv_rf"]],
        }
    )

    st.dataframe(data)
    smart_ai_guide(
    "Model Comparison",
    [
        "Accuracy measures overall correct predictions.",
        "Cross Validation Score shows model stability across different data splits.",
        "Higher CV Score indicates consistent performance.",
        "Comparison helps choose the most reliable model.",
        "Ensemble models like Random Forest often perform better on complex patterns."
    ]
)

# =====================================================
# ================= PERFORMANCE =======================
# =====================================================

elif page == "Performance":

    st.title("Model Performance (Best Model)")

    y_pred = best_model.predict(X_test)

    # Confusion Matrix
    fig, ax = plt.subplots()
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm)
    disp.plot(ax=ax)
    st.pyplot(fig)

    # ROC Curve
    y_prob = best_model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig2, ax2 = plt.subplots()
    ax2.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    ax2.plot([0, 1], [0, 1], linestyle="--")
    ax2.legend()
    st.pyplot(fig2)
    smart_ai_guide(
    "Model Performance",
    [
        "Confusion Matrix shows true vs predicted classifications.",
        "True Positives are correctly predicted high-risk customers.",
        "False Positives are safe customers wrongly flagged as risky.",
        "ROC Curve shows model performance across all thresholds.",
        "AUC measures overall discriminative ability.",
        "Higher AUC indicates better separation of risk classes."
    ]
)

# =====================================================
# ================= RISK INSIGHTS =====================
# =====================================================
elif page == "Risk Insights":

    st.title("Advanced Risk Analytics Dashboard")

    feature_names = ["Income", "Age", "Loan Amount", "Credit Score"]

    # ================= FEATURE IMPORTANCE =================
    st.subheader("📊 Feature Importance")

    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    else:
        importances = np.abs(best_model.coef_[0])

    df_imp = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    ).sort_values(by="Importance", ascending=False)

    fig1, ax1 = plt.subplots()
    ax1.bar(df_imp["Feature"], df_imp["Importance"])
    ax1.set_ylabel("Importance Score")
    st.pyplot(fig1)
    plt.close(fig1)
    smart_ai_guide(
    "Risk Insights",
    [
        "Risk Threshold determines the cutoff probability at which a customer is classified as High Risk.",
        "Predict Default Probability represents the model’s estimated likelihood of loan default.",
        "Feature Importance shows which input factors most influence the model’s decision.",
        "Higher importance means the feature has stronger impact on prediction.",
        "This helps financial institutions understand decision drivers and improve transparency.",
        "Adjusting threshold balances between false positives and false negatives.",
        "This improves strategic risk control and credit approval decisions."
    ]
)

    # ================= RISK DISTRIBUTION =================
    st.subheader("📈 Risk Probability Distribution")

    probs = best_model.predict_proba(X_test)[:, 1]

    fig2, ax2 = plt.subplots()
    ax2.hist(probs, bins=20)
    ax2.set_xlabel("Predicted Default Probability")
    ax2.set_ylabel("Number of Applicants")
    st.pyplot(fig2)
    plt.close(fig2)

    # ================= THRESHOLD SIMULATION =================
    st.subheader("🎯 Threshold Sensitivity Analysis")

    thresholds = np.linspace(0, 1, 50)
    approvals = []

    for t in thresholds:
        approvals.append((probs < t).sum())

    fig3, ax3 = plt.subplots()
    ax3.plot(thresholds, approvals)
    ax3.set_xlabel("Risk Threshold")
    ax3.set_ylabel("Approved Applications")
    st.pyplot(fig3)
    plt.close(fig3)

    # ================= RISK SEGMENTATION =================
    st.subheader("📋 Risk Segmentation Summary")

    risk_df = pd.DataFrame({"Probability": probs})

    risk_df["Risk Category"] = pd.cut(
        risk_df["Probability"],
        bins=[0, 0.3, 0.7, 1],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )

    summary = risk_df["Risk Category"].value_counts()

    st.dataframe(summary)
# =====================================================
# =================== HISTORY =========================
# =====================================================
elif page == "History":

    st.title("Prediction History")

    cursor.execute("SELECT * FROM history")
    rows = cursor.fetchall()

    if len(rows) == 0:
        st.info("No prediction history yet. Make a prediction first.")
    else:
        df = pd.DataFrame(
            rows,
            columns=[
                "Income",
                "Age",
                "Loan",
                "Credit Score",
                "Model",
                "Prediction",
                "Probability",
            ],
        )
        st.dataframe(df)
        smart_ai_guide(
    "Prediction History",
    [
        "This table stores all previous credit evaluations.",
        "Probability column shows model confidence.",
        "Prediction indicates High Risk (1) or Low Risk (0).",
        "Tracking history enables auditability.",
        "Historical data helps analyze lending trends."
    ]
)
