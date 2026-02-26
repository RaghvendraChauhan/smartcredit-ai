# ======================================================
# SMART CREDIT AI - ENTERPRISE EDITION
# ======================================================
import plotly.graph_objects as go
import shap
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sqlite3
import random
import yfinance as yf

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

.info-point {
    opacity: 0;
    transform: translateY(15px);
    animation: slideFade 0.6s ease forwards;
}

.info-point:nth-child(1) { animation-delay: 0.1s; }
.info-point:nth-child(2) { animation-delay: 0.2s; }
.info-point:nth-child(3) { animation-delay: 0.3s; }
.info-point:nth-child(4) { animation-delay: 0.4s; }
.info-point:nth-child(5) { animation-delay: 0.5s; }
.info-point:nth-child(6) { animation-delay: 0.6s; }
.info-point:nth-child(7) { animation-delay: 0.7s; }
.info-point:nth-child(8) { animation-delay: 0.8s; }

@keyframes slideFade {
    to {
        opacity: 1;
        transform: translateY(0);
    }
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
# ================= INFO SECTION ==================

with st.expander("❗ Info", expanded=False):
    st.markdown("""
### 📊 Page Overview – SmartCredit AI

* This page is the main Credit Risk Evaluation Dashboard.  
* It allows financial institutions to analyze loan applicants.  
* The system predicts default probability using trained ML models.  

---

### 🔝 KPI Summary (Top Section)

* *Best Accuracy* – Highest accuracy achieved among trained models.  
* *Best CV Score* – Cross-validation score measuring model stability.  
* *Total Predictions* – Number of credit evaluations stored in database.  
* *High Risk Rate* – Percentage of applicants classified as high risk.  

These KPIs give executives a quick snapshot of model reliability and portfolio risk exposure.

---

### 🌍 Market Risk Intelligence (Macro Layer)

This system integrates *real-world market indicators* to simulate enterprise-level credit risk strategy.

#### 📈 S&P 500 – 1 Month Trend

* Shows the performance of the U.S. stock market.
* Reflects overall investor confidence.
* Falling markets may signal economic stress.
* Rising markets indicate economic stability and growth.
* Helps understand broader economic direction affecting borrowers.

#### 📊 VIX (Volatility Index) – The "Fear Index"

* Measures expected market volatility.
* Low VIX (<20) → Calm & stable market conditions.
* Moderate VIX (20–30) → Increased uncertainty.
* High VIX (>30) → Panic / systemic risk environment.
* Higher volatility often correlates with higher loan default risk.

---

### 🏦 Why This Helps Credit Risk Decisions

Traditional ML models evaluate *individual borrower risk*.

But real financial institutions combine:

* Micro Risk (Customer-level prediction)
* Macro Risk (Economic environment conditions)

When macro risk increases:

* Default probability across portfolio rises.
* Banks tighten lending standards.
* Credit thresholds may be adjusted dynamically.
* Risk appetite becomes more conservative.

This is called *Dynamic Risk Adjustment*.

---

### 🔄 Real-World Application Context

This system simulates:

* Enterprise credit approval engine.
* Risk-adjusted lending strategy.
* Macro-aware underwriting decisions.
* Portfolio-level risk management thinking.

While market data is not second-by-second real-time,
it updates regularly using financial data sources.

For credit underwriting, daily or periodic macro signals
are realistic and operationally sufficient.

---

### 🧠 How The Risk Engine Works

* User inputs Income, Age, Loan Amount, and Credit Score.  
* Features are scaled before model inference.  
* Selected ML model calculates probability of default.  
* Risk Threshold determines classification cutoff.  
* Prediction is saved in the database for tracking.  
* Market conditions provide macroeconomic context to decision-making.  

---

### 🎯 What This Simulates

* Real-world fintech credit approval engine.  
* Automated risk assessment workflow.  
* Decision-support system for loan officers.  
* Macro + Micro risk integration.  
* Complete ML inference pipeline integrated with database tracking.  

---

### 🔄 Processing Flow

User Inputs → Feature Scaling → ML Model → Probability → Decision → Store Result  
+  
Market Conditions → Macro Risk Level → Strategic Risk Adjustment
""")
 # ================= MARKET RISK PANEL =================

def market_risk_panel():

    st.markdown("## 🌍 Market Risk Intelligence")

    sp500 = yf.download("^GSPC", period="1mo")
    vix = yf.download("^VIX", period="1mo")

    col1, col2 = st.columns(2)

    with col1:
        fig1, ax1 = plt.subplots()
        ax1.plot(sp500.iloc[:, 3])  # Close column safely
        ax1.set_title("S&P 500 - 1 Month")
        st.pyplot(fig1)
        plt.close(fig1)
        # 🔹 ADD THIS LABEL
        st.caption("📈 1-Month Trend: Shows overall stock market direction and economic confidence.")

    with col2:
        fig2, ax2 = plt.subplots()
        ax2.plot(vix.iloc[:, 3])  # Close column safely
        ax2.set_title("VIX (Volatility Index)")
        st.pyplot(fig2)
        plt.close(fig2)
        # 🔹 ADD THIS LABEL
        st.caption("⚡ Fear Index: Measures expected market volatility and systemic risk level.")

    # GUARANTEED scalar extraction
    latest_vix = float(vix.iloc[-1, 3])

    if latest_vix < 20:
        st.success("Macro Risk Level: LOW")
        macro_level = "Low"
    elif latest_vix < 30:
        st.warning("Macro Risk Level: MODERATE")
        macro_level = "Moderate"
    else:
        st.error("Macro Risk Level: HIGH")
        macro_level = "High"

    return latest_vix, macro_level
# =====================================================
# ================= RISK METER ========================
# =====================================================

def risk_meter(prob):

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        title={'text': "Risk Score (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "darkred"},
            'steps': [
                {'range': [0, 40], 'color': "green"},
                {'range': [40, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "red"},
            ],
        }
    ))

    st.plotly_chart(fig, use_container_width=True)

 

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
            "Choose Model",
            ["Best Model", "Logistic Regression", "Random Forest"]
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

            if prediction == 1:
                st.error(f"High Risk | Probability: {prob:.2f}")
            else:
                st.success(f"Low Risk | Probability: {prob:.2f}")

            # ================= RISK METER =================
            st.markdown("### 🎯 Risk Meter")
            risk_meter(prob)

            # ================= SHAP =================
            st.markdown("### 🧠 AI Decision Explanation (SHAP)")

            explainer = shap.Explainer(model, X_test)
            shap_values = explainer(scaled)

            feature_names = ["Income", "Age", "Loan Amount", "Credit Score"]

            # Handle different SHAP output shapes (Logistic vs RF)
            values = shap_values.values

            # Always reduce to 1D correctly
            if values.ndim == 3:
                # Take first sample, positive class
                impacts = values[0, :, 1] if values.shape[2] == 2 else values[0, :, 0]
            elif values.ndim == 2:
                impacts = values[0]
            else:
                impacts = values.flatten()

            impacts = np.array(impacts).reshape(-1)
           

            shap_df = pd.DataFrame({
                "Feature": feature_names,
                "Impact": impacts
            }).sort_values(by="Impact", key=lambda x: abs(x), ascending=False)

            st.dataframe(shap_df)

  

            fig_shap, ax_shap = plt.subplots()
            ax_shap.barh(shap_df["Feature"], shap_df["Impact"])
            ax_shap.set_title("Feature Impact on This Prediction")
            st.pyplot(fig_shap)
            plt.close(fig_shap)

            # ================= SAVE TO DATABASE =================
            cursor.execute(
                "INSERT INTO history VALUES (?,?,?,?,?,?,?)",
                (income, age, loan, score, model_choice, prediction, prob),
            )
            conn.commit()

            # ================= MARKET PANEL =================
            latest_vix, macro_level = market_risk_panel()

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
