"""
╔══════════════════════════════════════════════════════════════════╗
║   LOAN APPROVAL PREDICTOR — Streamlit Frontend                  ║
║   Run: streamlit run loan_app.py                                ║
╚══════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─── Page config (must be first Streamlit call) ───────────────────
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Light-pink CSS theme ─────────────────────────────────────────
st.markdown("""
<style>
    /* ── global background ── */
    .stApp { background-color: #FFF0F5; }

    /* ── sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(160deg, #FFB3C6 0%, #FF6B9D 100%);
    }
    section[data-testid="stSidebar"] * { color: #1a1a1a !important; }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stNumberInput label,
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stMarkdown p { color: #1a1a1a !important; }
    section[data-testid="stSidebar"] .stButton > button { color: white !important; }

    /* ── top header card ── */
    .header-card {
        background: linear-gradient(135deg, #FF6B9D 0%, #C9184A 100%);
        padding: 2rem 2.5rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 6px 25px rgba(201,24,74,0.25);
    }
    .header-card h1 { color: white; margin: 0; font-size: 2.2rem; }
    .header-card p  { color: #FFD6E0; margin: 0.3rem 0 0; font-size: 1rem; }

    /* ── result cards ── */
    .result-approved {
        background: linear-gradient(135deg, #FF6B9D, #FFB3C6);
        border-radius: 16px; padding: 2rem;
        text-align: center; color: white;
        box-shadow: 0 4px 20px rgba(255,107,157,0.4);
    }
    .result-rejected {
        background: linear-gradient(135deg, #C9184A, #FF4D6D);
        border-radius: 16px; padding: 2rem;
        text-align: center; color: white;
        box-shadow: 0 4px 20px rgba(201,24,74,0.4);
    }
    .result-emoji  { font-size: 4rem; margin-bottom: 0.5rem; }
    .result-title  { font-size: 2rem; font-weight: 700; margin: 0.3rem 0; }
    .result-sub    { font-size: 1rem; opacity: 0.9; }

    /* ── metric chips ── */
    .metric-chip {
        background: white; border-radius: 12px;
        padding: 1rem 1.2rem; text-align: center;
        box-shadow: 0 2px 10px rgba(255,107,157,0.15);
        border-left: 4px solid #FF6B9D;
    }
    .metric-chip h3 { color: #C9184A; margin: 0; font-size: 1.6rem; }
    .metric-chip p  { color: #888; margin: 0.2rem 0 0; font-size: 0.85rem; }

    /* ── section titles ── */
    .section-title {
        color: #C9184A; font-size: 1.25rem;
        font-weight: 700; margin: 1.5rem 0 0.75rem;
        border-bottom: 2px solid #FFB3C6; padding-bottom: 0.4rem;
    }

    /* ── input panel ── */
    .stNumberInput input, .stSelectbox select {
        border: 1.5px solid #FFB3C6 !important;
        border-radius: 8px !important;
    }

    /* ── button ── */
    .stButton > button {
        background: linear-gradient(135deg, #FF6B9D, #C9184A);
        color: white; font-weight: 700; font-size: 1.1rem;
        border: none; border-radius: 50px;
        padding: 0.7rem 3rem;
        box-shadow: 0 4px 15px rgba(201,24,74,0.35);
        transition: transform 0.15s;
        width: 100%;
    }
    .stButton > button:hover { transform: translateY(-2px); }

    /* ── progress bar override ── */
    .stProgress > div > div { background-color: #FF6B9D !important; }

    /* ── footer ── */
    .footer {
        text-align: center; color: #C9184A;
        font-size: 0.8rem; margin-top: 3rem;
        padding-top: 1rem; border-top: 1px solid #FFB3C6;
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# HELPERS — load model & artefacts
# ══════════════════════════════════════════════════════════════════

MODEL_DIR = os.path.join(os.path.dirname(__file__), "loan_outputs")


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load model, scaler, and feature names from disk (cached)."""
    with open(f"{MODEL_DIR}/best_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(f"{MODEL_DIR}/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(f"{MODEL_DIR}/feature_names.pkl", "rb") as f:
        features = pickle.load(f)
    return model, scaler, features


def build_input_row(applicant_income, coapplicant_income,
                    loan_amount, loan_term,
                    credit_history, dependents,
                    gender, married, education,
                    self_employed, property_area,
                    feature_names) -> np.ndarray:
    """
    Replicate every feature-engineering & encoding step from training,
    then align to the exact feature_names order the model expects.
    """
    # ── Derived features ─────────────────────────────────────────
    total_income      = applicant_income + coapplicant_income
    income_loan_ratio = total_income / (loan_amount + 1)
    emi               = loan_amount / (loan_term + 1)
    credit_category   = 1 if credit_history >= 1 else 0   # Good=1, Bad=0 (label-encoded)

    # ── Income category bins ──────────────────────────────────────
    if total_income <= 2500:
        income_cat = "Low"
    elif total_income <= 6000:
        income_cat = "Medium"
    else:
        income_cat = "High"

    # ── Loan amount category bins ─────────────────────────────────
    if loan_amount <= 100:
        loan_cat = "Small"
    elif loan_amount <= 200:
        loan_cat = "Medium"
    else:
        loan_cat = "Large"

    # ── Encode binary fields (same order as LabelEncoder during training) ──
    gender_enc       = 1 if gender == "Male" else 0
    married_enc      = 1 if married == "Yes" else 0
    education_enc    = 0 if education == "Graduate" else 1   # Graduate=0
    self_emp_enc     = 1 if self_employed == "Yes" else 0

    # ── Build base dict with numeric / label-encoded columns ──────
    row = {
        "Gender"            : gender_enc,
        "Married"           : married_enc,
        "Dependents"        : int(dependents),
        "Education"         : education_enc,
        "Self_Employed"     : self_emp_enc,
        "ApplicantIncome"   : applicant_income,
        "CoapplicantIncome" : coapplicant_income,
        "LoanAmount"        : loan_amount,
        "Loan_Amount_Term"  : loan_term,
        "Credit_History"    : credit_history,
        "Total_Income"      : total_income,
        "Income_Loan_Ratio" : income_loan_ratio,
        "EMI"               : emi,
        "Credit_Category"   : credit_category,
    }

    # ── One-hot encoding for Property_Area (drop_first=True → Rural dropped) ──
    row["Property_Area_Semiurban"] = 1 if property_area == "Semiurban" else 0
    row["Property_Area_Urban"]     = 1 if property_area == "Urban"     else 0

    # ── One-hot for Income_Category (drop_first → Low dropped) ───
    row["Income_Category_Medium"]  = 1 if income_cat == "Medium" else 0
    row["Income_Category_High"]    = 1 if income_cat == "High"   else 0

    # ── One-hot for Loan_Category (drop_first → Large dropped) ───
    row["Loan_Category_Medium"]    = 1 if loan_cat == "Medium"   else 0
    row["Loan_Category_Small"]     = 1 if loan_cat == "Small"    else 0

    # ── Align to training column order; fill missing with 0 ───────
    df_row = pd.DataFrame([row])
    for col in feature_names:
        if col not in df_row.columns:
            df_row[col] = 0
    df_row = df_row[feature_names]

    return df_row.values


# ══════════════════════════════════════════════════════════════════
# FEATURE IMPORTANCE CHART
# ══════════════════════════════════════════════════════════════════

def show_feature_importance(model, feature_names):
    """Horizontal bar chart for Random Forest feature importances."""
    importances = model.feature_importances_
    fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    fi_df = fi_df.sort_values("Importance", ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#FFF0F5")
    ax.set_facecolor("white")
    colors = ["#FF6B9D" if i == 0 else "#FFB3C6" for i in range(len(fi_df))]
    ax.barh(fi_df["Feature"][::-1], fi_df["Importance"][::-1],
            color=colors[::-1], edgecolor="white")
    ax.set_title("Top 10 Feature Importances", color="#C9184A",
                 fontsize=12, pad=10)
    ax.set_xlabel("Importance", color="#555")
    ax.tick_params(colors="#555")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()


# ══════════════════════════════════════════════════════════════════
# PROBABILITY GAUGE
# ══════════════════════════════════════════════════════════════════

def show_gauge(prob_approved: float):
    """Simple coloured progress bar + percentage text."""
    pct = int(prob_approved * 100)
    bar_color = "#FF6B9D" if prob_approved >= 0.5 else "#C9184A"

    st.markdown(f"""
    <div style='margin-top:0.5rem;'>
      <div style='display:flex; justify-content:space-between; color:#888; font-size:0.85rem;'>
        <span>0 %</span><span style='color:{bar_color}; font-weight:700;'>{pct}% Approval Probability</span><span>100 %</span>
      </div>
      <div style='background:#FFD6E0; border-radius:50px; height:18px; margin-top:5px;'>
        <div style='width:{pct}%; background:{bar_color};
             border-radius:50px; height:18px; transition:width 0.5s;'></div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════

def main():
    # ── Load artefacts ────────────────────────────────────────────
    try:
        model, scaler, feature_names = load_artifacts()
    except FileNotFoundError:
        st.error("⚠️ Model files not found. Please run `loan_ml_pipeline.py` first.")
        st.stop()

    # ── Header card ───────────────────────────────────────────────
    st.markdown("""
    <div class='header-card'>
      <h1>🏦 Loan Approval Predictor</h1>
      <p>AI-powered loan eligibility check using Random Forest · Instant · Transparent</p>
    </div>
    """, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════
    # SIDEBAR — input form
    # ════════════════════════════════════════════════════════════
    with st.sidebar:
        st.markdown("## 📋 Applicant Details")
        st.markdown("Fill in the loan application information below.")

        st.markdown("**💰 Income Information**")
        applicant_income    = st.number_input("Applicant Monthly Income (₹)",
                                              min_value=0, max_value=200000,
                                              value=5000, step=500)
        coapplicant_income  = st.number_input("Co-applicant Monthly Income (₹)",
                                              min_value=0, max_value=100000,
                                              value=0, step=500)

        st.markdown("**🏠 Loan Information**")
        loan_amount = st.number_input("Loan Amount (₹ thousands)",
                                      min_value=1, max_value=1000,
                                      value=150, step=10)
        loan_term   = st.selectbox("Loan Term (months)",
                                   options=[12, 36, 60, 84, 120, 180,
                                            240, 300, 360, 480],
                                   index=7)

        st.markdown("**👤 Personal Details**")
        gender         = st.selectbox("Gender",       ["Male", "Female"])
        married        = st.selectbox("Married",      ["Yes", "No"])
        dependents     = st.selectbox("Dependents",   [0, 1, 2, 3])
        education      = st.selectbox("Education",    ["Graduate", "Not Graduate"])
        self_employed  = st.selectbox("Self Employed",["No", "Yes"])
        property_area  = st.selectbox("Property Area",["Urban", "Semiurban", "Rural"])
        credit_history = st.selectbox("Credit History",
                                      options=[1, 0],
                                      format_func=lambda x: "✅ Good (paid on time)" if x == 1
                                                             else "❌ Bad (missed payments)")

        st.markdown("---")
        predict_btn = st.button("🔍 Check Loan Approval", use_container_width=True)

    # ════════════════════════════════════════════════════════════
    # MAIN PANEL — two columns
    # ════════════════════════════════════════════════════════════
    col_result, col_info = st.columns([1.1, 1], gap="large")

    with col_info:
        st.markdown("<div class='section-title'>📊 Your Financial Profile</div>",
                    unsafe_allow_html=True)

        total_income      = applicant_income + coapplicant_income
        income_loan_ratio = total_income / (loan_amount + 1)
        emi               = loan_amount / (loan_term + 1)

        m1, m2 = st.columns(2)
        with m1:
            st.markdown(f"""
            <div class='metric-chip'>
              <h3>₹{total_income:,}</h3>
              <p>Total Monthly Income</p>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class='metric-chip'>
              <h3>₹{loan_amount:,}K</h3>
              <p>Loan Amount</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        m3, m4 = st.columns(2)
        with m3:
            st.markdown(f"""
            <div class='metric-chip'>
              <h3>{income_loan_ratio:.1f}×</h3>
              <p>Income-to-Loan Ratio</p>
            </div>""", unsafe_allow_html=True)
        with m4:
            st.markdown(f"""
            <div class='metric-chip'>
              <h3>₹{emi:.1f}K</h3>
              <p>Est. Monthly EMI</p>
            </div>""", unsafe_allow_html=True)

        # ── Feature importance chart ──────────────────────────
        st.markdown("<div class='section-title'>🔍 What Drives Approval?</div>",
                    unsafe_allow_html=True)
        if hasattr(model, "feature_importances_"):
            show_feature_importance(model, feature_names)
        else:
            st.info("Feature importance is available for tree-based models only.")

    with col_result:
        st.markdown("<div class='section-title'>🎯 Prediction Result</div>",
                    unsafe_allow_html=True)

        if not predict_btn:
            st.info("👈 Fill in the form on the left and click **Check Loan Approval** to get your result.")

            # ── Quick tips ──────────────────────────────────────
            st.markdown("<div class='section-title'>💡 Tips to Improve Approval Chances</div>",
                        unsafe_allow_html=True)
            tips = [
                ("🏆 Good Credit History", "The single most important factor. Always pay EMIs on time."),
                ("💰 Higher Income",       "A higher income-to-loan ratio signals strong repayment ability."),
                ("📉 Smaller Loan",        "Requesting a smaller amount relative to income boosts chances."),
                ("👫 Co-applicant Income", "Including a co-applicant's income strengthens your application."),
                ("🎓 Education",           "Graduates statistically receive more approvals."),
            ]
            for icon_title, desc in tips:
                st.markdown(f"**{icon_title}** — {desc}")
        else:
            # ── Input validation ──────────────────────────────
            errors = []
            if applicant_income < 150:
                errors.append("Applicant income must be ≥ ₹150.")
            if loan_amount < 9:
                errors.append("Loan amount must be ≥ ₹9,000.")
            if loan_amount > total_income * 60:
                errors.append("Loan amount is very high relative to income. Reduce it for better chances.")

            if errors:
                for e in errors:
                    st.error(f"⚠️ {e}")
                st.stop()

            # ── Build input & predict ─────────────────────────
            with st.spinner("Analysing application…"):
                X_input = build_input_row(
                    applicant_income, coapplicant_income,
                    loan_amount, loan_term,
                    credit_history, dependents,
                    gender, married, education,
                    self_employed, property_area,
                    feature_names
                )
                X_scaled    = scaler.transform(X_input)
                prediction  = model.predict(X_scaled)[0]
                prob        = model.predict_proba(X_scaled)[0]
                prob_approved = prob[1]
                prob_rejected = prob[0]

            # ── Result card ───────────────────────────────────
            if prediction == 1:
                st.markdown(f"""
                <div class='result-approved'>
                  <div class='result-emoji'>✅</div>
                  <div class='result-title'>Loan Approved!</div>
                  <div class='result-sub'>Congratulations! Your application meets our criteria.</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='result-rejected'>
                  <div class='result-emoji'>❌</div>
                  <div class='result-title'>Not Approved</div>
                  <div class='result-sub'>Your application did not meet the current criteria.</div>
                </div>""", unsafe_allow_html=True)

            # ── Probability gauge ─────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            show_gauge(prob_approved)

            # ── Detailed probability breakdown ────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            p1, p2 = st.columns(2)
            with p1:
                st.markdown(f"""
                <div class='metric-chip'>
                  <h3 style='color:#27ae60;'>{prob_approved*100:.1f}%</h3>
                  <p>Approval Probability</p>
                </div>""", unsafe_allow_html=True)
            with p2:
                st.markdown(f"""
                <div class='metric-chip'>
                  <h3 style='color:#C9184A;'>{prob_rejected*100:.1f}%</h3>
                  <p>Rejection Probability</p>
                </div>""", unsafe_allow_html=True)

            # ── Application summary ───────────────────────────
            st.markdown("<div class='section-title'>📄 Application Summary</div>",
                        unsafe_allow_html=True)
            summary = {
                "Gender"            : gender,
                "Married"           : married,
                "Dependents"        : dependents,
                "Education"         : education,
                "Self Employed"     : self_employed,
                "Property Area"     : property_area,
                "Credit History"    : "Good ✅" if credit_history == 1 else "Bad ❌",
                "Total Income"      : f"₹{total_income:,}/month",
                "Loan Amount"       : f"₹{loan_amount}K",
                "Loan Term"         : f"{loan_term} months",
                "Income-to-Loan"    : f"{income_loan_ratio:.2f}×",
                "Est. Monthly EMI"  : f"₹{emi:.2f}K",
            }
            st.dataframe(
                pd.DataFrame(list(summary.items()), columns=["Field", "Value"]),
                hide_index=True, use_container_width=True
            )

    # ── Footer ────────────────────────────────────────────────────
    st.markdown("""
    <div class='footer'>
      🏦 Loan Approval Predictor · Powered by Random Forest · Built with Streamlit & Scikit-learn<br>
      <em>This tool is for educational purposes. Always consult a financial advisor.</em>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
