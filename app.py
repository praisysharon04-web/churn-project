import streamlit as st
import pandas as pd
import joblib
import shap
from pathlib import Path
import streamlit.components.v1 as components

from src.preprocessing import build_preprocessor, clean_total_charges, engineer_features, encode_binary

MODEL_DIR = Path("models")
DEFAULT_MODEL = MODEL_DIR / "random_forest.joblib"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"

st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;500;600;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    /* ── Global resets ── */
    *, *::before, *::after { box-sizing: border-box; }

    html, body {
        background-color: #080E1C !important;
        color: #D8DAEA !important;
        font-family: 'DM Sans', sans-serif !important;
    }

    /* ── App shell & main containers ── */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    section[data-testid="stSidebar"],
    .main, .block-container,
    [class*="appview-container"],
    [class*="main-container"] {
        background-color: #080E1C !important;
        color: #D8DAEA !important;
    }

    [data-testid="stMainBlockContainer"] {
        padding: 2rem 2.5rem 4rem !important;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"],
    [data-testid="stSidebarContent"] {
        background: #0D1526 !important;
        border-right: 1px solid rgba(201,164,76,0.15) !important;
    }

    /* ── Headings ── */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Cormorant Garamond', serif !important;
        color: #EAE4D0 !important;
        letter-spacing: 0.02em;
    }

    h3[data-testid="stHeading"] {
        color: #EAE4D0 !important;
    }

    /* ── Paragraphs & markdown ── */
    p, li, span, label,
    .stMarkdown, .stMarkdown p,
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stText"] {
        color: #B0B8CC !important;
        font-family: 'DM Sans', sans-serif !important;
    }

    /* ── Form container ── */
    [data-testid="stForm"] {
        background: #0D1526 !important;
        border: 1px solid rgba(201,164,76,0.18) !important;
        border-radius: 1.25rem !important;
        padding: 2rem !important;
        box-shadow: 0 32px 80px rgba(0,0,0,0.55) !important;
    }

    /* ── Labels ── */
    label, .stSelectbox label, .stTextInput label,
    .stNumberInput label, .stSlider label,
    [data-testid*="InputInstructions"],
    [class*="stWidgetLabel"] p,
    [class*="stWidgetLabel"] label {
        color: #8A94AC !important;
        font-size: 0.72rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.1em !important;
        font-weight: 500 !important;
    }

    /* ── Text inputs ── */
    [data-testid="stTextInputRootElement"] input,
    [data-testid="stNumberInput"] input,
    input[type="text"], input[type="number"] {
        background: #111927 !important;
        color: #EAE4D0 !important;
        border: 1px solid rgba(201,164,76,0.22) !important;
        border-radius: 0.6rem !important;
        caret-color: #c9a44c !important;
    }

    [data-testid="stTextInputRootElement"] input:focus,
    [data-testid="stNumberInput"] input:focus {
        border-color: #c9a44c !important;
        box-shadow: 0 0 0 2px rgba(201,164,76,0.18) !important;
    }

    /* ── Selectbox ── */
    [data-testid="stSelectbox"] > div > div {
        background: #111927 !important;
        color: #EAE4D0 !important;
        border: 1px solid rgba(201,164,76,0.22) !important;
        border-radius: 0.6rem !important;
    }

    [data-testid="stSelectbox"] svg { color: #c9a44c !important; }

    /* dropdown list */
    [data-testid="stSelectboxVirtualDropdown"],
    [role="listbox"], [role="option"],
    ul[data-testid*="list"] {
        background: #111927 !important;
        color: #EAE4D0 !important;
        border: 1px solid rgba(201,164,76,0.22) !important;
    }

    [role="option"]:hover {
        background: rgba(201,164,76,0.1) !important;
    }

    /* ── Slider ── */
    [data-testid="stSlider"] [role="slider"] {
        background: #c9a44c !important;
    }

    [data-testid="stSlider"] [class*="StyledThumb"] {
        background: #c9a44c !important;
        border-color: #c9a44c !important;
    }

    [data-testid="stSlider"] [class*="StyledTrack"] {
        background: rgba(201,164,76,0.25) !important;
    }

    [data-testid="stSlider"] [data-testid="stTickBar"] p {
        color: #8A94AC !important;
    }

    /* ── Submit button ── */
    [data-testid="stFormSubmitButton"] button,
    .stButton > button {
        background: linear-gradient(135deg, #b8892e 0%, #c9a44c 50%, #dbb96a 100%) !important;
        color: #080E1C !important;
        border: none !important;
        border-radius: 0.75rem !important;
        padding: 0.8rem 2rem !important;
        font-weight: 700 !important;
        font-size: 0.9rem !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase !important;
        font-family: 'DM Sans', sans-serif !important;
        transition: opacity 0.2s, transform 0.15s !important;
        width: 100% !important;
    }

    [data-testid="stFormSubmitButton"] button:hover,
    .stButton > button:hover {
        opacity: 0.88 !important;
        transform: translateY(-1px) !important;
    }

    /* ── Metrics ── */
    [data-testid="stMetric"] {
        background: #0D1526 !important;
        border: 1px solid rgba(201,164,76,0.2) !important;
        border-radius: 1rem !important;
        padding: 1.25rem 1.5rem !important;
    }

    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] span {
        color: #8A94AC !important;
        font-size: 0.75rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.1em !important;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {
        color: #c9a44c !important;
        font-family: 'Cormorant Garamond', serif !important;
        font-size: 2rem !important;
    }

    /* ── Expander ── */
    [data-testid="stExpander"] {
        background: #0D1526 !important;
        border: 1px solid rgba(201,164,76,0.18) !important;
        border-radius: 0.9rem !important;
    }

    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span {
        color: #c9a44c !important;
    }

    /* ── Warning / error / info banners ── */
    [data-testid="stNotification"],
    [data-testid="stAlert"] {
        background: #101825 !important;
        border-color: rgba(201,164,76,0.3) !important;
        color: #D8DAEA !important;
    }

    /* ── Horizontal rule ── */
    hr { border-color: rgba(201,164,76,0.15) !important; margin: 1.5rem 0 !important; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; background: #080E1C; }
    ::-webkit-scrollbar-thumb { background: rgba(201,164,76,0.3); border-radius: 3px; }

    /* ── Number-input chevrons ── */
    [data-testid="stNumberInputStepDown"],
    [data-testid="stNumberInputStepUp"],
    button[data-testid*="Step"] {
        background: #111927 !important;
        color: #c9a44c !important;
        border-color: rgba(201,164,76,0.22) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Hero banner ──────────────────────────────────────────────────────────────
col1, col2 = st.columns([3, 1])

with col1:
    st.markdown(
        """
        <div style="padding: 2rem 0;">
            <p style="margin:0 0 0.4rem; color:#c9a44c; font-size:0.7rem; letter-spacing:0.18em; text-transform:uppercase; font-family:'DM Sans',sans-serif;">
                ◆ &nbsp; Retention Intelligence Platform
            </p>
            <h1 style="
                margin:0; font-family:'Cormorant Garamond',serif;
                font-size:2.6rem; font-weight:700; color:#EAE4D0; line-height:1.1;
            ">Telco Churn Predictor</h1>
            <p style="margin:0.8rem 0 0; color:#6B7591; font-size:0.9rem; line-height:1.6; max-width:520px;">
                Analyse a customer profile, estimate churn probability with a calibrated
                Random Forest model, and surface SHAP-driven feature explanations for
                actionable retention decisions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    # Add a decorative element or logo space
    st.markdown(
        """
        <div style="height: 120px; display: flex; align-items: center; justify-content: center;">
            <div style="
                width: 80px; height: 80px; border-radius: 50%;
                background: linear-gradient(135deg, #c9a44c 0%, #dbb96a 100%);
                display: flex; align-items: center; justify-content: center;
                box-shadow: 0 8px 24px rgba(201,164,76,0.3);
            ">
                <span style="font-size: 2rem; color: #080E1C;">📊</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Add decorative accent line
st.markdown(
    """
    <hr style="
        border: none; height: 2px;
        background: linear-gradient(90deg, transparent, #c9a44c 40%, #dbb96a 60%, transparent);
        margin: 1rem 0 2rem 0;
    ">
    """,
    unsafe_allow_html=True,
)

st.markdown("---")

# ── Model readiness check ────────────────────────────────────────────────────
if not PREPROCESSOR_PATH.exists() or not DEFAULT_MODEL.exists():
    st.warning(
        "Model artifacts are missing. Run `python src/train_model.py` first to create the preprocessor and model files."
    )

# ── Customer profile form ─────────────────────────────────────────────────────
with st.form(key="customer_form"):
    st.markdown(
        "<h3 style='margin-top:0; font-size:1.5rem;'>Customer Profile</h3>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='font-size:0.82rem; margin-bottom:1.25rem;'>Fill in the fields below and click <em>Predict</em> to score churn risk.</p>",
        unsafe_allow_html=True,
    )

    # Row 1 — identity
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        customer_id = st.text_input("Customer ID", value="7590-VHVEG")
    with c2:
        gender = st.selectbox("Gender", ["Male", "Female"])
    with c3:
        senior = st.selectbox("Senior Citizen", ["0", "1"])

    # Row 2 — household
    c4, c5 = st.columns(2)
    with c4:
        partner = st.selectbox("Partner", ["Yes", "No"])
    with c5:
        dependents = st.selectbox("Dependents", ["Yes", "No"])

    st.markdown("<p style='margin:1rem 0 0.1rem; font-size:0.7rem; letter-spacing:0.1em; text-transform:uppercase; color:#8A94AC;'>Tenure</p>", unsafe_allow_html=True)
    tenure = st.slider("", 0, 72, 18, label_visibility="collapsed")

    st.markdown("<hr style='border-color:rgba(201,164,76,0.12); margin:1rem 0;'>", unsafe_allow_html=True)
    st.markdown("<h4 style='font-size:1.1rem; margin:0 0 0.75rem;'>Services</h4>", unsafe_allow_html=True)

    # Row 3 — phone
    c6, c7 = st.columns(2)
    with c6:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    with c7:
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

    # Row 4 — internet + security
    c8, c9, c10 = st.columns(3)
    with c8:
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    with c9:
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    with c10:
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])

    # Row 5 — device / support / streaming
    c11, c12, c13, c14 = st.columns(4)
    with c11:
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    with c12:
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    with c13:
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    with c14:
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    st.markdown("<hr style='border-color:rgba(201,164,76,0.12); margin:1rem 0;'>", unsafe_allow_html=True)
    st.markdown("<h4 style='font-size:1.1rem; margin:0 0 0.75rem;'>Billing & Contract</h4>", unsafe_allow_html=True)

    # Row 6 — contract / billing
    c15, c16, c17 = st.columns(3)
    with c15:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    with c16:
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    with c17:
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )

    # Row 7 — charges
    c18, c19 = st.columns(2)
    with c18:
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=70.0, step=1.0)
    with c19:
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=float(tenure) * 70.0, step=1.0)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    predict_button = st.form_submit_button("⬡  Predict Churn Risk")

# ── Prediction output ────────────────────────────────────────────────────────
if predict_button:
    if PREPROCESSOR_PATH.exists() and DEFAULT_MODEL.exists():
        model = joblib.load(DEFAULT_MODEL)
        preprocessor = joblib.load(PREPROCESSOR_PATH)

        data = pd.DataFrame([
            {
                "customerID": customer_id,
                "gender": gender,
                "SeniorCitizen": int(senior),
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
        ])

        # Apply the same preprocessing as training data
        data = clean_total_charges(data)
        data = engineer_features(data)
        data = encode_binary(data)

        data_prepared = preprocessor.transform(data.drop(columns=["customerID"]))
        probability = model.predict_proba(data_prepared)[0, 1]
        churn_flag = int(probability >= 0.5)

        st.markdown("<div style='height:0.25rem'></div>", unsafe_allow_html=True)

        m1, m2 = st.columns(2)
        with m1:
            st.metric(label="Churn Probability", value=f"{probability:.2%}")
        with m2:
            st.metric(label="Predicted Churn", value="Yes" if churn_flag else "No")

        with st.expander("SHAP Explanation"):
            try:
                explainer = shap.Explainer(model, data_prepared)
                shap_values = explainer(data_prepared)
                force_plot = shap.plots.force(shap_values[0], matplotlib=False)
                components.html(force_plot.html(), height=420)
            except Exception:
                st.write("SHAP explanation is not available for this model. Please run the training pipeline and try again.")

        st.write("---")
        st.subheader("Business Takeaway")
        st.write(
            "Higher tenure, longer contracts, and online security features typically reduce churn risk. "
            "Customers on month-to-month contracts with electronic check payments are the highest-risk segment."
        )
    else:
        st.error("Model files are not present. Train the models first in `src/train_model.py`.")