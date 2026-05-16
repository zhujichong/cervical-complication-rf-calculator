
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "random_forest_model.joblib.gz"
CAL_MODEL_PATH = APP_DIR / "random_forest_isotonic_calibrated_model.joblib.gz"
META_PATH = APP_DIR / "model_metadata.json"

st.set_page_config(
    page_title="Random Forest Complication Risk Calculator",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    cal_model = joblib.load(CAL_MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, cal_model, meta

model, cal_model, meta = load_model()
FEATURES = meta["feature_columns"]

def yes_no(label, default="No", help_text=None):
    return 1 if st.selectbox(label, ["No", "Yes"], index=1 if default == "Yes" else 0, help=help_text) == "Yes" else 0

def number(label, value, min_value=None, max_value=None, step=0.1, help_text=None):
    return st.number_input(label, value=float(value), min_value=min_value, max_value=max_value, step=step, help=help_text)

def make_input_dataframe(values):
    row = {}
    for f in FEATURES:
        row[f] = values.get(f, np.nan)
    return pd.DataFrame([row], columns=FEATURES)

def risk_level(p):
    if p < 0.08:
        return "Low risk", "success"
    if p < 0.18:
        return "Moderate risk", "warning"
    return "High risk", "error"

# -----------------------------
# Header
# -----------------------------
st.title("Random Forest Prediction Model for Postoperative Complications")
st.caption(
    "Outcome: any postoperative complication after cervical spine surgery. "
    "This web calculator uses a Random Forest model trained on preoperative variables."
)

with st.expander("Model information", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training cohort", f"{meta['training_n']:,}", f"Events: {meta['training_events']}")
    c2.metric("Validation cohort", f"{meta['validation_n']:,}", f"Events: {meta['validation_events']}")
    c3.metric("Features", meta["feature_count"])
    c4.metric("Threshold", f"{meta['training_youden_threshold']:.3f}")
    st.write(
        f"Validation AUC of raw Random Forest: **{meta['validation_auc_raw_random_forest']:.3f}**; "
        f"Brier score: **{meta['validation_brier_raw_random_forest']:.3f}**."
    )
    st.write(
        f"Validation AUC after isotonic probability calibration: "
        f"**{meta['validation_auc_isotonic_calibrated_random_forest']:.3f}**; "
        f"Brier score: **{meta['validation_brier_isotonic_calibrated_random_forest']:.3f}**."
    )

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Display options")
prob_mode = st.sidebar.radio(
    "Probability output",
    ["Raw Random Forest probability", "Isotonic-calibrated Random Forest probability"],
    index=1
)
threshold = st.sidebar.slider(
    "Classification threshold",
    min_value=0.01,
    max_value=0.99,
    value=float(meta["training_youden_threshold"]),
    step=0.01
)
st.sidebar.info(
    "The threshold is initialized using the Youden index from the training set. "
    "Changing it affects classification only, not predicted probability."
)

# -----------------------------
# Input panels
# -----------------------------
values = {}

tab1, tab2, tab3, tab4 = st.tabs([
    "Basic & comorbidities",
    "Disease-related factors",
    "Laboratory indicators",
    "Batch prediction"
])

with tab1:
    st.subheader("Basic information and modifiable comorbidities")
    c1, c2, c3 = st.columns(3)
    with c1:
        values["Age"] = number("Age, years", 58, min_value=10.0, max_value=100.0, step=1.0)
        values["Gender"] = 1 if st.selectbox("Gender", ["Female", "Male"], index=1) == "Male" else 0
        values["BMI"] = number("BMI, kg/m²", 24.8, min_value=10.0, max_value=45.0, step=0.1)
    with c2:
        values["Smoking"] = yes_no("Smoking")
        values["Hypertension"] = yes_no("Hypertension", default="Yes")
        values["Diabetes_mellitus"] = yes_no("Diabetes mellitus")
    with c3:
        values["Coronary_heart_disease"] = yes_no("Coronary heart disease")
        values["Cerebrovascular_disease"] = yes_no("Cerebrovascular disease")
        values["Preoperative_VAS_score"] = number("Preoperative VAS score", 4, min_value=0.0, max_value=10.0, step=1.0)

with tab2:
    st.subheader("Disease-related and radiographic factors")
    c1, c2, c3 = st.columns(3)
    with c1:
        values["OPLL"] = yes_no("OPLL", default="Yes")
        values["OALL"] = yes_no("OALL")
        values["Cervical_instability"] = yes_no("Cervical instability")
    with c2:
        values["Osteoporosis"] = yes_no("Osteoporosis")
        values["History_of_cervical_spine_surgery"] = yes_no("Previous cervical spine surgery")
    with c3:
        values["Neural_function_grade"] = number("Neurological function grade", 2, min_value=0.0, max_value=10.0, step=1.0)

with tab3:
    st.subheader("Preoperative laboratory indicators")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        values["WBC"] = number("WBC, ×10⁹/L", 7.6, step=0.1)
        values["RBC"] = number("RBC, ×10¹²/L", 4.35, step=0.01)
        values["HCT"] = number("HCT", 0.39, step=0.01)
        values["PLT"] = number("PLT, ×10⁹/L", 220, step=1.0)
    with c2:
        values["hs_CRP"] = st.selectbox("hs-CRP category", [1, 2, 3], index=1, help="1: ≤0.8; 2: >0.8 and <10; 3: ≥10")
        values["ESR"] = number("ESR, mm/h", 16, step=1.0)
        values["ALB"] = number("ALB, g/L", 39.5, step=0.1)
    with c3:
        values["PAB"] = number("PAB, mg/L", 235, step=1.0)
        values["ChE"] = number("ChE, U/L", 6500, step=10.0)
        values["BUN"] = number("BUN, mmol/L", 5.2, step=0.1)
    with c4:
        values["Cr"] = number("Cr, μmol/L", 72, step=1.0)
        values["Cys_C"] = number("Cys-C, mg/L", 0.95, step=0.01)
        values["Ccr"] = number("Ccr, mL/min", 82, step=1.0)

# -----------------------------
# Prediction section
# -----------------------------
input_df = make_input_dataframe(values)

raw_prob = float(model.predict_proba(input_df)[0, 1])
cal_prob = float(cal_model.predict_proba(input_df)[0, 1])
display_prob = cal_prob if prob_mode.startswith("Isotonic") else raw_prob
pred_class = int(display_prob >= threshold)
level_text, level_type = risk_level(display_prob)

st.divider()
st.subheader("Individualized prediction result")

r1, r2, r3, r4 = st.columns([1.2, 1, 1, 1])
r1.metric("Predicted risk", f"{display_prob*100:.1f}%")
r2.metric("Raw RF probability", f"{raw_prob*100:.1f}%")
r3.metric("Calibrated RF probability", f"{cal_prob*100:.1f}%")
r4.metric("Classification", "Complication" if pred_class == 1 else "No complication")

if level_type == "success":
    st.success(f"Risk group: {level_text}")
elif level_type == "warning":
    st.warning(f"Risk group: {level_text}")
else:
    st.error(f"Risk group: {level_text}")

st.progress(min(display_prob, 1.0))

# Risk burden scores
core_score = int(values.get("Smoking", 0) + values.get("Hypertension", 0) + values.get("Diabetes_mellitus", 0))
renal_abnormal = int(
    values.get("Cr", 0) > 104 or
    values.get("BUN", 0) > 7.1 or
    values.get("Cys_C", 0) > 1.05 or
    values.get("Ccr", 999) < 60
)
inflammation_abnormal = int(
    values.get("WBC", 0) > 10 or
    values.get("hs_CRP", 0) == 3 or
    values.get("ESR", 0) > 20
)
extended_score = int(
    (values.get("BMI", 0) >= 24) +
    values.get("Smoking", 0) +
    values.get("Hypertension", 0) +
    values.get("Diabetes_mellitus", 0) +
    values.get("Coronary_heart_disease", 0) +
    (values.get("ALB", 999) < 35) +
    renal_abnormal +
    inflammation_abnormal
)

s1, s2, s3, s4 = st.columns(4)
s1.metric("Core risk burden score", f"{core_score}/3")
s2.metric("Extended risk burden score", f"{extended_score}/8")
s3.metric("Renal dysfunction signal", "Yes" if renal_abnormal else "No")
s4.metric("Inflammatory signal", "Yes" if inflammation_abnormal else "No")

with st.expander("Input data used by the Random Forest model", expanded=False):
    st.dataframe(input_df, use_container_width=True)

with tab4:
    st.subheader("Batch prediction")
    st.write("Upload a CSV file with the same feature names as the model input. A sample file is included in the project folder.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in FEATURES if c not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            batch_x = batch_df[FEATURES].copy()
            batch_raw = model.predict_proba(batch_x)[:, 1]
            batch_cal = cal_model.predict_proba(batch_x)[:, 1]
            batch_out = batch_df.copy()
            batch_out["Random_Forest_probability"] = batch_raw
            batch_out["Random_Forest_isotonic_calibrated_probability"] = batch_cal
            batch_out["Predicted_class"] = (batch_cal >= threshold).astype(int)
            st.dataframe(batch_out, use_container_width=True)
            st.download_button(
                label="Download prediction results",
                data=batch_out.to_csv(index=False).encode("utf-8-sig"),
                file_name="random_forest_batch_predictions.csv",
                mime="text/csv"
            )

st.divider()
st.caption(
    "Research-use web calculator. The model should be clinically deployed only after locking the preprocessing pipeline, "
    "model version, calibration strategy, validation results, and institutional approval."
)
