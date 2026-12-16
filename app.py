# ============================================================
# HEART RISK AI - PROOF OF CONCEPT
# XGBoost + SHAP + RAG + LLM
# ============================================================

import json
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import shap

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Heart Risk AI POC",
    page_icon="❤️",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"

DATA_PATH = ROOT / "heart_attack_prediction_dataset.csv"
SMARTWATCH_DATA_PATH = ROOT / "smartwatch_data" / "galaxy_watch4_daywise_simple_1year.csv"


# ============================================================
# LOAD MODEL, PREPROCESSOR, RAG AND METRICS
# ============================================================

@st.cache_resource
def load_assets():

    # Preprocessor
    pre = joblib.load(
        ART / "preprocessor.joblib"
    )

    # XGBoost model
    from xgboost import XGBClassifier

    model = XGBClassifier()

    model.load_model(
        str(ART / "xgboost_model.json")
    )

    # RAG index
    rag = joblib.load(
        ART / "rag_index.joblib"
    )

    # Model metrics
    with open(
        ART / "metrics.json",
        "r"
    ) as f:

        metrics = json.load(f)

    return pre, model, rag, metrics


# Load everything
pre, model, rag, metrics = load_assets()


# ============================================================
# RAG RETRIEVAL
# ============================================================

def retrieve_evidence(query, k=3):

    """
    Retrieve the top-k most relevant documents
    from the existing RAG knowledge base.
    """

    qv = rag["vectorizer"].transform(
        [query]
    )

    scores = cosine_similarity(
        qv,
        rag["matrix"]
    ).ravel()

    idx = np.argsort(scores)[::-1][:k]

    return [
        (
            rag["documents"][i],
            float(scores[i])
        )
        for i in idx
    ]


# ============================================================
# PATIENT DATA PROCESSING
# ============================================================

def make_patient_df(values):

    """
    Convert simulator input into the same
    feature structure expected by the trained model.
    """

    values = values.copy()

    # --------------------------------------------------------
    # Blood Pressure
    # --------------------------------------------------------

    systolic, diastolic = map(
        int,
        values["Blood Pressure"].split("/")
    )

    values["Systolic_BP"] = systolic

    values["Diastolic_BP"] = diastolic

    values["Pulse_Pressure"] = (
        systolic - diastolic
    )

    # --------------------------------------------------------
    # Derived lifestyle features
    # --------------------------------------------------------

    values["Exercise_per_Sedentary_Hour"] = (

        values["Exercise Hours Per Week"]

        /

        (
            values["Sedentary Hours Per Day"] * 7
            + 1e-6
        )
    )

    values["Activity_Sleep_Ratio"] = (

        values["Physical Activity Days Per Week"]

        /

        (
            values["Sleep Hours Per Day"]
            + 1e-6
        )
    )

    # Blood Pressure itself is not used after
    # extracting systolic/diastolic values

    values.pop(
        "Blood Pressure",
        None
    )

    return pd.DataFrame(
        [values]
    )


# ============================================================
# CLEAN SHAP FEATURE NAMES
# ============================================================

def clean_feature_name(name):

    name = str(name)

    # Remove preprocessing prefixes
    name = name.replace(
        "categorical__",
        ""
    )

    name = name.replace(
        "remainder__",
        ""
    )

    # --------------------------------------------------------
    # Direct replacements
    # --------------------------------------------------------

    replacements = {

        "Age":
            "Age",

        "Cholesterol":
            "Cholesterol",

        "Heart Rate":
            "Heart Rate",

        "Diabetes":
            "Diabetes",

        "Family History":
            "Family History",

        "Smoking":
            "Smoking",

        "Obesity":
            "Obesity",

        "Alcohol Consumption":
            "Alcohol Consumption",

        "Exercise Hours Per Week":
            "Exercise Hours / Week",

        "Diet":
            "Diet",

        "Previous Heart Problems":
            "Previous Heart Problems",

        "Medication Use":
            "Medication Use",

        "Stress Level":
            "Stress Level",

        "Sedentary Hours Per Day":
            "Sedentary Hours / Day",

        "Income":
            "Income",

        "BMI":
            "BMI",

        "Triglycerides":
            "Triglycerides",

        "Physical Activity Days Per Week":
            "Physical Activity Days / Week",

        "Sleep Hours Per Day":
            "Sleep Hours / Day",

        "Country":
            "Country",

        "Continent":
            "Continent",

        "Hemisphere":
            "Hemisphere",

        "Systolic_BP":
            "Systolic Blood Pressure",

        "Diastolic_BP":
            "Diastolic Blood Pressure",

        "Pulse_Pressure":
            "Pulse Pressure",

        "Exercise_per_Sedentary_Hour":
            "Exercise-to-Sedentary Ratio",

        "Activity_Sleep_Ratio":
            "Activity-to-Sleep Ratio"
    }


    # --------------------------------------------------------
    # Handle one-hot encoded features
    # --------------------------------------------------------

    for original, readable in replacements.items():

        if name.startswith(
            original + "_"
        ):

            category = name[
                len(original) + 1:
            ]

            return (
                f"{readable}: {category}"
            )

        if name == original:

            return readable


    return name


# ============================================================
# RAG DOCUMENT FORMATTER
# ============================================================

def format_evidence_for_llm(evidence):

    """
    Convert RAG results into plain text,
    regardless of whether the stored document
    is a dictionary or a string.
    """

    lines = []

    for document, score in evidence:

        if isinstance(
            document,
            dict
        ):

            topic = document.get(
                "topic",
                "Medical Evidence"
            )

            text = document.get(
                "text",
                ""
            )

            lines.append(
                f"- {topic} "
                f"(relevance {score:.3f}): "
                f"{text}"
            )

        else:

            lines.append(
                f"- Medical Evidence "
                f"(relevance {score:.3f}): "
                f"{str(document)}"
            )

    return "\n".join(lines)


# ============================================================
# LLM EXPLANATION
# ============================================================

def llm_explanation(
    risk_pct,
    risk_category,
    shap_items,
    evidence
):

    """
    Generate a patient-specific explanation.

    Gemini is optional.

    If GEMINI_API_KEY is unavailable,
    a deterministic explanation is generated.
    """

    api_key = os.getenv(
        "GEMINI_API_KEY"
    )


    # ========================================================
    # GEMINI
    # ========================================================

    if api_key:

        try:

            from google import genai

            client = genai.Client(
                api_key=api_key
            )


            # ------------------------------------------------
            # SHAP information
            # ------------------------------------------------

            factors = "\n".join(

                [
                    f"- {name}: "
                    f"{value:+.3f}"
                    for name, value
                    in shap_items
                ]
            )


            # ------------------------------------------------
            # RAG information
            # ------------------------------------------------

            evidence_text = (
                format_evidence_for_llm(
                    evidence
                )
            )


            # ------------------------------------------------
            # Prompt
            # ------------------------------------------------

            prompt = f"""

You are an AI explanation assistant
for a clinical decision-support proof of concept.

You must NOT:
- diagnose the patient
- prescribe treatment
- claim certainty
- invent medical evidence
- say that the ML prediction is a diagnosis

Explain the model output clearly and cautiously.

Model:
XGBoost

Risk score:
{risk_pct:.1f}%

Risk category:
{risk_category}

Top SHAP factors:
{factors}

Retrieved medical evidence:
{evidence_text}

Explain the result using exactly these sections:

### Risk Summary

Explain what the model score means.

### Main Contributing Factors

Explain the strongest positive and negative SHAP contributors.

Make it clear that SHAP describes the model's behaviour,
not medical causality.

### Relevant Evidence

Summarize how the retrieved evidence relates
to the important factors.

Do not invent information that is not present
in the retrieved evidence.

### Safety Note

State that this is a proof-of-concept model
and not a medical diagnosis.
Mention that a real recurrence prediction system
would require longitudinal patient data,
clinical validation, and appropriate medical oversight.

Keep the explanation concise and understandable.
"""


            response = client.models.generate_content(

                model="gemini-2.5-flash",

                contents=prompt
            )


            return response.text


        except Exception as e:

            st.warning(
                "Gemini could not be reached. "
                "The deterministic explanation "
                "was used instead."
            )


    # ========================================================
    # DETERMINISTIC FALLBACK
    # ========================================================

    positive = [

        (name, value)

        for name, value
        in shap_items

        if value > 0
    ]


    negative = [

        (name, value)

        for name, value
        in shap_items

        if value < 0
    ]


    positive_text = ", ".join(

        [
            f"{name} "
            f"(+{value:.3f})"

            for name, value
            in positive[:3]
        ]
    )


    negative_text = ", ".join(

        [
            f"{name} "
            f"({value:.3f})"

            for name, value
            in negative[:3]
        ]
    )


    # --------------------------------------------------------
    # Evidence topics
    # --------------------------------------------------------

    evidence_topics = []


    for document, score in evidence[:3]:

        if isinstance(
            document,
            dict
        ):

            evidence_topics.append(
                document.get(
                    "topic",
                    "Medical evidence"
                )
            )

        else:

            evidence_topics.append(
                "Medical evidence"
            )


    evidence_text = ", ".join(
        evidence_topics
    )


    return f"""
### Risk Summary

The XGBoost model estimates a
**{risk_pct:.1f}% probability** for the
dataset's `Heart Attack Risk = 1` class.

The current model classification is
**{risk_category}**.

This is a machine-learning model output
and is **not a medical diagnosis**.


### Main Contributing Factors

Features that pushed the model prediction
toward higher risk include:

**{positive_text or "No major positive contributors identified."}**


Features that pushed the model prediction
toward lower risk include:

**{negative_text or "No major negative contributors identified."}**

SHAP describes how the model used these
features for this individual prediction.
It does not establish medical causality.


### Relevant Evidence

The RAG system retrieved evidence related to:

**{evidence_text or "the patient's strongest model factors"}**

The retrieved evidence is provided to ground
the explanation in the knowledge base.


### Safety Note

This application is a proof-of-concept using
the supplied Kaggle-style dataset.

It should not be used for real clinical decisions.

A true heart-attack recurrence system would require
longitudinal patient/event data, clinical validation,
carefully defined prediction horizons, and appropriate
medical oversight.
"""


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Model Information")

    st.write(
        "### Primary Model"
    )

    st.write(
        "**XGBoost**"
    )

    st.write(
        "### Explainability"
    )

    st.write(
        "**SHAP**"
    )

    st.write(
        "### Evidence"
    )

    st.write(
        "**RAG Knowledge Base**"
    )

    st.write(
        "### Generative AI"
    )

    st.write(
        "**Gemini LLM**"
    )

    st.divider()

    st.write(
        f"Test ROC-AUC: "
        f"**{metrics['roc_auc']:.3f}**"
    )

    st.write(
        f"Test Accuracy: "
        f"**{metrics['accuracy']:.3f}**"
    )

    st.divider()

    st.warning(
        "Demo only — not a medical diagnostic tool."
    )


# ============================================================
# TITLE
# ============================================================

st.title(
    "❤️ Heart Risk AI"
)

st.subheader(
    "Patient Risk Assessment & Explainable AI Simulator"
)

st.caption(
    "XGBoost + SHAP + RAG + LLM"
)

st.write(
    """
    This proof-of-concept demonstrates how patient information
    can be processed by a machine-learning model, explained
    using SHAP, grounded using retrieved medical evidence,
    and communicated through an AI-generated explanation.
    """
)


# ============================================================
# LOAD DATASET
# ============================================================

if DATA_PATH.exists():

    try:

        dataset = pd.read_csv(
            DATA_PATH
        )

        if "Country" in dataset.columns:

            country_options = sorted(
                dataset[
                    "Country"
                ]
                .dropna()
                .unique()
                .tolist()
            )

        else:

            country_options = [
                "India"
            ]

    except Exception:

        country_options = [
            "India"
        ]

else:

    country_options = [
        "India"
    ]


# ============================================================
# SMARTWATCH DATA INTEGRATION
# ============================================================

st.divider()
st.header("⌚ Samsung Galaxy Watch 4 — Daily Data")
st.caption(
    "Load a day from your exported watch data. Compatible measurements are "
    "shown below; only daily average heart rate is mapped to an existing model input."
)

if SMARTWATCH_DATA_PATH.exists():
    try:
        smartwatch_df = pd.read_csv(SMARTWATCH_DATA_PATH)
        if "local_date" not in smartwatch_df.columns:
            st.error("The smartwatch CSV must contain a 'local_date' column.")
        else:
            smartwatch_df["local_date"] = pd.to_datetime(
                smartwatch_df["local_date"], errors="coerce"
            )
            smartwatch_df = smartwatch_df.dropna(subset=["local_date"])
            smartwatch_df = smartwatch_df.sort_values("local_date")

            if smartwatch_df.empty:
                st.warning("No valid dates were found in the smartwatch CSV.")
            else:
                date_options = smartwatch_df["local_date"].dt.strftime("%Y-%m-%d").tolist()
                selected_watch_date = st.selectbox(
                    "Select a date from your watch export",
                    date_options,
                    index=len(date_options) - 1,
                    key="watch_selected_date"
                )
                selected_watch_row = smartwatch_df.loc[
                    smartwatch_df["local_date"].dt.strftime("%Y-%m-%d") == selected_watch_date
                ].iloc[0]

                watch_col1, watch_col2, watch_col3, watch_col4 = st.columns(4)

                def watch_metric_value(column, suffix="", decimals=1):
                    value = selected_watch_row.get(column, np.nan)
                    if pd.isna(value):
                        return "No data"
                    if decimals == 0:
                        return f"{int(round(float(value))):,}{suffix}"
                    return f"{float(value):.{decimals}f}{suffix}"

                with watch_col1:
                    st.metric("Average heart rate", watch_metric_value("heart_rate_mean_bpm", " bpm"))
                with watch_col2:
                    st.metric("Steps", watch_metric_value("steps_total", "", 0))
                with watch_col3:
                    st.metric("Exercise duration", watch_metric_value("exercise_duration_hours", " hrs", 2))
                with watch_col4:
                    sleep_minutes = selected_watch_row.get("sleep_window_minutes", np.nan)
                    sleep_display = "No data" if pd.isna(sleep_minutes) else f"{float(sleep_minutes) / 60:.2f} hrs"
                    st.metric("Sleep window", sleep_display)

                has_hr = bool(selected_watch_row.get("has_heart_rate_data", False))
                if has_hr:
                    hr_value = selected_watch_row.get("heart_rate_mean_bpm", np.nan)
                    if pd.notna(hr_value):
                        st.write(f"**Heart-rate records for this date:** {int(selected_watch_row.get('heart_rate_record_count', 0) or 0)}")
                        if st.button("Use this day's average heart rate in the patient form", key="apply_watch_heart_rate"):
                            rounded_hr = int(round(float(hr_value)))
                            if 40 <= rounded_hr <= 110:
                                st.session_state["heart_rate"] = rounded_hr
                                st.success(f"Heart Rate input set to {rounded_hr} bpm. Review it in Patient Information below.")
                            else:
                                st.warning(
                                    f"The recorded average ({rounded_hr} bpm) is outside the existing model input range (40–110 bpm), so it was not copied."
                                )
                    else:
                        st.info("This date is marked as having heart-rate data, but its average is unavailable.")
                else:
                    st.info("No heart-rate measurement is available for this date, so no model input can be prefilled.")

                with st.expander("View all available smartwatch measurements for this date"):
                    display_columns = [
                        ("heart_rate_min_observed_bpm", "Minimum observed heart rate (bpm)"),
                        ("heart_rate_max_observed_bpm", "Maximum observed heart rate (bpm)"),
                        ("exercise_session_count", "Exercise sessions"),
                        ("movement_activity_level_mean", "Mean movement activity level"),
                        ("hrv_sdnn_mean_ms", "HRV SDNN mean (ms)"),
                        ("hrv_rmssd_mean_ms", "HRV RMSSD mean (ms)"),
                        ("spo2_mean_pct", "SpO2 mean (%)"),
                        ("respiratory_rate_mean_bpm", "Respiratory rate mean (breaths/min)"),
                    ]
                    rows = []
                    for column, label in display_columns:
                        value = selected_watch_row.get(column, np.nan)
                        rows.append({"Measurement": label, "Value": "No data" if pd.isna(value) else round(float(value), 2)})
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                st.info(
                    "Mapping note: daily average heart rate can populate the model's Heart Rate field. "
                    "Daily exercise duration is not converted into weekly exercise hours; steps, movement, "
                    "HRV, SpO2 and respiratory rate are displayed for reference because they are not "
                    "features in this trained model. Missing watch measurements are left missing."
                )
    except Exception as e:
        st.error("The smartwatch CSV could not be loaded. Check that it is a valid day-wise export.")
        st.exception(e)
else:
    st.warning(
        "Smartwatch CSV not found. Place 'galaxy_watch4_daywise_simple_1year.csv' "
        "inside the project's 'smartwatch_data' folder."
    )


# ============================================================
# PATIENT INFORMATION
# ============================================================

st.divider()

st.header(
    "👤 Patient Information"
)

st.caption(
    "Enter the patient's values below. "
    "Numeric continuous variables are typed manually; "
    "integer-valued variables use sliders."
)


# ============================================================
# THREE-COLUMN INPUT LAYOUT
# ============================================================
col1, col2, col3 = st.columns(3)


# ============================================================
# COLUMN 1 — BASIC / CLINICAL
# ============================================================
with col1:
    st.subheader("Basic & Clinical")

    # Integer → Slider
    # Dataset range: 18–90
    age = st.slider(
        "Age",
        min_value=18,
        max_value=90,
        value=55,
        step=1
    )

    # Categorical → Selectbox
    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

    # Measured numeric value → Typed input
    # Dataset range: 120–400
    cholesterol = st.number_input(
        "Cholesterol",
        min_value=120,
        max_value=400,
        value=220,
        step=1,
        format="%d"
    )

    # Integer → Slider
    # Dataset range: 40–110
    heart_rate = st.slider(
        "Heart Rate",
        min_value=40,
        max_value=110,
        value=75,
        step=1,
        key="heart_rate"
    )

    # Blood pressure values are typed manually.
    # Dataset ranges: systolic 90–180, diastolic 60–110
    systolic_bp = st.number_input(
        "Systolic Blood Pressure",
        min_value=90,
        max_value=180,
        value=120,
        step=1,
        format="%d"
    )

    diastolic_bp = st.number_input(
        "Diastolic Blood Pressure",
        min_value=60,
        max_value=110,
        value=80,
        step=1,
        format="%d"
    )

    # Measured numeric value → Typed input
    # Dataset range: approximately 18–40
    bmi = st.number_input(
        "BMI",
        min_value=18.0,
        max_value=40.0,
        value=25.0,
        step=0.1,
        format="%.1f"
    )


# ============================================================
# COLUMN 2 — MEDICAL / LIFESTYLE
# ============================================================
with col2:
    st.subheader("Medical & Lifestyle")

    # Binary → Yes / No
    diabetes = st.selectbox(
        "Diabetes",
        ["No", "Yes"]
    )

    family_history = st.selectbox(
        "Family History",
        ["No", "Yes"]
    )

    smoking = st.selectbox(
        "Smoking",
        ["No", "Yes"]
    )

    obesity = st.selectbox(
        "Obesity",
        ["No", "Yes"]
    )

    alcohol = st.selectbox(
        "Alcohol Consumption",
        ["No", "Yes"]
    )

    previous_heart_problems = st.selectbox(
        "Previous Heart Problems",
        ["No", "Yes"]
    )

    medication_use = st.selectbox(
        "Medication Use",
        ["No", "Yes"]
    )

    # Categorical → Selectbox
    diet = st.selectbox(
        "Diet",
        ["Average", "Unhealthy", "Healthy"]
    )


# ============================================================
# COLUMN 3 — LIFESTYLE / OTHER
# ============================================================
with col3:
    st.subheader("Lifestyle & Other")

    # Measured numeric value → Typed input
    # Dataset range: approximately 0–20 hours/week
    exercise_hours = st.number_input(
        "Exercise Hours Per Week",
        min_value=0.0,
        max_value=20.0,
        value=3.0,
        step=0.1,
        format="%.1f"
    )

    # Measured numeric value → Typed input
    # Dataset range: approximately 0–12 hours/day
    sedentary_hours = st.number_input(
        "Sedentary Hours Per Day",
        min_value=0.0,
        max_value=12.0,
        value=7.0,
        step=0.1,
        format="%.1f"
    )

    # Numeric income → Typed input
    # Dataset range: 20,062–299,954
    income = st.number_input(
        "Income",
        min_value=20062,
        max_value=299954,
        value=150000,
        step=1000,
        format="%d"
    )

    # Measured numeric value → Typed input
    # Dataset range: 30–800
    triglycerides = st.number_input(
        "Triglycerides",
        min_value=30,
        max_value=800,
        value=150,
        step=1,
        format="%d"
    )

    # Integer / ordinal → Slider
    # Dataset range: 1–10
    stress_level = st.slider(
        "Stress Level",
        min_value=1,
        max_value=10,
        value=5,
        step=1
    )

    # Integer → Slider
    # Dataset range: 0–7 days/week
    physical_activity_days = st.slider(
        "Physical Activity Days Per Week",
        min_value=0,
        max_value=7,
        value=3,
        step=1
    )

    # Integer → Slider
    # Dataset range: 4–10 hours/day
    sleep_hours = st.slider(
        "Sleep Hours Per Day",
        min_value=4,
        max_value=10,
        value=7,
        step=1
    )


# ============================================================
# LOCATION
# ============================================================
st.divider()
st.subheader("🌍 Location")

loc1, loc2, loc3 = st.columns(3)

with loc1:
    country = st.selectbox(
        "Country",
        country_options
    )

with loc2:
    continent = st.selectbox(
        "Continent",
        [
            "Africa",
            "Asia",
            "Australia",
            "Europe",
            "North America",
            "South America"
        ]
    )

with loc3:
    hemisphere = st.selectbox(
        "Hemisphere",
        [
            "Northern Hemisphere",
            "Southern Hemisphere"
        ]
    )


# ============================================================
# RUN BUTTON
# ============================================================

st.divider()

run_prediction = st.button(

    "🚀 Run Complete Patient Assessment",

    type="primary",

    use_container_width=True
)


# ============================================================
# RUN THE COMPLETE PIPELINE
# ============================================================

if run_prediction:


    # ========================================================
    # STEP 1 — ENCODE CATEGORICAL VALUES
    # ========================================================

    diabetes_value = (
        1
        if diabetes == "Yes"
        else 0
    )

    family_history_value = (
        1
        if family_history == "Yes"
        else 0
    )

    smoking_value = (
        1
        if smoking == "Yes"
        else 0
    )

    obesity_value = (
        1
        if obesity == "Yes"
        else 0
    )

    alcohol_value = (
        1
        if alcohol == "Yes"
        else 0
    )

    previous_heart_value = (
        1
        if previous_heart_problems == "Yes"
        else 0
    )

    medication_value = (
        1
        if medication_use == "Yes"
        else 0
    )


    # ========================================================
    # STEP 2 — RECREATE BLOOD PRESSURE STRING
    # ========================================================

    blood_pressure = (

        f"{int(systolic_bp)}"
        f"/"
        f"{int(diastolic_bp)}"
    )


    # ========================================================
    # STEP 3 — CREATE PATIENT RECORD
    # ========================================================

    patient = {

        "Age":
            age,

        "Sex":
            sex,

        "Cholesterol":
            cholesterol,

        "Blood Pressure":
            blood_pressure,

        "Heart Rate":
            heart_rate,


        "Diabetes":
            diabetes_value,

        "Family History":
            family_history_value,

        "Smoking":
            smoking_value,

        "Obesity":
            obesity_value,

        "Alcohol Consumption":
            alcohol_value,


        "Exercise Hours Per Week":
            exercise_hours,

        "Diet":
            diet,


        "Previous Heart Problems":
            previous_heart_value,

        "Medication Use":
            medication_value,


        "Stress Level":
            stress_level,

        "Sedentary Hours Per Day":
            sedentary_hours,

        "Income":
            income,

        "BMI":
            bmi,

        "Triglycerides":
            triglycerides,


        "Physical Activity Days Per Week":
            physical_activity_days,

        "Sleep Hours Per Day":
            sleep_hours,


        "Country":
            country,

        "Continent":
            continent,

        "Hemisphere":
            hemisphere
    }


    # ========================================================
    # STEP 4 — DATA PROCESSING
    # ========================================================

    try:

        raw_patient = make_patient_df(
            patient
        )

        patient_processed = pre.transform(
            raw_patient
        )

    except Exception as e:

        st.error(
            "The patient data could not be "
            "processed by the saved preprocessor."
        )

        st.exception(e)

        st.stop()


    # ========================================================
    # STEP 5 — XGBOOST PREDICTION
    # ========================================================

    try:

        risk_probability = float(

            model.predict_proba(

                patient_processed

            )[0, 1]
        )

    except Exception as e:

        st.error(
            "The XGBoost model could not "
            "generate a prediction."
        )

        st.exception(e)

        st.stop()


    risk_percentage = (
        risk_probability * 100
    )


    # ========================================================
    # STEP 6 — RISK CATEGORY
    # ========================================================

    if risk_percentage < 30:

        risk_category = "LOW"

        risk_icon = "🟢"


    elif risk_percentage < 60:

        risk_category = "MODERATE"

        risk_icon = "🟡"


    else:

        risk_category = "HIGH"

        risk_icon = "🔴"


    # ========================================================
    # DASHBOARD — RISK ASSESSMENT
    # ========================================================

    st.divider()

    st.header(
        "📊 Risk Assessment"
    )


    risk_col1, risk_col2, risk_col3 = (
        st.columns(3)
    )


    with risk_col1:

        st.metric(

            "XGBoost Risk Score",

            f"{risk_percentage:.1f}%"
        )


    with risk_col2:

        st.metric(

            "Risk Category",

            f"{risk_icon} {risk_category}"
        )


    with risk_col3:

        st.metric(

            "Prediction Model",

            "XGBoost"
        )


    st.progress(
        min(
            max(
                risk_probability,
                0.0
            ),
            1.0
        )
    )


    st.info(
        "This is a proof-of-concept model output "
        "and is not a medical diagnosis."
    )


    # ========================================================
    # PATIENT INPUT SUMMARY
    # ========================================================

    with st.expander(
        "👤 View Patient Input Summary"
    ):

        summary_col1, summary_col2 = (
            st.columns(2)
        )


        with summary_col1:

            st.write(
                f"**Age:** {age}"
            )

            st.write(
                f"**Sex:** {sex}"
            )

            st.write(
                f"**Cholesterol:** {cholesterol}"
            )

            st.write(
                f"**Blood Pressure:** "
                f"{blood_pressure}"
            )

            st.write(
                f"**BMI:** {bmi}"
            )

            st.write(
                f"**Heart Rate:** {heart_rate}"
            )


        with summary_col2:

            st.write(
                f"**Smoking:** {smoking}"
            )

            st.write(
                f"**Diabetes:** {diabetes}"
            )

            st.write(
                f"**Previous Heart Problems:** "
                f"{previous_heart_problems}"
            )

            st.write(
                f"**Exercise Hours / Week:** "
                f"{exercise_hours}"
            )

            st.write(
                f"**Stress Level:** "
                f"{stress_level}"
            )

            st.write(
                f"**Diet:** {diet}"
            )


    # ========================================================
    # STEP 7 — SHAP
    # ========================================================

    st.divider()

    st.header(
        "🔎 Why did the model make this prediction?"
    )

    st.write(
        "SHAP explains how individual patient "
        "features influenced this XGBoost prediction."
    )


    # --------------------------------------------------------
    # Create SHAP explainer
    # --------------------------------------------------------

    try:

        explainer = shap.TreeExplainer(
            model
        )

        shap_values = explainer.shap_values(
            patient_processed
        )

    except Exception as e:

        st.error(
            "SHAP could not calculate "
            "the explanation."
        )

        st.exception(e)

        st.stop()


    # --------------------------------------------------------
    # Handle different SHAP output formats
    # --------------------------------------------------------

    if isinstance(
        shap_values,
        list
    ):

        shap_values = shap_values[-1]


    shap_values = np.asarray(
        shap_values
    )


    # Remove unnecessary dimensions

    shap_values = np.squeeze(
        shap_values
    )


    # Make sure we have one value per feature

    if shap_values.ndim > 1:

        shap_values = shap_values[0]


    # --------------------------------------------------------
    # Feature names
    # --------------------------------------------------------

    try:

        feature_names = (
            pre.get_feature_names_out()
        )

    except Exception:

        feature_names = [
            f"Feature {i + 1}"

            for i in range(
                len(shap_values)
            )
        ]


    # --------------------------------------------------------
    # Check dimensions
    # --------------------------------------------------------

    if len(feature_names) != len(
        shap_values
    ):

        st.error(
            "The number of SHAP values does not "
            "match the number of processed features."
        )

        st.write(
            f"SHAP values: "
            f"{len(shap_values)}"
        )

        st.write(
            f"Feature names: "
            f"{len(feature_names)}"
        )

        st.stop()


    # --------------------------------------------------------
    # Clean names
    # --------------------------------------------------------

    clean_names = [

        clean_feature_name(
            name
        )

        for name in feature_names
    ]


    # --------------------------------------------------------
    # SHAP dataframe
    # --------------------------------------------------------

    shap_df = pd.DataFrame({

        "Feature":
            clean_names,

        "SHAP Value":
            shap_values.astype(float)
    })


    # --------------------------------------------------------
    # Sort by absolute contribution
    # --------------------------------------------------------

    shap_df["Absolute SHAP"] = (

        shap_df[
            "SHAP Value"
        ].abs()
    )


    shap_df = shap_df.sort_values(

        "Absolute SHAP",

        ascending=False
    )


    # --------------------------------------------------------
    # Top 10
    # --------------------------------------------------------

    top_shap = (
        shap_df
        .head(10)
        .copy()
    )


    # ========================================================
    # SHAP BAR CHART
    # ========================================================

    st.subheader(
        "🔎 Top Factors Influencing This Prediction"
    )

    st.caption(
        "Positive values push the prediction "
        "toward higher risk; negative values "
        "push it toward lower risk."
    )


    chart_df = (

        top_shap
        .set_index("Feature")
        [["SHAP Value"]]
    )


    st.bar_chart(

        chart_df,

        horizontal=True
    )


    # ========================================================
    # SHAP TABLE
    # ========================================================

    st.subheader(
        "Feature Contributions"
    )


    display_df = top_shap[
        [
            "Feature",
            "SHAP Value"
        ]
    ].copy()


    display_df["Direction"] = (

        display_df[
            "SHAP Value"
        ].apply(

            lambda x:

                "↑ Increased predicted risk"

                if x > 0

                else

                "↓ Decreased predicted risk"
        )
    )


    display_df["SHAP Value"] = (

        display_df[
            "SHAP Value"
        ].round(4)
    )


    st.dataframe(

        display_df,

        use_container_width=True,

        hide_index=True
    )


    # ========================================================
    # POSITIVE / NEGATIVE SHAP FACTORS
    # ========================================================

    positive_features = (

        top_shap[
            top_shap[
                "SHAP Value"
            ] > 0
        ]
        .head(3)
    )


    negative_features = (

        top_shap[
            top_shap[
                "SHAP Value"
            ] < 0
        ]
        .head(3)
    )


    st.subheader(
        "🧠 What is driving this prediction?"
    )


    col_pos, col_neg = (
        st.columns(2)
    )


    with col_pos:

        st.markdown(
            "### 🔴 Increasing predicted risk"
        )


        if len(
            positive_features
        ) > 0:

            for _, row in (
                positive_features.iterrows()
            ):

                st.write(

                    f"**{row['Feature']}**  "
                    f"(SHAP: "
                    f"+{row['SHAP Value']:.3f})"
                )

        else:

            st.write(
                "No major positive contributors "
                "were identified."
            )


    with col_neg:

        st.markdown(
            "### 🟢 Decreasing predicted risk"
        )


        if len(
            negative_features
        ) > 0:

            for _, row in (
                negative_features.iterrows()
            ):

                st.write(

                    f"**{row['Feature']}**  "
                    f"(SHAP: "
                    f"{row['SHAP Value']:.3f})"
                )

        else:

            st.write(
                "No major negative contributors "
                "were identified."
            )


    with st.expander(
        "ℹ️ How to interpret SHAP"
    ):

        st.write(
            """
            SHAP values describe how individual
            features influenced the model's prediction
            for this particular patient.

            **Positive SHAP value**

            The feature pushed the model toward
            a higher predicted risk.

            **Negative SHAP value**

            The feature pushed the model toward
            a lower predicted risk.

            A SHAP value does NOT mean that the
            feature medically causes or prevents
            a heart attack. It explains the behaviour
            of the machine-learning model.
            """
        )


    # ========================================================
    # STEP 8 — RAG
    # ========================================================

    st.divider()

    st.header(
        "📚 Evidence from Medical Knowledge Base"
    )

    st.write(
        "The strongest SHAP contributors are used "
        "to retrieve relevant information from "
        "the RAG knowledge base."
    )


    # --------------------------------------------------------
    # Create RAG query
    # --------------------------------------------------------

    rag_factors = (

        top_shap
        .head(5)
        ["Feature"]
        .tolist()
    )


    rag_query = (

        "cardiovascular heart attack risk "
        "patient risk factors "

        + ", ".join(
            rag_factors
        )
    )


    st.caption(
        f"RAG query: {rag_query}"
    )


    # --------------------------------------------------------
    # Retrieve evidence
    # --------------------------------------------------------

    try:

        evidence = retrieve_evidence(

            rag_query,

            k=3
        )

    except Exception as e:

        evidence = []

        st.warning(
            "RAG retrieval could not "
            "be completed."
        )

        st.exception(e)


    # --------------------------------------------------------
    # Display evidence
    # --------------------------------------------------------

    if evidence:

        for i, (
            document,
            score
        ) in enumerate(

            evidence,

            start=1
        ):

            if isinstance(
                document,
                dict
            ):

                topic = document.get(

                    "topic",

                    "Medical Evidence"
                )

                text = document.get(

                    "text",

                    ""
                )

            else:

                topic = (
                    "Medical Evidence"
                )

                text = str(
                    document
                )


            with st.expander(

                f"Evidence {i} — "
                f"{topic} — "
                f"Relevance: {score:.3f}"
            ):

                st.markdown(
                    f"**Topic:** {topic}"
                )

                st.write(
                    text
                )


    else:

        st.info(
            "No relevant evidence was retrieved "
            "from the knowledge base."
        )


    # ========================================================
    # STEP 9 — LLM
    # ========================================================

    st.divider()

    st.header(
        "🤖 AI-Generated Explanation"
    )

    st.caption(
        "The LLM does not make the prediction. "
        "It explains the XGBoost result using "
        "SHAP findings and retrieved evidence."
    )


    # --------------------------------------------------------
    # Prepare SHAP information
    # --------------------------------------------------------

    shap_items = [

        (
            row["Feature"],

            float(
                row["SHAP Value"]
            )
        )

        for _, row
        in top_shap
        .head(5)
        .iterrows()
    ]


    # --------------------------------------------------------
    # Generate explanation
    # --------------------------------------------------------

    explanation = llm_explanation(

        risk_percentage,

        risk_category,

        shap_items,

        evidence
    )


    st.markdown(
        explanation
    )


    # ========================================================
    # COMPLETE PIPELINE SUMMARY
    # ========================================================

    st.divider()

    st.header(
        "🔗 Complete AI Pipeline"
    )


    pipeline_col1, pipeline_col2, pipeline_col3, pipeline_col4, pipeline_col5 = (
        st.columns(5)
    )


    with pipeline_col1:

        st.metric(
            "1. Prediction",
            "XGBoost"
        )


    with pipeline_col2:

        st.metric(
            "2. Explanation",
            "SHAP"
        )


    with pipeline_col3:

        st.metric(
            "3. Evidence",
            "RAG"
        )


    with pipeline_col4:

        st.metric(
            "4. Communication",
            "LLM"
        )


    with pipeline_col5:

        st.metric(
            "5. Output",
            "Dashboard"
        )


    st.success(
        "XGBoost predicts → SHAP explains → "
        "RAG grounds → LLM communicates."
    )


    # ========================================================
    # FINAL SAFETY MESSAGE
    # ========================================================

    st.warning(
        "⚠️ Proof-of-concept only: this system is "
        "not a medical diagnostic tool and should "
        "not be used to make clinical decisions."
    )