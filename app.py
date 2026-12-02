

import streamlit as st
import pandas as pd
import xgboost as xgb

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Digital Wellbeing Predictor",
    page_icon="📱",
    layout="centered"
)

# ==================================================
# FEATURE CONFIGURATION
# ==================================================

EXPECTED_FEATURES = [
    "age",
    "daily_screen_time",
    "social_media_usage",
    "gaming_time",
    "work_study_hours",
    "app_sessions",
    "stress_level"
]

# ==================================================
# LOAD XGBOOST MODEL
# ==================================================

@st.cache_resource
def load_model():
    model = xgb.XGBClassifier()
    model.load_model("xgb_model.json")
    return model


try:
    model = load_model()
    booster = model.get_booster()

    # Use the feature names stored in the model
    if booster.feature_names is not None:
        if set(booster.feature_names) != set(EXPECTED_FEATURES):
            raise ValueError(
                f"Feature mismatch. Model features: {booster.feature_names}"
            )

    # Check model feature count
    if booster.num_features() != len(EXPECTED_FEATURES):
        raise ValueError("Model expects a different number of features.")

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ==================================================
# APPLICATION HEADER
# ==================================================

st.title("📱 Smartphone Addiction Predictor")

st.write(
    "Enter the user's smartphone usage details "
    "to estimate the likelihood of addiction."
)

st.caption(
    "Default numeric values are dataset medians. "
    "Stress level defaults to Moderate (1)."
)


# ==================================================
# INPUT FORM
# ==================================================

with st.form("prediction_form"):

    st.subheader("User Profile")

    age = st.number_input(
        "Age (years)",
        min_value=13,
        max_value=55,
        value=28,
        step=1
    )

    st.subheader("Smartphone Usage")

    daily_screen_time = st.number_input(
        "Daily screen time (hours)",
        min_value=0.0,
        max_value=12.0,
        value=4.88,
        step=0.1,
        format="%.2f"
    )

    social_media_usage = st.number_input(
        "Social media usage (hours/day)",
        min_value=0.0,
        max_value=7.0,
        value=2.0,
        step=0.1,
        format="%.2f"
    )

    gaming_time = st.number_input(
        "Gaming time (hours/day)",
        min_value=0.0,
        max_value=6.0,
        value=1.0,
        step=0.1,
        format="%.2f"
    )

    work_study_hours = st.number_input(
        "Work/study hours (hours/day)",
        min_value=0.0,
        max_value=14.0,
        value=4.77,
        step=0.1,
        format="%.2f"
    )

    app_sessions = st.number_input(
        "App sessions / phone checks per day",
        min_value=8,
        max_value=180,
        value=36,
        step=1
    )

    st.subheader("Stress")

    stress_level = st.selectbox(
        "Stress level",
        options=[0, 1, 2],
        index=1,
        format_func=lambda x: {
            0: "Low (0)",
            1: "Moderate (1)",
            2: "High (2)"
        }[x]
    )

    submitted = st.form_submit_button(
        "Predict Addiction",
        use_container_width=True
    )


# ==================================================
# PREDICTION USING XGBOOST BOOSTER
# ==================================================

if submitted:

    try:

        # Create input DataFrame
        input_df = pd.DataFrame([{
            "age": age,
            "daily_screen_time": daily_screen_time,
            "social_media_usage": social_media_usage,
            "gaming_time": gaming_time,
            "work_study_hours": work_study_hours,
            "app_sessions": app_sessions,
            "stress_level": stress_level
        }])

        # Ensure correct feature order
        input_df = input_df[EXPECTED_FEATURES]

        # Convert input to XGBoost DMatrix
        # Explicitly attach feature names
        dmatrix = xgb.DMatrix(
            input_df,
            feature_names=EXPECTED_FEATURES
        )

        # Direct prediction using Booster
        # This bypasses the sklearn predict wrapper
        probability = float(
            booster.predict(dmatrix)[0]
        )

        # Binary classification threshold
        prediction = int(probability >= 0.5)

        # ==================================================
        # DISPLAY RESULTS
        # ==================================================

        st.divider()

        st.subheader("Prediction Results")

        st.metric(
            "Estimated Addiction Probability",
            f"{probability:.1%}"
        )

        st.progress(
            min(max(probability, 0.0), 1.0)
        )

        if prediction == 1:

            st.error("⚠️ Prediction: Addicted")

        else:

            st.success("✅ Prediction: Not Addicted")

        # ==================================================
        # DISPLAY INPUT VALUES
        # ==================================================

        with st.expander("View values sent to the model"):

            st.dataframe(
                input_df,
                use_container_width=True
            )

    except Exception as e:

        st.error(f"Prediction failed: {e}")

        st.exception(e)


# ==================================================
# DISCLAIMER
# ==================================================

st.divider()

st.info(
    "This is an educational machine-learning prediction, "
    "not a clinical diagnosis."
)
#=======

import streamlit as st
import pandas as pd
import xgboost as xgb
from pathlib import Path


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Digital Wellbeing Predictor",
    page_icon="📱",
    layout="centered"
)

# ==================================================
# FEATURE CONFIGURATION
# ==================================================

EXPECTED_FEATURES = [
    "age",
    "daily_screen_time",
    "social_media_usage",
    "gaming_time",
    "work_study_hours",
    "app_sessions",
    "stress_level"
]

# ==================================================
# LOAD XGBOOST MODEL
# ==================================================

@st.cache_resource
def load_model():
    model = xgb.XGBClassifier()
    model.load_model("xgb_model.json")
    return model


try:
    model = load_model()
    booster = model.get_booster()

    # Use the feature names stored in the model
    if booster.feature_names is not None:
        if set(booster.feature_names) != set(EXPECTED_FEATURES):
            raise ValueError(
                f"Feature mismatch. Model features: {booster.feature_names}"
            )

    # Check model feature count
    if booster.num_features() != len(EXPECTED_FEATURES):
        raise ValueError("Model expects a different number of features.")

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ==================================================
# APPLICATION HEADER
# ==================================================

st.title("📱 Smartphone Addiction Predictor")

st.write(
    "Enter the user's smartphone usage details "
    "to estimate the likelihood of addiction."
)

st.caption(
    "Default numeric values are dataset medians. "
    "Stress level defaults to Moderate (1)."
)


# ==================================================
# INPUT FORM
# ==================================================

with st.form("prediction_form"):

    st.subheader("User Profile")

    age = st.number_input(
        "Age (years)",
        min_value=13,
        max_value=55,
        value=28,
        step=1
    )

    st.subheader("Smartphone Usage")

    daily_screen_time = st.number_input(
        "Daily screen time (hours)",
        min_value=0.0,
        max_value=12.0,
        value=4.88,
        step=0.1,
        format="%.2f"
    )

    social_media_usage = st.number_input(
        "Social media usage (hours/day)",
        min_value=0.0,
        max_value=7.0,
        value=2.0,
        step=0.1,
        format="%.2f"
    )

    gaming_time = st.number_input(
        "Gaming time (hours/day)",
        min_value=0.0,
        max_value=6.0,
        value=1.0,
        step=0.1,
        format="%.2f"
    )

    work_study_hours = st.number_input(
        "Work/study hours (hours/day)",
        min_value=0.0,
        max_value=14.0,
        value=4.77,
        step=0.1,
        format="%.2f"
    )

    app_sessions = st.number_input(
        "App sessions / phone checks per day",
        min_value=8,
        max_value=180,
        value=36,
        step=1
    )

    st.subheader("Stress")

    stress_level = st.selectbox(
        "Stress level",
        options=[0, 1, 2],
        index=1,
        format_func=lambda x: {
            0: "Low (0)",
            1: "Moderate (1)",
            2: "High (2)"
        }[x]
    )

    submitted = st.form_submit_button(
        "Predict Addiction",
        use_container_width=True
    )


# ==================================================
# PREDICTION USING XGBOOST BOOSTER
# ==================================================

if submitted:

    try:

        # Create input DataFrame
        input_df = pd.DataFrame([{
            "age": age,
            "daily_screen_time": daily_screen_time,
            "social_media_usage": social_media_usage,
            "gaming_time": gaming_time,
            "work_study_hours": work_study_hours,
            "app_sessions": app_sessions,
            "stress_level": stress_level
        }])

        # Ensure correct feature order
        input_df = input_df[EXPECTED_FEATURES]

        # Convert input to XGBoost DMatrix
        # Explicitly attach feature names
        dmatrix = xgb.DMatrix(
            input_df,
            feature_names=EXPECTED_FEATURES
        )

        # Direct prediction using Booster
        # This bypasses the sklearn predict wrapper
        probability = float(
            booster.predict(dmatrix)[0]
        )

        # Binary classification threshold
        prediction = int(probability >= 0.5)

        # ==================================================
        # DISPLAY RESULTS
        # ==================================================

        st.divider()

        st.subheader("Prediction Results")

        st.metric(
            "Estimated Addiction Probability",
            f"{probability:.1%}"
        )

        st.progress(
            min(max(probability, 0.0), 1.0)
        )

        # if prediction == 1:

        #     st.error("⚠️ Prediction: Addicted")

        # else:

        #     st.success("✅ Prediction: Not Addicted")

        if prediction == 1:

            st.error("⚠️ Prediction: Addicted")

            st.markdown("### Bro needs to touch some grass 😭")

            cat_image = Path(__file__).parent / "addicted_cat.webp"

            st.image(
                str(cat_image),
                caption="Your phone has officially won this battle 💀",
                width=400
            )

        else:

            st.success("🗿 Prediction: Not Addicted")
            st.markdown("### ABSOLUTE LEGEND 🗿")

            gif_path = Path(__file__).parent / "not_addicted_cat.gif"

            st.image(
                str(gif_path),
                caption="Bro has achieved smartphone enlightenment.",
                width=400
            )

            st.balloons()

        # ==================================================
        # DISPLAY INPUT VALUES
        # ==================================================

        with st.expander("View values sent to the model"):

            st.dataframe(
                input_df,
                use_container_width=True
            )

    except Exception as e:

        st.error(f"Prediction failed: {e}")

        st.exception(e)


# ==================================================
# DISCLAIMER
# ==================================================

st.divider()

st.info(
    "This is an educational machine-learning prediction, "
    "not a clinical diagnosis."
)

