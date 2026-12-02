import streamlit as st
import pandas as pd
import xgboost as xgb

st.set_page_config(page_title="Digital Wellbeing Predictor", page_icon="📱", layout="centered")

@st.cache_resource
def load_model():
    model = xgb.XGBClassifier()
    model.load_model("xgb_model.json")
    return model

model = load_model()

st.title("📱 Smartphone Addiction Predictor")
st.write("Enter the user's smartphone usage details to estimate the likelihood of addiction.")
st.caption("Default numeric values are dataset medians. Stress level defaults to Moderate (1); verify this category against your training data.")

with st.form("prediction_form"):
    st.subheader("User profile")
    age = st.number_input("Age (years)", min_value=13, max_value=55, value=28, step=1)

    st.subheader("Smartphone usage")
    daily_screen_time = st.number_input("Daily screen time (hours)", min_value=0.0, max_value=12.0, value=4.88, step=0.1, format="%.2f")
    social_media_usage = st.number_input("Social media usage (hours/day)", min_value=0.0, max_value=7.0, value=2.0, step=0.1, format="%.2f")
    gaming_time = st.number_input("Gaming time (hours/day)", min_value=0.0, max_value=6.0, value=1.0, step=0.1, format="%.2f")
    work_study_hours = st.number_input("Work/study hours (hours/day)", min_value=0.0, max_value=14.0, value=4.77, step=0.1, format="%.2f")
    app_sessions = st.number_input("App sessions / phone checks per day", min_value=8, max_value=180, value=36, step=1)

    st.subheader("Stress")
    stress_level = st.selectbox("Stress level", options=[0, 1, 2], index=1,
        format_func=lambda x: {0: "Low (0)", 1: "Moderate (1)", 2: "High (2)"}[x])
    submitted = st.form_submit_button("Predict addiction")

if submitted:
    # input_df = pd.DataFrame([{
    #     "age": age,
    #     "daily_screen_time": daily_screen_time,
    #     "social_media_usage": social_media_usage,
    #     "gaming_time": gaming_time,
    #     "work_study_hours": work_study_hours,
    #     "app_sessions": app_sessions,
    #     "stress_level": stress_level,
    # }])
    input_df = pd.DataFrame([{
        "age": age,
        "daily_screen_time": daily_screen_time,
        "social_media_usage": social_media_usage,
        "gaming_time": gaming_time,
        "work_study_hours": work_study_hours,
        "app_sessions": app_sessions,
        "stress_level": stress_level
    }])


    input_df = input_df[model.feature_names_in_]
    prediction = int(model.predict(input_df)[0])

    st.divider()
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(input_df)[0][1])
        st.metric("Estimated addiction probability", f"{probability:.1%}")
        st.progress(probability)

    if prediction == 1:
        st.error("Prediction: Addicted")
    else:
        st.success("Prediction: Not addicted")

    with st.expander("View values sent to the model"):
        st.dataframe(input_df, use_container_width=True)

st.info("This is an educational machine-learning prediction, not a clinical diagnosis.")
