
import streamlit as st
import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="ModelPilot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 ModelPilot")
st.subheader("Automated Machine Learning & Monitoring Platform")

# API connection
try:
    health = requests.get(f"{API_URL}/health", timeout=5)

    if health.status_code == 200:
        st.success("API Connected")
    else:
        st.error("API is not responding correctly")

except requests.RequestException:
    st.error("Cannot connect to ModelPilot API.")
    st.info("Start the FastAPI server first.")
    st.stop()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Overview",
        "Make Prediction",
        "Student Prediction",
        "Model Registry",
        "Monitoring",
        "Data Drift",
        "Train Model",
        "Model Rollback"
    ]
)

# Overview
if page == "Overview":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    metrics = requests.get(
        f"{API_URL}/monitoring"
    ).json()

    registry = requests.get(
        f"{API_URL}/model-registry"
    ).json()

    col1.metric("Total Requests", metrics["total_requests"])
    col2.metric("Successful Predictions", metrics["successful_predictions"])
    col3.metric("Model Versions", registry["total_versions"])

    st.write("### Available Models")

    st.write(registry["available_versions"])
    st.write("Active Model:", registry["active_model"])

# Prediction
elif page == "Make Prediction":

    st.header("Make a Flower Prediction")

    sepal_length = st.number_input(
        "Sepal Length", min_value=4.1, max_value=8.0, value=5.1
    )

    sepal_width = st.number_input(
        "Sepal Width", min_value=2.1, max_value=5.0, value=3.5
    )

    petal_length = st.number_input(
        "Petal Length", min_value=1.1, max_value=7.0, value=1.4
    )

    petal_width = st.number_input(
        "Petal Width", min_value=0.2, max_value=3.0, value=0.2
    )

    if st.button("Predict"):

        payload = {
            "sepal_length": sepal_length,
            "sepal_width": sepal_width,
            "petal_length": petal_length,
            "petal_width": petal_width
        }

        response = requests.post(
            f"{API_URL}/predict",
            json=payload
        )

        if response.status_code == 200:
            result = response.json()
            st.success(f"Prediction: {result['flower_name']}")
        else:
            st.error(response.text)

# Model Registry
elif page == "Model Registry":

    st.header("Model Registry")

    response = requests.get(f"{API_URL}/model-registry")

    if response.status_code == 200:
        data = response.json()

        st.metric("Total Model Files", data["total_versions"])

        for model in data["available_versions"]:
            st.write(f"📦 {model}")

# Monitoring
elif page == "Monitoring":

    st.header("Prediction Monitoring")

    response = requests.get(f"{API_URL}/monitoring")

    if response.status_code == 200:
        metrics = response.json()

        col1, col2 = st.columns(2)

        col1.metric("Total Requests", metrics["total_requests"])
        col2.metric("Successful Predictions", metrics["successful_predictions"])

        col3, col4 = st.columns(2)

        col3.metric("Failed Predictions", metrics["failed_predictions"])
        col4.metric(
            "Average Latency (ms)",
            round(metrics["average_latency"], 2)
        )

    history = requests.get(
        f"{API_URL}/prediction-history"
    )

    if history.status_code == 200:
        st.write("### Prediction History")
        history_data = history.json()

    if history_data.get("history"):
        history_df = pd.DataFrame(history_data["history"])
        st.dataframe(history_df, use_container_width=True)
    else:
        st.info("No prediction history available.")

# Data Drift
elif page == "Data Drift":

    st.header("Data Drift Detection")

    if st.button("Check Data Drift"):

        response = requests.get(
            f"{API_URL}/detect-drift"
        )

        if response.status_code == 200:
            result = response.json()["result"]

            if result["drift_detected"]:
                st.warning("Data drift detected!")
            else:
                st.success("No data drift detected.")

            st.metric(
                "Drifted Features",
                result["drifted_features"]
            )

            st.json(result["feature_results"])

        else:
            st.error(response.text)

# Train Model
elif page == "Train Model":

    st.header("Automated Model Training")

    if st.button("Start Training"):

        with st.spinner("Training models..."):

            response = requests.post(
                f"{API_URL}/train"
            )

        if response.status_code == 200:
            result = response.json()

            st.success(result["message"])

            st.write("### Training Results")
            st.json(result["results"])

            st.info(
                f"Best Model: {result['best_model']}"
            )

        else:
            st.error(response.text)

# Rollback
elif page == "Model Rollback":

    st.header("Restore an Earlier Model Version")

    version = st.number_input(
        "Enter model version",
        min_value=1,
        step=1
    )

    if st.button("Rollback Model"):

        response = requests.post(
            f"{API_URL}/rollback/{version}"
        )

        if response.status_code == 200:
            st.success("Model rollback successful!")
            st.json(response.json())
        else:
            st.error(response.text)

# Student Prediction
if page == "Student Prediction":

    st.title("Student Performance Prediction")
    st.write("Predict whether a student will Pass or Fail.")

    study_hours = st.number_input(
        "Study Hours", min_value=0.0, max_value=24.0, value=6.0
    )

    attendance = st.number_input(
        "Attendance (%)", min_value=0.0,
        max_value=100.0, value=80.0
    )

    previous_marks = st.number_input(
        "Previous Marks", min_value=0.0,
        max_value=100.0, value=65.0
    )

    if st.button("Predict Student Result"):

        import requests

        payload = {
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_marks": previous_marks
        }

        try:
            response = requests.post(
                "http://127.0.0.1:8000/predict-student",
                json=payload,
                timeout=10
            )

            if response.status_code == 200:
                result = response.json()
                st.success(
                    f"Predicted Result: {result['prediction']}"
                )
                st.info(f"Model: {result['model']}")
            else:
                st.error(f"API Error: {response.text}")

        except requests.exceptions.RequestException:
            st.error("Could not connect to ModelPilot API.")
