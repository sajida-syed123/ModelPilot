
import pandas as pd
from scipy.stats import ks_2samp


def detect_data_drift(reference_data, current_data):

    column_mapping = {
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width"
    }

    reference_data = reference_data.rename(columns=column_mapping)
    current_data = current_data.rename(columns=column_mapping)

    feature_columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
    ]

    drift_results = {}

    for column in feature_columns:

        statistic, p_value = ks_2samp(
            reference_data[column].dropna(),
            current_data[column].dropna()
        )

        drift_results[column] = {
            "p_value": round(float(p_value), 4),
            "drift_detected": bool(p_value < 0.05)
        }

    drift_count = sum(
        result["drift_detected"]
        for result in drift_results.values()
    )

    return {
        "drift_detected": drift_count > 0,
        "drifted_features": drift_count,
        "feature_results": drift_results
    }
