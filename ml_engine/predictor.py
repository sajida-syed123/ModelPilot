
import joblib
import os

MODEL_PATH = "models/decision_tree.pkl"


def make_prediction(input_data):

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Active model not found.")

    model = joblib.load(MODEL_PATH)

    prediction = model.predict([input_data])

    return prediction[0]
