
import mlflow
import pandas as pd

from ml_engine.model_saver import save_model
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("ModelPilot Experiments")


def train_models(df):

    # Separate features and target
    X = df.drop(columns=["species"])
    y = df["species"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Define models
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    results = {}

    # Train and evaluate models
    for name, model in models.items():

        with mlflow.start_run(run_name=name):

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            accuracy = accuracy_score(y_test, predictions)

            f1 = f1_score(
                y_test,
                predictions,
                average="weighted"
            )

            # Log results in MLflow
            mlflow.log_param("model_name", name)
            mlflow.log_param("test_size", 0.2)
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_score", f1)

            results[name] = {
                "accuracy": round(accuracy, 4),
                "f1_score": round(f1, 4)
            }

    # Select best model
    best_model_name = max(
        results,
        key=lambda name: results[name]["f1_score"]
    )

    best_model = models[best_model_name]

    save_model(
        best_model,
        best_model_name.lower().replace(" ", "_")
    )

    return {
        "results": results,
        "best_model_name": best_model_name,
        "best_model": best_model
    }
