
import joblib
import os
import glob
import re


def save_model(model, model_name):

    os.makedirs("models", exist_ok=True)

    pattern = f"models/{model_name}_v*.pkl"
    existing_versions = glob.glob(pattern)

    versions = [
        int(re.search(r"_v(\d+)\.pkl$", file).group(1))
        for file in existing_versions
        if re.search(r"_v(\d+)\.pkl$", file)
    ]

    version = max(versions, default=0) + 1

    version_path = f"models/{model_name}_v{version}.pkl"
    latest_path = f"models/{model_name}.pkl"

    joblib.dump(model, version_path)
    joblib.dump(model, latest_path)

    print(f"Model version saved: {version_path}")
    print(f"Latest model updated: {latest_path}")

    return {
        "model_name": model_name,
        "version": version,
        "version_path": version_path
    }


def rollback_model(model_name, version):

    version_path = f"models/{model_name}_v{version}.pkl"

    if not os.path.exists(version_path):
        raise FileNotFoundError(
            f"Model version {version} does not exist."
        )

    model = joblib.load(version_path)

    latest_path = f"models/{model_name}.pkl"
    joblib.dump(model, latest_path)

    return {
        "message": "Model rollback successful",
        "active_model": latest_path,
        "restored_version": version
    }
