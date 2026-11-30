import os
from sklearn.datasets import load_iris
from ml_engine.auto_trainer import train_models
from ml_engine.model_saver import rollback_model
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from ml_engine.predictor import make_prediction
from monitoring.drift_detector import detect_data_drift
from datetime import datetime
from app.monitoring import (
    record_request,
    record_success,
    record_failure,
    get_metrics
)
import pandas as pd
import joblib
import logging

# Configure logging
logging.basicConfig(
    filename="modelpilot.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)
prediction_history = []

import time

# Create FastAPI application
app = FastAPI(
    title="ModelPilot API",
    description="Automated Machine Learning Prediction Platform",
    version="1.0.0"
)

logger.info("ModelPilot API started successfully!")
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    record_request()
    record_failure()

    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request data"}
    )


# Input validation
class PredictionInput(BaseModel):
    sepal_length: float = Field(gt=4.0, le=8.0)
    sepal_width: float = Field(gt=2.0, le=5.0)
    petal_length: float = Field(gt=1.0, le=7.0)
    petal_width: float = Field(gt=0.1, le=3.0)

class StudentPredictionInput(BaseModel):
    study_hours: float = Field(ge=0, le=24)
    attendance: float = Field(ge=0, le=100)
    previous_marks: float = Field(ge=0, le=100)

# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to ModelPilot API!",
        "status": "Running"
    }


# Model information endpoint
@app.get("/model-info")
def model_info():
    return {
        "model_name": "Decision Tree",
        "model_type": "Classification",
        "status": "Loaded"
    }


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "ModelPilot API"
    }

# Prediction endpoint
@app.post("/predict")
def predict(data: PredictionInput):
    try:
        record_request()
        start_time = time.perf_counter()

        logger.info("Prediction request received.")

        input_data = [
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width
        ]

        prediction = make_prediction(input_data)
        flower_name = str(prediction)

        end_time = time.perf_counter()
        latency = (end_time - start_time) * 1000

        logger.info(f"Prediction latency: {latency:.2f} ms")

        record_success(latency)

        prediction_history.append({
            "input": input_data,
            "prediction": flower_name,
            "flower_name": flower_name,
            "timestamp": datetime.now().isoformat()
        })

        logger.info("Prediction completed successfully.")

        return {
            "prediction": flower_name,
            "flower_name": flower_name,
            "model": "Decision Tree"
        }

    except Exception:
        logger.exception("Prediction failed.")
        record_failure()
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again."
        )
    

# Student Prediction Endpoint
@app.post("/predict-student")
def predict_student(data: StudentPredictionInput):
    try:
        # Load the separately trained student model
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "models",
            "student_model.pkl"
        )

        student_model = joblib.load(model_path)

        # Prepare student input
        input_data = pd.DataFrame([{
            "study_hours": data.study_hours,
            "attendance": data.attendance,
            "previous_marks": data.previous_marks
        }])

        # Make prediction
        prediction = student_model.predict(input_data)[0]

        logger.info(f"Student prediction: {prediction}")

        return {
            "prediction": str(prediction),
            "model": "Student Decision Tree",
            "input": {
                "study_hours": data.study_hours,
                "attendance": data.attendance,
                "previous_marks": data.previous_marks
            }
        }

    except Exception:
        logger.exception("Student prediction failed.")
        raise HTTPException(
            status_code=500,
            detail="Student prediction failed. Please try again."
        )


@app.get("/monitoring")
def monitoring_dashboard():
    return get_metrics()

@app.get("/prediction-history")
def get_prediction_history():
    return {
        "total_predictions": len(prediction_history),
        "history": prediction_history
    }

@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file"
        )

    try:
        df = pd.read_csv(file.file)
        missing_values = int(df.isnull().sum().sum())
        numeric_columns = [
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width"
        ]

        for column in numeric_columns:
            if not pd.api.types.is_numeric_dtype(df[column]):
                raise HTTPException(
                    status_code=400,
                    detail=f"Column '{column}' must contain numeric values"
                )

        if missing_values > 0:
            raise HTTPException(
                status_code=400,
                detail=f"Dataset contains {missing_values} missing values"
            )

        required_columns = [
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
            "species"
        ]

        missing_columns = [
            column for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing columns: {missing_columns}"
            )
        summary = df.describe().to_dict()

        data_types = {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        }
        df.to_csv("data/uploaded_dataset.csv", index=False)

        return {
            "filename": file.filename,
            "rows": len(df),
            "columns": list(df.columns),
            "summary": summary,
            "data_types": data_types,
            "message": "CSV uploaded and validated successfully"
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read CSV file"
        )
    
@app.post("/train")
async def train_uploaded_dataset():
        try:
            df = pd.read_csv("data/iris_dataset.csv")

            training_result = train_models(df)

            return {
                "message": "Automated training completed successfully",
                "results": training_result["results"],
                "best_model": training_result["best_model_name"]
            }

        except FileNotFoundError:
            raise HTTPException(
                status_code=404,
                detail="No uploaded dataset found. Upload a CSV first."
            )

        except Exception as e:
            logger.exception("Training failed")
            raise HTTPException(
                status_code=500,
                detail=str(e)
            )
        

@app.get("/model-registry")
def model_registry():

    model_files = [
        file for file in os.listdir("models")
        if file.endswith(".pkl")
        and "_v" in file
    ]

    model_files.sort()

    active_model = "decision_tree.pkl"

    return {
        "total_versions": len(model_files),
        "available_versions": model_files,
        "active_model": active_model
    }


@app.post("/rollback/{version}")
def rollback(version: int):

    try:
        result = rollback_model("decision_tree", version)
        return result

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except Exception:
        logger.exception("Rollback failed")
        raise HTTPException(
            status_code=500,
            detail="Rollback failed."
        )
    

@app.get("/detect-drift")
def detect_drift():

    try:
        reference_data = pd.read_csv("data/iris_dataset.csv")
        current_data = pd.read_csv("data/uploaded_dataset.csv")

        result = detect_data_drift(
            reference_data,
            current_data
        )

        return {
            "message": "Data drift analysis completed",
            "result": result
        }

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Reference or uploaded dataset not found."
        )

    except Exception:
        logger.exception("Drift detection failed")
        raise HTTPException(
            status_code=500,
            detail="Drift detection failed."
        )
