
# ModelPilot 🤖
### Automated Machine Learning Deployment & Monitoring Platform

ModelPilot is an MLOps platform that automates machine learning model training, evaluation, deployment, version management, prediction, and monitoring.


## 📸 Project Screenshots

### Dashboard Overview
![ModelPilot Overview](screenshots/modelpilot_overview.png.jpg)

### Flower Prediction
![ModelPilot Prediction](screenshots/modelpilot_prediction.png.jpg)

### Prediction Monitoring
![ModelPilot Monitoring](screenshots/modelpilot_monitoring.png.jpg)


## 🚀 Features

- Automated ML model training
- Decision Tree and Random Forest comparison
- Model evaluation using Accuracy and F1-score
- Best model selection
- Model versioning and registry
- Model rollback
- REST API using FastAPI
- Interactive dashboard using Streamlit
- Prediction history and latency monitoring
- Data drift detection using the Kolmogorov-Smirnov test
- CSV dataset upload
- ML experiment tracking using MLflow

## 🛠️ Tech Stack

- Python
- Scikit-learn
- Pandas
- NumPy
- FastAPI
- Streamlit
- MLflow
- Joblib
- SciPy

## 📁 Project Structure

```text
ModelPilot/
├── app/
├── ml_engine/
├── monitoring/
├── dashboard/
├── models/
├── data/
├── deployment/
├── pipelines/
├── tests/
├── README.md
└── requirements.txt
```

## ⚙️ Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd MODELPILOT
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the FastAPI server:

```bash
python -m uvicorn app.main:app --reload
```

Start the Streamlit dashboard in another terminal:

```bash
python -m streamlit run dashboard/dashboard.py
```

## 🌐 Access

- Dashboard: http://localhost:8501
- API: http://127.0.0.1:8000
- API Documentation: http://127.0.0.1:8000/docs
- MLflow UI: http://127.0.0.1:5000

## 📊 Model Evaluation

The platform compares Decision Tree and Random Forest models using accuracy and weighted F1-score.

Example evaluation results:

| Model | Accuracy | F1-score |
|---|---:|---:|
| Decision Tree | 0.9333 | 0.9333 |
| Random Forest | 0.9000 | 0.8997 |

## 🎯 Project Goal

To demonstrate an end-to-end MLOps workflow through automated training, model deployment, version management, and monitoring.

## 👩‍💻 Author

Developed as an individual final-year project.
