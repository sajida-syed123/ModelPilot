import joblib
import pandas as pd

model = joblib.load("models/student_model.pkl")

student = pd.DataFrame([{
    "study_hours": 6,
    "attendance": 80,
    "previous_marks": 65
}])

prediction = model.predict(student)

print("Student Result:", prediction[0])
