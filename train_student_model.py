
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load student dataset
data = pd.read_csv("data/student_performance.csv")

# Separate input features and target
X = data[["study_hours", "attendance", "previous_marks"]]
y = data["final_result"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions, zero_division=0))

# Save separately from the Iris model
joblib.dump(model, "models/student_model.pkl")

print("Student model saved successfully!")

