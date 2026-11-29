
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from ml_engine.evaluator import evaluate_model
from ml_engine.model_selector import select_best_model
from ml_engine.model_saver import save_model

# 1. Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Create models
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

# Store evaluation results
all_results = {}

# 4. Train and evaluate models
for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results = evaluate_model(y_test, predictions)

    all_results[name] = results

    print(f"\n{name} Results")
    print("-" * 30)

    for metric, value in results.items():
        print(f"{metric}: {value}")


# 5. Automatically select the best model
best_model_name = select_best_model(all_results)

# 6. Save the selected model
best_model = models[best_model_name]

save_model(best_model, best_model_name.replace(" ", "_").lower())