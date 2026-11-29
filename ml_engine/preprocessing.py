from sklearn.datasets import load_iris
import pandas as pd

# Load the Iris dataset
iris = load_iris()

# Convert dataset into a DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Add flower species
df["target"] = iris.target

# Display dataset
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nFlower names:")
print(iris.target_names)