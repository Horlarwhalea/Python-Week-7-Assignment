"""
Data Analysis with Pandas & Matplotlib
Assignment Submission
Author: Your Name
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# --- Task 1: Load and Explore the Dataset ---

# Load Iris dataset
iris = load_iris(as_frame=True)
df = iris.frame   # Get DataFrame

print("First 5 rows of the dataset:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nChecking for missing values:")
print(df.isnull().sum())

# --- Task 2: Basic Data Analysis ---

print("\nBasic Statistics:")
print(df.describe())

# Grouping by target (species index)
grouped = df.groupby("target").mean()
print("\nMean values per species:")
print(grouped)

# Map species names
df["species"] = df["target"].map(dict(zip(range(3), iris.target_names)))
print(df.head())

print("\nObservations:")
print("- Setosa has the smallest petals.")
print("- Virginica has the largest petals and sepals.")
print("- Versicolor lies between Setosa and Virginica.")

# --- Task 3: Data Visualization ---

# 1. Line Chart - Cumulative Sepal Length
plt.figure(figsize=(8,5))
df["sepal length (cm)"].cumsum().plot()
plt.title("Cumulative Sepal Length Over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Cumulative Sepal Length (cm)")
plt.show()

# 2. Bar Chart - Average Petal Length per Species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None, palette="viridis")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram - Distribution of Sepal Width
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=20, color="skyblue", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot - Sepal Length vs Petal Length
plt.figure(figsize=(8,5))
sns.scatterplot(
    x="sepal length (cm)",
    y="petal length (cm)",
    hue="species",
    data=df,
    palette="deep"
)
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# --- Error Handling Example ---
try:
    df2 = pd.read_csv("nonexistent_file.csv")
except FileNotFoundError:
    print("Error: File not found. Please check the dataset path.")

print("\n✅ Analysis Complete.")
