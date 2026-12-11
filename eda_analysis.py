
# Task 2: Exploratory Data Analysis (EDA)

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Load Titanic dataset
df = pd.read_csv("raw_titanic.csv")

# Display first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display number of rows and columns
print("\nDataset Shape:")
print(df.shape)

# Display summary statistics
print("\nSummary Statistics:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# HISTOGRAMS

numeric_cols = ['age', 'fare', 'sibsp', 'parch']

plt.figure(figsize=(12, 8))

for i, col in enumerate(numeric_cols, 1):
    plt.subplot(2, 2, i)
    sns.histplot(df[col].dropna(), kde=True)
    plt.title(f'Histogram of {col}')

plt.tight_layout()
plt.savefig("histograms.png")
plt.show()


# BOXPLOTS

plt.figure(figsize=(12, 8))

for i, col in enumerate(numeric_cols, 1):
    plt.subplot(2, 2, i)
    sns.boxplot(x=df[col].dropna())
    plt.title(f'Boxplot of {col}')

plt.tight_layout()
plt.savefig("boxplots.png")
plt.show()

# CORRELATION HEATMAP

plt.figure(figsize=(10, 6))

correlation = df.select_dtypes(include='number').corr()

sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f')

plt.title("Titanic Dataset Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()


# PAIRPLOT

sns.pairplot(
    df[['age', 'fare', 'sibsp', 'parch', 'survived']].dropna(),
    hue='survived'
)

plt.savefig("pairplot.png")
plt.show()
