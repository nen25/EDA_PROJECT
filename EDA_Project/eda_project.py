import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/titanic.csv")

# ============= BASIC EXPLORATION ============= #
print("\n------ DATA INFO ------")
print(df.info())

print("\n------ DESCRIBE ------")
print(df.describe())

print("\n------ MISSING VALUES ------")
print(df.isnull().sum())

# ============= HISTOGRAM ============= #
plt.figure(figsize=(8,5))
df['Age'].hist()
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# ============= BOX PLOT ============= #
plt.figure(figsize=(8,5))
sns.boxplot(x=df["Fare"])
plt.title("Fare Boxplot")
plt.show()

# ============= COUNT PLOT ============= #
plt.figure(figsize=(8,5))
sns.countplot(data=df, x="Survived", hue="Sex")
plt.title("Survival by Gender")
plt.show()

# ============= SCATTER PLOT ============= #
plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x="Age", y="Fare")
plt.title("Age vs Fare")
plt.show()

# ============= HEATMAP ============= #
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
