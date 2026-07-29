"""
analysis.py
-----------
Exploratory data analysis and model evaluation plots — same visualizations
as the original project (actual vs predicted, feature scatter plots,
correlation heatmap).

Run with:
    python analysis.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from train_model import load_and_clean_data, DATA_PATH

df = load_and_clean_data(DATA_PATH)

le = LabelEncoder()
df["city"] = le.fit_transform(df["city"])

X = df[["bedrooms", "bathrooms", "floors", "city"]]
y = df["price"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Price")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.close()

# Feature vs Price scatter plots
features = ["bedrooms", "bathrooms", "floors", "city"]
for col in features:
    plt.figure(figsize=(6, 4))
    plt.scatter(df[col], df["price"], alpha=0.5, color="green")
    plt.xlabel(col.capitalize())
    plt.ylabel("Price")
    plt.title(f"Price vs {col.capitalize()}")
    plt.tight_layout()
    plt.savefig(f"price_vs_{col}.png")
    plt.close()

# Correlation heatmap
corr = df.corr()
print("\nCorrelation with target (price):")
print(corr["price"].sort_values(ascending=False))

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig("correlation_matrix.png")
plt.close()

print("\nSaved plots: actual_vs_predicted.png, price_vs_<feature>.png, correlation_matrix.png")
