
import pandas as pd

df = pd.read_csv("final_corrected_dataset.csv")

categorical_features = [
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Weather Condition",
    "Seasonality"
]

numeric_features = [
    "Price",
    "Discount",
    "Holiday/Promotion",
    "Competitor Pricing",
    "Month",
    "Day",
    "Day of Week",
    "Day of Year",
    "Week of Year",
    "Quarter",
    "Is Weekend"
]

selected_features = categorical_features + numeric_features

X = df[selected_features].copy()
y = df["Units Sold"].copy()

print("\n========== FINAL FEATURE SELECTION ==========")
print("Categorical Features:", len(categorical_features))
print("Numerical Features:", len(numeric_features))
print("Selected Features:", selected_features)
print("Input Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nFirst 5 Input Rows:")
print(X.head())

print("\nFirst 5 Target Values:")
print(y.head())

print("\nFINAL FEATURE SELECTION COMPLETED!")