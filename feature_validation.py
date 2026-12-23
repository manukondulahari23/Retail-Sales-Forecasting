

import pandas as pd

# 1. Load Dataset
df = pd.read_csv("final_corrected_dataset.csv")

# 2. Categorical Features
categorical_features = [
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Weather Condition",
    "Seasonality"
]

# 3. Numerical Features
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

# 4. Final Input Features
selected_features = categorical_features + numeric_features

# Check whether all selected columns exist
missing_columns = [
    col for col in selected_features + ["Units Sold"]
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# 5. Separate Input and Target
X = df[selected_features].copy()
y = df["Units Sold"].copy()

# 6. Display Results
print("\n========== FINAL FEATURE SELECTION ==========")

print("\nCategorical Features:", len(categorical_features))
print("Numerical Features:", len(numeric_features))

print("\nSelected Input Features:")
for feature in selected_features:
    print("-", feature)

print("\nTarget Variable:", y.name)

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nFirst 5 Input Rows:")
print(X.head())

print("\nFirst 5 Target Values:")
print(y.head())

print("\nMissing Values:")
print(X.isnull().sum())

print("\nExcluded from Model Input:")
print([
    "Date",
    "Units Sold (Target only)",
    "Demand Forecast",
    "Seasonality_Original",
    "Demand Forecast Was Negative",
    "Year",
    "Inventory Level",
    "Units Ordered"
])

print("\nFINAL FEATURE SELECTION COMPLETED!")
