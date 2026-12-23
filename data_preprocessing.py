import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from joblib import dump

# 1. Load split datasets
train = pd.read_csv("train_data.csv")
validation = pd.read_csv("validation_data.csv")
test = pd.read_csv("test_data.csv")

# 2. Define input features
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

# 3. Check missing values
for name, data in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:
    missing = data[selected_features + ["Units Sold"]].isnull().sum().sum()
    print(name, "Missing Values:", missing)

    if missing > 0:
        raise ValueError(f"{name} dataset contains missing values.")

# 4. Separate Inputs (X) and Target (y)
X_train = train[selected_features]
X_val = validation[selected_features]
X_test = test[selected_features]

y_train = train["Units Sold"]
y_val = validation["Units Sold"]
y_test = test["Units Sold"]

# 5. Preprocessing for Linear Regression
lr_preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features),

    ("numerical", StandardScaler(), numeric_features)
])

# 6. Preprocessing for Random Forest and XGBoost
tree_preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features),

    ("numerical", "passthrough", numeric_features)
])

# 7. Fit only on training data
X_train_lr = lr_preprocessor.fit_transform(X_train)
X_val_lr = lr_preprocessor.transform(X_val)
X_test_lr = lr_preprocessor.transform(X_test)

X_train_tree = tree_preprocessor.fit_transform(X_train)
X_val_tree = tree_preprocessor.transform(X_val)
X_test_tree = tree_preprocessor.transform(X_test)

# 8. Save preprocessors
dump(lr_preprocessor, "linear_regression_preprocessor.joblib")
dump(tree_preprocessor, "tree_models_preprocessor.joblib")

# 9. Save processed datasets
processed_data = {
    "X_train_lr": X_train_lr,
    "X_val_lr": X_val_lr,
    "X_test_lr": X_test_lr,
    "X_train_tree": X_train_tree,
    "X_val_tree": X_val_tree,
    "X_test_tree": X_test_tree,
    "y_train": y_train.to_numpy(),
    "y_val": y_val.to_numpy(),
    "y_test": y_test.to_numpy()
}

dump(processed_data, "preprocessed_data.joblib")

# 10. Display results
print("\n========== DATA PREPROCESSING RESULTS ==========")

print("\nLinear Regression:")
print("Training:", X_train_lr.shape)
print("Validation:", X_val_lr.shape)
print("Testing:", X_test_lr.shape)

print("\nRandom Forest and XGBoost:")
print("Training:", X_train_tree.shape)
print("Validation:", X_val_tree.shape)
print("Testing:", X_test_tree.shape)

print("\nTarget Shapes:")
print("Training:", y_train.shape)
print("Validation:", y_val.shape)
print("Testing:", y_test.shape)

print("\nDATA PREPROCESSING COMPLETED!")