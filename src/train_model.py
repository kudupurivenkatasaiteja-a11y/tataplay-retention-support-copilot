import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"

# Load clean data
subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")
recharges = pd.read_csv(DATA_DIR / "recharges.csv")

print("Subscribers:", subscribers.shape)
print("Recharges:", recharges.shape)
# --------------------------------
# 2. RECHARGE FEATURE ENGINEERING
# --------------------------------

recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])

CUTOFF_DATE = pd.Timestamp("2026-03-31")

# Use only recharge records available before cutoff
recharges = recharges[
    recharges["recharge_date"] <= CUTOFF_DATE
].copy()

# Count successful, failed and pending recharges
recharge_features = recharges.pivot_table(
    index="subscriber_id",
    columns="status",
    values="recharge_id",
    aggfunc="count",
    fill_value=0
)

# Rename columns
recharge_features = recharge_features.rename(columns={
    "success": "n_success_6m",
    "failed": "n_failed_6m",
    "pending": "n_pending_6m"
})

# Add missing status columns if necessary
for col in ["n_success_6m", "n_failed_6m", "n_pending_6m"]:
    if col not in recharge_features.columns:
        recharge_features[col] = 0

# Calculate latest recharge date
last_recharge = recharges.groupby("subscriber_id")[
    "recharge_date"
].max()

# Calculate days since last recharge
recency = (CUTOFF_DATE - last_recharge).dt.days
recency.name = "recency_days"

# Combine recharge features
recharge_features = recharge_features.join(recency)

# Merge with subscriber dataset
df = subscribers.merge(
    recharge_features,
    on="subscriber_id",
    how="left"
)

# Subscribers without recharge history
df[["n_success_6m", "n_failed_6m", "n_pending_6m"]] = (
    df[["n_success_6m", "n_failed_6m", "n_pending_6m"]]
    .fillna(0)
)

df["recency_days"] = df["recency_days"].fillna(999)

print("\nRecharge features created!")
print(df[[
    "subscriber_id",
    "n_success_6m",
    "n_failed_6m",
    "n_pending_6m",
    "recency_days"
]].head())
# --------------------------------
# 3. SELECT FEATURES AND TARGET
# --------------------------------

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

feature_columns = numeric_features + categorical_features

X = df[feature_columns].copy()
y = df["churned"].copy()

print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)
print("Churn distribution:")
print(y.value_counts())


# --------------------------------
# 4. TRAIN, VALIDATION AND TEST SPLIT
# --------------------------------

# First separate the final test set (20%)
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split remaining data into training (75%) and validation (25%)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("\nDataset split completed!")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
# --------------------------------
# 5. PREPROCESSING PIPELINE
# --------------------------------

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

print("\nPreprocessing pipeline created!")
# --------------------------------
# 6. MODEL TRAINING AND TUNING
# --------------------------------

# Logistic Regression pipeline
logistic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=2000, random_state=42))
])

logistic_params = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

# Random Forest pipeline
forest_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42, class_weight="balanced"))
])

forest_params = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Tune Logistic Regression
print("\nTraining Logistic Regression...")

logistic_search = GridSearchCV(
    logistic_pipeline,
    logistic_params,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

logistic_search.fit(X_train, y_train)

print("Best Logistic parameters:", logistic_search.best_params_)
print("Best Logistic CV F1:", logistic_search.best_score_)

# Tune Random Forest
print("\nTraining Random Forest...")

forest_search = GridSearchCV(
    forest_pipeline,
    forest_params,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

forest_search.fit(X_train, y_train)

print("Best Random Forest parameters:", forest_search.best_params_)
print("Best Random Forest CV F1:", forest_search.best_score_)
# --------------------------------
# 7. MODEL SELECTION AND THRESHOLD
# --------------------------------

FN_COST = 1200
FP_COST = 300


def calculate_business_cost(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    cost = (fn * FN_COST) + (fp * FP_COST)

    return cost, tn, fp, fn, tp


# Get validation probabilities
logistic_probabilities = logistic_search.best_estimator_.predict_proba(
    X_val
)[:, 1]

forest_probabilities = forest_search.best_estimator_.predict_proba(
    X_val
)[:, 1]

best_cost = float("inf")
best_model = None
best_threshold = None

# Compare both models at different thresholds
for model_name, probabilities, estimator in [
    ("Logistic Regression", logistic_probabilities,
     logistic_search.best_estimator_),
    ("Random Forest", forest_probabilities,
     forest_search.best_estimator_)
]:
    for threshold in np.arange(0.10, 0.81, 0.01):
        cost, tn, fp, fn, tp = calculate_business_cost(
            y_val, probabilities, threshold
        )

        if cost < best_cost:
            best_cost = cost
            best_model = estimator
            best_model_name = model_name
            best_threshold = threshold

print("\nBest model:", best_model_name)
print("Best threshold:", round(best_threshold, 2))
print("Validation business cost: Rs.", best_cost)
# --------------------------------
# 8. FINAL TEST EVALUATION
# --------------------------------

# Predict churn probabilities for the untouched test set
test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

# Calculate evaluation metrics
tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(y_test, test_predictions, zero_division=0)
recall = recall_score(y_test, test_predictions, zero_division=0)
f1 = f1_score(y_test, test_predictions, zero_division=0)

test_cost = (fn * FN_COST) + (fp * FP_COST)

print("\nFINAL TEST RESULTS")
print("------------------")
print("Selected model:", best_model_name)
print("Threshold:", round(best_threshold, 2))
print("Accuracy:", round(accuracy, 3))
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1 Score:", round(f1, 3))
print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)
print("Test business cost: Rs.", test_cost)


# --------------------------------
# 9. SAVE REQUIRED OUTPUT FILES
# --------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save test predictions
test_scores = pd.DataFrame({
    "subscriber_id": subscribers.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": test_probabilities,
    "churned": y_test.values
})

test_scores.to_csv(
    OUTPUT_DIR / "test_scores.csv",
    index=False
)

# Save the trained model and its settings
model_artifact = {
    "pipeline": best_model,
    "threshold": best_threshold,
    "model_name": best_model_name,
    "feature_columns": feature_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features
}

joblib.dump(
    model_artifact,
    OUTPUT_DIR / "churn_model.joblib"
)

print("\nPart B files saved successfully!")
print("Model:", OUTPUT_DIR / "churn_model.joblib")
print("Test scores:", OUTPUT_DIR / "test_scores.csv")

# --------------------------------
# 8. FINAL TEST EVALUATION
# --------------------------------

# Predict churn probabilities for the untouched test set
test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

# Calculate evaluation metrics
tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(y_test, test_predictions, zero_division=0)
recall = recall_score(y_test, test_predictions, zero_division=0)
f1 = f1_score(y_test, test_predictions, zero_division=0)

test_cost = (fn * FN_COST) + (fp * FP_COST)

print("\nFINAL TEST RESULTS")
print("------------------")
print("Selected model:", best_model_name)
print("Threshold:", round(best_threshold, 2))
print("Accuracy:", round(accuracy, 3))
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1 Score:", round(f1, 3))
print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)
print("Test business cost: Rs.", test_cost)


# --------------------------------
# 9. SAVE REQUIRED OUTPUT FILES
# --------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save test predictions
test_scores = pd.DataFrame({
    "subscriber_id": subscribers.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": test_probabilities,
    "churned": y_test.values
})

test_scores.to_csv(
    OUTPUT_DIR / "test_scores.csv",
    index=False
)

# Save the trained model and its settings
model_artifact = {
    "pipeline": best_model,
    "threshold": best_threshold,
    "model_name": best_model_name,
    "feature_columns": feature_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features
}

joblib.dump(
    model_artifact,
    OUTPUT_DIR / "churn_model.joblib"
)

print("\nPart B files saved successfully!")
print("Model:", OUTPUT_DIR / "churn_model.joblib")
print("Test scores:", OUTPUT_DIR / "test_scores.csv")