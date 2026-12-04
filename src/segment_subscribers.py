import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"

# Load datasets
subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")
recharges = pd.read_csv(DATA_DIR / "recharges.csv")

# Load trained churn model
model_package = joblib.load(OUTPUT_DIR / "churn_model.joblib")

churn_model = model_package["pipeline"]
churn_threshold = model_package["threshold"]

print("Subscribers loaded:", subscribers.shape)
print("Recharges loaded:", recharges.shape)
print("Churn model loaded:", model_package["model_name"])
print("Churn threshold:", round(churn_threshold, 2))

# --------------------------------
# 2. CREATE SUBSCRIBER FEATURES
# --------------------------------

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)

# Count successful and failed recharges
recharge_summary = recharges.pivot_table(
    index="subscriber_id",
    columns="status",
    values="recharge_id",
    aggfunc="count",
    fill_value=0
)

recharge_summary = recharge_summary.rename(columns={
    "success": "successful_recharges",
    "failed": "failed_recharges"
})

# Ensure both columns exist
for col in ["successful_recharges", "failed_recharges"]:
    if col not in recharge_summary.columns:
        recharge_summary[col] = 0

# Merge recharge information with subscriber data
df = subscribers.merge(
    recharge_summary[
        ["successful_recharges", "failed_recharges"]
    ],
    on="subscriber_id",
    how="left"
)

df[["successful_recharges", "failed_recharges"]] = (
    df[["successful_recharges", "failed_recharges"]]
    .fillna(0)
)

# Calculate monthly revenue at risk
df["monthly_revenue"] = df["monthly_recharge_inr"]

print("\nSubscriber features created!")
print(df[[
    "subscriber_id",
    "monthly_revenue",
    "successful_recharges",
    "failed_recharges"
]].head())

# --------------------------------
# 3. CUSTOMER SEGMENTATION
# --------------------------------

segment_features = [
    "tenure_months",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "support_calls_90d",
    "successful_recharges",
    "failed_recharges"
]

# Prepare data for clustering
X_segment = df[segment_features].copy()

# Handle missing values
X_segment = X_segment.fillna(X_segment.median())

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_segment)

# Apply K-Means clustering
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["segment_id"] = kmeans.fit_predict(X_scaled)

print("\nCustomer segmentation completed!")
print(df["segment_id"].value_counts().sort_index())

# --------------------------------
# 4. ANALYSE CUSTOMER SEGMENTS
# --------------------------------

segment_summary = df.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    avg_monthly_revenue=("monthly_revenue", "mean"),
    avg_tenure=("tenure_months", "mean"),
    avg_support_calls=("support_calls_90d", "mean"),
    avg_failed_recharges=("failed_recharges", "mean"),
    churn_rate=("churned", "mean")
).round(2)

print("\nSEGMENT SUMMARY")
print(segment_summary)

# --------------------------------
# --------------------------------
# 5. ASSIGN BUSINESS SEGMENT NAMES
# --------------------------------

# First identify the segment with highest churn
high_churn_segment = segment_summary["churn_rate"].idxmax()

remaining = [
    sid for sid in segment_summary.index
    if sid != high_churn_segment
]

# Among remaining segments, identify highest revenue
high_value_segment = segment_summary.loc[
    remaining, "avg_monthly_revenue"
].idxmax()

remaining.remove(high_value_segment)

# Among remaining segments, identify highest support calls
high_support_segment = segment_summary.loc[
    remaining, "avg_support_calls"
].idxmax()

remaining.remove(high_support_segment)

# The last segment becomes Regular
regular_segment = remaining[0]

segment_names = {
    high_churn_segment: "High Churn Risk",
    high_value_segment: "High Value",
    high_support_segment: "Needs Support",
    regular_segment: "Regular"
}

df["segment"] = df["segment_id"].map(segment_names)

print("\nSEGMENT NAMES")
print(df["segment"].value_counts())
# --------------------------------
# 6. CALCULATE RETENTION PRIORITY
# --------------------------------

# Use the same features as the trained churn model
model_features = model_package["feature_columns"]

# Build recharge features for churn prediction
recharge_features = recharges.pivot_table(
    index="subscriber_id",
    columns="status",
    values="recharge_id",
    aggfunc="count",
    fill_value=0
)

recharge_features = recharge_features.rename(columns={
    "success": "n_success_6m",
    "failed": "n_failed_6m",
    "pending": "n_pending_6m"
})

for col in ["n_success_6m", "n_failed_6m", "n_pending_6m"]:
    if col not in recharge_features.columns:
        recharge_features[col] = 0

last_recharge = recharges.groupby("subscriber_id")[
    "recharge_date"
].max()

recency = (
    pd.Timestamp("2026-03-31") - last_recharge
).dt.days

recency.name = "recency_days"

recharge_features = recharge_features.join(recency)

prediction_df = subscribers.merge(
    recharge_features,
    on="subscriber_id",
    how="left"
)

prediction_df[
    ["n_success_6m", "n_failed_6m", "n_pending_6m"]
] = prediction_df[
    ["n_success_6m", "n_failed_6m", "n_pending_6m"]
].fillna(0)

prediction_df["recency_days"] = (
    prediction_df["recency_days"].fillna(999)
)

# Predict churn probability
churn_probabilities = churn_model.predict_proba(
    prediction_df[model_features]
)[:, 1]

prediction_df["churn_probability"] = churn_probabilities

# Estimate monthly revenue at risk
prediction_df["monthly_revenue_at_risk"] = (
    prediction_df["monthly_recharge_inr"]
    * prediction_df["churn_probability"]
)

# Assign priority based on probability
prediction_df["priority"] = np.where(
    prediction_df["churn_probability"] >= churn_threshold,
    "High",
    "Standard"
)

print("\nRETENTION PRIORITY CREATED!")
print(prediction_df["priority"].value_counts())

# --------------------------------
# 7. SAVE PART C OUTPUT FILES
# --------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save subscriber segments
segment_columns = [
    "subscriber_id",
    "segment_id",
    "segment",
    "monthly_revenue",
    "tenure_months",
    "churned"
]

df[segment_columns].to_csv(
    OUTPUT_DIR / "segments.csv",
    index=False
)

# Add segment information to retention list
segment_lookup = df[
    ["subscriber_id", "segment"]
]

prediction_df = prediction_df.merge(
    segment_lookup,
    on="subscriber_id",
    how="left"
)

# Sort by expected monthly revenue at risk
retention_priority = prediction_df.sort_values(
    "monthly_revenue_at_risk",
    ascending=False
)

priority_columns = [
    "subscriber_id",
    "city",
    "plan_id",
    "monthly_recharge_inr",
    "churn_probability",
    "monthly_revenue_at_risk",
    "priority",
    "segment"
]

retention_priority[priority_columns].to_csv(
    OUTPUT_DIR / "retention_priority.csv",
    index=False
)

print("\nPART C COMPLETED!")
print("Segments saved:", OUTPUT_DIR / "segments.csv")
print("Retention priority saved:", OUTPUT_DIR / "retention_priority.csv")
print("Total subscribers:", len(df))
print("Retention records:", len(retention_priority))