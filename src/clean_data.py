
import pandas as pd
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------
# 1. Clean subscriber data
# ---------------------------------

subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
subscribers = subscribers.drop_duplicates()

# Correct invalid ages
subscribers.loc[
    (subscribers["age"] < 10) | (subscribers["age"] > 100),
    "age"
] = float("nan")

# Standardize city names
city_mapping = {
    "bombay": "mumbai",
    "new delhi": "delhi",
    "madras": "chennai",
    "bangalore": "bengaluru",
    "hyd": "hyderabad",
    "calcutta": "kolkata"
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .replace(city_mapping)
    .str.title()
)

# Standardize auto-renew values
subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .str.strip()
    .str.lower()
    .map({
        "y": "Yes",
        "yes": "Yes",
        "n": "No",
        "no": "No"
    })
)

subscribers.to_csv(CLEAN_DIR / "subscribers.csv", index=False)

print("Clean subscribers:", subscribers.shape)

# ---------------------------------
# 2. Clean recharge data
# ---------------------------------

recharges = pd.read_csv(RAW_DIR / "recharges.csv")
recharges["status"] = (
    recharges["status"]
    .astype(str)
    .str.strip()
    .str.lower()
)

recharges = recharges.drop_duplicates()

# Identify invalid recharge amounts
raw_amounts = recharges["amount_inr"].astype(str).str.strip()
plain_number = raw_amounts.str.fullmatch(r"-?\d+(\.\d+)?")
invalid_mask = ~plain_number

# Build monthly recharge lookup
monthly_recharge = pd.to_numeric(
    subscribers.set_index("subscriber_id")["monthly_recharge_inr"],
    errors="coerce"
)

# Convert valid amounts
recharges["amount_inr"] = pd.to_numeric(
    raw_amounts.where(plain_number),
    errors="coerce"
)

# Repair invalid amounts
recharges.loc[invalid_mask, "amount_inr"] = (
    recharges.loc[invalid_mask, "subscriber_id"]
    .map(monthly_recharge)
)

# Remove unknown subscribers
recharges = recharges[
    recharges["subscriber_id"].isin(subscribers["subscriber_id"])
].copy()

# Convert dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

recharges.to_csv(CLEAN_DIR / "recharges.csv", index=False)

print("Clean recharges:", recharges.shape)
print("Missing recharge amounts:", recharges["amount_inr"].isna().sum())
print("Missing recharge dates:", recharges["recharge_date"].isna().sum())

# ---------------------------------
# 3. Copy plans data
# ---------------------------------

shutil.copy2(
    RAW_DIR / "plans.csv",
    CLEAN_DIR / "plans.csv"
)

print("Clean plans file copied successfully!")
print("\nPart A data cleaning completed!")
