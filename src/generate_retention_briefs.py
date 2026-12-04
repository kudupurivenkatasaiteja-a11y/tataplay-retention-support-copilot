import textwrap
import json
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

import mock_llm

DATA_DIR = BASE_DIR / "data"
CLEAN_DIR = DATA_DIR / "clean"
RAW_DIR = DATA_DIR / "raw"
POLICY_DIR = DATA_DIR / "policies"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

CUTOFF_DATE = pd.Timestamp("2026-03-31")
START_DATE = CUTOFF_DATE - pd.DateOffset(months=6)

print("Project paths configured successfully!")

# Load datasets
subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
priority = pd.read_csv(OUTPUT_DIR / "retention_priority.csv")

# Convert recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)

# Keep recharges from the last six months
recent_recharges = recharges[
    (recharges["recharge_date"] > START_DATE) &
    (recharges["recharge_date"] <= CUTOFF_DATE)
].copy()

# Count failed recharges for each subscriber
failed_counts = (
    recent_recharges[
        recent_recharges["status"].str.lower() == "failed"
    ]
    .groupby("subscriber_id")
    .size()
    .reset_index(name="failed_recharges_6m")
)

# Merge subscriber information with failed recharge counts
customer_data = subscribers.merge(
    failed_counts,
    on="subscriber_id",
    how="left"
)

customer_data["failed_recharges_6m"] = (
    customer_data["failed_recharges_6m"]
    .fillna(0)
    .astype(int)
)

# Keep only high-priority subscribers
high_priority = priority[
    priority["priority"] == "High"
].copy()

# Add subscriber details
high_priority = high_priority.merge(
    customer_data[
        ["subscriber_id", "tenure_months", "failed_recharges_6m"]
    ],
    on="subscriber_id",
    how="left"
)

print("Subscribers:", len(subscribers))
print("High-priority subscribers:", len(high_priority))
print("Failed recharge counts calculated!")
print(high_priority[
    ["subscriber_id", "tenure_months", "failed_recharges_6m"]
].head())

# Load retention policy
policy_file = POLICY_DIR / "retention_offers_policy.txt"

with open(policy_file, "r", encoding="utf-8") as file:
    retention_policy = file.read()

print("\nRetention policy loaded successfully!")
print(retention_policy[:300])

# Call the mock AI with retry handling
def call_llm(messages, max_retries=3):

    for attempt in range(max_retries):
        response = mock_llm.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": "Bearer test"},
            json={
                "model": "mock-model",
                "messages": messages,
                "temperature": 0
            },
            timeout=30
        )

        if response.status_code == 429:
            print("Rate limit reached. Retrying...")
            continue

        if response.status_code != 200:
            raise RuntimeError(
                f"Mock AI error: {response.status_code}"
            )

        return response.json()["choices"][0]["message"]["content"]

    raise RuntimeError("Maximum retries reached")


# Generate one retention brief
def generate_brief(row):

    system_prompt = """
    RETENTION BRIEF

    You are a Tata Play retention assistant.
    Recommend an action using only the supplied policy context.
    Return valid JSON with these fields:
    subscriber_id, risk_band, recommended_action, policy_source.
    """

    user_prompt = f"""
    subscriber_id: {row['subscriber_id']}
    risk_band: High
    tenure_months: {int(row['tenure_months'])}
    failed_recharges_6m: {int(row['failed_recharges_6m'])}

    POLICY CONTEXT:
    [retention_offers_policy.txt]
    {retention_policy}
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    messages[1]["content"] = textwrap.dedent(user_prompt).strip()

    answer = call_llm(messages)

    return json.loads(answer)


print("\nMock AI function created successfully!")

# Generate retention briefs
mock_llm.reset()

output_file = OUTPUT_DIR / "retention_briefs.jsonl"

success_count = 0
failed_count = 0

with open(output_file, "w", encoding="utf-8") as file:

    for _, row in high_priority.iterrows():

        try:
            brief = generate_brief(row)

            # Check required fields
            required_fields = {
                "subscriber_id",
                "risk_band",
                "recommended_action",
                "policy_source"
            }

            if not required_fields.issubset(brief.keys()):
                raise ValueError("Missing required fields")

            if brief["subscriber_id"] != row["subscriber_id"]:
                raise ValueError("Subscriber ID mismatch")

            file.write(json.dumps(brief) + "\n")
            success_count += 1

        except Exception as error:
            failed_count += 1
            print(
                f"Failed: {row['subscriber_id']} - {error}"
            )

print("\nRetention brief generation completed!")
print("Successful briefs:", success_count)
print("Failed briefs:", failed_count)
print("Saved:", output_file)