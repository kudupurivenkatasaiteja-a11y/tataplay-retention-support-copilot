
import json
import sys
import re
from pathlib import Path

# Add project root to Python import path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import pandas as pd
import mock_llm

# Project folders
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Call the mock LLM with retry handling
def call_llm(messages, max_retries=3):

    for attempt in range(max_retries):
        response = mock_llm.post(
            mock_llm.URL,
            headers={"Authorization": "Bearer anything"},
            json={
                "model": "mock-model",
                "messages": messages
            },
            timeout=30
        )

        # Retry when the API is rate-limited
        if response.status_code == 429:
            print("Rate limit reached. Retrying...")
            continue

        if response.status_code != 200:
            raise RuntimeError(
                f"LLM request failed: HTTP {response.status_code}"
            )

        return response.json()["choices"][0]["message"]["content"]

    raise RuntimeError("LLM request failed after retries")


# Build the classifier prompt using few-shot examples
def build_classifier_prompt():

    examples = pd.read_csv(
        RAW_DIR / "few_shot_examples.csv"
    )

    example_text = ""

    for _, row in examples.iterrows():
        example_text += (
            f"Ticket: {row['text']}\n"
            f"Label: {row['label']}\n\n"
        )

    system_prompt = f"""
TICKET CLASSIFIER

You classify customer support tickets for Tata Play.

Use the examples below to understand the four categories.

{example_text}

Return only the label.
Do not explain your answer.
The only valid labels are:
billing, signal, plan_change, cancellation.
"""

    return system_prompt


# Classify all support tickets
def classify_tickets():

    tickets = pd.read_csv(
        RAW_DIR / "tickets.csv"
    )

    system_prompt = build_classifier_prompt()

    results = []

    for _, ticket in tickets.iterrows():

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": ticket["text"]
            }
        ]

        predicted_category = call_llm(messages).strip().lower()

        results.append({
            "ticket_id": ticket["ticket_id"],
            "subscriber_id": ticket["subscriber_id"],
            "text": ticket["text"],
            "true_category": ticket["true_category"],
            "predicted_category": predicted_category,
            "correct": predicted_category == ticket["true_category"]
        })

    result_df = pd.DataFrame(results)

    output_file = OUTPUT_DIR / "ticket_classification.csv"
    result_df.to_csv(output_file, index=False)

    accuracy = result_df["correct"].mean()

    print("\nTicket classification completed!")
    print("Total tickets:", len(result_df))
    print("Correct predictions:", result_df["correct"].sum())
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("\nPredicted category counts:")
    print(result_df["predicted_category"].value_counts())
    print("\nSaved:", output_file)


# Valid ticket categories
VALID_CATEGORIES = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}


# Validate extracted information
def validate_extraction(data):

    required_fields = {
        "subscriber_id",
        "category",
        "urgency",
        "wants_refund"
    }

    if not isinstance(data, dict):
        raise ValueError("Response must be a JSON object")

    if not required_fields.issubset(data.keys()):
        raise ValueError("Missing required fields")

    subscriber_id = data["subscriber_id"]

    if subscriber_id is not None:

        if not isinstance(subscriber_id, str):
            raise ValueError("Invalid subscriber ID")

        if not re.fullmatch(r"TP\d{5}", subscriber_id):
            raise ValueError("Invalid subscriber ID format")

    if data["category"] not in VALID_CATEGORIES:
        raise ValueError("Invalid category")

    if type(data["urgency"]) is not int or not 1 <= data["urgency"] <= 5:
        raise ValueError("Urgency must be an integer from 1 to 5")

    if type(data["wants_refund"]) is not bool:
        raise ValueError("wants_refund must be true or false")

    return True

# Extract information from one ticket
def extract_one_ticket(ticket_text):

    messages = [
        {
            "role": "system",
            "content": """
TICKET EXTRACTOR

Extract these four fields:
subscriber_id, category, urgency, wants_refund.

Return JSON only.

Use null if subscriber_id is missing.

Category must be one of:
billing, signal, plan_change, cancellation.

Urgency must be an integer from 1 to 5.
wants_refund must be true or false.
"""
        },
        {
            "role": "user",
            "content": ticket_text
        }
    ]

    # Try extraction maximum two times
    for attempt in range(2):

        response_text = call_llm(messages)

        try:
            data = json.loads(response_text)

            validate_extraction(data)

            return data

        except (json.JSONDecodeError, ValueError) as error:

            if attempt == 1:
                raise ValueError(
                    f"Extraction failed after retry: {error}"
                )

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: "
                    + str(error)
                    + ". Return a corrected JSON object."
                )
            })


# Extract information from all tickets
def extract_tickets():

    tickets = pd.read_csv(
        RAW_DIR / "tickets.csv"
    )

    output_file = OUTPUT_DIR / "ticket_extractions.jsonl"

    successful = 0
    failed = 0

    with open(output_file, "w", encoding="utf-8") as file:

        for _, ticket in tickets.iterrows():

            try:
                extracted = extract_one_ticket(ticket["text"])

                # Add original ticket ID
                extracted["ticket_id"] = ticket["ticket_id"]

                # Save one JSON object per line
                file.write(
                    json.dumps(extracted) + "\n"
                )

                successful += 1

            except Exception as error:

                print(
                    f"Extraction failed for {ticket['ticket_id']}: {error}"
                )

                failed += 1

    print("\nTicket extraction completed!")
    print("Successful:", successful)
    print("Failed:", failed)
    print("Saved:", output_file)

if __name__ == "__main__":
    mock_llm.reset()
    classify_tickets()
    extract_tickets()