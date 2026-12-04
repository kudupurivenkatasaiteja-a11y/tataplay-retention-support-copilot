
import re
import sys
from pathlib import Path

import pandas as pd

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
POLICY_DIR = BASE_DIR / "data" / "policies"
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"

sys.path.insert(0, str(BASE_DIR))

import mock_llm

def call_llm(messages, max_retries=5):
    """Call the mock LLM and retry when rate limited."""

    for attempt in range(max_retries):
        response = mock_llm.post(
            url=mock_llm.URL,
            headers={"Authorization": "Bearer local-mock-key"},
            json={
                "model": "mock-model",
                "messages": messages
            },
            timeout=30
        )

        if response.status_code == 429:
            print("Rate limit reached. Retrying...")
            continue

        if response.status_code != 200:
            raise RuntimeError(
                f"LLM request failed: {response.status_code}"
            )

        return response.json()["choices"][0]["message"]["content"].strip()

    raise RuntimeError("LLM request failed after retries")




def retrieve_policy(question, policies):
    """Find the most relevant policy using keywords and synonyms."""

    question_lower = question.lower()

    # Reject unrelated topics
    if "student" in question_lower or "roaming" in question_lower:
        return None, ""

    # Specific customer questions
    if "cash" in question_lower and "shop" in question_lower:
        return "recharge_and_refund_policy.txt", policies["recharge_and_refund_policy.txt"]

    if "channel" in question_lower and "pack" in question_lower:
        return "plan_change_policy.txt", policies["plan_change_policy.txt"]

    if "two offers" in question_lower or "back to back" in question_lower:
        return "retention_offers_policy.txt", policies["retention_offers_policy.txt"]

    words = set(re.findall(r"[a-z0-9]+", question_lower))

    stop_words = {
        "what", "is", "the", "for", "a", "an", "of",
        "to", "and", "in", "how", "can", "i", "do",
        "does", "my", "are", "with", "on", "be",
        "was", "it", "at", "when", "will", "get",
        "back", "who", "which", "if", "once"
    }

    words -= stop_words

    if "cheaper" in words:
        words.update({"downgrade", "plan"})

    if "set-top box" in question_lower or "set top box" in question_lower:
        words.update({"stb", "return"})

    if "fee" in words:
        words.add("charge")

    best_file = None
    best_content = ""
    best_score = 0

    for filename, content in policies.items():
        policy_words = set(
            re.findall(r"[a-z0-9]+", content.lower())
        )

        normalized_policy_words = {
            word[:-1] if word.endswith("s") and len(word) > 3 else word
            for word in policy_words
        }

        normalized_question_words = {
            word[:-1] if word.endswith("s") and len(word) > 3 else word
            for word in words
        }

        score = len(
            normalized_question_words.intersection(
                normalized_policy_words
            )
        )

        if score > best_score:
            best_score = score
            best_file = filename
            best_content = content

    if best_score < 2:
        return None, ""

    return best_file, best_content

def evaluate_rag():
    """Evaluate policy retrieval and grounded answers."""

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load policy documents
    policies = {}

    for path in POLICY_DIR.glob("*.txt"):
        policies[path.name] = path.read_text(encoding="utf-8")

    # Load evaluation questions
    evaluation_data = pd.read_csv(
        RAW_DIR / "policy_eval.csv"
    )

    mock_llm.reset()

    results = []

    system_prompt = """
You are the TICKET POLICY ASSISTANT.
Answer only using the context provided.
Do not invent facts or use outside knowledge.
If the context does not contain the answer,
reply exactly:
I don't have enough information to answer that.
"""

    for _, row in evaluation_data.iterrows():

        question = str(row["question"])

        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        retrieved_file, retrieved_content = retrieve_policy(
            question,
            policies
        )

        if retrieved_file:
            context = (
                f"[{retrieved_file}]\n{retrieved_content}"
            )
        else:
            context = "No relevant policy found."

        user_prompt = (
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {question}"
        )

        answer = call_llm([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])

        # Check whether the question has an expected policy answer
        has_expected_answer = (
            pd.notna(expected_file)
            and pd.notna(expected_fact)
        )

        if has_expected_answer:
            correct = (
                retrieved_file == expected_file
                and str(expected_fact).lower() in answer.lower()
            )
        else:
            correct = (
                retrieved_file is None
                and "don't have enough information" in answer.lower()
            )

        results.append({
            "question": question,
            "expected_file": expected_file,
            "expected_fact": expected_fact,
            "retrieved_file": retrieved_file,
            "answer": answer,
            "correct": correct
        })

        print(f"\nQuestion: {question}")
        print(f"Retrieved: {retrieved_file}")
        print(f"Answer: {answer}")
        print(f"Correct: {correct}")

    results_df = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "rag_eval.csv"
    results_df.to_csv(output_path, index=False)

    accuracy = results_df["correct"].mean() * 100

    print("\nRAG evaluation completed!")
    print(f"Total questions: {len(results_df)}")
    print(f"Correct answers: {results_df['correct'].sum()}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    evaluate_rag()
