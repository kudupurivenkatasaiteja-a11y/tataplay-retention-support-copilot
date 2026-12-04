
import os
import time
import warnings
import mock_llm


def call_llm(messages, temperature=0.0, max_tokens=300):

    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "mock":
        url = mock_llm.URL
        post_request = mock_llm.post
        model = "mock-model"
        api_key = "anything"

    elif mode == "live":
        import requests

        url = os.getenv("LLM_API_URL")
        api_key = os.getenv("LLM_API_KEY")
        model = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
        post_request = requests.post

        if not url or not api_key:
            raise ValueError("Set LLM_API_URL and LLM_API_KEY.")

    else:
        raise ValueError("LLM_MODE must be mock or live.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(4):

        response = post_request(
            url,
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 429:
            if attempt < 3:
                delay = 0.05 * (2 ** attempt)
                print(f"Rate limited. Retrying in {delay} seconds...")
                time.sleep(delay)
                continue

            raise RuntimeError("LLM rate limit exceeded after retries.")

        if response.status_code != 200:
            raise RuntimeError(
                f"LLM request failed: {response.status_code}"
            )

        result = response.json()
        choices = result.get("choices", [])

        if not choices:
            raise RuntimeError("LLM returned no choices.")

        choice = choices[0]
        content = choice.get("message", {}).get("content")

        if content is None:
            raise RuntimeError("LLM returned empty content.")

        if choice.get("finish_reason") == "length":
            warnings.warn("LLM response may have been truncated.")

        return content

    raise RuntimeError("LLM request failed.")
