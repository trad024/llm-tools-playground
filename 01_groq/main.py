import os
import sys
import time
from lmnr import Laminar, observe
from groq import Groq, RateLimitError, APIStatusError
from config import (
    GROQ_API_KEY, MODELS, PROMPT, MAX_COMPLETION_TOKENS, MAX_RETRIES, BASE_DELAY,
)

HEADERS = [
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
    "retry-after",
]


def display_rate_limit_headers(headers):
    print("--- RATE LIMIT HEADERS ---")
    for name in HEADERS:
        print(f"{name}: {headers.get(name, 'Not provided')}")


@observe(name="groq_call", ignore_inputs=["client", "sleep"])
def call_with_retry(client, model, sleep=time.sleep):
    """Return the raw response. On 429: wait retry-after (else exponential
    backoff BASE_DELAY * 2**attempt) and retry, at most MAX_RETRIES times."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return client.chat.completions.with_raw_response.create(
                model=model,
                messages=[{"role": "user", "content": PROMPT}],
                max_completion_tokens=MAX_COMPLETION_TOKENS,
            )
        except RateLimitError as e:
            if attempt == MAX_RETRIES:
                print(f"429: giving up after {MAX_RETRIES} retries")
                raise
            retry_after = e.response.headers.get("retry-after")
            delay = float(retry_after) if retry_after else BASE_DELAY * 2**attempt
            src = "retry-after" if retry_after else "exponential backoff"
            print(f"429: waiting {delay}s ({src}), retry {attempt + 1}/{MAX_RETRIES}")
            sleep(delay)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console is cp1252
    # max_retries=0 disables the SDK's silent retries so ours are the only ones.
    Laminar.initialize(
        project_api_key=os.environ["LMNR_PROJECT_API_KEY"],
        base_url=os.getenv("LMNR_BASE_URL", "http://localhost"),
        http_port=int(os.getenv("LMNR_HTTP_PORT", "8000")),
        grpc_port=int(os.getenv("LMNR_GRPC_PORT", "8001")),
    )
    client = Groq(api_key=GROQ_API_KEY, max_retries=0)
    for model in MODELS:
        print(f"\n{'=' * 60}\nMODEL: {model}\n")
        start = time.perf_counter()
        try:
            raw = call_with_retry(client, model)
        except APIStatusError as e:
            print(f"HTTP {e.status_code}: {e.message}")
            continue
        latency = time.perf_counter() - start
        completion = raw.parse()
        print("--- MODEL RESPONSE ---")
        print(completion.choices[0].message.content)
        print("\n--- PERFORMANCE ---")
        print(f"Latency: {latency:.2f} seconds")
        print(f"Model returned: {completion.model}")
        print(f"Tokens: {completion.usage.total_tokens}\n")
        display_rate_limit_headers(raw.headers)
    Laminar.flush()  # send buffered spans before exit


if __name__ == "__main__":
    main()
