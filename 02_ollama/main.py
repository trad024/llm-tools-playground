"""Ollama (local 3B model) vs Groq on five prompts: tokens/sec + answers side by side."""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from lmnr import Attributes, Laminar, observe

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

OLLAMA_MODEL = "llama3.2:3b"  # already pulled; any 1B-4B model works
GROQ_MODEL = "openai/gpt-oss-20b"
MAX_TOKENS = 300
PROMPTS = [
    "Explain what an AI agent is in three sentences.",
    "What is the difference between RAM and disk storage?",
    "Write a Python function that checks whether a string is a palindrome.",
    "Summarize the causes of the French Revolution in 4 bullet points.",
    "What is 17 * 23? Show your steps briefly.",
]


@observe(name="ollama_local", span_type="LLM")
def ask_ollama(prompt):
    body = json.dumps({
        "model": OLLAMA_MODEL, "stream": False,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"num_predict": MAX_TOKENS, "temperature": 0},
    }).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat", body,
                                 {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=300))
    # Ollama reports generation time in nanoseconds -> pure model speed, no load time.
    tps = d["eval_count"] / (d["eval_duration"] / 1e9)
    Laminar.set_span_attributes({
        Attributes.PROVIDER: "ollama", Attributes.REQUEST_MODEL: OLLAMA_MODEL,
        Attributes.RESPONSE_MODEL: d.get("model", OLLAMA_MODEL),
        Attributes.INPUT_TOKEN_COUNT: d.get("prompt_eval_count", 0),
        Attributes.OUTPUT_TOKEN_COUNT: d["eval_count"],
        "tokens_per_second": round(tps, 1)})
    return d["message"]["content"], d["eval_count"], tps


# Groq intentionally untraced: Laminar traces cover the local Ollama calls only.
def ask_groq(client, prompt):
    start = time.perf_counter()
    r = client.chat.completions.create(
        model=GROQ_MODEL, max_completion_tokens=MAX_TOKENS, temperature=0,
        reasoning_effort="low", messages=[{"role": "user", "content": prompt}])
    secs = time.perf_counter() - start
    n = r.usage.completion_tokens
    # ponytail: wall-clock incl. network, Groq exposes no pure generation time here
    return r.choices[0].message.content or "", n, n / secs


@observe(name="comparison", ignore_inputs=["client"])
def compare(client, prompt):
    """Parent span: its output holds both answers + speeds, so the comparison is saved in Laminar."""
    o_txt, o_n, o_tps = ask_ollama(prompt)
    g_txt, g_n, g_tps = ask_groq(client, prompt)
    return {"prompt": prompt,
            "ollama": {"model": OLLAMA_MODEL, "answer": o_txt, "tokens": o_n, "tok_per_s": round(o_tps, 1)},
            "groq": {"model": GROQ_MODEL, "answer": g_txt, "tokens": g_n, "tok_per_s": round(g_tps, 1)}}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    key = os.getenv("LMNR_OLLAMA_API_KEY") or os.getenv("LMNR_PROJECT_API_KEY")  # own project if set
    if key:
        Laminar.initialize(
            project_api_key=key,
            base_url=os.getenv("LMNR_BASE_URL", "http://localhost"),
            http_port=int(os.getenv("LMNR_HTTP_PORT", "8000")),
            grpc_port=int(os.getenv("LMNR_GRPC_PORT", "8001")))
    client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=0)
    out = [f"# Ollama `{OLLAMA_MODEL}` vs Groq `{GROQ_MODEL}`\n",
           "| # | Ollama tok/s | Groq tok/s |", "|---|---|---|"]
    details = []
    for i, p in enumerate(PROMPTS, 1):
        r = compare(client, p)
        o_txt, o_n, o_tps = r["ollama"]["answer"], r["ollama"]["tokens"], r["ollama"]["tok_per_s"]
        g_txt, g_n, g_tps = r["groq"]["answer"], r["groq"]["tokens"], r["groq"]["tok_per_s"]
        print(f"[{i}] ollama {o_tps:.1f} tok/s ({o_n} tok) | groq {g_tps:.1f} tok/s ({g_n} tok)")
        out.append(f"| {i} | {o_tps:.1f} | {g_tps:.1f} |")
        details.append(f"\n## Prompt {i}: {p}\n\n**Ollama:**\n\n{o_txt}\n\n**Groq:**\n\n{g_txt}\n")
    report = "\n".join(out + details)
    Path(__file__).with_name("report.md").write_text(report, encoding="utf-8")
    print("\nSaved report.md")
    Laminar.flush()


if __name__ == "__main__":
    main()
