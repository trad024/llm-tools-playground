"""LangGraph: draft -> review -(too long)-> draft (loop) ; review -(ok)-> approve (human) -> END.

State is shared by all nodes. Every state transition is logged (console + transitions.log).
Run:  python 04_langgraph/main.py [--auto yes|no]   (--auto skips the prompt, for tests)
"""
import argparse
import logging
import os
import sys
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from lmnr import Laminar, observe

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")

PROVIDER, MODEL = "ollama", "llama3.2:3b"  # or "groq", "openai/gpt-oss-20b"
TOPIC = "what an AI agent is"
MAX_WORDS = 40      # review rule: the answer must be at most this long
MAX_REVISIONS = 3   # loop guard

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S",
                    handlers=[logging.StreamHandler(), logging.FileHandler(HERE / "transitions.log", "w", "utf-8")])
log = logging.getLogger("graph")
for noisy in ("httpx", "langchain_core.callbacks.manager"):  # request logs + lmnr's missing interrupt hooks
    logging.getLogger(noisy).setLevel(logging.CRITICAL)


class State(TypedDict):
    topic: str
    draft: str
    feedback: str
    revisions: int
    approved: bool


model = init_chat_model(MODEL, model_provider=PROVIDER, temperature=0)


def draft(state: State) -> dict:
    prompt = f"Explain {state['topic']}."
    if state["feedback"]:
        prompt += f"\n\nYour previous answer was rejected: {state['feedback']}\nPrevious answer: {state['draft']}"
    text = model.invoke(prompt).content
    return {"draft": text, "revisions": state["revisions"] + 1}


def review(state: State) -> dict:
    n = len(state["draft"].split())
    if n > MAX_WORDS:
        return {"feedback": f"{n} words is too long; rewrite in at most {MAX_WORDS} words."}
    return {"feedback": ""}


def route_after_review(state: State) -> str:
    if state["feedback"] and state["revisions"] < MAX_REVISIONS:
        return "draft"  # the loop
    return "approve"


def approve(state: State) -> dict:
    # Pauses the graph; the value passed to Command(resume=...) comes back here.
    answer = interrupt({"question": "Approve this draft?", "draft": state["draft"]})
    return {"approved": str(answer).strip().lower() in ("y", "yes")}


g = StateGraph(State)
g.add_node("draft", draft)
g.add_node("review", review)
g.add_node("approve", approve)
g.add_edge(START, "draft")
g.add_edge("draft", "review")
g.add_conditional_edges("review", route_after_review, ["draft", "approve"])
g.add_edge("approve", END)
graph = g.compile(checkpointer=InMemorySaver())  # checkpointer is required for interrupt/resume


def run_stream(inp, config, auto):
    """Stream the graph, logging each transition. Returns the human question if paused."""
    for chunk in graph.stream(inp, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                log.info("TRANSITION approve -> PAUSED (waiting for human)")
                return update[0].value
            shown = {k: (v[:60] + "..." if isinstance(v, str) and len(v) > 60 else v) for k, v in update.items()}
            log.info(f"TRANSITION {node} -> {shown}")
    return None


@observe(name="langgraph_run")
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", choices=["yes", "no"], help="answer the approval step without a prompt")
    auto = ap.parse_args().auto
    if os.getenv("LMNR_PROJECT_API_KEY"):
        Laminar.initialize(
            project_api_key=os.environ["LMNR_PROJECT_API_KEY"],
            base_url=os.getenv("LMNR_BASE_URL", "http://localhost"),
            http_port=int(os.getenv("LMNR_HTTP_PORT", "8000")),
            grpc_port=int(os.getenv("LMNR_GRPC_PORT", "8001")))

    config = {"configurable": {"thread_id": "run-1"}}
    log.info(f"START provider={PROVIDER} model={MODEL}")
    ask = run_stream({"topic": TOPIC, "draft": "", "feedback": "", "revisions": 0, "approved": False}, config, auto)
    if ask:
        print(f"\n--- DRAFT FOR APPROVAL ---\n{ask['draft']}\n")
        answer = auto or input("Approve? [y/n]: ")
        log.info(f"HUMAN answered: {answer}")
        run_stream(Command(resume=answer), config, auto)
    final = graph.get_state(config).values
    log.info(f"END approved={final['approved']} revisions={final['revisions']}")
    Laminar.flush()


if __name__ == "__main__":
    main()
