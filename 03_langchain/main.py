import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from lmnr import Laminar, observe

from config import MODELS, PROVIDER

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


@tool
def hf_top_models(task: str, limit: int = 3) -> list[str]:
    """Most downloaded Hugging Face Hub models for a task, e.g. 'text-classification'."""
    return [f"{m.id} ({m.downloads} downloads)"
            for m in HfApi(token=False).list_models(filter=task, sort="downloads", limit=limit)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if os.getenv("LMNR_PROJECT_API_KEY"):  # optional tracing; auto-instruments LangChain
        Laminar.initialize(
            project_api_key=os.environ["LMNR_PROJECT_API_KEY"],
            base_url=os.getenv("LMNR_BASE_URL", "http://localhost"),
            http_port=int(os.getenv("LMNR_HTTP_PORT", "8000")),
            grpc_port=int(os.getenv("LMNR_GRPC_PORT", "8001")))

    # Model abstraction: provider + model come only from config.
    model = init_chat_model(MODELS[PROVIDER], model_provider=PROVIDER, temperature=0)
    print(f"Provider: {PROVIDER} | Model: {MODELS[PROVIDER]}\n")
    run(model)
    Laminar.flush()


@observe(name="langchain_run", ignore_inputs=["model"])  # one parent trace per run
def run(model):
    # 1) Model call: prompt | model | parser
    chain = ChatPromptTemplate.from_template("Explain {topic} in one sentence.") | model | StrOutputParser()
    print("--- MODEL CALL ---")
    print(chain.invoke({"topic": "an AI agent"}))

    # 2) Tool call: the model chooses the tool + args, we execute it.
    tools = {t.name: t for t in (multiply, hf_top_models)}
    ai = model.bind_tools(list(tools.values())).invoke(
        "Use the tool: what are the top 3 most downloaded text-classification models on Hugging Face?")
    print("\n--- TOOL CALL ---")
    for call in ai.tool_calls:
        print(f"model requested: {call['name']}({call['args']})")
        print(f"tool result: {tools[call['name']].invoke(call['args'])}")
    if not ai.tool_calls:
        print("model did not call the tool:", ai.content)


if __name__ == "__main__":
    main()
