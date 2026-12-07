"""MCP client: launch server.py, discover its tools, let a model call one.
Run: python 06_mcp/client.py
"""
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from lmnr import Laminar, observe
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")

PROVIDER, MODEL = "groq", "openai/gpt-oss-20b"  # small local models (e.g. "ollama", "llama3.2:3b") fumble nested-JSON tool args
GOOD = '{"action_items":[{"task":"Draft wireframes","owner":"Sarah","deadline":"Friday","status":"committed"}],"decisions":[],"open_questions":[]}'
BAD = '{"action_items":[{"task":"Draft wireframes","owner":null,"deadline":"Friday","status":"committed"}],"decisions":[],"open_questions":[]}'


@observe(name="mcp_run", ignore_inputs=["session"])
async def run(session: ClientSession, question: str):
    # 1) Discovery: ask the server what tools it offers (this is the MCP standard part).
    tools = (await session.list_tools()).tools
    print("MCP tools:", [t.name for t in tools])

    # 2) Give those tool schemas to the model (OpenAI function format).
    model = init_chat_model(MODEL, model_provider=PROVIDER, temperature=0).bind_tools(
        [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.inputSchema}}
         for t in tools])
    ai = await model.ainvoke(question)

    # 3) The model only asks; the call goes through MCP to the server process.
    for call in ai.tool_calls:
        print(f"model requested: {call['name']}({call['args']})")
        result = await session.call_tool(call["name"], call["args"])
        print("MCP result:", result.content[0].text)
    if not ai.tool_calls:
        print("model did not call a tool:", ai.content)


async def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if os.getenv("LMNR_PROJECT_API_KEY"):
        Laminar.initialize(
            project_api_key=os.environ["LMNR_PROJECT_API_KEY"],
            base_url=os.getenv("LMNR_BASE_URL", "http://localhost"),
            http_port=int(os.getenv("LMNR_HTTP_PORT", "8000")),
            grpc_port=int(os.getenv("LMNR_GRPC_PORT", "8001")))
    params = StdioServerParameters(command=sys.executable, args=[str(HERE / "server.py")])
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        for label, payload in (("good", GOOD), ("bad", BAD)):
            print(f"\n--- {label} record ---")
            await run(session, f"Use the tool to check whether this meeting JSON is valid: {payload}")
    Laminar.flush()


if __name__ == "__main__":
    asyncio.run(main())
