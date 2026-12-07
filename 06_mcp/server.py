"""MCP server (stdio) exposing one local tool: validate a meeting-extraction JSON against the Stage 5 schema."""
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_pydantic"))
from schemas import Meeting  # noqa: E402

mcp = FastMCP("meeting-validator")


@mcp.tool()
def validate_meeting(raw_json: str) -> str:
    """Check whether a meeting-notes JSON string (action_items, decisions, open_questions) is valid.
    Returns 'VALID' or the list of problems."""
    try:
        m = Meeting.model_validate_json(raw_json)
        return f"VALID ({len(m.action_items)} action items)"
    except ValidationError as e:
        return "INVALID: " + "; ".join(f"{'.'.join(map(str, x['loc'])) or '<root>'}: {x['msg']}" for x in e.errors())


if __name__ == "__main__":
    mcp.run()  # stdio transport: the client launches this process
