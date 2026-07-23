"""
MCP HTTP Transport Server
Implements the Model Context Protocol over HTTP for tool access.
"""

import logging
import sys
import traceback
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Tool implementations
from tools.web_search import web_search
from tools.calculator import calculate
from tools.fetch_url import fetch_url
from tools.weather_mock import get_weather_mock

# ---------------------------------------------------------------------------
# Structured logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "name": "%(name)s", "message": "%(message)s"}',
    stream=sys.stdout,
)
logger = logging.getLogger("mcp-server")

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MCP Tool Server",
    description="Model Context Protocol HTTP transport server providing tool access",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Tool registry — defines schema and callable for each tool
# ---------------------------------------------------------------------------
TOOLS: dict[str, dict[str, Any]] = {
    "web_search": {
        "name": "web_search",
        "description": (
            "Search the web using DuckDuckGo. Returns the top 5 results including "
            "title, URL, and a short snippet for each result."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query string.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "callable": web_search,
    },
    "calculate": {
        "name": "calculate",
        "description": (
            "Evaluate a mathematical expression using SymPy. Supports basic arithmetic, "
            "sqrt, log, exp, sin, cos, tan, and constants pi and e."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A mathematical expression to evaluate, e.g. 'sqrt(16) + 2*pi'.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        "callable": calculate,
    },
    "fetch_url": {
        "name": "fetch_url",
        "description": (
            "Fetch the text content of a URL using requests and BeautifulSoup. "
            "Returns the main readable text from the page, stripping HTML tags."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The fully-qualified URL to fetch (must start with http:// or https://).",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum number of characters to return (default 4000).",
                    "default": 4000,
                },
            },
            "required": ["url"],
            "additionalProperties": False,
        },
        "callable": fetch_url,
    },
    "get_weather_mock": {
        "name": "get_weather_mock",
        "description": (
            "Return mock weather data for a given city (demo purposes only). "
            "Returns temperature, humidity, wind speed, and a short description."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "Name of the city to get weather for.",
                },
                "units": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature units (default: celsius).",
                    "default": "celsius",
                },
            },
            "required": ["city"],
            "additionalProperties": False,
        },
        "callable": get_weather_mock,
    },
}


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class ToolCallRequest(BaseModel):
    name: str
    arguments: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", summary="Server info")
async def server_info() -> JSONResponse:
    """Return server metadata and capabilities (MCP server info endpoint)."""
    logger.info("Server info requested")
    return JSONResponse(
        content={
            "name": "mcp-tool-server",
            "version": "1.0.0",
            "protocol": "mcp-http/1.0",
            "capabilities": {
                "tools": True,
                "resources": False,
                "prompts": False,
                "logging": True,
            },
            "tools_count": len(TOOLS),
        }
    )


@app.post("/tools/list", summary="List available tools")
async def tools_list() -> JSONResponse:
    """Return the list of available tools with their JSON Schema descriptions."""
    logger.info("Tool list requested, returning %d tools", len(TOOLS))
    tool_list = [
        {
            "name": spec["name"],
            "description": spec["description"],
            "inputSchema": spec["inputSchema"],
        }
        for spec in TOOLS.values()
    ]
    return JSONResponse(content={"tools": tool_list})


@app.post("/tools/call", summary="Execute a tool")
async def tools_call(request: ToolCallRequest) -> JSONResponse:
    """
    Execute a named tool with the provided arguments.

    Returns:
        {"content": [{"type": "text", "text": "<result>"}]}

    Errors:
        400 — unknown tool name
        500 — tool execution error
    """
    tool_name = request.name
    arguments = request.arguments

    logger.info("Tool call: name=%s arguments=%s", tool_name, arguments)

    # Validate tool exists
    if tool_name not in TOOLS:
        known = list(TOOLS.keys())
        logger.warning("Unknown tool requested: %s (known: %s)", tool_name, known)
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unknown_tool",
                "message": f"Tool '{tool_name}' is not registered on this server.",
                "known_tools": known,
            },
        )

    tool_fn = TOOLS[tool_name]["callable"]

    try:
        result = tool_fn(**arguments)
        logger.info("Tool '%s' executed successfully", tool_name)
        return JSONResponse(
            content={
                "content": [
                    {"type": "text", "text": str(result)}
                ],
                "isError": False,
            }
        )
    except TypeError as exc:
        # Bad arguments passed to the tool
        logger.error("Tool '%s' argument error: %s", tool_name, exc)
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_arguments",
                "message": str(exc),
            },
        ) from exc
    except ValueError as exc:
        # Tool raised a validation / safety error
        logger.error("Tool '%s' value error: %s", tool_name, exc)
        raise HTTPException(
            status_code=400,
            detail={
                "error": "tool_validation_error",
                "message": str(exc),
            },
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "Tool '%s' execution failed: %s\n%s",
            tool_name,
            exc,
            traceback.format_exc(),
        )
        raise HTTPException(
            status_code=500,
            detail={
                "error": "tool_execution_error",
                "message": f"Tool '{tool_name}' failed: {exc}",
            },
        ) from exc


# ---------------------------------------------------------------------------
# Generic exception handler — return structured JSON errors
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception: %s\n%s", exc, traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={"error": "internal_server_error", "message": str(exc)},
    )
