"""
Module 7: Multi-Agent A2A Orchestration
Researcher Agent - Gathers factual information via web search and AWS docs retrieval.
"""

import os
import uuid
import json
import time
import logging
from typing import Any

import requests
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from strands import Agent
from strands.models import BedrockModel

# ---------------------------------------------------------------------------
# Structured logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "logger": "%(name)s", "message": %(message)s}',
)
logger = logging.getLogger("researcher")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BEDROCK_MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20241022-v2:0")
MILVUS_HOST = os.environ.get("MILVUS_HOST", "milvus.memory.svc.cluster.local:19530")

# ---------------------------------------------------------------------------
# A2A protocol models (identical to orchestrator)
# ---------------------------------------------------------------------------

class MessagePart(BaseModel):
    text: str

class A2AMessage(BaseModel):
    role: str = "user"
    parts: list[MessagePart]

class A2ARequest(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    message: A2AMessage

class A2AResponse(BaseModel):
    id: str
    status: str
    message: A2AMessage
    metadata: dict[str, Any] = Field(default_factory=dict)

# ---------------------------------------------------------------------------
# Agent Card
# ---------------------------------------------------------------------------
AGENT_CARD = {
    "name": "ResearcherAgent",
    "description": (
        "Specialist research agent that gathers factual information by searching "
        "the web and AWS documentation. Returns structured findings with sources."
    ),
    "version": "1.0.0",
    "url": "http://researcher:8080",
    "capabilities": {
        "streaming": True,
        "tools": ["web_search", "document_search"],
    },
    "skills": [
        {
            "id": "web_search",
            "name": "Web Search",
            "description": "Search the web via DuckDuckGo for current information, news, and facts",
        },
        {
            "id": "document_search",
            "name": "Document Search",
            "description": "Search AWS documentation stored in Milvus vector database",
        },
    ],
}

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
RESEARCHER_SYSTEM_PROMPT = """You are a specialist research agent. Your sole purpose is to gather 
factual, accurate information in response to research queries.

Your responsibilities:
1. Use the web_search tool to find current information from the web
2. Use the search_aws_docs tool to find relevant AWS documentation and technical details
3. Synthesize findings from multiple sources into a structured, factual response
4. Always cite your sources (URLs, document titles, or search queries used)
5. Return findings in a clear, structured format with sections for key facts, sources, and confidence level

Guidelines:
- Prioritize accuracy over completeness — only report what you found, not assumptions
- If search results are unavailable, clearly state that and explain what you attempted
- Include direct quotes or data points where available
- Organize findings by topic or source for clarity
- Note any conflicting information found across sources
- Always list the sources/queries used at the end of your response

Format your response as:
## Findings
[Key facts organized by topic]

## Sources
[List of sources consulted]

## Confidence
[High/Medium/Low with brief rationale]
"""

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def web_search(query: str) -> str:
    """
    Search the web using DuckDuckGo Instant Answer API.
    Falls back to mock results if the request fails.

    Args:
        query: The search query string

    Returns:
        JSON string with search results or mock data
    """
    logger.info(
        json.dumps({
            "event": "web_search",
            "query": query,
        })
    )
    try:
        url = f"https://api.duckduckgo.com/?q={requests.utils.quote(query)}&format=json&no_html=1&skip_disambig=1"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        results = []

        # Extract abstract (main answer)
        if data.get("Abstract"):
            results.append({
                "type": "abstract",
                "title": data.get("Heading", query),
                "text": data["Abstract"],
                "url": data.get("AbstractURL", ""),
                "source": data.get("AbstractSource", "DuckDuckGo"),
            })

        # Extract related topics
        for topic in data.get("RelatedTopics", [])[:5]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append({
                    "type": "related",
                    "text": topic["Text"],
                    "url": topic.get("FirstURL", ""),
                    "source": "DuckDuckGo Related Topics",
                })

        # Extract answer if present
        if data.get("Answer"):
            results.append({
                "type": "answer",
                "text": data["Answer"],
                "source": "DuckDuckGo Instant Answer",
            })

        if not results:
            results.append({
                "type": "no_results",
                "text": f"No instant answers found for: {query}",
                "suggestion": "Try a more specific query or different keywords",
            })

        logger.info(
            json.dumps({
                "event": "web_search_success",
                "query": query,
                "result_count": len(results),
            })
        )
        return json.dumps({"query": query, "results": results}, indent=2)

    except Exception as exc:
        logger.warning(
            json.dumps({
                "event": "web_search_fallback",
                "query": query,
                "error": str(exc),
            })
        )
        # Return mock results so the agent can still produce a response
        mock_results = {
            "query": query,
            "source": "mock_fallback",
            "note": f"Live search unavailable ({exc}). Returning mock placeholder.",
            "results": [
                {
                    "type": "mock",
                    "text": (
                        f"[Mock result for '{query}'] "
                        "Web search is currently unavailable. "
                        "Please consult official documentation or retry later."
                    ),
                    "url": f"https://duckduckgo.com/?q={query.replace(' ', '+')}",
                    "source": "mock",
                }
            ],
        }
        return json.dumps(mock_results, indent=2)


def search_aws_docs(query: str) -> str:
    """
    Search AWS documentation stored in a Milvus vector database.
    Falls back to a placeholder response if pymilvus is unavailable or connection fails.

    Args:
        query: The documentation search query

    Returns:
        JSON string with relevant document chunks or placeholder
    """
    logger.info(
        json.dumps({
            "event": "search_aws_docs",
            "query": query,
            "milvus_host": MILVUS_HOST,
        })
    )
    try:
        from pymilvus import connections, Collection  # type: ignore

        host_part = MILVUS_HOST.split(":")
        host = host_part[0]
        port = int(host_part[1]) if len(host_part) > 1 else 19530

        connections.connect(alias="default", host=host, port=port, timeout=5)

        collection = Collection("aws_docs")
        collection.load()

        # Use the query as a text embedding placeholder — in production this
        # would call an embedding model; here we do a basic search.
        results = collection.query(
            expr=f'content like "%{query[:50]}%"',
            output_fields=["title", "content", "url"],
            limit=5,
        )

        docs = [
            {
                "title": r.get("title", "AWS Documentation"),
                "content": r.get("content", "")[:500],
                "url": r.get("url", "https://docs.aws.amazon.com"),
            }
            for r in results
        ]

        logger.info(
            json.dumps({
                "event": "search_aws_docs_success",
                "query": query,
                "doc_count": len(docs),
            })
        )
        return json.dumps({"query": query, "documents": docs}, indent=2)

    except ImportError:
        logger.warning(
            json.dumps({
                "event": "search_aws_docs_no_pymilvus",
                "query": query,
            })
        )
        placeholder = {
            "query": query,
            "source": "placeholder",
            "note": "pymilvus is not installed. Install it with: pip install pymilvus",
            "documents": [
                {
                    "title": "AWS Documentation (placeholder)",
                    "content": (
                        f"[Placeholder for AWS docs search: '{query}'] "
                        "To enable real document search, install pymilvus and ensure "
                        f"Milvus is reachable at {MILVUS_HOST} with an 'aws_docs' collection."
                    ),
                    "url": f"https://docs.aws.amazon.com/search/doc-search.html?searchPath=documentation&searchQuery={query.replace(' ', '+')}",
                }
            ],
        }
        return json.dumps(placeholder, indent=2)

    except Exception as exc:
        logger.warning(
            json.dumps({
                "event": "search_aws_docs_fallback",
                "query": query,
                "error": str(exc),
            })
        )
        placeholder = {
            "query": query,
            "source": "placeholder",
            "note": f"Milvus unavailable ({exc}). Returning placeholder.",
            "documents": [
                {
                    "title": "AWS Documentation (placeholder)",
                    "content": (
                        f"[Placeholder for AWS docs search: '{query}'] "
                        f"Could not connect to Milvus at {MILVUS_HOST}. "
                        "Please verify the service is running and accessible."
                    ),
                    "url": f"https://docs.aws.amazon.com/search/doc-search.html?searchPath=documentation&searchQuery={query.replace(' ', '+')}",
                }
            ],
        }
        return json.dumps(placeholder, indent=2)

# ---------------------------------------------------------------------------
# Strands researcher agent builder
# ---------------------------------------------------------------------------

def build_researcher_agent() -> Agent:
    """Build the Strands researcher agent with Bedrock backend and search tools."""
    model = BedrockModel(model_id=BEDROCK_MODEL_ID)
    return Agent(
        model=model,
        system_prompt=RESEARCHER_SYSTEM_PROMPT,
        tools=[web_search, search_aws_docs],
    )

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="ResearcherAgent",
    description="A2A Specialist Research Agent — web search and AWS docs retrieval",
    version="1.0.0",
)

@app.get("/.well-known/agent.json")
async def get_agent_card() -> JSONResponse:
    """A2A Agent Discovery endpoint."""
    return JSONResponse(content=AGENT_CARD)

@app.post("/a2a")
async def handle_a2a(request: A2ARequest) -> A2AResponse:
    """
    A2A task endpoint.
    Receives a research query, uses web_search and search_aws_docs tools,
    and returns structured findings with sources.
    """
    task_id = request.id
    user_text = " ".join(p.text for p in request.message.parts)

    logger.info(
        json.dumps({
            "event": "task_received",
            "task_id": task_id,
            "query": user_text,
        })
    )

    start_time = time.monotonic()

    try:
        researcher = build_researcher_agent()
        response = researcher(user_text)
        result_text = str(response)

        elapsed = round(time.monotonic() - start_time, 3)

        logger.info(
            json.dumps({
                "event": "task_complete",
                "task_id": task_id,
                "elapsed_seconds": elapsed,
                "response_len": len(result_text),
            })
        )

        return A2AResponse(
            id=task_id,
            status="completed",
            message=A2AMessage(
                role="agent",
                parts=[MessagePart(text=result_text)],
            ),
            metadata={
                "agent": "ResearcherAgent",
                "elapsed_seconds": elapsed,
                "model": BEDROCK_MODEL_ID,
                "tools_available": ["web_search", "search_aws_docs"],
            },
        )

    except Exception as exc:
        elapsed = round(time.monotonic() - start_time, 3)
        error_msg = f"ResearcherAgent error: {exc}"

        logger.error(
            json.dumps({
                "event": "task_error",
                "task_id": task_id,
                "error": str(exc),
                "elapsed_seconds": elapsed,
            })
        )

        return A2AResponse(
            id=task_id,
            status="error",
            message=A2AMessage(
                role="agent",
                parts=[MessagePart(text=error_msg)],
            ),
            metadata={
                "agent": "ResearcherAgent",
                "elapsed_seconds": elapsed,
                "error": str(exc),
            },
        )

@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "agent": "ResearcherAgent"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
