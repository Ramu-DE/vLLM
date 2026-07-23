"""
Module 7: Multi-Agent A2A Orchestration
Orchestrator Agent - Routes tasks to specialist sub-agents via A2A protocol.
"""

import os
import uuid
import json
import time
import logging
import asyncio
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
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
logger = logging.getLogger("orchestrator")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BEDROCK_MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20241022-v2:0")
RESEARCHER_URL   = os.environ.get("RESEARCHER_URL",  "http://researcher:8080")
ANALYST_URL      = os.environ.get("ANALYST_URL",     "http://analyst:8080")
SUMMARIZER_URL   = os.environ.get("SUMMARIZER_URL",  "http://summarizer:8080")

# ---------------------------------------------------------------------------
# A2A protocol models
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
    "name": "OrchestratorAgent",
    "description": (
        "Multi-agent orchestrator that decomposes complex queries into subtasks "
        "and delegates to specialist agents: researcher, analyst, and summarizer."
    ),
    "version": "1.0.0",
    "url": "http://orchestrator:8080",
    "capabilities": {
        "streaming": True,
        "delegation": True,
    },
    "skills": [
        {
            "id": "research",
            "name": "Research",
            "description": "Delegate fact-finding and web search to ResearcherAgent",
        },
        {
            "id": "analysis",
            "name": "Analysis",
            "description": "Delegate calculations and data analysis to AnalystAgent",
        },
        {
            "id": "summarization",
            "name": "Summarization",
            "description": "Delegate synthesis and summarization to SummarizerAgent",
        },
    ],
}

# ---------------------------------------------------------------------------
# Intent classification helper
# ---------------------------------------------------------------------------

INTENT_KEYWORDS = {
    "research": [
        "find", "search", "research", "look up", "what is", "who is",
        "latest", "news", "information about", "features", "pricing",
        "throughput", "benchmark", "compare",
    ],
    "analysis": [
        "calculate", "compute", "cost", "how much", "how many", "average",
        "mean", "total", "percentage", "analyze", "analysis", "trade-off",
        "trade off", "tradeoff", "versus", " vs ", "tokens", "nodes",
    ],
    "summarization": [
        "summarize", "summary", "synthesize", "conclude", "final answer",
        "overall", "in conclusion",
    ],
}

def classify_intent(text: str) -> list[str]:
    """Return ordered list of agent roles needed to answer the query."""
    text_lower = text.lower()
    scores: dict[str, int] = {"research": 0, "analysis": 0, "summarization": 0}

    for intent, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                scores[intent] += 1

    # Always end with summarization when multiple agents are involved
    selected = [k for k, v in scores.items() if v > 0]

    # Ensure logical ordering: research → analysis → summarization
    ordered = []
    for role in ["research", "analysis", "summarization"]:
        if role in selected:
            ordered.append(role)

    # If nothing matched, default to research → summarization
    if not ordered:
        ordered = ["research", "summarization"]

    # If we have research or analysis but no summarization, add it
    if len(ordered) > 1 and "summarization" not in ordered:
        ordered.append("summarization")
    elif len(ordered) == 1 and ordered[0] != "summarization":
        ordered.append("summarization")

    return ordered

# ---------------------------------------------------------------------------
# A2A HTTP client helpers
# ---------------------------------------------------------------------------

async def call_agent(base_url: str, agent_name: str, text: str, task_id: str) -> str:
    """Send an A2A task to a sub-agent and return the response text."""
    payload = {
        "id": task_id,
        "message": {
            "role": "user",
            "parts": [{"text": text}],
        },
    }
    logger.info(
        json.dumps({
            "event": "delegating",
            "agent": agent_name,
            "task_id": task_id,
            "query_preview": text[:120],
        })
    )
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{base_url}/a2a", json=payload)
            resp.raise_for_status()
            data = resp.json()
            parts = data.get("message", {}).get("parts", [])
            result = " ".join(p.get("text", "") for p in parts)
            logger.info(
                json.dumps({
                    "event": "received_response",
                    "agent": agent_name,
                    "task_id": task_id,
                    "response_len": len(result),
                })
            )
            return result
    except Exception as exc:
        logger.error(
            json.dumps({
                "event": "delegation_error",
                "agent": agent_name,
                "task_id": task_id,
                "error": str(exc),
            })
        )
        return f"[{agent_name} unavailable: {exc}]"

# ---------------------------------------------------------------------------
# Strands orchestrator agent
# ---------------------------------------------------------------------------

ORCHESTRATOR_SYSTEM_PROMPT = """You are an expert orchestrator agent responsible for breaking complex questions 
into focused subtasks and delegating them to the right specialist agents.

Your specialist agents:
- ResearcherAgent: Finds facts, searches the web, retrieves documentation, looks up pricing, features, benchmarks
- AnalystAgent: Performs calculations, statistical analysis, cost modeling, trade-off analysis
- SummarizerAgent: Synthesizes multiple findings into a coherent, well-structured final answer

Your workflow:
1. Analyze the user query and identify ALL required subtasks
2. Classify each subtask: research / analysis / summarization
3. Formulate precise, self-contained sub-queries for each specialist
4. Integrate the results into a final plan for the summarizer
5. Always end by having the summarizer produce a unified answer

Guidelines:
- Be explicit about what each specialist should focus on
- Pass relevant context from earlier steps to later steps
- For cost calculations, give the analyst exact numbers from the query
- For comparisons, ask the analyst for trade-off analysis after the researcher gathers facts
- Attribution: note which agent provided which piece of information
"""

def build_orchestrator_agent() -> Agent:
    """Build the Strands orchestrator agent with Bedrock backend."""
    model = BedrockModel(model_id=BEDROCK_MODEL_ID)
    return Agent(
        model=model,
        system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
    )

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="OrchestratorAgent",
    description="A2A Multi-Agent Orchestrator",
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
    Accepts a task, classifies intent, delegates to sub-agents, returns unified response.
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

    # -----------------------------------------------------------------------
    # Step 1: Classify intent and decide which agents to call
    # -----------------------------------------------------------------------
    agents_needed = classify_intent(user_text)

    logger.info(
        json.dumps({
            "event": "intent_classified",
            "task_id": task_id,
            "agents_needed": agents_needed,
        })
    )

    # -----------------------------------------------------------------------
    # Step 2: Build per-agent sub-queries using the orchestrator LLM
    # -----------------------------------------------------------------------
    orchestrator = build_orchestrator_agent()

    planning_prompt = f"""User query: {user_text}

Agents to use (in order): {', '.join(agents_needed)}

For each agent, write a precise sub-query. Format your response as JSON:
{{
  "research_query":    "<query for researcher, or null>",
  "analysis_query":   "<query for analyst, or null>",
  "summarization_input": "<instructions for summarizer including what to synthesize, or null>"
}}

Only include keys for agents in the list above. Return ONLY valid JSON."""

    try:
        plan_response = orchestrator(planning_prompt)
        plan_text = str(plan_response)
        # Extract JSON from potential markdown code block
        if "```" in plan_text:
            plan_text = plan_text.split("```")[1]
            if plan_text.startswith("json"):
                plan_text = plan_text[4:]
        plan = json.loads(plan_text.strip())
    except Exception as exc:
        logger.warning(
            json.dumps({"event": "plan_parse_error", "error": str(exc), "falling_back": True})
        )
        # Fallback: use original query for all agents
        plan = {
            "research_query":      user_text if "research" in agents_needed else None,
            "analysis_query":      user_text if "analysis" in agents_needed else None,
            "summarization_input": user_text if "summarization" in agents_needed else None,
        }

    # -----------------------------------------------------------------------
    # Step 3: Call sub-agents (research and analysis can be parallel)
    # -----------------------------------------------------------------------
    agent_results: dict[str, str] = {}

    async def run_research():
        q = plan.get("research_query")
        if q and "research" in agents_needed:
            agent_results["research"] = await call_agent(
                RESEARCHER_URL, "ResearcherAgent", q, f"{task_id}-research"
            )

    async def run_analysis():
        q = plan.get("analysis_query")
        if q and "analysis" in agents_needed:
            agent_results["analysis"] = await call_agent(
                ANALYST_URL, "AnalystAgent", q, f"{task_id}-analysis"
            )

    # Run research and analysis in parallel
    await asyncio.gather(run_research(), run_analysis())

    # -----------------------------------------------------------------------
    # Step 4: Summarization (sequential — needs prior results)
    # -----------------------------------------------------------------------
    if "summarization" in agents_needed:
        synthesis_parts = []
        if "research" in agent_results:
            synthesis_parts.append(f"[Research findings]\n{agent_results['research']}")
        if "analysis" in agent_results:
            synthesis_parts.append(f"[Analysis results]\n{agent_results['analysis']}")

        base_instructions = plan.get("summarization_input") or "Synthesize the following:"
        summarizer_input = (
            f"{base_instructions}\n\n"
            + "\n\n".join(synthesis_parts)
            + f"\n\nOriginal question: {user_text}"
        )
        agent_results["summarization"] = await call_agent(
            SUMMARIZER_URL, "SummarizerAgent", summarizer_input, f"{task_id}-summarize"
        )

    # -----------------------------------------------------------------------
    # Step 5: Build final answer
    # -----------------------------------------------------------------------
    if "summarization" in agent_results:
        final_answer = agent_results["summarization"]
    elif "analysis" in agent_results:
        final_answer = agent_results["analysis"]
    elif "research" in agent_results:
        final_answer = agent_results["research"]
    else:
        final_answer = "Unable to generate a response."

    elapsed = round(time.monotonic() - start_time, 3)

    logger.info(
        json.dumps({
            "event": "task_complete",
            "task_id": task_id,
            "agents_called": list(agent_results.keys()),
            "elapsed_seconds": elapsed,
        })
    )

    return A2AResponse(
        id=task_id,
        status="completed",
        message=A2AMessage(
            role="agent",
            parts=[MessagePart(text=final_answer)],
        ),
        metadata={
            "agents_called": list(agent_results.keys()),
            "elapsed_seconds": elapsed,
            "model": BEDROCK_MODEL_ID,
        },
    )

@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "agent": "OrchestratorAgent"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
