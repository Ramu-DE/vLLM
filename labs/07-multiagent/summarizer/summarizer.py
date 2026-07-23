"""
Module 7: Multi-Agent A2A Orchestration
Summarizer Agent - Synthesizes multi-agent findings into a final structured report.
"""

import os
import uuid
import json
import time
import logging
import re
from typing import Any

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
logger = logging.getLogger("summarizer")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BEDROCK_MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20241022-v2:0")

# ---------------------------------------------------------------------------
# A2A protocol models  (identical to orchestrator)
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
    "name": "SummarizerAgent",
    "description": (
        "Specialist agent that synthesizes findings from multiple agents "
        "(researcher, analyst) into a coherent, well-structured final report "
        "with clear attribution of sources."
    ),
    "version": "1.0.0",
    "url": "http://summarizer:8080",
    "capabilities": {
        "synthesis": True,
        "summarization": True,
        "report_generation": True,
    },
    "skills": [
        {
            "id": "synthesis",
            "name": "Synthesis",
            "description": "Combine findings from multiple agents into a unified answer",
        },
        {
            "id": "summarization",
            "name": "Summarization",
            "description": "Distill long text into concise key points",
        },
        {
            "id": "report_generation",
            "name": "Report Generation",
            "description": "Produce well-structured markdown reports with headers and bullets",
        },
    ],
}

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SUMMARIZER_SYSTEM_PROMPT = """You are an expert synthesis agent. Your role is to synthesize findings 
from multiple specialist agents (ResearcherAgent, AnalystAgent) into a coherent, well-structured 
final answer.

Guidelines:
- Use markdown headers (##, ###) to organize your response into clear sections
- Use bullet points for lists of facts, features, or key points
- Always cite which agent provided each piece of information, e.g. "(ResearcherAgent)" or "(AnalystAgent)"
- Be concise but complete — include all important findings, omit filler
- Start with a brief executive summary (2–3 sentences)
- End with a clear Conclusion or Recommendation section
- If findings from different agents conflict, note the discrepancy explicitly
- Preserve any numbers, calculations, or data exactly as provided by the AnalystAgent
"""

# ---------------------------------------------------------------------------
# Strands tools
# ---------------------------------------------------------------------------

def format_report(sections: dict[str, str]) -> str:
    """
    Format a dict of {title: content} sections into a markdown report string.

    Args:
        sections: Ordered dict mapping section title to section body text.

    Returns:
        A markdown-formatted string with ## headers for each section.
    """
    lines: list[str] = []
    for title, content in sections.items():
        lines.append(f"## {title}")
        lines.append("")
        lines.append(content.strip())
        lines.append("")
    return "\n".join(lines).strip()


def extract_key_points(text: str) -> str:
    """
    Extract key findings from long text and return as a bullet-point string.

    Uses sentence-boundary splitting as a simple heuristic: each sentence
    that is substantive (>40 chars) becomes one bullet point.

    Args:
        text: Long text to distill.

    Returns:
        A markdown bullet-list string of key findings.
    """
    # Split on sentence boundaries: ". ", "! ", "? ", or newlines
    raw_sentences = re.split(r'(?<=[.!?])\s+|\n+', text)

    bullets: list[str] = []
    for sentence in raw_sentences:
        sentence = sentence.strip()
        # Keep substantive sentences; skip very short fragments or headings
        if len(sentence) >= 40 and not sentence.startswith("#"):
            # Normalise trailing punctuation
            if not sentence.endswith((".", "!", "?")):
                sentence += "."
            bullets.append(f"- {sentence}")

    if not bullets:
        # Fallback: treat the whole text as one point
        return f"- {text.strip()}"

    return "\n".join(bullets)


# ---------------------------------------------------------------------------
# Strands agent builder
# ---------------------------------------------------------------------------

def build_summarizer_agent() -> Agent:
    """Build the Strands summarizer agent with Bedrock backend."""
    model = BedrockModel(model_id=BEDROCK_MODEL_ID)
    return Agent(
        model=model,
        system_prompt=SUMMARIZER_SYSTEM_PROMPT,
        tools=[format_report, extract_key_points],
    )

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="SummarizerAgent",
    description="A2A Synthesis & Report Generation Sub-Agent",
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

    Receives combined research + analysis findings from the orchestrator,
    synthesizes them into a clean structured final report, and returns it.
    """
    task_id = request.id
    input_text = " ".join(p.text for p in request.message.parts)

    logger.info(
        json.dumps({
            "event": "task_received",
            "task_id": task_id,
            "input_length": len(input_text),
            "preview": input_text[:200],
        })
    )

    start_time = time.monotonic()

    # Build a focused synthesis prompt that nudges the LLM to use the tools
    synthesis_prompt = f"""You have received the following combined findings from specialist agents.
Synthesize them into a final, well-structured report.

Use the `extract_key_points` tool on any lengthy section before writing the summary.
Use the `format_report` tool to assemble the final markdown report from the sections you produce.

---
{input_text}
---

Produce the final structured report now."""

    try:
        agent = build_summarizer_agent()
        response = agent(synthesis_prompt)
        final_report = str(response)
    except Exception as exc:
        logger.error(
            json.dumps({
                "event": "synthesis_error",
                "task_id": task_id,
                "error": str(exc),
            })
        )
        # Graceful fallback: return key points extracted via heuristic
        final_report = (
            "## Summary (fallback — LLM unavailable)\n\n"
            + extract_key_points(input_text)
        )

    elapsed = round(time.monotonic() - start_time, 3)

    logger.info(
        json.dumps({
            "event": "task_complete",
            "task_id": task_id,
            "report_length": len(final_report),
            "elapsed_seconds": elapsed,
        })
    )

    return A2AResponse(
        id=task_id,
        status="completed",
        message=A2AMessage(
            role="agent",
            parts=[MessagePart(text=final_report)],
        ),
        metadata={
            "elapsed_seconds": elapsed,
            "model": BEDROCK_MODEL_ID,
            "agent": "SummarizerAgent",
        },
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "agent": "SummarizerAgent"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
