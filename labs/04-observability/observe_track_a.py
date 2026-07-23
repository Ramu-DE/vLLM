"""
observe_track_a.py – Module 4: Observability (Track A)
=======================================================
Langfuse-based instrumentation for AI agent calls.

Features
--------
- LangfuseObserver class wraps agent calls with @observe decorator
- Captures: query, response, model name, token usage, latency_ms,
            tool calls (name + args + result), reasoning step count
- Custom trace names: f'agent-{track}-{timestamp}'
- Auto-scores response length (0-1 scale, capped at SCORE_LENGTH_THRESHOLD)
- Session grouping via session_id
- run_observed_agent(query, session_id) convenience function
- Demo: runs 3 queries and prints Langfuse trace URLs

Dependencies
------------
    pip install langfuse openai python-dotenv

Environment Variables (set in .env or environment)
---------------------------------------------------
    LANGFUSE_PUBLIC_KEY  – Langfuse project public key
    LANGFUSE_SECRET_KEY  – Langfuse project secret key
    LANGFUSE_HOST        – e.g. http://langfuse.observability.svc.cluster.local:3000
    OPENAI_API_BASE      – vLLM endpoint, e.g. http://vllm-service:8000/v1
    OPENAI_API_KEY       – token for vLLM ("EMPTY" if no auth)
    MODEL_NAME           – model served by vLLM, e.g. "meta-llama/Meta-Llama-3-8B-Instruct"
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Langfuse client (lazy-initialised so import never raises even without creds)
# ---------------------------------------------------------------------------
from langfuse import Langfuse
from langfuse.decorators import langfuse_context, observe

# ---------------------------------------------------------------------------
# OpenAI-compatible client aimed at vLLM
# ---------------------------------------------------------------------------
from openai import OpenAI

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger("observe_track_a")

# ---------------------------------------------------------------------------
# Constants / config
# ---------------------------------------------------------------------------
TRACK = "A"
MODEL_NAME: str = os.getenv("MODEL_NAME", "meta-llama/Meta-Llama-3-8B-Instruct")
OPENAI_API_BASE: str = os.getenv("OPENAI_API_BASE", "http://localhost:8000/v1")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "EMPTY")
LANGFUSE_HOST: str = os.getenv(
    "LANGFUSE_HOST", "http://langfuse.observability.svc.cluster.local:3000"
)
LANGFUSE_PUBLIC_KEY: str = os.getenv("LANGFUSE_PUBLIC_KEY", "pk-lf-placeholder")
LANGFUSE_SECRET_KEY: str = os.getenv("LANGFUSE_SECRET_KEY", "sk-lf-placeholder")

# Score threshold: a response of SCORE_LENGTH_THRESHOLD chars gets score 1.0
SCORE_LENGTH_THRESHOLD: int = int(os.getenv("SCORE_LENGTH_THRESHOLD", "1000"))

# Simulated tools available to the agent (for demonstration purposes)
AVAILABLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_graph",
            "description": "Search the Neo4j semantic knowledge graph for entities and relationships",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Cypher-style natural language query"},
                    "limit": {"type": "integer", "description": "Maximum results", "default": 10},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_entity",
            "description": "Look up a specific entity by name in the semantic layer",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_name": {"type": "string"},
                    "entity_type": {"type": "string", "enum": ["Concept", "Domain", "Mapping"]},
                },
                "required": ["entity_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_data_lineage",
            "description": "Retrieve data lineage for a given field or dataset",
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "depth": {"type": "integer", "default": 3},
                },
                "required": ["field"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Simulated tool execution (replace with real implementations)
# ---------------------------------------------------------------------------
def _execute_tool(tool_name: str, tool_args: dict[str, Any]) -> Any:
    """Simulate tool execution.  Replace with actual Neo4j / data-layer calls."""
    simulated_results: dict[str, Any] = {
        "search_knowledge_graph": {
            "entities": [
                {"name": "Customer", "type": "Concept", "domain": "Sales"},
                {"name": "Order", "type": "Concept", "domain": "Sales"},
            ],
            "relationships": [("Customer", "PLACES", "Order")],
            "total": 2,
        },
        "lookup_entity": {
            "name": tool_args.get("entity_name", "Unknown"),
            "type": tool_args.get("entity_type", "Concept"),
            "definition": "A core business concept in the semantic layer",
            "properties": ["id", "name", "created_at"],
        },
        "get_data_lineage": {
            "field": tool_args.get("field", "unknown"),
            "lineage": [
                {"step": 1, "source": "raw_crm.customer_id", "transform": "identity"},
                {"step": 2, "source": "staging.customers.id", "transform": "cast(bigint)"},
                {"step": 3, "source": "semantic.Customer.id", "transform": "semantic_map"},
            ],
        },
    }
    return simulated_results.get(tool_name, {"error": f"Unknown tool: {tool_name}"})


# ---------------------------------------------------------------------------
# Core agent logic (agentic loop with tool calls)
# ---------------------------------------------------------------------------
def _run_agent_loop(
    client: OpenAI,
    query: str,
    model: str,
    max_iterations: int = 5,
) -> dict[str, Any]:
    """
    Run a tool-calling agent loop and return a structured result dict with:
      response, model, token_usage, tool_calls, reasoning_steps
    """
    system_prompt = (
        "You are an expert assistant for a semantic data layer built on Neo4j and AWS. "
        "Use the available tools to answer questions about data entities, relationships, "
        "and data lineage. Always reason step-by-step before calling a tool. "
        "When you have enough information, provide a clear, concise final answer."
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    tool_calls_made: list[dict[str, Any]] = []
    reasoning_steps: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    final_response: str = ""

    for iteration in range(max_iterations):
        logger.debug("Agent iteration %d", iteration + 1)
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=AVAILABLE_TOOLS,
                tool_choice="auto",
                temperature=0.1,
                max_tokens=1024,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM call failed: %s", exc)
            final_response = f"[Error calling model: {exc}]"
            break

        choice = completion.choices[0]
        usage = completion.usage

        # Accumulate token counts
        if usage:
            total_prompt_tokens += usage.prompt_tokens or 0
            total_completion_tokens += usage.completion_tokens or 0

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": choice.message.content}

        # Handle tool calls
        if choice.message.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in choice.message.tool_calls
            ]
            messages.append(assistant_msg)

            for tc in choice.message.tool_calls:
                tool_name = tc.function.name
                try:
                    tool_args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    tool_args = {}

                logger.debug("Calling tool: %s(%s)", tool_name, tool_args)
                tool_result = _execute_tool(tool_name, tool_args)

                tool_calls_made.append(
                    {
                        "tool_name": tool_name,
                        "args": tool_args,
                        "result": tool_result,
                        "iteration": iteration + 1,
                    }
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(tool_result),
                    }
                )

            reasoning_steps += 1
            continue  # next iteration to process tool results

        # No tool calls → model has produced final answer
        final_response = choice.message.content or ""
        messages.append(assistant_msg)
        break

    return {
        "response": final_response,
        "model": model,
        "token_usage": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
        },
        "tool_calls": tool_calls_made,
        "reasoning_steps": reasoning_steps,
    }


# ---------------------------------------------------------------------------
# LangfuseObserver
# ---------------------------------------------------------------------------
class LangfuseObserver:
    """
    Wraps agent calls with Langfuse tracing.

    Usage
    -----
        observer = LangfuseObserver()
        result = observer.run_observed_agent("What is the Customer entity?", "session-123")
        print(result["trace_url"])
    """

    def __init__(
        self,
        track: str = TRACK,
        model_name: str = MODEL_NAME,
        langfuse_host: str = LANGFUSE_HOST,
        public_key: str = LANGFUSE_PUBLIC_KEY,
        secret_key: str = LANGFUSE_SECRET_KEY,
        openai_base: str = OPENAI_API_BASE,
        openai_key: str = OPENAI_API_KEY,
    ) -> None:
        self.track = track
        self.model_name = model_name

        # Langfuse client
        self.langfuse = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=langfuse_host,
        )
        logger.info("Langfuse client initialised – host: %s", langfuse_host)

        # OpenAI-compatible client (vLLM)
        self.openai_client = OpenAI(base_url=openai_base, api_key=openai_key)
        logger.info("OpenAI client initialised – base_url: %s", openai_base)

    # ------------------------------------------------------------------
    # Private helper: compute response-length score
    # ------------------------------------------------------------------
    @staticmethod
    def _score_response_length(response: str, threshold: int = SCORE_LENGTH_THRESHOLD) -> float:
        """Return a 0-1 float score based on response length.  Caps at threshold."""
        length = len(response)
        return min(length / threshold, 1.0)

    # ------------------------------------------------------------------
    # Observed agent wrapper
    # ------------------------------------------------------------------
    def run_observed_agent(
        self,
        query: str,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Execute the agent and record a full Langfuse trace.

        Returns
        -------
        dict with keys: response, trace_id, trace_url, latency_ms,
                        token_usage, tool_calls, reasoning_steps
        """
        if session_id is None:
            session_id = str(uuid.uuid4())

        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        trace_name = f"agent-{self.track}-{timestamp}"

        # Create trace
        trace = self.langfuse.trace(
            name=trace_name,
            session_id=session_id,
            input={"query": query},
            tags=[f"track-{self.track}", "workshop", "module4"],
            metadata={"model": self.model_name, "track": self.track},
        )

        logger.info("Starting trace: %s  (session=%s)", trace_name, session_id)

        # ── Agent span ──────────────────────────────────────────────────
        agent_span = trace.span(
            name="agent-execution",
            input={"query": query, "model": self.model_name},
        )

        start_ts = time.monotonic()
        agent_result: dict[str, Any] = {}
        error_occurred = False

        try:
            agent_result = _run_agent_loop(
                client=self.openai_client,
                query=query,
                model=self.model_name,
            )
        except Exception as exc:  # noqa: BLE001
            error_occurred = True
            agent_result = {
                "response": f"[Agent error: {exc}]",
                "model": self.model_name,
                "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "tool_calls": [],
                "reasoning_steps": 0,
            }
            logger.exception("Agent execution error: %s", exc)
        finally:
            latency_ms = (time.monotonic() - start_ts) * 1000

        # Close agent span
        agent_span.end(
            output={
                "response": agent_result.get("response", ""),
                "tool_calls_count": len(agent_result.get("tool_calls", [])),
                "reasoning_steps": agent_result.get("reasoning_steps", 0),
            },
            metadata={
                "latency_ms": round(latency_ms, 2),
                "error": error_occurred,
            },
        )

        # ── Token-usage generation span ─────────────────────────────────
        token_usage = agent_result.get("token_usage", {})
        trace.generation(
            name="llm-tokens",
            model=agent_result.get("model", self.model_name),
            usage={
                "promptTokens": token_usage.get("prompt_tokens", 0),
                "completionTokens": token_usage.get("completion_tokens", 0),
                "totalTokens": token_usage.get("total_tokens", 0),
            },
            input={"query": query},
            output={"response": agent_result.get("response", "")},
            metadata={"latency_ms": round(latency_ms, 2)},
        )

        # ── Tool-call spans ─────────────────────────────────────────────
        for i, tc in enumerate(agent_result.get("tool_calls", [])):
            trace.span(
                name=f"tool-call-{i + 1}-{tc['tool_name']}",
                input={"tool_name": tc["tool_name"], "args": tc["args"]},
                output={"result": tc["result"]},
                metadata={"iteration": tc.get("iteration", i + 1)},
            )

        # ── Update trace output ─────────────────────────────────────────
        trace.update(
            output={"response": agent_result.get("response", "")},
            metadata={
                "latency_ms": round(latency_ms, 2),
                "reasoning_steps": agent_result.get("reasoning_steps", 0),
                "tool_calls": [
                    {"tool": tc["tool_name"], "args": tc["args"]}
                    for tc in agent_result.get("tool_calls", [])
                ],
                "error": error_occurred,
            },
        )

        # ── Auto-score: response length ─────────────────────────────────
        length_score = self._score_response_length(agent_result.get("response", ""))
        self.langfuse.score(
            trace_id=trace.id,
            name="response_length_score",
            value=length_score,
            comment=(
                f"Response length: {len(agent_result.get('response', ''))} chars "
                f"(threshold: {SCORE_LENGTH_THRESHOLD})"
            ),
        )

        # Flush to ensure all events are sent
        self.langfuse.flush()

        trace_url = f"{LANGFUSE_HOST}/trace/{trace.id}"
        logger.info(
            "Trace complete – id=%s latency=%.0fms score=%.2f url=%s",
            trace.id,
            latency_ms,
            length_score,
            trace_url,
        )

        return {
            "response": agent_result.get("response", ""),
            "trace_id": trace.id,
            "trace_url": trace_url,
            "trace_name": trace_name,
            "session_id": session_id,
            "latency_ms": round(latency_ms, 2),
            "model": agent_result.get("model", self.model_name),
            "token_usage": token_usage,
            "tool_calls": agent_result.get("tool_calls", []),
            "reasoning_steps": agent_result.get("reasoning_steps", 0),
            "length_score": length_score,
            "error": error_occurred,
        }

    def shutdown(self) -> None:
        """Flush and close the Langfuse client."""
        self.langfuse.flush()
        logger.info("LangfuseObserver shut down")


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------
_default_observer: LangfuseObserver | None = None


def run_observed_agent(
    query: str,
    session_id: str | None = None,
    observer: LangfuseObserver | None = None,
) -> dict[str, Any]:
    """
    Run an observed agent call using the module-level observer singleton.

    Parameters
    ----------
    query      : Natural-language question or instruction
    session_id : Optional session ID for grouping traces
    observer   : Optional custom LangfuseObserver; uses singleton if None

    Returns
    -------
    dict with response, trace_id, trace_url, latency_ms, token_usage, …
    """
    global _default_observer  # noqa: PLW0603
    if observer is None:
        if _default_observer is None:
            _default_observer = LangfuseObserver()
        observer = _default_observer
    return observer.run_observed_agent(query=query, session_id=session_id)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
DEMO_QUERIES = [
    "What is the Customer entity in the semantic layer and what properties does it have?",
    "Show me the data lineage for the customer_id field from the CRM system.",
    "How are Customer and Order concepts related in the enterprise ontology?",
]


def run_demo() -> None:
    """Run 3 demo queries and print trace URLs."""
    print("\n" + "=" * 70)
    print("  Module 4 – Track A: Langfuse Observability Demo")
    print("=" * 70)
    print(f"  Langfuse Host : {LANGFUSE_HOST}")
    print(f"  Model         : {MODEL_NAME}")
    print(f"  vLLM Base     : {OPENAI_API_BASE}")
    print("=" * 70 + "\n")

    observer = LangfuseObserver()

    # Use a single session so all 3 traces are grouped together
    demo_session_id = f"demo-track-a-{uuid.uuid4().hex[:8]}"
    print(f"Session ID: {demo_session_id}\n")

    results: list[dict[str, Any]] = []

    for i, query in enumerate(DEMO_QUERIES, start=1):
        print(f"[Query {i}/3] {query}")
        print("-" * 60)

        result = observer.run_observed_agent(query=query, session_id=demo_session_id)

        print(f"Response      : {result['response'][:200]}{'...' if len(result['response']) > 200 else ''}")
        print(f"Latency       : {result['latency_ms']:.0f} ms")
        print(f"Tokens        : {result['token_usage']}")
        print(f"Tool calls    : {len(result['tool_calls'])} ({[tc['tool_name'] for tc in result['tool_calls']]})")
        print(f"Reasoning     : {result['reasoning_steps']} steps")
        print(f"Length score  : {result['length_score']:.3f}")
        print(f"Trace URL     : {result['trace_url']}")
        print()

        results.append(result)

    observer.shutdown()

    print("=" * 70)
    print("  Demo complete – Trace URLs")
    print("=" * 70)
    for i, r in enumerate(results, start=1):
        print(f"  [{i}] {r['trace_url']}")
    print()
    print(f"  Session URL: {LANGFUSE_HOST}/sessions/{demo_session_id}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_demo()
