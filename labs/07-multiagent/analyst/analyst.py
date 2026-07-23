"""
Module 7: Multi-Agent A2A Orchestration
Analyst Agent - Performs calculations, cost modeling, and trade-off analysis.
"""

import ast
import json
import logging
import operator
import os
import time
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from strands import Agent, tool
from strands.models import BedrockModel

# ---------------------------------------------------------------------------
# Structured logging (same style as orchestrator)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "logger": "%(name)s", "message": %(message)s}',
)
logger = logging.getLogger("analyst")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BEDROCK_MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20241022-v2:0")

# ---------------------------------------------------------------------------
# A2A protocol models (same as orchestrator)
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
    "name": "AnalystAgent",
    "description": (
        "Specialist analyst agent that performs precise calculations, cost modeling, "
        "trade-off analysis, and statistical analysis. Always shows work and uses "
        "tools for all numerical computations."
    ),
    "version": "1.0.0",
    "url": "http://analyst:8080",
    "capabilities": {
        "calculations": True,
        "cost_modeling": True,
        "tradeoff_analysis": True,
        "statistical_analysis": True,
    },
    "skills": [
        {
            "id": "calculate",
            "name": "Calculate",
            "description": "Safely evaluate mathematical expressions and perform arithmetic",
        },
        {
            "id": "cost_model",
            "name": "Cost Model",
            "description": "Estimate AWS instance and LLM token costs using current pricing",
        },
        {
            "id": "compare_tradeoffs",
            "name": "Compare Tradeoffs",
            "description": "Produce a structured comparison table for two options across criteria",
        },
    ],
}

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
ANALYST_SYSTEM_PROMPT = """You are a precise analyst agent specializing in calculations, cost modeling, and trade-off analysis.

Your responsibilities:
- Perform precise calculations and always show your work step by step
- Model costs using the provided pricing tools
- Analyze trade-offs between options using structured comparisons
- Use tools for ALL numerical computations — never calculate in your head

Guidelines:
- Always use the calculate tool for arithmetic, even simple operations
- Always use the cost_model tool when estimating AWS or LLM costs
- Always use the compare_tradeoffs tool when comparing two or more options
- Present results clearly with units, labels, and intermediate steps
- Highlight key insights and recommendations based on the data
- Be thorough and systematic; double-check your results
"""

# ---------------------------------------------------------------------------
# Safe expression evaluator
# ---------------------------------------------------------------------------

# Allowed AST node types for safe math evaluation
_SAFE_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Num,          # Python < 3.8
    ast.Constant,     # Python >= 3.8
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)

# Allowed operator implementations
_OPS = {
    ast.Add:      operator.add,
    ast.Sub:      operator.sub,
    ast.Mult:     operator.mul,
    ast.Div:      operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod:      operator.mod,
    ast.Pow:      operator.pow,
    ast.USub:     operator.neg,
    ast.UAdd:     operator.pos,
}

def _eval_node(node: ast.AST) -> float:
    """Recursively evaluate a safe AST node."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    # Python < 3.8 compatibility
    if isinstance(node, ast.Num):
        return float(node.n)
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        op_func = _OPS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op_func(left, right)
    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand)
        op_func = _OPS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_func(operand)
    raise ValueError(f"Unsafe or unsupported expression node: {type(node).__name__}")

def safe_eval(expression: str) -> float:
    """
    Safely evaluate a mathematical expression string.
    Uses ast.parse to verify the expression only contains safe math nodes
    before evaluating — never uses eval() directly on untrusted input.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax: {exc}") from exc

    # Walk the tree and reject any unsafe node type
    for node in ast.walk(tree):
        if not isinstance(node, _SAFE_NODES):
            raise ValueError(
                f"Expression contains disallowed element: {type(node).__name__}. "
                "Only basic arithmetic (+, -, *, /, //, %, **) is permitted."
            )

    return _eval_node(tree)

# ---------------------------------------------------------------------------
# Pricing tables
# ---------------------------------------------------------------------------

INSTANCE_PRICING: dict[str, float] = {
    # AWS Inferentia2
    "inf2.xlarge":   0.228,
    "inf2.8xlarge":  0.912,
    "inf2.24xlarge": 6.492,
    "inf2.48xlarge": 12.984,
    # General purpose compute
    "m5.xlarge":     0.192,
    "m5.2xlarge":    0.384,
    "m5.4xlarge":    0.768,
    "m5.8xlarge":    1.536,
    # Compute optimised
    "c5.xlarge":     0.170,
    "c5.2xlarge":    0.340,
    # GPU instances
    "g5.xlarge":     1.006,
    "g5.2xlarge":    1.212,
    "p3.2xlarge":    3.060,
}

LLM_PRICING: dict[str, dict[str, float]] = {
    # Claude Sonnet (per 1K tokens)
    "claude-sonnet": {"input": 0.003, "output": 0.015},
    # Claude Haiku (per 1K tokens)
    "claude-haiku":  {"input": 0.00025, "output": 0.00125},
    # Claude Opus (per 1K tokens)
    "claude-opus":   {"input": 0.015, "output": 0.075},
}

# ---------------------------------------------------------------------------
# Strands tools
# ---------------------------------------------------------------------------

@tool
def calculate(expression: str) -> str:
    """
    Safely evaluate a mathematical expression and return the result.

    Only basic arithmetic operators are allowed (+, -, *, /, //, %, **).
    No function calls, variables, or imports are permitted.

    Args:
        expression: A mathematical expression string, e.g. "2 * (3 + 4) / 7"

    Returns:
        A string showing the expression and its computed result.
    """
    logger.info(json.dumps({"event": "tool_call", "tool": "calculate", "expression": expression}))
    try:
        result = safe_eval(expression)
        # Format nicely: show integer when result has no fractional part
        if result == int(result) and abs(result) < 1e15:
            formatted = str(int(result))
        else:
            formatted = f"{result:.6g}"
        output = f"Expression: {expression}\nResult: {formatted}"
        logger.info(json.dumps({"event": "tool_result", "tool": "calculate", "result": formatted}))
        return output
    except Exception as exc:
        error_msg = f"Calculation error for '{expression}': {exc}"
        logger.warning(json.dumps({"event": "tool_error", "tool": "calculate", "error": str(exc)}))
        return error_msg


@tool
def cost_model(
    instance_type: str = "",
    hours: float = 0.0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    llm_model: str = "claude-sonnet",
    quantity: int = 1,
) -> str:
    """
    Estimate cloud infrastructure and LLM inference costs.

    Pricing table (hourly, USD):
      inf2.xlarge  = $0.228/hr   m5.xlarge  = $0.192/hr
      inf2.8xlarge = $0.912/hr   m5.2xlarge = $0.384/hr
      g5.xlarge    = $1.006/hr   c5.xlarge  = $0.170/hr

    LLM pricing (per 1K tokens, USD):
      claude-sonnet: input=$0.003  output=$0.015
      claude-haiku:  input=$0.00025 output=$0.00125
      claude-opus:   input=$0.015  output=$0.075

    Args:
        instance_type: EC2/Inferentia instance type (e.g. "inf2.xlarge").
                       Leave empty to skip compute cost.
        hours:         Number of hours the instance will run. Ignored if
                       instance_type is empty.
        input_tokens:  Number of input (prompt) tokens for LLM cost.
                       0 = skip LLM cost.
        output_tokens: Number of output (completion) tokens for LLM cost.
        llm_model:     LLM model key: "claude-sonnet", "claude-haiku",
                       or "claude-opus". Default "claude-sonnet".
        quantity:      Number of instances (default 1).

    Returns:
        A formatted cost breakdown string.
    """
    logger.info(
        json.dumps({
            "event": "tool_call",
            "tool": "cost_model",
            "instance_type": instance_type,
            "hours": hours,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "llm_model": llm_model,
            "quantity": quantity,
        })
    )

    lines: list[str] = ["=== Cost Estimate ==="]
    total_cost = 0.0

    # ---- Compute cost ----
    if instance_type:
        instance_key = instance_type.lower().strip()
        if instance_key in INSTANCE_PRICING:
            rate = INSTANCE_PRICING[instance_key]
            compute_cost = rate * hours * quantity
            total_cost += compute_cost
            lines.append(f"\nCompute Cost:")
            lines.append(f"  Instance:  {instance_type} x{quantity}")
            lines.append(f"  Rate:      ${rate:.3f}/hr")
            lines.append(f"  Duration:  {hours:.1f} hours")
            lines.append(f"  Subtotal:  ${compute_cost:.4f}")
        else:
            available = ", ".join(sorted(INSTANCE_PRICING.keys()))
            lines.append(
                f"\nCompute Cost: UNKNOWN instance type '{instance_type}'. "
                f"Available types: {available}"
            )

    # ---- LLM token cost ----
    if input_tokens > 0 or output_tokens > 0:
        model_key = llm_model.lower().strip()
        if model_key in LLM_PRICING:
            prices = LLM_PRICING[model_key]
            input_cost  = (input_tokens  / 1000.0) * prices["input"]
            output_cost = (output_tokens / 1000.0) * prices["output"]
            token_total = input_cost + output_cost
            total_cost += token_total
            lines.append(f"\nLLM Token Cost ({llm_model}):")
            lines.append(f"  Input tokens:   {input_tokens:,}  @ ${prices['input']:.5f}/1K = ${input_cost:.4f}")
            lines.append(f"  Output tokens:  {output_tokens:,} @ ${prices['output']:.5f}/1K = ${output_cost:.4f}")
            lines.append(f"  Subtotal:       ${token_total:.4f}")
        else:
            available = ", ".join(sorted(LLM_PRICING.keys()))
            lines.append(
                f"\nLLM Cost: UNKNOWN model '{llm_model}'. "
                f"Available models: {available}"
            )

    lines.append(f"\nTotal Estimated Cost: ${total_cost:.4f}")
    if hours > 0 and instance_type:
        monthly_hours = 730.0
        monthly_scale = monthly_hours / hours if hours > 0 else 0
        monthly_compute = total_cost * monthly_scale
        lines.append(f"Monthly Projection (730 hrs): ${monthly_compute:.2f}")

    result = "\n".join(lines)
    logger.info(json.dumps({"event": "tool_result", "tool": "cost_model", "total": total_cost}))
    return result


@tool
def compare_tradeoffs(
    option_a: str,
    option_b: str,
    criteria: list,
) -> str:
    """
    Produce a structured side-by-side comparison table for two options.

    Args:
        option_a:  Name/description of the first option.
        option_b:  Name/description of the second option.
        criteria:  List of dicts with keys:
                     - "name":     criterion label (str)
                     - "a_value":  value for option A (str)
                     - "b_value":  value for option B (str)
                     - "winner":   "A", "B", or "tie" (optional)
                     - "notes":    additional notes (optional str)

    Returns:
        A formatted comparison table as a string.
    """
    logger.info(
        json.dumps({
            "event": "tool_call",
            "tool": "compare_tradeoffs",
            "option_a": option_a,
            "option_b": option_b,
            "criteria_count": len(criteria) if criteria else 0,
        })
    )

    if not criteria:
        return "No criteria provided for comparison."

    # Determine column widths dynamically
    col_criterion = max(len("Criterion"),    max(len(str(c.get("name", "")))    for c in criteria))
    col_a         = max(len(option_a[:30]),  max(len(str(c.get("a_value", ""))) for c in criteria))
    col_b         = max(len(option_b[:30]),  max(len(str(c.get("b_value", ""))) for c in criteria))
    col_winner    = max(len("Winner"), 6)

    # Add padding
    col_criterion += 2
    col_a         += 2
    col_b         += 2

    sep = (
        "+"
        + "-" * (col_criterion + 2)
        + "+"
        + "-" * (col_a + 2)
        + "+"
        + "-" * (col_b + 2)
        + "+"
        + "-" * (col_winner + 2)
        + "+"
    )

    def row(c: str, a: str, b: str, w: str = "") -> str:
        return (
            f"| {c:<{col_criterion}} "
            f"| {a:<{col_a}} "
            f"| {b:<{col_b}} "
            f"| {w:<{col_winner}} |"
        )

    lines: list[str] = [
        f"\n=== Trade-off Comparison: {option_a} vs {option_b} ===\n",
        sep,
        row("Criterion", option_a[:col_a], option_b[:col_b], "Winner"),
        sep,
    ]

    scores: dict[str, int] = {"A": 0, "B": 0, "tie": 0}

    for c in criteria:
        name    = str(c.get("name",    ""))
        a_val   = str(c.get("a_value", ""))
        b_val   = str(c.get("b_value", ""))
        winner  = str(c.get("winner",  "")).upper()
        notes   = str(c.get("notes",   ""))

        if winner in ("A", "B", "TIE"):
            winner_display = winner if winner != "TIE" else "Tie"
            scores[winner if winner != "TIE" else "tie"] += 1
        else:
            winner_display = ""

        lines.append(row(name, a_val, b_val, winner_display))
        if notes:
            lines.append(row(f"  ↳ {notes}", "", "", ""))

    lines.append(sep)

    # Summary
    lines.append(f"\nSummary:")
    lines.append(f"  {option_a} wins: {scores['A']} criteria")
    lines.append(f"  {option_b} wins: {scores['B']} criteria")
    lines.append(f"  Ties:            {scores['tie']} criteria")

    if scores["A"] > scores["B"]:
        lines.append(f"\n→ Recommendation: {option_a} leads on more criteria.")
    elif scores["B"] > scores["A"]:
        lines.append(f"\n→ Recommendation: {option_b} leads on more criteria.")
    else:
        lines.append("\n→ Both options are roughly equivalent — context-specific factors should decide.")

    result = "\n".join(lines)
    logger.info(
        json.dumps({
            "event": "tool_result",
            "tool": "compare_tradeoffs",
            "score_a": scores["A"],
            "score_b": scores["B"],
        })
    )
    return result

# ---------------------------------------------------------------------------
# Strands analyst agent builder
# ---------------------------------------------------------------------------

def build_analyst_agent() -> Agent:
    """Build the Strands analyst agent with Bedrock backend and custom tools."""
    model = BedrockModel(model_id=BEDROCK_MODEL_ID)
    return Agent(
        model=model,
        system_prompt=ANALYST_SYSTEM_PROMPT,
        tools=[calculate, cost_model, compare_tradeoffs],
    )

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AnalystAgent",
    description="A2A Analyst Sub-Agent — calculations, cost modeling, trade-off analysis",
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
    Accepts an analysis task, invokes the Strands analyst agent with tools,
    and returns the result as an A2AResponse.
    """
    task_id   = request.id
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
        analyst = build_analyst_agent()
        response = analyst(user_text)
        result_text = str(response)
        status = "completed"
        logger.info(
            json.dumps({
                "event": "task_complete",
                "task_id": task_id,
                "response_len": len(result_text),
                "elapsed_seconds": round(time.monotonic() - start_time, 3),
            })
        )
    except Exception as exc:
        logger.error(
            json.dumps({
                "event": "task_error",
                "task_id": task_id,
                "error": str(exc),
                "elapsed_seconds": round(time.monotonic() - start_time, 3),
            })
        )
        result_text = f"Analysis error: {exc}"
        status = "error"

    elapsed = round(time.monotonic() - start_time, 3)

    return A2AResponse(
        id=task_id,
        status=status,
        message=A2AMessage(
            role="agent",
            parts=[MessagePart(text=result_text)],
        ),
        metadata={
            "agent": "AnalystAgent",
            "elapsed_seconds": elapsed,
            "model": BEDROCK_MODEL_ID,
        },
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "agent": "AnalystAgent"}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
