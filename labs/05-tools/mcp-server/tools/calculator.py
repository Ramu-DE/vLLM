"""
calculator tool
---------------
Safely evaluates mathematical expressions using SymPy's sympify.
Supports: arithmetic operators, sqrt, log, exp, sin, cos, tan, pi, e.
"""

import logging
import re

logger = logging.getLogger("mcp-server.tools.calculator")

# Forbidden substrings — block any attempt at code injection
_UNSAFE_PATTERNS: list[str] = [
    "__import__",
    "__builtins__",
    "__class__",
    "__globals__",
    "exec",
    "eval",
    "compile",
    "open",
    "os.",
    "sys.",
    "subprocess",
    "importlib",
    "getattr",
    "setattr",
    "delattr",
    "globals(",
    "locals(",
    "vars(",
    "dir(",
]

# Allowed SymPy symbols for the evaluation namespace
_SYMPY_NAMESPACE: dict = {}  # populated lazily on first call


def _build_namespace() -> dict:
    """Build the safe SymPy evaluation namespace (called once)."""
    import sympy as sp  # noqa: PLC0415

    return {
        # Arithmetic / algebra
        "sqrt": sp.sqrt,
        "Abs": sp.Abs,
        "abs": sp.Abs,
        "factorial": sp.factorial,
        "ceiling": sp.ceiling,
        "floor": sp.floor,
        "round": round,
        # Exponential / logarithm
        "exp": sp.exp,
        "log": sp.log,
        "log2": lambda x: sp.log(x, 2),
        "log10": lambda x: sp.log(x, 10),
        # Trigonometry
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "atan2": sp.atan2,
        # Hyperbolic
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        # Constants
        "pi": sp.pi,
        "e": sp.E,
        "E": sp.E,
        "inf": sp.oo,
        "oo": sp.oo,
        # Power
        "pow": sp.Pow,
    }


def _check_safety(expression: str) -> None:
    """
    Scan the expression for unsafe keywords / patterns.

    Raises:
        ValueError: If any unsafe pattern is detected.
    """
    lowered = expression.lower()
    for pattern in _UNSAFE_PATTERNS:
        if pattern.lower() in lowered:
            raise ValueError(
                f"Unsafe expression: contains forbidden keyword '{pattern}'."
            )

    # Also block expressions that look like attribute access on unknown objects
    # e.g. "os.system", "sys.exit"
    if re.search(r"\b\w+\s*\.\s*\w+\s*\(", expression):
        # Allow common math-style calls that are in our namespace names
        # (none of the allowed names contain a dot)
        raise ValueError(
            "Unsafe expression: method calls on objects are not allowed."
        )


def calculate(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.

    Supported operations:
        - Basic arithmetic: +, -, *, /, **, %
        - Functions: sqrt, log, log2, log10, exp, abs, factorial, ceiling, floor
        - Trigonometry: sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, tanh
        - Constants: pi, e (or E)

    Args:
        expression: A string containing a mathematical expression.

    Returns:
        The numeric result as a string (float if possible, else symbolic string).

    Raises:
        ValueError: For empty input, unsafe patterns, or non-mathematical input.
        ArithmeticError: For mathematical errors (division by zero, etc.).
    """
    global _SYMPY_NAMESPACE  # noqa: PLW0603

    if not expression or not expression.strip():
        raise ValueError("The 'expression' argument must be a non-empty string.")

    expression = expression.strip()
    logger.info("Evaluating expression: %r", expression)

    # Safety check before any evaluation
    _check_safety(expression)

    # Build namespace once
    if not _SYMPY_NAMESPACE:
        _SYMPY_NAMESPACE = _build_namespace()

    try:
        import sympy as sp  # noqa: PLC0415

        # sympify with our restricted local namespace
        parsed = sp.sympify(expression, locals=_SYMPY_NAMESPACE)

        # Attempt numeric evaluation
        numeric = parsed.evalf()

        # Return as plain float string if it's a number, else symbolic form
        if numeric.is_number:
            float_val = float(numeric)
            # Avoid -0.0
            if float_val == 0.0:
                float_val = 0.0
            result_str = f"{float_val:g}"
            logger.info("Expression %r => %s", expression, result_str)
            return result_str

        # Symbolic result (e.g. an unevaluated integral or symbolic expression)
        result_str = str(numeric)
        logger.info("Expression %r => %s (symbolic)", expression, result_str)
        return result_str

    except sp.SympifyError as exc:
        logger.warning("Failed to parse expression %r: %s", expression, exc)
        raise ValueError(
            f"Could not parse expression: {expression!r}. "
            "Please use standard mathematical notation."
        ) from exc
    except ZeroDivisionError as exc:
        logger.warning("Division by zero in expression %r", expression)
        raise ArithmeticError(f"Division by zero in expression: {expression!r}") from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected error evaluating %r: %s", expression, exc)
        raise ValueError(
            f"Could not evaluate expression {expression!r}: {exc}"
        ) from exc
