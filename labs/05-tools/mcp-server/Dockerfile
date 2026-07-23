# Multi-stage Dockerfile for MCP Server
# Stage 1: Builder — install dependencies
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install into a prefix
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install \
    fastapi \
    "uvicorn[standard]" \
    requests \
    beautifulsoup4 \
    duckduckgo-search \
    sympy

# Stage 2: Runtime — minimal image
FROM python:3.11-slim AS runtime

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Create non-root user and group
RUN groupadd --gid 1001 mcpgroup && \
    useradd --uid 1001 --gid mcpgroup --no-create-home --shell /bin/false mcpuser

WORKDIR /app

# Copy application code
COPY server.py .
COPY tools/ ./tools/

# Set ownership
RUN chown -R mcpuser:mcpgroup /app

# Switch to non-root user
USER mcpuser

# Expose MCP server port
EXPOSE 3000

# Security: read-only root filesystem is enforced at runtime via Kubernetes/Docker flags.
# /tmp is provided as a tmpfs mount at runtime (see agent-with-mcp.yaml).

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:3000/')" || exit 1

# Start the MCP server
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "3000", "--log-level", "info"]
