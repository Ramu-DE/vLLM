#!/usr/bin/env python3
"""
Module 4 — Track B: Observability with AWS CloudWatch + X-Ray
=============================================================
Instruments the Strands agent (Bedrock backend) with:
  • AWS X-Ray   — distributed tracing for every agent call and tool invocation
  • CloudWatch  — custom metrics: latency, token usage, tool call counts, errors
  • Structured JSON logs → CloudWatch Logs

Usage (inside EKS pod with IRSA):
    python observe_track_b.py
    python observe_track_b.py --region us-west-2 --namespace Workshop/Agents
"""

import argparse
import json
import logging
import os
import sys
import time
import uuid
from typing import Any

import boto3
from botocore.exceptions import ClientError

# ── X-Ray SDK ──────────────────────────────────────────────────────────────
try:
    from aws_xray_sdk.core import patch_all, xray_recorder
    from aws_xray_sdk.core.models.segment import Segment
    _XRAY_AVAILABLE = True
    patch_all()  # auto-instrument boto3, requests, httpx
except ImportError:
    _XRAY_AVAILABLE = False
    print("[WARN] aws-xray-sdk not installed — tracing disabled. "
          "Install: pip install aws-xray-sdk")

# ── Agent imports (same mock as track A — swap for real Strands in production) ──
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "02-agents"))
try:
    from agent_track_b import TrackBAgent
    _AGENT_AVAILABLE = True
except ImportError:
    _AGENT_AVAILABLE = False
    print("[WARN] agent_track_b not importable — running standalone demo")

# ── Structured logging → CloudWatch Logs ───────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,
    format="%(message)s",           # raw JSON — CloudWatch will parse it
)
logger = logging.getLogger("observe_track_b")


def _log(event: str, **kwargs: Any) -> None:
    """Emit a structured JSON log line (picked up by CloudWatch Logs agent)."""
    record = {"timestamp": time.time(), "event": event, **kwargs}
    logger.info(json.dumps(record))


# ── CloudWatch metrics helper ───────────────────────────────────────────────

class CloudWatchMetrics:
    """Thin wrapper around boto3 CloudWatch for custom metric emission."""

    def __init__(self, namespace: str, region: str, dimensions: list[dict]) -> None:
        self.namespace  = namespace
        self.dimensions = dimensions
        try:
            self.cw = boto3.client("cloudwatch", region_name=region)
            _log("cloudwatch_init", namespace=namespace, region=region)
        except Exception as exc:
            _log("cloudwatch_init_error", error=str(exc))
            self.cw = None

    def put(self, name: str, value: float, unit: str = "None") -> None:
        """Emit a single metric data point."""
        if not self.cw:
            _log("metric_skipped", metric=name, value=value, reason="no_client")
            return
        try:
            self.cw.put_metric_data(
                Namespace=self.namespace,
                MetricData=[
                    {
                        "MetricName": name,
                        "Dimensions": self.dimensions,
                        "Value": value,
                        "Unit": unit,
                        "Timestamp": time.time(),
                    }
                ],
            )
            _log("metric_emitted", metric=name, value=value, unit=unit)
        except ClientError as exc:
            _log("metric_error", metric=name, error=exc.response["Error"]["Message"])

    def put_many(self, metrics: list[tuple[str, float, str]]) -> None:
        """Emit multiple metrics in a single API call (max 20 per call)."""
        if not self.cw:
            return
        data = [
            {
                "MetricName": name,
                "Dimensions": self.dimensions,
                "Value": value,
                "Unit": unit,
                "Timestamp": time.time(),
            }
            for name, value, unit in metrics
        ]
        # Batch into groups of 20 (CloudWatch limit)
        for i in range(0, len(data), 20):
            batch = data[i : i + 20]
            try:
                self.cw.put_metric_data(Namespace=self.namespace, MetricData=batch)
            except ClientError as exc:
                _log("batch_metric_error", error=exc.response["Error"]["Message"])


# ── X-Ray instrumentation helpers ──────────────────────────────────────────

def _begin_segment(name: str, trace_id: str | None = None) -> "Segment | None":
    if not _XRAY_AVAILABLE:
        return None
    try:
        seg = xray_recorder.begin_segment(
            name=name,
            traceid=trace_id or f"1-{int(time.time()):08x}-{uuid.uuid4().hex[:24]}",
        )
        return seg
    except Exception:
        return None


def _end_segment() -> None:
    if _XRAY_AVAILABLE:
        try:
            xray_recorder.end_segment()
        except Exception:
            pass


def _add_annotation(key: str, value: Any) -> None:
    if _XRAY_AVAILABLE:
        try:
            xray_recorder.current_segment().put_annotation(key, str(value))
        except Exception:
            pass


def _add_metadata(key: str, value: Any, namespace: str = "agent") -> None:
    if _XRAY_AVAILABLE:
        try:
            xray_recorder.current_segment().put_metadata(key, value, namespace)
        except Exception:
            pass


# ── Instrumented agent runner ───────────────────────────────────────────────

class InstrumentedBedrockAgent:
    """
    Wraps TrackBAgent (Bedrock backend) with CloudWatch + X-Ray instrumentation.

    For each agent.run() call it:
      1. Opens an X-Ray segment with trace_id annotation
      2. Measures wall-clock latency
      3. Emits CloudWatch metrics: AgentLatencyMs, TotalTokens, ToolCallCount, ErrorCount
      4. Emits a structured log line for every call
      5. Closes the X-Ray segment (even on error)
    """

    def __init__(
        self,
        model_id: str,
        region: str,
        cw_namespace: str,
        cw_dimensions: list[dict],
    ) -> None:
        self.model_id = model_id
        self.region   = region
        self.metrics  = CloudWatchMetrics(cw_namespace, region, cw_dimensions)

        if _AGENT_AVAILABLE:
            self.agent = TrackBAgent(model_id=model_id, region=region)
        else:
            self.agent = None
            _log("agent_unavailable", model_id=model_id)

    # ── public interface ────────────────────────────────────────────────────

    def run(self, query: str) -> dict[str, Any]:
        """Run the agent and record full telemetry."""
        trace_id  = f"1-{int(time.time()):08x}-{uuid.uuid4().hex[:24]}"
        segment   = _begin_segment("bedrock-agent-call", trace_id=trace_id)
        start     = time.perf_counter()
        error     = None
        result: dict[str, Any] = {}

        try:
            _add_annotation("model_id", self.model_id)
            _add_annotation("query_length", len(query))

            # ── sub-segment: LLM inference ──────────────────────────────
            if _XRAY_AVAILABLE:
                with xray_recorder.in_subsegment("bedrock-inference") as sub:
                    sub.put_annotation("model", self.model_id)
                    result = self._call_agent(query)
            else:
                result = self._call_agent(query)

            # ── annotate tools used ─────────────────────────────────────
            tools_used = [t["tool"] for t in result.get("tools_used", [])]
            _add_annotation("tools_used", ",".join(tools_used) or "none")
            _add_metadata("tool_calls", result.get("tools_used", []))
            _add_metadata("token_usage", result.get("token_usage", {}))

        except Exception as exc:
            error = str(exc)
            _add_annotation("error", error)
            _log("agent_error", trace_id=trace_id, query=query[:120], error=error)
            result = {"query": query, "response": f"Error: {error}",
                      "tools_used": [], "token_usage": {}, "latency_ms": 0}

        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            result["latency_ms"] = int(elapsed_ms)
            _end_segment()

        # ── emit CloudWatch metrics ─────────────────────────────────────
        token_usage  = result.get("token_usage", {})
        total_tokens = token_usage.get("total_tokens", 0)
        tool_count   = len(result.get("tools_used", []))

        self.metrics.put_many([
            ("AgentLatencyMs",  elapsed_ms,   "Milliseconds"),
            ("TotalTokens",     total_tokens,  "Count"),
            ("ToolCallCount",   tool_count,    "Count"),
            ("ErrorCount",      1 if error else 0, "Count"),
            ("PromptTokens",    token_usage.get("prompt_tokens", 0),     "Count"),
            ("CompletionTokens",token_usage.get("completion_tokens", 0), "Count"),
        ])

        # ── structured log ──────────────────────────────────────────────
        _log(
            "agent_call_complete",
            trace_id=trace_id,
            model_id=self.model_id,
            query=query[:120],
            latency_ms=int(elapsed_ms),
            total_tokens=total_tokens,
            tool_count=tool_count,
            error=error,
        )

        return result

    # ── private ─────────────────────────────────────────────────────────────

    def _call_agent(self, query: str) -> dict[str, Any]:
        if self.agent:
            return self.agent.agent.run(query)
        # Fallback mock result when agent isn't available
        time.sleep(0.05)
        return {
            "query":       query,
            "response":    f"[Mock Bedrock] Answer for: {query}",
            "tools_used":  [],
            "token_usage": {"prompt_tokens": 50, "completion_tokens": 80, "total_tokens": 130},
        }


# ── CloudWatch dashboard JSON definition ────────────────────────────────────

def _dashboard_body(namespace: str, region: str) -> str:
    """Return CloudWatch dashboard JSON for the agent metrics."""
    return json.dumps({
        "widgets": [
            {
                "type": "metric",
                "width": 12, "height": 6,
                "properties": {
                    "title": "Agent Latency (p50 / p95 / p99)",
                    "view": "timeSeries",
                    "metrics": [
                        [namespace, "AgentLatencyMs", "Track", "B", {"stat": "p50",  "label": "p50"}],
                        [namespace, "AgentLatencyMs", "Track", "B", {"stat": "p95",  "label": "p95"}],
                        [namespace, "AgentLatencyMs", "Track", "B", {"stat": "p99",  "label": "p99"}],
                    ],
                    "period": 60,
                    "region": region,
                    "yAxis": {"left": {"label": "ms"}},
                },
            },
            {
                "type": "metric",
                "width": 6, "height": 6,
                "properties": {
                    "title": "Token Usage",
                    "view": "timeSeries",
                    "metrics": [
                        [namespace, "TotalTokens",      "Track", "B", {"stat": "Sum", "label": "Total"}],
                        [namespace, "PromptTokens",     "Track", "B", {"stat": "Sum", "label": "Prompt"}],
                        [namespace, "CompletionTokens", "Track", "B", {"stat": "Sum", "label": "Completion"}],
                    ],
                    "period": 300,
                    "region": region,
                },
            },
            {
                "type": "metric",
                "width": 6, "height": 6,
                "properties": {
                    "title": "Tool Calls & Errors",
                    "view": "timeSeries",
                    "metrics": [
                        [namespace, "ToolCallCount", "Track", "B", {"stat": "Sum", "color": "#2ca02c"}],
                        [namespace, "ErrorCount",    "Track", "B", {"stat": "Sum", "color": "#d62728"}],
                    ],
                    "period": 60,
                    "region": region,
                },
            },
        ]
    })


def create_cloudwatch_dashboard(namespace: str, region: str) -> None:
    """Create (or update) a CloudWatch dashboard for Track B agent metrics."""
    cw = boto3.client("cloudwatch", region_name=region)
    dashboard_name = "MAI-Workshop-TrackB-Agents"
    try:
        cw.put_dashboard(
            DashboardName=dashboard_name,
            DashboardBody=_dashboard_body(namespace, region),
        )
        _log("dashboard_created", name=dashboard_name, namespace=namespace)
        print(f"✅ CloudWatch dashboard created: {dashboard_name}")
    except ClientError as exc:
        _log("dashboard_error", error=exc.response["Error"]["Message"])
        print(f"⚠️  Dashboard creation failed: {exc}")


# ── CloudWatch Alarms ────────────────────────────────────────────────────────

def create_alarms(namespace: str, region: str, sns_topic_arn: str | None = None) -> None:
    """
    Create CloudWatch alarms for:
      • p95 latency > 30 000 ms
      • Error rate > 5 % (ErrorCount / total calls)
    """
    cw = boto3.client("cloudwatch", region_name=region)
    alarms = [
        {
            "AlarmName":           "AgentLatencyP95-High",
            "AlarmDescription":    "p95 agent latency exceeded 30 seconds",
            "Namespace":           namespace,
            "MetricName":          "AgentLatencyMs",
            "Dimensions":          [{"Name": "Track", "Value": "B"}],
            "Statistic":           "p95",
            "Period":              300,
            "EvaluationPeriods":   2,
            "Threshold":           30_000,
            "ComparisonOperator":  "GreaterThanThreshold",
            "TreatMissingData":    "notBreaching",
        },
        {
            "AlarmName":           "AgentErrorRate-High",
            "AlarmDescription":    "Agent error count exceeded threshold",
            "Namespace":           namespace,
            "MetricName":          "ErrorCount",
            "Dimensions":          [{"Name": "Track", "Value": "B"}],
            "Statistic":           "Sum",
            "Period":              60,
            "EvaluationPeriods":   3,
            "Threshold":           5,
            "ComparisonOperator":  "GreaterThanOrEqualToThreshold",
            "TreatMissingData":    "notBreaching",
        },
    ]

    for alarm_cfg in alarms:
        if sns_topic_arn:
            alarm_cfg["AlarmActions"]   = [sns_topic_arn]
            alarm_cfg["OKActions"]      = [sns_topic_arn]
        try:
            cw.put_metric_alarm(**alarm_cfg)
            print(f"✅ Alarm created: {alarm_cfg['AlarmName']}")
        except ClientError as exc:
            print(f"⚠️  Alarm failed ({alarm_cfg['AlarmName']}): {exc}")


# ── Main demo ────────────────────────────────────────────────────────────────

def run_demo(
    model_id:  str,
    region:    str,
    namespace: str,
    create_dashboard: bool,
) -> None:
    dimensions = [{"Name": "Track", "Value": "B"}, {"Name": "Model", "Value": model_id}]
    agent = InstrumentedBedrockAgent(
        model_id=model_id,
        region=region,
        cw_namespace=namespace,
        cw_dimensions=dimensions,
    )

    if create_dashboard:
        create_cloudwatch_dashboard(namespace, region)
        create_alarms(namespace, region)

    demo_queries = [
        "What is vLLM and why is it useful for Inferentia?",
        "Calculate compound interest on $10000 at 5% for 3 years",
        "What time is it and summarize what Amazon EKS does",
    ]

    print("\n🚀 Track B — CloudWatch + X-Ray Observability Demo")
    print("=" * 60)

    all_results = []
    for i, query in enumerate(demo_queries, 1):
        print(f"\n── Query {i}/{len(demo_queries)} ──")
        print(f"Query : {query}")
        result = agent.run(query)
        all_results.append(result)
        print(f"Answer: {result['response'][:200]}{'...' if len(result['response']) > 200 else ''}")
        print(f"Latency: {result['latency_ms']} ms  |  "
              f"Tokens: {result.get('token_usage', {}).get('total_tokens', 'n/a')}  |  "
              f"Tools: {len(result.get('tools_used', []))}")

    # Summary
    avg_latency = sum(r["latency_ms"] for r in all_results) / len(all_results)
    total_tokens = sum(r.get("token_usage", {}).get("total_tokens", 0) for r in all_results)
    print(f"\n{'='*60}")
    print(f"Queries    : {len(all_results)}")
    print(f"Avg latency: {avg_latency:.0f} ms")
    print(f"Total tokens: {total_tokens}")
    print(f"\nMetrics emitted to CloudWatch namespace: {namespace}")
    if _XRAY_AVAILABLE:
        print("X-Ray traces available in AWS Console → X-Ray → Traces")
    else:
        print("⚠️  Install aws-xray-sdk for distributed tracing support")
    print("\n✅ Track B observability demo complete!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track B Observability — CloudWatch + X-Ray"
    )
    parser.add_argument("--model-id",  default=os.getenv("BEDROCK_MODEL_ID",
        "anthropic.claude-3-5-sonnet-20241022-v2:0"))
    parser.add_argument("--region",    default=os.getenv("AWS_DEFAULT_REGION", "us-east-1"))
    parser.add_argument("--namespace", default=os.getenv("CW_NAMESPACE", "Workshop/Agents"))
    parser.add_argument("--create-dashboard", action="store_true",
                        help="Create CloudWatch dashboard and alarms")
    args = parser.parse_args()

    run_demo(
        model_id=args.model_id,
        region=args.region,
        namespace=args.namespace,
        create_dashboard=args.create_dashboard,
    )


if __name__ == "__main__":
    main()
