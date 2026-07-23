#!/usr/bin/env python3
"""
Module 6 — Track B: RAG with Amazon Bedrock Knowledge Bases
============================================================
Implements the full RAG pipeline using AWS managed services:
  • Amazon Bedrock Knowledge Base for document storage + retrieval
  • Amazon Titan Embeddings v2 for embedding
  • RetrieveAndGenerate API for single-call RAG
  • Strands agent tool wrapping the KB retrieval

Contrast with Track A (ingest_pipeline.py + Milvus) to understand
the ops complexity trade-off.

Usage:
    python rag_track_b.py --kb-id <KNOWLEDGE_BASE_ID>
    python rag_track_b.py --kb-id <KB_ID> --model-id anthropic.claude-3-5-sonnet-20241022-v2:0
    python rag_track_b.py --demo-only   # runs with a mock KB for workshop demo
"""

import argparse
import json
import os
import sys
import time
from typing import Any

import boto3
from botocore.exceptions import ClientError

# ── Strands agent import ────────────────────────────────────────────────────
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "02-agents"))
try:
    from agent_track_b import TrackBAgent
    _AGENT_AVAILABLE = True
except ImportError:
    _AGENT_AVAILABLE = False


# ── Bedrock Knowledge Base client ──────────────────────────────────────────

class BedrockKnowledgeBase:
    """
    Wrapper around Amazon Bedrock Knowledge Base retrieval APIs.

    Two retrieval modes:
      retrieve()             — returns raw chunks with scores (Track B equivalent
                               of Milvus collection.search())
      retrieve_and_generate() — end-to-end RAG in a single API call; Bedrock
                               handles context injection and generation
    """

    def __init__(
        self,
        knowledge_base_id: str,
        model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0",
        region: str = "us-east-1",
    ) -> None:
        self.kb_id    = knowledge_base_id
        self.model_id = model_id
        self.region   = region
        self._runtime = boto3.client("bedrock-agent-runtime", region_name=region)
        self._bedrock = boto3.client("bedrock-agent",         region_name=region)
        print(f"✅ BedrockKnowledgeBase initialised (kb_id={knowledge_base_id})")

    # ── retrieve: raw chunks ────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Semantic search over the Knowledge Base.
        Returns top_k chunks with content, source URI, and relevance score.

        Equivalent to Track A:
            collection.search(data=[query_embedding], ..., limit=top_k)
        """
        try:
            response = self._runtime.retrieve(
                knowledgeBaseId=self.kb_id,
                retrievalQuery={"text": query},
                retrievalConfiguration={
                    "vectorSearchConfiguration": {
                        "numberOfResults": top_k,
                        "overrideSearchType": "HYBRID",   # BM25 + dense — best of both
                    }
                },
            )
        except ClientError as exc:
            print(f"❌ retrieve() failed: {exc}")
            return []

        chunks = []
        for result in response.get("retrievalResults", []):
            chunks.append(
                {
                    "content":   result["content"]["text"],
                    "source_uri": result["location"].get("s3Location", {}).get("uri", ""),
                    "score":     result.get("score", 0.0),
                    "metadata":  result.get("metadata", {}),
                }
            )

        print(f"✅ Retrieved {len(chunks)} chunks for: {query[:60]}...")
        return chunks

    # ── retrieve_and_generate: single-call RAG ──────────────────────────────

    def retrieve_and_generate(
        self,
        query: str,
        session_id: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """
        Single-call RAG: retrieve context + generate response in one API call.

        This is the key Track B advantage — no separate embedding, retrieval,
        prompt construction, or generation steps. Bedrock manages the full chain.

        Equivalent to Track A:
            chunks = collection.search(...)
            prompt = build_prompt(query, chunks)
            response = llm(prompt)
        """
        request: dict[str, Any] = {
            "input":              {"text": query},
            "retrieveAndGenerateConfiguration": {
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": self.kb_id,
                    "modelArn": f"arn:aws:bedrock:{self.region}::foundation-model/{self.model_id}",
                    "retrievalConfiguration": {
                        "vectorSearchConfiguration": {
                            "numberOfResults": top_k,
                            "overrideSearchType": "HYBRID",
                        }
                    },
                    "generationConfiguration": {
                        "promptTemplate": {
                            "textPromptTemplate": (
                                "You are a knowledgeable AI assistant for AWS infrastructure. "
                                "Use the retrieved context to answer the question accurately. "
                                "Always cite the source document when referencing specific facts.\n\n"
                                "$search_results$\n\n"
                                "Question: $query$\n\n"
                                "Answer (with citations):"
                            )
                        },
                        "inferenceConfig": {
                            "textInferenceConfig": {
                                "maxTokens":   1024,
                                "temperature": 0.1,   # low temp for factual answers
                                "topP":        0.9,
                            }
                        },
                    },
                },
            },
        }

        if session_id:
            request["sessionId"] = session_id

        try:
            t0       = time.perf_counter()
            response = self._runtime.retrieve_and_generate(**request)
            latency  = (time.perf_counter() - t0) * 1000

            output     = response["output"]["text"]
            citations  = self._parse_citations(response.get("citations", []))
            session_id = response.get("sessionId", session_id)

            print(f"✅ RAG complete in {latency:.0f}ms — {len(citations)} citation(s)")

            return {
                "query":      query,
                "response":   output,
                "citations":  citations,
                "session_id": session_id,
                "latency_ms": int(latency),
            }

        except ClientError as exc:
            print(f"❌ retrieve_and_generate() failed: {exc}")
            return {"query": query, "response": f"Error: {exc}",
                    "citations": [], "session_id": None, "latency_ms": 0}

    # ── helpers ─────────────────────────────────────────────────────────────

    def _parse_citations(self, raw_citations: list) -> list[dict[str, Any]]:
        """Flatten the nested Bedrock citation structure into a simple list."""
        citations = []
        for cite in raw_citations:
            for ref in cite.get("retrievedReferences", []):
                citations.append(
                    {
                        "text":   ref["content"]["text"][:300],
                        "source": ref["location"].get("s3Location", {}).get("uri", ""),
                        "score":  ref.get("score", 0.0),
                    }
                )
        return citations


# ── Strands agent tool wrapping KB retrieval ────────────────────────────────

def build_rag_agent(kb: BedrockKnowledgeBase, model_id: str, region: str) -> "TrackBAgent":
    """
    Build a Strands agent with a KB-backed search tool.

    In production replace the lambda with a proper @tool decorated function
    from the Strands SDK once installed.
    """

    def search_aws_docs(query: str) -> str:
        """
        Search AWS documentation for relevant information.
        Args:
            query: The search query
        Returns:
            Relevant documentation passages with source citations
        """
        chunks = kb.retrieve(query, top_k=5)
        if not chunks:
            return "No relevant documentation found."
        parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk["source_uri"].split("/")[-1] if chunk["source_uri"] else "unknown"
            parts.append(
                f"[{i}] (score={chunk['score']:.3f}, source={source})\n{chunk['content'][:400]}"
            )
        return "\n\n".join(parts)

    search_aws_docs.__name__ = "search_aws_docs"

    if _AGENT_AVAILABLE:
        agent = TrackBAgent(model_id=model_id, region=region)
        # Inject KB search tool alongside existing tools
        agent.agent.tools["search_aws_docs"] = search_aws_docs
        return agent
    return None


# ── Mock KB for workshop demo (no real AWS account needed) ──────────────────

class MockBedrockKnowledgeBase:
    """
    Returns realistic-looking responses without hitting real AWS APIs.
    Used when --demo-only flag is set or KB_ID is not configured.
    """

    KB_CONTENT = {
        "eks": (
            "Amazon EKS is a managed Kubernetes service. It runs and scales the Kubernetes "
            "control plane across multiple AWS Availability Zones. IRSA (IAM Roles for Service "
            "Accounts) maps K8s service accounts to IAM roles, eliminating the need for static "
            "credentials in pods. Source: eks/userguide/what-is-eks.html"
        ),
        "bedrock": (
            "Amazon Bedrock is a fully managed service offering foundation models from Anthropic, "
            "Meta, Mistral, and Amazon via a single API. Knowledge Bases handles chunking, "
            "embedding (Titan Embeddings v2), and storage in a supported vector database. "
            "Source: bedrock/userguide/what-is-bedrock.html"
        ),
        "inferentia": (
            "AWS Inferentia2 delivers up to 70% cost savings vs GPU instances for inference. "
            "inf2.xlarge: 1 chip, 4 vCPUs, 16 GB RAM. Neuron SDK integrates with PyTorch via "
            "torch_neuronx. vLLM supports Inferentia2 through the Neuron backend. "
            "Source: dlami/tutorial-inferentia-launching.html"
        ),
        "vllm": (
            "vLLM's PagedAttention divides the KV cache into fixed-size blocks, eliminating "
            "memory fragmentation and improving GPU/Neuron utilization by up to 24x. "
            "Set --tensor-parallel-size N for TP across N accelerators. "
            "Source: vllm-docs/serving/distributed_serving.html"
        ),
    }

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        q = query.lower()
        results = []
        for keyword, content in self.KB_CONTENT.items():
            if keyword in q or any(w in q for w in keyword.split()):
                results.append(
                    {"content": content, "source_uri": f"s3://workshop-docs/{keyword}.txt",
                     "score": 0.92, "metadata": {}}
                )
        if not results:
            results = [{"content": list(self.KB_CONTENT.values())[0],
                        "source_uri": "s3://workshop-docs/overview.txt",
                        "score": 0.65, "metadata": {}}]
        return results[:top_k]

    def retrieve_and_generate(self, query: str, **_kwargs) -> dict:
        chunks = self.retrieve(query)
        context = "\n".join(c["content"] for c in chunks)
        return {
            "query":      query,
            "response":   f"[Mock RAG] Based on the documentation:\n\n{context[:500]}",
            "citations":  [{"text": c["content"][:100], "source": c["source_uri"], "score": c["score"]}
                           for c in chunks],
            "session_id": f"mock-{int(time.time())}",
            "latency_ms": 42,
        }


# ── Demo runner ─────────────────────────────────────────────────────────────

def run_demo(kb: "BedrockKnowledgeBase | MockBedrockKnowledgeBase", model_id: str, region: str) -> None:
    print("\n🚀 Track B RAG Demo — Bedrock Knowledge Bases")
    print("=" * 60)

    queries = [
        "How does Amazon EKS handle Kubernetes control plane availability?",
        "What are the main benefits of using vLLM on AWS Inferentia2?",
        "How do I configure IRSA for Bedrock access from EKS pods?",
        "What is the difference between Bedrock Knowledge Bases and Milvus?",
    ]

    session_id: str | None = None

    for i, query in enumerate(queries, 1):
        print(f"\n── Query {i}/{len(queries)} ──")
        print(f"Q: {query}")

        # ── Mode 1: retrieve() — show raw chunks ──────────────────────
        if i == 1:
            print("\n📦 [retrieve() mode — raw chunks]")
            chunks = kb.retrieve(query, top_k=3)
            for j, chunk in enumerate(chunks, 1):
                print(f"  Chunk {j} (score={chunk['score']:.3f}): "
                      f"{chunk['content'][:120]}...")

        # ── Mode 2: retrieve_and_generate() — full RAG ────────────────
        print("\n🤖 [retrieve_and_generate() mode — full RAG]")
        result = kb.retrieve_and_generate(query, session_id=session_id, top_k=3)
        session_id = result.get("session_id")   # maintain session across turns

        print(f"A: {result['response'][:300]}{'...' if len(result['response']) > 300 else ''}")
        print(f"Latency: {result['latency_ms']} ms  |  Citations: {len(result['citations'])}")

        for k, cite in enumerate(result["citations"][:2], 1):
            src = cite["source"].split("/")[-1]
            print(f"  [{k}] {src}: {cite['text'][:80]}...")

    # ── Comparison summary ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("📊 Track A vs Track B RAG Comparison:")
    print()
    print(f"{'Aspect':<28} {'Track A (Milvus)':<28} {'Track B (Bedrock KB)'}")
    print("-" * 84)
    rows = [
        ("Setup time",          "~30 min (Helm + ingest)", "~5 min (console/CLI)"),
        ("Embedding model",     "all-MiniLM-L6-v2 (local)", "Titan Embeddings v2 (managed)"),
        ("Search type",         "Dense vector (IVF_FLAT)", "Hybrid BM25 + dense"),
        ("Single-call RAG",     "No — 3 steps manual",    "Yes — RetrieveAndGenerate"),
        ("Session continuity",  "Manual (session_id dict)","Built-in session_id"),
        ("Operational burden",  "You manage all",          "AWS manages all"),
        ("Data residency",      "Full control (in VPC)",   "VPC endpoint available"),
        ("Cost (1M queries)",   "~$20 (infra amortised)",  "~$40–80 (per-call pricing)"),
        ("Customisation",       "Full schema control",     "Limited to KB settings"),
    ]
    for aspect, track_a, track_b in rows:
        print(f"  {aspect:<26} {track_a:<28} {track_b}")

    print("\n✅ Track B RAG demo complete!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track B RAG — Bedrock Knowledge Bases"
    )
    parser.add_argument("--kb-id",    default=os.getenv("KB_ID"),
                        help="Bedrock Knowledge Base ID")
    parser.add_argument("--model-id", default=os.getenv("BEDROCK_MODEL_ID",
                        "anthropic.claude-3-5-sonnet-20241022-v2:0"))
    parser.add_argument("--region",   default=os.getenv("AWS_DEFAULT_REGION", "us-east-1"))
    parser.add_argument("--top-k",    type=int, default=5)
    parser.add_argument("--demo-only", action="store_true",
                        help="Use mock KB (no AWS account required)")
    args = parser.parse_args()

    if args.demo_only or not args.kb_id:
        print("ℹ️  Running in demo mode (mock Knowledge Base)")
        kb = MockBedrockKnowledgeBase()
    else:
        kb = BedrockKnowledgeBase(
            knowledge_base_id=args.kb_id,
            model_id=args.model_id,
            region=args.region,
        )

    run_demo(kb, args.model_id, args.region)


if __name__ == "__main__":
    main()
