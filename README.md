# Building Production-Ready AI Agents on Amazon EKS
## vLLM + Strands Agents SDK Workshop

> A full-day hands-on workshop teaching how to build, deploy, and operate production AI agents on Amazon EKS — twice. Once with a fully open-source stack, then with AWS managed services. Experience both paths; understand the trade-offs.

---

## Overview

This workshop runs two parallel tracks sharing the same agent business logic but differing in infrastructure:

- **Track A (Open-Source):** vLLM on AWS Inferentia + Milvus + Langfuse + MCP servers
- **Track B (AWS Managed):** Amazon Bedrock + AgentCore Memory + CloudWatch/X-Ray + AgentCore Code Interpreter

Both tracks use the **Strands Agents SDK** and the **A2A (Agent-to-Agent) protocol**, so participants swap backends by changing 3 lines of code.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                       AMAZON EKS CLUSTER                            │
│                                                                     │
│  ┌────────────────────────────┐  ┌────────────────────────────┐    │
│  │   TRACK A: OPEN-SOURCE     │  │   TRACK B: AWS MANAGED     │    │
│  │                            │  │                            │    │
│  │  Inference:  vLLM          │  │  Inference:  Bedrock       │    │
│  │  (AWS Inferentia inf2)     │  │  (Claude / Llama3)         │    │
│  │                            │  │                            │    │
│  │  Memory:     Milvus        │  │  Memory:     Bedrock       │    │
│  │  (vector store on K8s)     │  │  AgentCore Memory          │    │
│  │                            │  │                            │    │
│  │  Observability: Langfuse   │  │  Observability:            │    │
│  │  (self-hosted)             │  │  CloudWatch + X-Ray        │    │
│  │                            │  │                            │    │
│  │  Tools: MCP Server         │  │  Tools: Bedrock            │    │
│  │  (K8s sidecar)             │  │  AgentCore Code Interp.    │    │
│  │                            │  │                            │    │
│  │  RAG: Milvus + MiniLM      │  │  RAG: Bedrock KB           │    │
│  │  (self-managed)            │  │  + Titan Embeddings v2     │    │
│  └────────────────────────────┘  └────────────────────────────┘    │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │           SHARED ACROSS BOTH TRACKS                         │   │
│  │   Strands Agents SDK  │  A2A Protocol  │  Agent Logic       │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### Prerequisites

| Tool | Min Version |
|---|---|
| kubectl | 1.28 |
| helm | 3.12 |
| aws-cli | 2.13 |
| python | 3.11 |
| eksctl | 0.180 (optional) |

### Setup

```bash
# 1. Configure AWS credentials
aws configure
aws eks update-kubeconfig --name ai-agents-workshop --region us-east-1

# 2. Install Python dependencies
pip install strands-agents boto3 pymilvus langfuse aws-xray-sdk \
            sentence-transformers openai fastapi uvicorn httpx

# 3. Initialise workshop infrastructure
cd labs/00-setup
bash workshop-init.sh

# 4. Verify everything is ready
python verify-setup.py
# Expected: all checks green ✅
```

### Enable Bedrock Model Access

```bash
# Ensure these models are enabled in your AWS account:
# Console → Bedrock → Model access
# - Anthropic Claude 3.5 Sonnet
# - Meta Llama 3.1 8B Instruct
aws bedrock list-foundation-models --region us-east-1 \
  --query 'modelSummaries[?modelId==`anthropic.claude-3-5-sonnet-20241022-v2:0`]'
```

---

## Workshop Modules

| # | Module | Track | Duration | Key Files |
|---|---|---|---|---|
| 0 | Environment Setup | Both | 30 min | `labs/00-setup/` |
| 1 | Deploy vLLM on Inferentia | Track A | 60 min | `labs/01-vllm/` |
| 2 | Build Agents with Strands SDK | Both | 60 min | `labs/02-agents/` |
| 3 | Memory: Milvus vs AgentCore | Both | 60 min | `labs/03-memory/` |
| 4 | Observability: Langfuse vs CloudWatch | Both | 60 min | `labs/04-observability/` |
| 5 | Tools: MCP vs Bedrock Code Interpreter | Both | 45 min | `labs/05-tools/` |
| 6 | RAG Pipeline | Both | 45 min | `labs/06-rag/` |
| 7 | Multi-Agent A2A Orchestration | Both | 60 min | `labs/07-multiagent/` |

**Total:** ~8 hours full workshop · ~4 hours core tracks only

---

## Running Individual Labs

```bash
# Module 1 — Deploy vLLM
kubectl apply -f labs/01-vllm/compile-job.yaml
kubectl wait --for=condition=complete job/llama-compile-job -n inference --timeout=600s
kubectl apply -f labs/01-vllm/vllm-deployment.yaml
kubectl apply -f labs/01-vllm/keda-scaler.yaml
python labs/01-vllm/test-inference.py

# Module 2 — Agents (Track A: vLLM / Track B: Bedrock)
python labs/02-agents/agent_track_a.py --url http://vllm-service.inference:8000
python labs/02-agents/agent_track_b.py --model-id anthropic.claude-3-5-sonnet-20241022-v2:0

# Module 3 — Memory
helm install milvus milvus/milvus -n memory -f labs/03-memory/milvus-values.yaml
python labs/03-memory/memory_track_a.py   # Milvus
python labs/03-memory/memory_track_b.py   # Bedrock AgentCore Memory

# Module 4 — Observability
python labs/04-observability/observe_track_a.py  # Langfuse
python labs/04-observability/observe_track_b.py --create-dashboard  # CloudWatch + X-Ray

# Module 5 — Tools
kubectl apply -f labs/05-tools/mcp-server/  # MCP sidecar

# Module 6 — RAG
kubectl apply -f labs/06-rag/ingest-docs-job.yaml
kubectl wait --for=condition=complete job/ingest-docs -n agents --timeout=300s
python labs/06-rag/ingest_pipeline.py --sample          # Track A (Milvus)
python labs/06-rag/rag_track_b.py --demo-only           # Track B (Bedrock KB)

# Module 7 — Multi-Agent A2A
kubectl apply -f labs/07-multiagent/a2a-deployment.yaml
kubectl wait --for=condition=available deployment/orchestrator -n agents --timeout=120s
kubectl port-forward svc/orchestrator 8080:8080 -n agents &
curl -s -X POST http://localhost:8080/a2a \
  -H 'Content-Type: application/json' \
  -d '{"message":{"role":"user","parts":[{"text":"Compare cost of vLLM on inf2.xlarge vs Bedrock Claude Sonnet for 1M tokens/day"}]}}'
```

---

## Track Comparison

| Layer | Track A (Open-Source) | Track B (AWS Managed) | Best for |
|---|---|---|---|
| Inference | vLLM on Inferentia | Amazon Bedrock | Cost: A / Ops: B |
| Memory | Milvus on K8s | Bedrock AgentCore Memory | Flexibility: A / Ops: B |
| Observability | Langfuse | CloudWatch + X-Ray | Features: A / Integration: B |
| Tools | MCP Server sidecar | Bedrock AgentCore Code Interp. | Control: A / Security: B |
| RAG | Milvus + local embeddings | Bedrock Knowledge Bases | Cost at scale: A / Setup: B |
| Setup time | ~3 hours | ~45 minutes | B wins clearly |
| Monthly cost (medium scale) | ~$800–1,200 | ~$2,000–4,000 | A wins clearly |
| Vendor lock-in | None | High | A wins clearly |
| Operational burden | High (you own everything) | Low (AWS manages) | B wins clearly |
| Customisation | Full | Limited to service limits | A wins clearly |

---

## Repository Structure

```
vLLM/
├── README.md                        ← This file
├── SPEC.md                          ← Full workshop specification
│
├── infrastructure/
│   ├── eks-cluster.yaml             ← eksctl cluster config
│   ├── namespaces.yaml
│   ├── rbac.yaml
│   ├── network-policies.yaml
│   └── irsa/
│       ├── bedrock-policy.json
│       └── s3-policy.json
│
└── labs/
    ├── 00-setup/
    │   ├── workshop-init.sh
    │   └── verify-setup.py
    ├── 01-vllm/
    │   ├── compile-job.yaml         ← Neuron model compilation
    │   ├── vllm-deployment.yaml     ← vLLM server + PVC
    │   ├── vllm-service.yaml
    │   ├── keda-scaler.yaml         ← KEDA autoscaling on Prometheus metrics
    │   └── test-inference.py
    ├── 02-agents/
    │   ├── agent_track_a.py         ← vLLM backend
    │   ├── agent_track_b.py         ← Bedrock backend
    │   └── tools.py
    ├── 03-memory/
    │   ├── milvus-values.yaml
    │   ├── memory_track_a.py        ← Milvus vector memory
    │   └── memory_track_b.py        ← Bedrock AgentCore Memory
    ├── 04-observability/
    │   ├── langfuse-values.yaml
    │   ├── observe_track_a.py       ← Langfuse instrumentation
    │   └── observe_track_b.py       ← CloudWatch + X-Ray instrumentation
    ├── 05-tools/
    │   └── mcp-server/
    │       ├── Dockerfile
    │       ├── server.py
    │       └── tools/
    ├── 06-rag/
    │   ├── ingest-docs-job.yaml
    │   ├── ingest_pipeline.py       ← Track A: Milvus ingestion
    │   └── rag_track_b.py           ← Track B: Bedrock Knowledge Base
    └── 07-multiagent/
        ├── a2a-deployment.yaml      ← K8s deployment for all 4 agents
        ├── orchestrator/orchestrator.py
        ├── researcher/researcher.py
        ├── analyst/analyst.py
        └── summarizer/summarizer.py
```

---

## Key Concepts

**vLLM** — High-throughput LLM inference server. PagedAttention eliminates KV-cache memory fragmentation. OpenAI-compatible REST API. Supports GPU, CPU, and AWS Inferentia via Neuron backend.

**Strands Agents SDK** — Declarative agent framework with built-in ReAct reasoning loop, tool registry, memory binding, and A2A protocol support. Same agent code works with vLLM or Bedrock by swapping the model provider.

**A2A Protocol** — Agent-to-Agent communication standard using JSON-RPC over HTTP. Each agent exposes `/.well-known/agent.json` (agent card) and `POST /a2a` (task endpoint). Enables multi-agent orchestration across languages and frameworks.

**KEDA** — Kubernetes Event-Driven Autoscaling. Scales deployments based on custom metrics (e.g., vLLM request queue depth from Prometheus) rather than just CPU/memory.

**IRSA** — IAM Roles for Service Accounts. Maps a Kubernetes ServiceAccount to an IAM role via EKS OIDC provider. Pods assume the role automatically — no static credentials needed.

**Milvus** — Open-source vector database. Stores embeddings with metadata. Supports IVF_FLAT, HNSW index types. pymilvus client. Inner Product (IP) metric for cosine similarity with normalised vectors.

**Langfuse** — Open-source LLM observability platform. Captures traces, spans, token usage, and latency for every LLM call. Self-hosted on K8s via Helm.

---

## Cost Estimates (Per Workshop Day)

| Track | Main Cost Driver | Estimated Cost |
|---|---|---|
| Track A (Open-Source) | 2x inf2.xlarge + 4x m5.xlarge × 8h | ~$13/day |
| Track B (AWS Managed) | ~2M Bedrock tokens + AgentCore + agents | ~$12.50/day |

> Both tracks cost approximately the same per day at workshop scale. At production scale, Track A becomes significantly cheaper due to no per-token pricing.

---

## Troubleshooting

**vLLM pod stuck in Pending**
```bash
kubectl describe pod -l app=vllm-server -n inference
# Check: Inferentia node group ready? Neuron device plugin installed?
kubectl get nodes -l aws.amazon.com/neuron-device=true
```

**Bedrock `AccessDeniedException`**
```bash
# Check IRSA annotation on ServiceAccount
kubectl get sa agent-sa -n agents -o yaml | grep role-arn
# Verify IAM role has bedrock:InvokeModel permission
aws iam get-role-policy --role-name <AGENT_ROLE> --policy-name bedrock-policy
```

**Milvus connection refused**
```bash
kubectl get pods -n memory
kubectl logs -l app=milvus -n memory | tail -20
# Milvus takes ~60s to start. Check PVC is bound:
kubectl get pvc -n memory
```

**KEDA not scaling vLLM**
```bash
kubectl get scaledobject vllm-scaler -n inference
# Verify Prometheus is scraping vLLM metrics:
kubectl port-forward svc/prometheus-server 9090:80 -n observability &
# Open http://localhost:9090 → query: vllm:request_queue_size
```

**A2A orchestrator returns `agent unavailable`**
```bash
# Check all sub-agent pods are Running
kubectl get pods -n agents
# Check service DNS resolves
kubectl exec -n agents deploy/orchestrator -- nslookup researcher
# Check sub-agent health
kubectl exec -n agents deploy/orchestrator -- curl http://researcher:8080/health
```

**Langfuse traces not appearing**
```bash
# Verify environment variables in agent pod
kubectl exec -n agents deploy/<agent> -- env | grep LANGFUSE
# Check Langfuse pod logs
kubectl logs -l app=langfuse -n observability | grep ERROR
```

---

## License

This workshop is provided for educational use. AWS, Anthropic, and other trademarks are property of their respective owners.
