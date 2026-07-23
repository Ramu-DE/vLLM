# SPEC: Building Production-Ready AI Agents on Amazon EKS
## vLLM + Strands Agents SDK Workshop

**Version:** 1.0  
**Folder:** `/home/ec2-user/semantic/vLLM/`  
**Status:** Draft  
**Date:** July 2026  

---

## 1. Overview

This workshop teaches practitioners how to build, deploy, and operate production-ready AI agents on Amazon EKS — twice. First using a fully open-source stack running entirely on-cluster, then swapping in AWS managed services to demonstrate the trade-offs in operational complexity, cost, and scalability.

The dual-track approach is deliberate: participants understand *why* each architectural decision exists by experiencing both paths, not just being told which one to choose.

### 1.1 Workshop Framing

> "Building AI agents often requires critical decisions about where to run inference, how to manage memory and observability, and whether to go fully self-managed or leverage AWS managed services."

This workshop answers those decisions with working code, not theory.

### 1.2 Target Audience

| Role | Prerequisites |
|---|---|
| ML Engineers | Kubernetes basics, Python, familiarity with LLMs |
| Platform Engineers | EKS/Kubernetes operational experience |
| Solutions Architects | AWS services familiarity, agent architecture concepts |
| Data Engineers | Python, basic K8s, RAG pipeline concepts |

### 1.3 Workshop Duration

- **Full workshop:** 8 hours (full day)
- **Core tracks only:** 4 hours (half day)
- **Individual modules:** 45–90 minutes each

---

## 2. Learning Objectives

By the end of this workshop participants will be able to:

1. Deploy vLLM on Amazon EKS with AWS Inferentia accelerators
2. Build AI agents using the Strands Agents SDK with tool use and memory
3. Set up end-to-end observability with Langfuse (open-source) and AWS X-Ray + CloudWatch
4. Implement a RAG pipeline connecting agents to Milvus (OSS) and Amazon Bedrock Knowledge Bases
5. Manage agent memory using Milvus (OSS) and Amazon Bedrock AgentCore Memory
6. Enable agent tool access via MCP servers and Amazon Bedrock AgentCore Code Interpreter
7. Orchestrate multi-agent workflows using the A2A (Agent-to-Agent) protocol
8. Compare open-source vs AWS managed trade-offs for each architectural layer
9. Deploy containerized LLM-powered agents as Kubernetes workloads
10. Monitor agent reasoning, tool calls, and latency in production

---

## 3. Dual-Track Architecture

The workshop runs two parallel tracks that share the same agent logic but differ in infrastructure:

```
┌─────────────────────────────────────────────────────────────────┐
│                    AMAZON EKS CLUSTER                           │
│                                                                 │
│  ┌──────────────────────────┐  ┌──────────────────────────┐    │
│  │   TRACK A: OPEN-SOURCE   │  │  TRACK B: AWS MANAGED    │    │
│  │                          │  │                          │    │
│  │  Inference: vLLM         │  │  Inference: Bedrock       │    │
│  │  (AWS Inferentia)        │  │  (Claude / Llama3)       │    │
│  │                          │  │                          │    │
│  │  Memory: Milvus          │  │  Memory: Bedrock         │    │
│  │  (vector store on K8s)   │  │  AgentCore Memory        │    │
│  │                          │  │                          │    │
│  │  Observability: Langfuse │  │  Observability:          │    │
│  │  (self-hosted)           │  │  CloudWatch + X-Ray      │    │
│  │                          │  │                          │    │
│  │  Tools: MCP Server       │  │  Tools: Bedrock          │    │
│  │  (containerized)         │  │  AgentCore Code Interp.  │    │
│  └──────────────────────────┘  └──────────────────────────┘    │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │          SHARED: Strands Agents SDK                     │   │
│  │          SHARED: A2A Protocol (multi-agent)             │   │
│  │          SHARED: Agent business logic                   │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 4. Technical Components

### 4.1 Inference Layer

#### Track A — vLLM on AWS Inferentia
- **Runtime:** vLLM v0.5+ with Neuron backend
- **Hardware:** `inf2.xlarge` or `inf2.8xlarge` EC2 nodes in EKS node group
- **Models:** Llama 3.1 8B or Mistral 7B (compiled for Neuron)
- **Serving:** OpenAI-compatible REST API endpoint
- **Autoscaling:** KEDA-based HPA on GPU/Neuron utilization metrics
- **Container:** `public.ecr.aws/neuronx/neuronx-nemo-megatron:latest` base

#### Track B — Amazon Bedrock
- **Access:** Bedrock runtime API called from EKS pods via IAM roles for service accounts (IRSA)
- **Models:** `anthropic.claude-3-5-sonnet`, `meta.llama3-1-8b-instruct`
- **Auth:** IRSA — no credentials in pods, no secrets management overhead
- **Endpoint:** `bedrock-runtime.us-east-1.amazonaws.com`

### 4.2 Agent Framework — Strands Agents SDK

The **Strands Agents SDK** is used for both tracks. It provides:
- Declarative agent definition with tools, memory, and model binding
- Built-in ReAct reasoning loop
- Tool registry with MCP and native tool support
- Streaming response support
- A2A protocol integration for multi-agent coordination

```python
# Example agent definition (same code, different model provider)
from strands import Agent
from strands.models import BedrockModel      # Track B
from strands.models import OpenAICompatible  # Track A (vLLM endpoint)

agent = Agent(
    model=model,          # swap model provider per track
    tools=[search_tool, calculator_tool, code_tool],
    memory=memory_store,  # swap memory backend per track
    system_prompt="You are a helpful research assistant...",
)
```

### 4.3 Memory Layer

#### Track A — Milvus on Kubernetes
- **Deployment:** Milvus Helm chart on EKS
- **Storage:** EBS CSI driver for persistent volumes
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (sidecar container)
- **Collections:** `short_term_memory`, `long_term_memory`, `session_context`
- **Access pattern:** agent reads/writes via pymilvus client

#### Track B — Amazon Bedrock AgentCore Memory
- **Service:** Bedrock AgentCore Memory API
- **Storage:** Fully managed, no ops overhead
- **Session management:** Built-in session ID tracking
- **Retention policy:** Configurable TTL per memory type
- **Access:** AWS SDK boto3 calls from agent code

### 4.4 Observability Layer

#### Track A — Langfuse (self-hosted)
- **Deployment:** Langfuse Helm chart on EKS
- **Backend:** PostgreSQL (RDS or on-cluster)
- **Instrumentation:** `langfuse` Python SDK decorator-based tracing
- **Captures:** LLM calls, tool invocations, latency per node, token usage
- **UI:** Langfuse dashboard on port-forwarded service

#### Track B — AWS CloudWatch + X-Ray
- **Traces:** AWS X-Ray SDK for end-to-end distributed tracing
- **Metrics:** CloudWatch custom metrics for token usage, latency, error rates
- **Logs:** Structured JSON logs → CloudWatch Log Groups
- **Dashboards:** Pre-built CloudWatch dashboard per agent
- **Alarms:** p95 latency > threshold, error rate > 1%

### 4.5 Tool Layer

#### Track A — MCP (Model Context Protocol) Servers
- **Transport:** Stdio or HTTP MCP server in sidecar containers
- **Tools exposed:**
  - `web_search` — DuckDuckGo or SearXNG
  - `code_executor` — sandboxed Python (restricted container)
  - `document_reader` — parse PDF/HTML from URLs
  - `calculator` — math expression evaluator
- **Registry:** Tool definitions loaded from MCP manifest YAML
- **Security:** NetworkPolicy restricting MCP sidecar egress

#### Track B — Amazon Bedrock AgentCore Code Interpreter
- **Service:** Bedrock AgentCore Code Interpreter API
- **Capabilities:** Python execution, file I/O, pandas/matplotlib support
- **Isolation:** Fully managed sandbox, no container security config needed
- **Integration:** Native Strands SDK tool binding

### 4.6 Multi-Agent Orchestration — A2A Protocol

Both tracks use the **A2A (Agent-to-Agent) protocol** for multi-agent coordination:

```
┌─────────────────┐     A2A      ┌─────────────────┐
│  Orchestrator   │ ──────────►  │  Researcher     │
│  Agent          │              │  Agent          │
│                 │ ◄──────────  │                 │
└────────┬────────┘   results   └─────────────────┘
         │ A2A
         ▼
┌─────────────────┐
│  Summarizer     │
│  Agent          │
└─────────────────┘
```

- **Protocol:** A2A v0.2 spec (JSON-RPC over HTTP)
- **Agent cards:** Each agent exposes a `/.well-known/agent.json` endpoint
- **Routing:** Orchestrator agent routes subtasks based on agent capability declarations
- **State passing:** Shared context via A2A message envelope

### 4.7 RAG Pipeline

```
User Query
    │
    ▼
Query Embedding (MiniLM / Titan Embeddings)
    │
    ▼
Vector Search (Milvus / Bedrock Knowledge Base)
    │
    ▼
Top-K Chunk Retrieval
    │
    ▼
Context Injection into Agent Prompt
    │
    ▼
LLM Generation (vLLM / Bedrock)
    │
    ▼
Grounded Response + Citations
```

**Document corpus:** AWS documentation (EKS, Bedrock, Inferentia) — ~500 pages pre-chunked and embedded at workshop start via init Job.

---

## 5. Infrastructure Specification

### 5.1 EKS Cluster

```yaml
Cluster:
  name: ai-agents-workshop
  version: "1.30"
  region: us-east-1

NodeGroups:
  - name: system
    instanceType: m5.xlarge
    minSize: 2
    maxSize: 4
    purpose: system workloads, Langfuse, Milvus

  - name: inferentia
    instanceType: inf2.xlarge
    minSize: 1
    maxSize: 4
    purpose: vLLM inference (Track A)
    taints:
      - key: aws.amazon.com/neuron
        effect: NoSchedule

  - name: agents
    instanceType: m5.2xlarge
    minSize: 2
    maxSize: 8
    purpose: agent pods, MCP servers
```

### 5.2 Kubernetes Namespaces

| Namespace | Contents |
|---|---|
| `inference` | vLLM deployment, Neuron device plugin |
| `agents` | Agent pods (Track A and B) |
| `memory` | Milvus cluster |
| `observability` | Langfuse, Prometheus, Grafana |
| `mcp` | MCP server sidecars |
| `workshop` | Participant namespaces (isolated per team) |

### 5.3 IAM & Security

- **IRSA:** Each agent ServiceAccount mapped to IAM role with least-privilege Bedrock policy
- **Pod Security:** `restricted` PodSecurityStandard on `agents` namespace
- **Network Policies:** Deny-all default, allow-list per namespace
- **Secrets:** AWS Secrets Manager + External Secrets Operator (no K8s Secret plaintext)
- **Image scanning:** ECR image scanning on push

### 5.4 Storage

| Component | Storage Class | Size | Type |
|---|---|---|---|
| Milvus etcd | gp3 | 10Gi | EBS |
| Milvus minio | gp3 | 50Gi | EBS |
| Langfuse PostgreSQL | gp3 | 20Gi | EBS |
| Model weights cache | gp3 | 100Gi | EBS (Inferentia node) |
| RAG document store | S3 | unlimited | S3 |

---

## 6. Workshop Modules

### Module 0 — Environment Setup (30 min)
**Objective:** Get every participant's environment ready before the first lab.

**Steps:**
1. Clone workshop repository
2. Configure AWS CLI + kubeconfig
3. Verify EKS cluster access (`kubectl get nodes`)
4. Verify Inferentia node group is ready
5. Run `workshop-init.sh` — deploys base namespaces, RBAC, secrets
6. Confirm vLLM health endpoint responds
7. Confirm Bedrock access (`aws bedrock list-foundation-models`)

**Deliverable:** `workshop-ready` pod shows all green checks.

---

### Module 1 — Deploy vLLM on AWS Inferentia (60 min)
**Track:** A (Open-Source)  
**Objective:** Serve an open-source LLM from EKS using vLLM with Neuron backend.

**Lab Steps:**

1. **Compile model for Inferentia**
```bash
# Run model compilation Job
kubectl apply -f labs/01-vllm/compile-job.yaml
kubectl wait --for=condition=complete job/model-compile -n inference
```

2. **Deploy vLLM server**
```yaml
# vllm-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-server
  namespace: inference
spec:
  replicas: 1
  template:
    spec:
      nodeSelector:
        node.kubernetes.io/instance-type: inf2.xlarge
      tolerations:
        - key: aws.amazon.com/neuron
          effect: NoSchedule
      containers:
        - name: vllm
          image: public.ecr.aws/workshop/vllm-neuron:latest
          args:
            - --model /models/llama-3.1-8b
            - --device neuron
            - --tensor-parallel-size 2
            - --port 8000
          resources:
            limits:
              aws.amazon.com/neuron: "1"
```

3. **Test inference endpoint**
```python
from openai import OpenAI
client = OpenAI(base_url="http://vllm-service.inference:8000/v1", api_key="none")
response = client.chat.completions.create(
    model="llama-3.1-8b",
    messages=[{"role": "user", "content": "What is Amazon EKS?"}]
)
print(response.choices[0].message.content)
```

4. **Set up KEDA autoscaler** based on request queue depth
5. **Load test** with locust — observe autoscaling behavior

**Key Learning:** vLLM abstracts hardware details. Same OpenAI-compatible API whether running on GPU, Inferentia, or CPU.

---

### Module 2 — Build Your First Agent with Strands SDK (60 min)
**Track:** A & B (both)  
**Objective:** Build a functional research agent with tools and test it against both inference backends.

**Lab Steps:**

1. **Define agent with Track A (vLLM)**
```python
from strands import Agent
from strands.models import OpenAICompatible
from strands.tools import tool

@tool
def web_search(query: str) -> str:
    """Search the web for information"""
    # calls MCP web search tool
    ...

@tool  
def calculate(expression: str) -> float:
    """Evaluate a mathematical expression"""
    import ast
    return eval(ast.parse(expression))

model = OpenAICompatible(
    base_url="http://vllm-service.inference:8000/v1",
    model="llama-3.1-8b"
)

agent = Agent(
    model=model,
    tools=[web_search, calculate],
    system_prompt="You are a helpful research assistant. Use tools to answer questions accurately."
)

response = agent("What is the current AWS Inferentia2 pricing per hour?")
```

2. **Swap to Track B (Bedrock) — change 3 lines**
```python
from strands.models import BedrockModel
model = BedrockModel(model_id="anthropic.claude-3-5-sonnet-20241022-v2:0")
# agent definition unchanged
```

3. **Compare outputs** — same prompt, same tools, different inference backend
4. **Inspect ReAct trace** — observe Thought → Action → Observation loop

**Key Learning:** Strands SDK decouples agent logic from inference provider. Swap backends without rewriting agent code.

---

### Module 3 — Memory: Milvus vs Bedrock AgentCore (60 min)
**Track:** A (Milvus) then B (Bedrock AgentCore Memory)  
**Objective:** Give agents persistent memory across sessions.

**Lab 3A — Milvus Setup:**
```bash
# Deploy Milvus via Helm
helm repo add milvus https://milvus-io.github.io/milvus-helm/
helm install milvus milvus/milvus \
  --namespace memory \
  --set cluster.enabled=false \
  --set persistence.persistentVolumeClaim.storageClass=gp3
```

```python
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType

# Connect from agent pod
connections.connect(host="milvus.memory.svc.cluster.local", port=19530)

# Create memory collection
schema = CollectionSchema(fields=[
    FieldSchema("id",        DataType.INT64,        is_primary=True, auto_id=True),
    FieldSchema("session_id",DataType.VARCHAR,       max_length=64),
    FieldSchema("content",   DataType.VARCHAR,       max_length=2048),
    FieldSchema("embedding", DataType.FLOAT_VECTOR,  dim=384),
    FieldSchema("timestamp", DataType.INT64),
])
collection = Collection("agent_memory", schema)
collection.create_index("embedding", {"index_type": "IVF_FLAT", "metric_type": "L2", "params": {"nlist": 128}})
```

**Lab 3B — Bedrock AgentCore Memory:**
```python
import boto3
client = boto3.client("bedrock-agentcore", region_name="us-east-1")

# Store memory
client.create_memory_record(
    memoryId="workshop-agent-memory",
    sessionId="session-001",
    content={"text": "User prefers concise answers with code examples"},
    memoryType="SESSION"
)

# Retrieve relevant memories
memories = client.retrieve_memory_records(
    memoryId="workshop-agent-memory",
    sessionId="session-001",
    query="user preferences"
)
```

**Comparison exercise:** Run same multi-turn conversation against both — measure retrieval latency and relevance.

---

### Module 4 — Observability: Langfuse vs CloudWatch + X-Ray (60 min)
**Track:** A (Langfuse) then B (CloudWatch + X-Ray)  
**Objective:** Instrument agents for production observability.

**Lab 4A — Langfuse Instrumentation:**
```python
from langfuse import Langfuse
from langfuse.decorators import observe, langfuse_context

langfuse = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host="http://langfuse.observability.svc.cluster.local"
)

@observe(name="research-agent-call")
def run_agent(user_query: str):
    langfuse_context.update_current_observation(
        input=user_query,
        metadata={"track": "open-source", "model": "llama-3.1-8b"}
    )
    response = agent(user_query)
    langfuse_context.update_current_observation(output=str(response))
    return response
```

**Lab 4B — X-Ray + CloudWatch:**
```python
from aws_xray_sdk.core import xray_recorder, patch_all
import boto3

patch_all()  # auto-instrument boto3, requests

@xray_recorder.capture("research-agent-call")
def run_agent(user_query: str):
    subsegment = xray_recorder.current_subsegment()
    subsegment.put_annotation("model", "claude-3-5-sonnet")
    subsegment.put_annotation("track", "aws-managed")
    response = agent(user_query)
    subsegment.put_metadata("token_usage", response.usage.dict())
    return response

# Emit custom CloudWatch metric
cloudwatch = boto3.client("cloudwatch")
cloudwatch.put_metric_data(
    Namespace="Workshop/Agents",
    MetricData=[{
        "MetricName": "AgentLatencyMs",
        "Value": latency_ms,
        "Unit": "Milliseconds"
    }]
)
```

**What to observe in each tool:**
- Token usage per agent call
- Tool call frequency and latency
- ReAct loop iteration count
- Error rate and failure modes
- End-to-end request latency p50/p95/p99

---

### Module 5 — Tool Access: MCP vs Bedrock AgentCore Code Interpreter (45 min)
**Track:** A (MCP) then B (Bedrock AgentCore)  
**Objective:** Give agents the ability to execute code and search the web.

**Lab 5A — MCP Server as Kubernetes Sidecar:**
```yaml
# agent-deployment.yaml — MCP sidecar pattern
containers:
  - name: agent
    image: workshop/strands-agent:latest
    env:
      - name: MCP_ENDPOINT
        value: "http://localhost:3000"

  - name: mcp-server
    image: workshop/mcp-tools:latest
    ports:
      - containerPort: 3000
    command: ["mcp-server", "--tools", "web_search,code_exec,calculator"]
    securityContext:
      runAsNonRoot: true
      allowPrivilegeEscalation: false
      readOnlyRootFilesystem: true
```

**Lab 5B — Bedrock AgentCore Code Interpreter:**
```python
from strands.tools.bedrock import CodeInterpreterTool

code_tool = CodeInterpreterTool(
    region="us-east-1",
    # no container management — fully managed sandbox
)

agent = Agent(
    model=bedrock_model,
    tools=[code_tool, web_search],
    system_prompt="You can write and execute Python code to solve problems."
)

# Agent can now write + run code autonomously
response = agent("Analyze this sales data and plot a bar chart: [120, 340, 210, 450, 380]")
```

---

### Module 6 — RAG Pipeline: Vector Search Integration (45 min)
**Track:** A & B  
**Objective:** Connect agents to a document corpus via retrieval-augmented generation.

**RAG Flow Implementation:**
```python
from strands import Agent, tool
from pymilvus import Collection  # Track A
# OR
import boto3  # Track B — Bedrock Knowledge Base

@tool
def search_aws_docs(query: str, top_k: int = 5) -> str:
    """Search AWS documentation for relevant information"""
    
    # Track A — Milvus
    query_embedding = embed(query)  # local embedding model
    collection = Collection("aws_docs")
    results = collection.search(
        data=[query_embedding],
        anns_field="embedding",
        param={"metric_type": "L2", "params": {"nprobe": 10}},
        limit=top_k,
        output_fields=["content", "source_url", "page_title"]
    )
    return format_results(results)

    # Track B — Bedrock Knowledge Base (swap above with below)
    kb_client = boto3.client("bedrock-agent-runtime")
    response = kb_client.retrieve(
        knowledgeBaseId=os.getenv("KB_ID"),
        retrievalQuery={"text": query},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": top_k}}
    )
    return format_kb_results(response["retrievalResults"])
```

**Document corpus ingestion** (pre-workshop init Job):
- 500 pages of AWS EKS, Bedrock, Inferentia documentation
- Chunked at 512 tokens with 50-token overlap
- Embedded with `all-MiniLM-L6-v2` (Track A) or Titan Embeddings v2 (Track B)

---

### Module 7 — Multi-Agent Orchestration with A2A Protocol (60 min)
**Track:** A & B  
**Objective:** Build a multi-agent system where a coordinator delegates to specialist agents.

**Agent Architecture:**
```
User Request
      │
      ▼
 Orchestrator Agent
 (routes based on intent)
      │
   ┌──┴──────────────┐
   ▼                 ▼
Researcher Agent   Analyst Agent
(web search,       (code execution,
 RAG retrieval)     data analysis)
      │                 │
      └────────┬────────┘
               ▼
         Summarizer Agent
         (final synthesis)
```

**A2A Agent Card definition:**
```python
# Each agent exposes this at /.well-known/agent.json
agent_card = {
    "name": "ResearcherAgent",
    "version": "1.0",
    "description": "Searches web and documents to gather information",
    "capabilities": {
        "streaming": True,
        "tools": ["web_search", "document_search"],
        "input_modes": ["text"],
        "output_modes": ["text"]
    },
    "endpoint": "http://researcher-agent.agents.svc.cluster.local:8080"
}
```

**Orchestrator routing logic:**
```python
from strands import Agent
from strands.a2a import A2AClient

researcher = A2AClient("http://researcher-agent.agents:8080")
analyst    = A2AClient("http://analyst-agent.agents:8080")
summarizer = A2AClient("http://summarizer-agent.agents:8080")

@tool
async def delegate_research(query: str) -> str:
    """Delegate research tasks to the researcher agent"""
    return await researcher.send_task({"query": query})

@tool
async def delegate_analysis(data: str, task: str) -> str:
    """Delegate analysis tasks to the analyst agent"""
    return await analyst.send_task({"data": data, "task": task})

orchestrator = Agent(
    model=model,
    tools=[delegate_research, delegate_analysis],
    system_prompt="""You are an orchestrator. Break complex requests into subtasks
    and delegate to specialist agents. Synthesize their outputs into a final answer."""
)
```

---

## 7. Track Comparison Matrix

| Layer | Track A (Open-Source) | Track B (AWS Managed) | Winner by Criteria |
|---|---|---|---|
| **Inference** | vLLM on Inferentia | Amazon Bedrock | Cost: A / Ops simplicity: B |
| **Memory** | Milvus on K8s | Bedrock AgentCore Memory | Flexibility: A / Ops: B |
| **Observability** | Langfuse | CloudWatch + X-Ray | Features: A / Integration: B |
| **Tools** | MCP Server sidecar | Bedrock AgentCore Code Interp | Control: A / Security: B |
| **RAG** | Milvus + local embeddings | Bedrock Knowledge Bases | Cost at scale: A / Setup time: B |
| **Setup time** | ~3 hours | ~45 minutes | B wins clearly |
| **Monthly cost (medium scale)** | ~$800–1,200 | ~$2,000–4,000 | A wins clearly |
| **Vendor lock-in** | None | High | A wins clearly |
| **Operational burden** | High (you own everything) | Low (AWS manages) | B wins clearly |
| **Customization** | Full | Limited to service limits | A wins clearly |
| **Compliance (data residency)** | Full control | VPC endpoint supported | Tie |

---

## 8. Repository Structure

```
vLLM/
├── SPEC.md                          ← This document
├── README.md                        ← Workshop quick start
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
├── labs/
│   ├── 00-setup/
│   │   ├── workshop-init.sh
│   │   └── verify-setup.py
│   ├── 01-vllm/
│   │   ├── compile-job.yaml
│   │   ├── vllm-deployment.yaml
│   │   ├── vllm-service.yaml
│   │   ├── keda-scaler.yaml
│   │   └── test-inference.py
│   ├── 02-agents/
│   │   ├── agent_track_a.py         ← vLLM backend
│   │   ├── agent_track_b.py         ← Bedrock backend
│   │   └── tools.py
│   ├── 03-memory/
│   │   ├── milvus-values.yaml
│   │   ├── memory_track_a.py
│   │   └── memory_track_b.py
│   ├── 04-observability/
│   │   ├── langfuse-values.yaml
│   │   ├── observe_track_a.py
│   │   ├── observe_track_b.py
│   │   └── cloudwatch-dashboard.json
│   ├── 05-tools/
│   │   ├── mcp-server/
│   │   │   ├── Dockerfile
│   │   │   ├── server.py
│   │   │   └── tools/
│   │   ├── agent-with-mcp.yaml
│   │   └── agent-with-bedrock-ci.py
│   ├── 06-rag/
│   │   ├── ingest-docs-job.yaml
│   │   ├── rag_track_a.py
│   │   └── rag_track_b.py
│   └── 07-multiagent/
│       ├── orchestrator/
│       ├── researcher/
│       ├── analyst/
│       ├── summarizer/
│       └── a2a-deployment.yaml
│
├── notebooks/
│   ├── 01_vllm_inference.ipynb
│   ├── 02_agent_comparison.ipynb
│   ├── 03_rag_evaluation.ipynb
│   └── 04_multiagent_demo.ipynb
│
└── docs/
    ├── architecture-diagrams/
    ├── troubleshooting.md
    └── cost-estimates.md
```

---

## 9. Prerequisites & Setup Requirements

### 9.1 AWS Account Requirements
- EKS cluster pre-provisioned (or eksctl access to create one)
- Bedrock model access enabled: Claude 3.5 Sonnet, Llama 3.1 8B
- Bedrock AgentCore enabled in region
- EC2 service quota: at least 2x `inf2.xlarge` instances
- IAM permissions: EKS, ECR, Bedrock, CloudWatch, X-Ray, S3, SecretsManager

### 9.2 Local Machine Requirements
```
kubectl     >= 1.28
helm        >= 3.12
aws-cli     >= 2.13
python      >= 3.11
eksctl      >= 0.180 (optional, for cluster creation)
docker      >= 24.0  (optional, for image builds)
```

### 9.3 Python Dependencies
```
strands-agents>=0.1.0
vllm>=0.5.0
pymilvus>=2.4.0
langfuse>=2.0.0
aws-xray-sdk>=2.12.0
boto3>=1.34.0
openai>=1.40.0
sentence-transformers>=3.0.0
locust>=2.20.0        # load testing
```

---

## 10. Success Criteria

### Per Module
| Module | Success Criteria |
|---|---|
| 0 — Setup | All pods Running, vLLM returns valid completion, Bedrock accessible |
| 1 — vLLM | Inference latency < 2s for 512-token response on Inferentia |
| 2 — Agents | Agent completes 3-step ReAct loop, tool call executes correctly |
| 3 — Memory | Agent recalls context from previous session turn correctly |
| 4 — Observability | Trace visible in Langfuse/X-Ray with token counts and latency |
| 5 — Tools | Agent executes Python code, returns correct output |
| 6 — RAG | Agent retrieves relevant doc chunk, cites source in response |
| 7 — Multi-Agent | Orchestrator delegates to 2 agents, synthesizes combined output |

### Workshop Completion Criteria
- Participant has working agent on both Track A and Track B
- Can articulate 3 trade-offs between open-source and managed approaches
- Multi-agent A2A workflow completes end-to-end without manual intervention
- Observability dashboard shows traces for all agent calls

---

## 11. Cost Estimates

### Track A (Open-Source) — Per Workshop Day
| Resource | Spec | Hours | Cost |
|---|---|---|---|
| inf2.xlarge (x2) | Inferentia nodes | 8h | ~$6.40 |
| m5.xlarge (x4) | System + agent nodes | 8h | ~$6.08 |
| EBS volumes | 200Gi total | 8h | ~$0.80 |
| **Total Track A** | | | **~$13/day** |

### Track B (AWS Managed) — Per Workshop Day
| Resource | Spec | Usage | Cost |
|---|---|---|---|
| Bedrock Claude 3.5 Sonnet | Input tokens | ~2M tokens | ~$6.00 |
| Bedrock AgentCore Memory | API calls | ~10K calls | ~$2.00 |
| Bedrock Knowledge Base | Queries | ~500 queries | ~$0.50 |
| CloudWatch + X-Ray | Traces + metrics | workshop scale | ~$1.00 |
| m5.xlarge (x2) | Agent nodes only | 8h | ~$3.04 |
| **Total Track B** | | | **~$12.50/day** |

> Both tracks cost approximately the same per day at workshop scale. At production scale, Track A becomes significantly cheaper due to no per-token pricing.

---

## 12. Known Constraints & Decisions

| Decision | Rationale |
|---|---|
| Strands SDK for both tracks | Demonstrates provider abstraction cleanly; one codebase, two backends |
| Inferentia over GPU | Cost-effective for inference workloads; workshop budget constraint |
| Milvus standalone (not cluster) | Sufficient for workshop scale; simplifies Helm deployment |
| Langfuse self-hosted | Free tier sufficient; avoids external account requirement |
| A2A over LangGraph | A2A is protocol-level, works across languages and frameworks |
| KEDA for autoscaling | Native K8s-friendly, works with custom Inferentia metrics |
| MCP sidecar pattern | Keeps tool servers co-located; avoids network latency for tool calls |

---

## 13. Out of Scope

- Fine-tuning or RLHF of models
- Multi-region EKS deployments
- Production IAM hardening (covered in separate security workshop)
- Cost optimization beyond workshop estimates
- CI/CD pipeline for agent deployment
- Model evaluation and benchmarking frameworks
- Guardrails and content filtering (covered in Bedrock Guardrails workshop)

---

*SPEC Version 1.0 — SemanticFlow Workshop Series — July 2026*
