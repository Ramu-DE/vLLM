#!/usr/bin/env python3
"""
Module 6 - RAG Pipeline: Document Ingestion
============================================
Reads .txt/.md files from a local directory, chunks them, embeds them with
sentence-transformers (all-MiniLM-L6-v2), and inserts them into a Milvus
collection called `aws_docs`.

Usage:
    python ingest_pipeline.py --docs-path /data/raw
    python ingest_pipeline.py --docs-path /data/raw --milvus-host localhost --milvus-port 19530
    python ingest_pipeline.py --sample   # use built-in sample AWS docs
"""

import argparse
import os
import re
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Optional heavy deps — fail gracefully so unit tests can import the module
# ---------------------------------------------------------------------------
try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False
    print("[WARN] sentence-transformers not installed — embeddings disabled")

try:
    from pymilvus import (
        Collection,
        CollectionSchema,
        DataType,
        FieldSchema,
        connections,
        utility,
    )
    _MILVUS_AVAILABLE = True
except ImportError:
    _MILVUS_AVAILABLE = False
    print("[WARN] pymilvus not installed — Milvus operations disabled")


# ---------------------------------------------------------------------------
# Sample AWS documentation (fallback when no S3 data is present)
# ---------------------------------------------------------------------------
SAMPLE_AWS_DOCS: list[dict[str, str]] = [
    {
        "title": "Amazon EKS Overview",
        "source": "https://docs.aws.amazon.com/eks/latest/userguide/what-is-eks.html",
        "content": textwrap.dedent("""\
            Amazon Elastic Kubernetes Service (Amazon EKS) is a managed Kubernetes service
            that makes it easy for you to run Kubernetes on AWS and on-premises.
            Kubernetes is an open-source system for automating deployment, scaling, and
            management of containerized applications.

            Amazon EKS runs and scales the Kubernetes control plane across multiple AWS
            Availability Zones to ensure high availability. Amazon EKS automatically scales
            control plane instances based on load, detects and replaces unhealthy control
            plane instances, and provides automated version updates and patches.

            With Amazon EKS, you can take advantage of all the performance, scale,
            reliability, and availability of AWS infrastructure, as well as integrations
            with AWS networking and security services such as Application Load Balancers for
            load distribution, IAM for role-based access control (RBAC), and VPC for pod
            networking. IAM Roles for Service Accounts (IRSA) allows pods to call AWS APIs
            by associating a Kubernetes service account with an IAM role, enabling
            fine-grained permissions for individual workloads without sharing credentials.

            Node groups in Amazon EKS can be managed or self-managed. Managed node groups
            automatically provision and register Amazon EC2 instances into your EKS cluster.
            Fargate profiles let you run pods without managing servers. Karpenter is an
            open-source node autoprovisioner that can launch nodes tailored to the exact
            requirements of pending pods within seconds.
        """),
    },
    {
        "title": "Amazon Bedrock Overview",
        "source": "https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html",
        "content": textwrap.dedent("""\
            Amazon Bedrock is a fully managed service that offers a choice of high-performing
            foundation models (FMs) from leading AI companies like AI21 Labs, Anthropic,
            Cohere, Meta, Mistral AI, Stability AI, and Amazon via a single API, along with
            a broad set of capabilities you need to build generative AI applications with
            security, privacy, and responsible AI.

            With the comprehensive capabilities of Amazon Bedrock, you can easily experiment
            with and evaluate top FMs for your use case, privately customize them with your
            data using techniques such as fine-tuning and Retrieval Augmented Generation
            (RAG), and build agents that execute tasks using your enterprise systems and data
            sources.

            Amazon Bedrock Knowledge Bases lets you connect foundation models to your private
            data stores. The service handles chunking, embedding, and storage in a supported
            vector database (Amazon OpenSearch Serverless, Amazon Aurora, Redis Enterprise,
            Pinecone, or MongoDB Atlas). The RetrieveAndGenerate API performs semantic search
            and passes context to the model in a single call.

            To access Bedrock from an EKS pod, configure IRSA: create an IAM role with
            bedrock:InvokeModel permissions, annotate your Kubernetes ServiceAccount with
            the role ARN, and the AWS SDK will automatically assume the role via the EKS
            OIDC provider. No static credentials are required.
        """),
    },
    {
        "title": "AWS Inferentia2 and Neuron SDK",
        "source": "https://docs.aws.amazon.com/dlami/latest/devguide/tutorial-inferentia-launching.html",
        "content": textwrap.dedent("""\
            AWS Inferentia2 is Amazon's second-generation machine learning inference chip,
            designed to deliver high performance at low cost for generative AI workloads.
            Inferentia2-based instances are available as the trn1 and inf2 families.

            Instance types:
            - inf2.xlarge: 1 Inferentia2 chip, 4 vCPUs, 16 GB RAM
            - inf2.8xlarge: 1 Inferentia2 chip, 32 vCPUs, 128 GB RAM
            - inf2.24xlarge: 6 Inferentia2 chips, 96 vCPUs, 384 GB RAM
            - inf2.48xlarge: 12 Inferentia2 chips, 192 vCPUs, 768 GB RAM
            - trn1.2xlarge: 1 Trainium chip, 8 vCPUs, 32 GB RAM
            - trn1.32xlarge: 16 Trainium chips, 128 vCPUs, 512 GB RAM
            - trn1n.32xlarge: 16 Trainium chips with 1600 Gbps EFA networking

            The AWS Neuron SDK provides PyTorch and TensorFlow integration via
            torch_neuronx and tensorflow-neuronx packages. Models are compiled ahead
            of time with neuron_cc for optimal hardware utilization. NeuronCore Pipeline
            enables model parallelism across multiple NeuronCores for large models.

            vLLM supports Inferentia2 through the Neuron backend, allowing LLM inference
            with the same API as GPU-based deployments. Specify --device neuron and
            --tensor-parallel-size equal to the number of NeuronCores available.
        """),
    },
    {
        "title": "vLLM Tensor Parallelism and Distributed Inference",
        "source": "https://docs.vllm.ai/en/latest/serving/distributed_serving.html",
        "content": textwrap.dedent("""\
            vLLM supports tensor parallelism (TP) and pipeline parallelism (PP) for
            serving large language models across multiple GPUs or accelerators.

            Tensor parallelism splits individual weight matrices across devices.
            For a transformer layer, the attention heads and MLP columns are sharded
            across TP ranks. Each rank holds 1/N of the parameters and performs 1/N
            of the compute, then an AllReduce collective synchronizes activations.
            Set --tensor-parallel-size N to activate TP across N GPUs on a single node.

            Pipeline parallelism splits the model depth-wise: different transformer
            layers run on different GPUs. Set --pipeline-parallel-size M combined with
            --tensor-parallel-size N to use M*N GPUs total.

            For multi-node deployments, vLLM uses Ray as the distributed runtime.
            Launch a Ray cluster, then start the engine with
            --tensor-parallel-size 8 --pipeline-parallel-size 2 to spread a model
            across 16 GPUs on two 8-GPU nodes. The LLM API and OpenAI-compatible
            server work identically regardless of parallelism configuration.

            PagedAttention, vLLM's memory management mechanism, divides the KV cache
            into fixed-size blocks (pages) and maintains a block table per sequence.
            This eliminates memory fragmentation and enables efficient batching,
            improving GPU utilization by up to 24x compared to naive implementations.
        """),
    },
]


# ---------------------------------------------------------------------------
# Core pipeline functions
# ---------------------------------------------------------------------------

def load_documents(path: str) -> list[dict[str, str]]:
    """
    Read all .txt and .md files under `path` and return a list of documents.

    Each document is a dict with:
        content (str): full text of the file
        source  (str): file path (used as source URL)
        title   (str): filename without extension
    """
    docs: list[dict[str, str]] = []
    root = Path(path)

    if not root.exists():
        print(f"[WARN] Path does not exist: {path}")
        return docs

    for ext in ("*.txt", "*.md"):
        for file_path in sorted(root.rglob(ext)):
            try:
                content = file_path.read_text(encoding="utf-8", errors="replace").strip()
                if not content:
                    print(f"[SKIP] Empty file: {file_path}")
                    continue
                docs.append(
                    {
                        "content": content,
                        "source": str(file_path),
                        "title": file_path.stem,
                    }
                )
                print(f"[LOAD] {file_path} ({len(content):,} chars)")
            except OSError as exc:
                print(f"[ERR ] Could not read {file_path}: {exc}")

    print(f"[INFO] Loaded {len(docs)} document(s) from {path}")
    return docs


def _split_into_sentences(text: str) -> list[str]:
    """Naive sentence splitter using punctuation boundaries."""
    # Split on '. ', '! ', '? ', '\n\n'
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_documents(
    docs: list[dict[str, str]],
    chunk_size: int = 512,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """
    Split each document into overlapping chunks.

    Strategy:
        1. Split document text into sentences.
        2. Accumulate sentences until the chunk reaches `chunk_size` characters.
        3. Start the next chunk `overlap` characters before the end of the
           current chunk to preserve context across boundaries.

    Returns list of chunk dicts:
        content     (str)  : chunk text
        source      (str)  : original file path / URL
        title       (str)  : document title
        chunk_index (int)  : 0-based index within the document
    """
    chunks: list[dict[str, Any]] = []

    for doc in docs:
        sentences = _split_into_sentences(doc["content"])
        current_chunk: list[str] = []
        current_len = 0
        chunk_index = 0

        for sentence in sentences:
            sentence_len = len(sentence)
            if current_len + sentence_len > chunk_size and current_chunk:
                # Emit current chunk
                chunk_text = " ".join(current_chunk)
                chunks.append(
                    {
                        "content": chunk_text,
                        "source": doc["source"],
                        "title": doc["title"],
                        "chunk_index": chunk_index,
                    }
                )
                chunk_index += 1

                # Build overlap: keep trailing sentences that total ~overlap chars
                overlap_sentences: list[str] = []
                overlap_len = 0
                for sent in reversed(current_chunk):
                    if overlap_len + len(sent) > overlap:
                        break
                    overlap_sentences.insert(0, sent)
                    overlap_len += len(sent)

                current_chunk = overlap_sentences
                current_len = overlap_len

            current_chunk.append(sentence)
            current_len += sentence_len

        # Flush remaining sentences
        if current_chunk:
            chunks.append(
                {
                    "content": " ".join(current_chunk),
                    "source": doc["source"],
                    "title": doc["title"],
                    "chunk_index": chunk_index,
                }
            )

    print(f"[INFO] Created {len(chunks)} chunk(s) from {len(docs)} document(s)")
    return chunks


def embed_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Add an `embedding` field to each chunk using all-MiniLM-L6-v2.
    Processes in batches of 32 for memory efficiency.

    Returns the same list with each dict augmented by `embedding` (list[float]).
    """
    if not _ST_AVAILABLE:
        raise RuntimeError(
            "sentence-transformers is not installed. "
            "Run: pip install sentence-transformers"
        )

    print("[INFO] Loading embedding model all-MiniLM-L6-v2 ...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    batch_size = 32
    total = len(chunks)

    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        texts = [c["content"] for c in batch]
        embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        for chunk, embedding in zip(batch, embeddings):
            chunk["embedding"] = embedding.tolist()

        end = min(start + batch_size, total)
        print(f"[INFO] Embedded {end}/{total} chunks")

    return chunks


def setup_milvus_collection(host: str, port: int | str) -> "Collection":
    """
    Connect to Milvus and create (or reuse) the `aws_docs` collection.

    Schema:
        id            AUTO_ID primary key
        content       VARCHAR(4096)
        source_url    VARCHAR(512)
        title         VARCHAR(256)
        chunk_index   INT32
        embedding     FLOAT_VECTOR(384)   ← all-MiniLM-L6-v2 output dim

    An IVF_FLAT index is created on the embedding field for ANN search.
    """
    if not _MILVUS_AVAILABLE:
        raise RuntimeError(
            "pymilvus is not installed. Run: pip install pymilvus"
        )

    collection_name = os.environ.get("COLLECTION_NAME", "aws_docs")
    print(f"[INFO] Connecting to Milvus at {host}:{port} ...")
    connections.connect(alias="default", host=host, port=str(port))

    if utility.has_collection(collection_name):
        print(f"[INFO] Collection '{collection_name}' already exists — reusing")
        collection = Collection(name=collection_name)
        collection.load()
        return collection

    print(f"[INFO] Creating collection '{collection_name}' ...")
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=4096),
        FieldSchema(name="source_url", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="chunk_index", dtype=DataType.INT32),
        FieldSchema(
            name="embedding",
            dtype=DataType.FLOAT_VECTOR,
            dim=384,  # all-MiniLM-L6-v2 output dimension
        ),
    ]
    schema = CollectionSchema(
        fields=fields,
        description="AWS documentation chunks for RAG",
        enable_dynamic_field=False,
    )
    collection = Collection(name=collection_name, schema=schema)

    # Create IVF_FLAT index for approximate nearest-neighbour search
    index_params = {
        "metric_type": "IP",        # Inner Product (cosine-equivalent with normalized vecs)
        "index_type": "IVF_FLAT",
        "params": {"nlist": 128},
    }
    collection.create_index(field_name="embedding", index_params=index_params)
    collection.load()

    print(f"[INFO] Collection '{collection_name}' created and index built")
    return collection


def _insert_batch(
    collection: "Collection",
    batch: list[dict[str, Any]],
) -> None:
    """Insert a list of chunks into the Milvus collection."""
    data = [
        [c["content"] for c in batch],
        [c["source"][:512] for c in batch],
        [c["title"][:256] for c in batch],
        [c["chunk_index"] for c in batch],
        [c["embedding"] for c in batch],
    ]
    collection.insert(data)


def ingest(
    docs_path: str,
    milvus_host: str = "localhost",
    milvus_port: int | str = 19530,
) -> None:
    """
    Full ingestion pipeline:
        1. Load documents from `docs_path` (or fall back to sample docs)
        2. Chunk documents
        3. Embed chunks
        4. Set up Milvus collection
        5. Insert chunks in batches of 100

    Progress is printed at each stage.
    """
    t0 = time.time()

    # ── Stage 1: Load ──────────────────────────────────────────────────────
    print("\n=== Stage 1/4: Loading documents ===")
    docs = load_documents(docs_path)

    if not docs:
        print("[INFO] No documents found in path — using built-in sample AWS docs")
        docs = SAMPLE_AWS_DOCS

    # ── Stage 2: Chunk ─────────────────────────────────────────────────────
    chunk_size = int(os.environ.get("CHUNK_SIZE", 512))
    chunk_overlap = int(os.environ.get("CHUNK_OVERLAP", 50))
    print(f"\n=== Stage 2/4: Chunking (size={chunk_size}, overlap={chunk_overlap}) ===")
    chunks = chunk_documents(docs, chunk_size=chunk_size, overlap=chunk_overlap)

    # ── Stage 3: Embed ─────────────────────────────────────────────────────
    print("\n=== Stage 3/4: Embedding chunks ===")
    chunks = embed_chunks(chunks)

    # ── Stage 4: Milvus insert ─────────────────────────────────────────────
    print("\n=== Stage 4/4: Inserting into Milvus ===")
    collection = setup_milvus_collection(host=milvus_host, port=milvus_port)

    insert_batch_size = 100
    total_inserted = 0
    for start in range(0, len(chunks), insert_batch_size):
        batch = chunks[start : start + insert_batch_size]
        _insert_batch(collection, batch)
        total_inserted += len(batch)
        print(f"[INFO] Inserted {total_inserted}/{len(chunks)} chunks")

    collection.flush()
    elapsed = time.time() - t0
    print(
        f"\n✅ Ingestion complete: {total_inserted} chunks in {elapsed:.1f}s "
        f"(collection: {collection.name}, entities: {collection.num_entities})"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest AWS documentation into Milvus for RAG"
    )
    parser.add_argument(
        "--docs-path",
        default=os.environ.get("DOCS_PATH", "/data/raw"),
        help="Directory containing .txt/.md files (default: /data/raw)",
    )
    parser.add_argument(
        "--milvus-host",
        default=os.environ.get("MILVUS_HOST", "localhost"),
        help="Milvus host (default: localhost)",
    )
    parser.add_argument(
        "--milvus-port",
        default=os.environ.get("MILVUS_PORT", "19530"),
        type=int,
        help="Milvus port (default: 19530)",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use built-in sample docs regardless of --docs-path",
    )
    args = parser.parse_args()

    if args.sample:
        print("[INFO] --sample flag set: using built-in AWS sample documents")
        # Trick load_documents into returning nothing so fallback triggers
        docs_path = "/nonexistent"
    else:
        docs_path = args.docs_path

    ingest(
        docs_path=docs_path,
        milvus_host=args.milvus_host,
        milvus_port=args.milvus_port,
    )


if __name__ == "__main__":
    main()
