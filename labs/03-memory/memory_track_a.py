#!/usr/bin/env python3
"""
Track A Memory Implementation - Milvus Vector Database
Provides agent memory using Milvus for vector storage and retrieval.
"""

import json
import time
import uuid
from typing import List, Dict, Any, Optional
import numpy as np
from pymilvus import (
    Collection, 
    CollectionSchema, 
    FieldSchema, 
    DataType, 
    connections, 
    utility,
    MilvusException
)
from sentence_transformers import SentenceTransformer


class MilvusMemory:
    """
    Milvus-based memory implementation for AI agents.
    Stores conversation history with semantic vector search capabilities.
    """
    
    def __init__(self, host: str = "milvus.memory", port: int = 19530, collection_name: str = "agent_memory"):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.collection = None
        self.embedding_model = None
        self.embedding_dimension = 384  # all-MiniLM-L6-v2 dimension
        
        # Initialize connections and models
        self._connect_to_milvus()
        self._load_embedding_model()
        self._setup_collection()
    
    def _connect_to_milvus(self):
        """Establish connection to Milvus server"""
        try:
            connections.connect(
                alias="default",
                host=self.host,
                port=self.port,
                timeout=10
            )
            print(f"✅ Connected to Milvus at {self.host}:{self.port}")
        except Exception as e:
            print(f"❌ Failed to connect to Milvus: {e}")
            raise
    
    def _load_embedding_model(self):
        """Load sentence transformer model for embeddings"""
        try:
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            print("✅ Loaded embedding model: all-MiniLM-L6-v2")
        except Exception as e:
            print(f"❌ Failed to load embedding model: {e}")
            raise
    
    def _setup_collection(self):
        """Create or load the memory collection with proper schema"""
        try:
            # Define schema
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="session_id", dtype=DataType.VARCHAR, max_length=64),
                FieldSchema(name="role", dtype=DataType.VARCHAR, max_length=16),
                FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=2048),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dimension),
                FieldSchema(name="timestamp", dtype=DataType.INT64)
            ]
            
            schema = CollectionSchema(
                fields=fields,
                description="Agent conversation memory with semantic search"
            )
            
            # Create or get collection
            if utility.has_collection(self.collection_name):
                self.collection = Collection(name=self.collection_name)
                print(f"✅ Loaded existing collection: {self.collection_name}")
            else:
                self.collection = Collection(
                    name=self.collection_name,
                    schema=schema
                )
                print(f"✅ Created new collection: {self.collection_name}")
            
            # Create index on embedding field for fast vector search
            index_params = {
                "metric_type": "IP",  # Inner Product (cosine similarity)
                "index_type": "IVF_FLAT",
                "params": {"nlist": 128}
            }
            
            if not self.collection.has_index():
                self.collection.create_index(
                    field_name="embedding",
                    index_params=index_params
                )
                print("✅ Created vector index")
            
            # Load collection into memory
            self.collection.load()
            print("✅ Collection loaded into memory")
            
        except Exception as e:
            print(f"❌ Failed to setup collection: {e}")
            raise
    
    def _embed_text(self, text: str) -> List[float]:
        """Generate embedding for text"""
        try:
            embedding = self.embedding_model.encode(text, normalize_embeddings=True)
            return embedding.tolist()
        except Exception as e:
            print(f"❌ Failed to embed text: {e}")
            raise
    
    def store(self, session_id: str, role: str, content: str) -> bool:
        """
        Store a conversation turn in memory.
        
        Args:
            session_id: Unique identifier for conversation session
            role: Role of the speaker (user, assistant, system)
            content: The actual message content
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Generate embedding for content
            embedding = self._embed_text(content)
            
            # Prepare data for insertion
            data = [
                [session_id],
                [role],
                [content],
                [embedding],
                [int(time.time() * 1000)]  # Timestamp in milliseconds
            ]
            
            # Insert into collection
            result = self.collection.insert(data)
            
            # Flush to ensure data is persisted
            self.collection.flush()
            
            print(f"✅ Stored memory: {role} message for session {session_id[:8]}...")
            return True
            
        except Exception as e:
            print(f"❌ Failed to store memory: {e}")
            return False
    
    def retrieve(self, session_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve relevant memories using semantic search.
        
        Args:
            session_id: Session to search within
            query: Query text for semantic search
            top_k: Number of results to return
            
        Returns:
            List of memory records with similarity scores
        """
        try:
            # Generate query embedding
            query_embedding = self._embed_text(query)
            
            # Define search parameters
            search_params = {
                "metric_type": "IP",
                "params": {"nprobe": 16}
            }
            
            # Search with session filter
            results = self.collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                expr=f'session_id == "{session_id}"',
                output_fields=["session_id", "role", "content", "timestamp"]
            )
            
            # Format results
            memories = []
            for hits in results:
                for hit in hits:
                    memory = {
                        "id": hit.id,
                        "session_id": hit.entity.get("session_id"),
                        "role": hit.entity.get("role"),
                        "content": hit.entity.get("content"),
                        "timestamp": hit.entity.get("timestamp"),
                        "similarity_score": hit.score
                    }
                    memories.append(memory)
            
            print(f"✅ Retrieved {len(memories)} memories for query: {query[:50]}...")
            return memories
            
        except Exception as e:
            print(f"❌ Failed to retrieve memories: {e}")
            return []
    
    def get_session_history(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get all conversation history for a session in chronological order.
        
        Args:
            session_id: Session identifier
            limit: Maximum number of records to return
            
        Returns:
            List of memory records ordered by timestamp
        """
        try:
            # Query for all records in session
            results = self.collection.query(
                expr=f'session_id == "{session_id}"',
                output_fields=["id", "session_id", "role", "content", "timestamp"],
                limit=limit
            )
            
            # Sort by timestamp
            history = sorted(results, key=lambda x: x["timestamp"])
            
            print(f"✅ Retrieved {len(history)} history records for session {session_id[:8]}...")
            return history
            
        except Exception as e:
            print(f"❌ Failed to get session history: {e}")
            return []
    
    def clear_session(self, session_id: str) -> bool:
        """
        Clear all memories for a specific session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Delete records matching session_id
            self.collection.delete(expr=f'session_id == "{session_id}"')
            self.collection.flush()
            
            print(f"✅ Cleared session memories: {session_id[:8]}...")
            return True
            
        except Exception as e:
            print(f"❌ Failed to clear session: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            stats = self.collection.get_stats()
            return {
                "total_records": stats.row_count,
                "collection_name": self.collection_name,
                "embedding_dimension": self.embedding_dimension
            }
        except Exception as e:
            print(f"❌ Failed to get stats: {e}")
            return {}


def main():
    """Demo the Milvus memory functionality"""
    print("🧠 Milvus Memory Demo")
    print("=" * 40)
    
    # Initialize memory
    memory = MilvusMemory()
    
    # Demo session ID
    session_id = str(uuid.uuid4())
    print(f"Demo session: {session_id}")
    
    # Store some conversation turns
    conversation_turns = [
        ("user", "Hello! I'm working on deploying AI agents on EKS. Can you help?"),
        ("assistant", "I'd be happy to help you deploy AI agents on Amazon EKS. What specific aspects would you like to focus on - the infrastructure setup, agent deployment, or monitoring?"),
        ("user", "I'm particularly interested in using vLLM for inference. Is that a good choice?"),
        ("assistant", "Yes, vLLM is an excellent choice for inference! It's optimized for high throughput and works great on EKS, especially with AWS Inferentia for cost-effective scaling."),
        ("user", "What about memory management for the agents?"),
        ("assistant", "For agent memory, you have several options: Milvus for vector storage (like we're using now), Redis for caching, or AWS services like DynamoDB. Milvus is great for semantic search across conversation history.")
    ]
    
    print(f"\n📝 Storing {len(conversation_turns)} conversation turns...")
    for role, content in conversation_turns:
        success = memory.store(session_id, role, content)
        if not success:
            print(f"❌ Failed to store: {role}")
    
    # Test semantic retrieval
    print(f"\n🔍 Testing semantic retrieval...")
    queries = [
        "How do I set up vLLM?",
        "What storage options are available?",
        "EKS deployment questions"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        results = memory.retrieve(session_id, query, top_k=3)
        
        for i, result in enumerate(results, 1):
            print(f"  {i}. [{result['role']}] (score: {result['similarity_score']:.3f})")
            print(f"     {result['content'][:100]}...")
    
    # Test session history
    print(f"\n📚 Full session history:")
    history = memory.get_session_history(session_id)
    
    for i, record in enumerate(history, 1):
        timestamp = record['timestamp']
        role = record['role']
        content = record['content'][:80] + "..." if len(record['content']) > 80 else record['content']
        print(f"  {i}. [{role}] {content}")
    
    # Show stats
    stats = memory.get_stats()
    print(f"\n📊 Memory Statistics:")
    print(f"  Total records: {stats.get('total_records', 'Unknown')}")
    print(f"  Collection: {stats.get('collection_name', 'Unknown')}")
    print(f"  Embedding dimension: {stats.get('embedding_dimension', 'Unknown')}")
    
    print(f"\n✅ Milvus memory demo completed!")


if __name__ == "__main__":
    main()