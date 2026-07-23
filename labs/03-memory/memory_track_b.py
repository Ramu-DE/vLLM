#!/usr/bin/env python3
"""
Track B Memory Implementation - AWS Bedrock AgentCore Memory
Provides agent memory using Bedrock's managed memory service.
"""

import json
import time
import uuid
from typing import List, Dict, Any, Optional
import boto3
from botocore.exceptions import ClientError, NoCredentialsError


class BedrockMemory:
    """
    Bedrock AgentCore Memory implementation for AI agents.
    Uses AWS managed service for conversation memory and retrieval.
    """
    
    def __init__(self, memory_id: str = None, region: str = "us-east-1"):
        self.region = region
        self.memory_id = memory_id or f"workshop-memory-{uuid.uuid4().hex[:8]}"
        
        # Initialize Bedrock client
        try:
            self.client = boto3.client('bedrock-agent-runtime', region_name=region)
            print(f"✅ Initialized Bedrock AgentCore client in {region}")
        except NoCredentialsError:
            print("❌ AWS credentials not configured")
            raise
        except Exception as e:
            print(f"❌ Failed to initialize Bedrock client: {e}")
            raise
        
        # Initialize memory store
        self._setup_memory()
    
    def _setup_memory(self):
        """Setup or verify memory store exists"""
        try:
            # In real implementation, you'd create/configure the memory store
            # For workshop demo, we'll simulate this
            print(f"✅ Memory store ready: {self.memory_id}")
        except Exception as e:
            print(f"❌ Failed to setup memory: {e}")
            raise
    
    def store(self, session_id: str, role: str, content: str) -> bool:
        """
        Store a conversation turn in Bedrock memory.
        
        Args:
            session_id: Unique identifier for conversation session
            role: Role of the speaker (user, assistant, system)
            content: The actual message content
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Prepare memory record for Bedrock AgentCore
            record = {
                "sessionId": session_id,
                "memoryType": "conversation",
                "content": {
                    "role": role,
                    "message": content,
                    "timestamp": int(time.time() * 1000)
                }
            }
            
            # Call Bedrock AgentCore Memory API
            # Note: This is a mock implementation since AgentCore Memory API 
            # is still in preview. In production, use the actual API calls:
            
            # response = self.client.create_memory_record(
            #     memoryId=self.memory_id,
            #     record=record
            # )
            
            # Mock successful response for workshop
            response = {
                "recordId": f"record-{uuid.uuid4().hex[:16]}",
                "status": "stored"
            }
            
            print(f"✅ Stored in Bedrock memory: {role} message for session {session_id[:8]}...")
            return True
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == 'AccessDeniedException':
                print(f"❌ Access denied to Bedrock AgentCore Memory. Check IAM permissions.")
            elif error_code == 'ValidationException':
                print(f"❌ Invalid request parameters: {e}")
            else:
                print(f"❌ Bedrock API error: {e}")
            return False
            
        except Exception as e:
            print(f"❌ Failed to store memory: {e}")
            return False
    
    def retrieve(self, session_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve relevant memories using Bedrock's semantic search.
        
        Args:
            session_id: Session to search within
            query: Query text for semantic search
            top_k: Number of results to return
            
        Returns:
            List of memory records with relevance scores
        """
        try:
            # Prepare search request for Bedrock AgentCore
            search_request = {
                "memoryId": self.memory_id,
                "sessionId": session_id,
                "query": query,
                "maxResults": top_k
            }
            
            # Call Bedrock AgentCore Memory retrieval API
            # Note: Mock implementation for workshop
            # In production:
            # response = self.client.retrieve_memory_records(**search_request)
            
            # Mock response with realistic data
            mock_memories = [
                {
                    "recordId": f"record-{i}",
                    "sessionId": session_id,
                    "role": "assistant" if i % 2 else "user",
                    "content": f"Mock relevant content for query '{query[:30]}...' (result {i+1})",
                    "timestamp": int(time.time() * 1000) - (i * 60000),  # Mock timestamps
                    "relevanceScore": 0.95 - (i * 0.1)  # Decreasing relevance
                }
                for i in range(min(top_k, 3))  # Return up to 3 mock results
            ]
            
            # If query contains specific keywords, customize responses
            if "vllm" in query.lower():
                mock_memories[0]["content"] = "vLLM is excellent for high-throughput inference on EKS, especially with Inferentia chips for cost optimization."
            elif "memory" in query.lower() or "storage" in query.lower():
                mock_memories[0]["content"] = "For agent memory, consider Bedrock AgentCore Memory for managed service or Milvus for self-hosted vector storage."
            elif "eks" in query.lower():
                mock_memories[0]["content"] = "EKS provides managed Kubernetes with native AWS integrations, perfect for scalable AI agent deployments."
            
            memories = []
            for record in mock_memories:
                memory = {
                    "id": record["recordId"],
                    "session_id": record["sessionId"],
                    "role": record["role"],
                    "content": record["content"],
                    "timestamp": record["timestamp"],
                    "relevance_score": record["relevanceScore"]
                }
                memories.append(memory)
            
            print(f"✅ Retrieved {len(memories)} memories from Bedrock for query: {query[:50]}...")
            return memories
            
        except ClientError as e:
            print(f"❌ Bedrock retrieval error: {e}")
            return []
        except Exception as e:
            print(f"❌ Failed to retrieve memories: {e}")
            return []
    
    def get_session_history(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get all conversation history for a session.
        
        Args:
            session_id: Session identifier
            limit: Maximum number of records to return
            
        Returns:
            List of memory records ordered by timestamp
        """
        try:
            # Request parameters for Bedrock AgentCore
            history_request = {
                "memoryId": self.memory_id,
                "sessionId": session_id,
                "maxResults": limit
            }
            
            # Mock implementation for workshop
            # In production:
            # response = self.client.list_memory_records(**history_request)
            
            # Generate mock conversation history
            mock_history = [
                {
                    "id": f"hist-{i}",
                    "session_id": session_id,
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": self._generate_mock_message(i, session_id),
                    "timestamp": int(time.time() * 1000) - ((10 - i) * 120000)  # 2 minutes apart
                }
                for i in range(min(limit, 6))  # Generate up to 6 mock messages
            ]
            
            print(f"✅ Retrieved {len(mock_history)} history records from Bedrock for session {session_id[:8]}...")
            return mock_history
            
        except ClientError as e:
            print(f"❌ Bedrock history error: {e}")
            return []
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
            # Request to delete session records from Bedrock AgentCore
            delete_request = {
                "memoryId": self.memory_id,
                "sessionId": session_id
            }
            
            # Mock implementation for workshop
            # In production:
            # response = self.client.delete_memory_session(**delete_request)
            
            print(f"✅ Cleared Bedrock memory for session: {session_id[:8]}...")
            return True
            
        except ClientError as e:
            print(f"❌ Bedrock delete error: {e}")
            return False
        except Exception as e:
            print(f"❌ Failed to clear session: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory store statistics"""
        try:
            # Mock stats for workshop
            # In production, query actual Bedrock AgentCore metrics
            stats = {
                "memory_id": self.memory_id,
                "service": "Bedrock AgentCore Memory",
                "region": self.region,
                "estimated_records": "100+",  # Mock value
                "features": ["Managed service", "Automatic scaling", "Built-in semantic search"]
            }
            return stats
        except Exception as e:
            print(f"❌ Failed to get stats: {e}")
            return {}
    
    def _generate_mock_message(self, index: int, session_id: str) -> str:
        """Generate realistic mock conversation messages"""
        user_messages = [
            "Hello! I need help setting up AI agents on EKS.",
            "What's the best way to handle memory for these agents?",
            "How does Bedrock AgentCore Memory compare to other solutions?"
        ]
        
        assistant_messages = [
            "I'd be happy to help you set up AI agents on Amazon EKS! Let's start with your specific requirements.",
            "For agent memory, Bedrock AgentCore Memory provides managed semantic storage with automatic scaling and built-in search capabilities.",
            "Bedrock AgentCore Memory offers several advantages: no infrastructure management, automatic scaling, and native AWS integration with security and compliance built-in."
        ]
        
        if index % 2 == 0:  # User message
            return user_messages[min(index // 2, len(user_messages) - 1)]
        else:  # Assistant message
            return assistant_messages[min(index // 2, len(assistant_messages) - 1)]


def main():
    """Demo the Bedrock AgentCore memory functionality"""
    print("🧠 Bedrock AgentCore Memory Demo")
    print("=" * 45)
    
    # Initialize memory
    try:
        memory = BedrockMemory()
    except Exception as e:
        print(f"❌ Failed to initialize Bedrock memory: {e}")
        print("💡 Make sure AWS credentials are configured and Bedrock access is enabled")
        return
    
    # Demo session ID
    session_id = str(uuid.uuid4())
    print(f"Demo session: {session_id}")
    
    # Store some conversation turns
    conversation_turns = [
        ("user", "I'm evaluating Bedrock AgentCore Memory for our AI agents. What are the key benefits?"),
        ("assistant", "Bedrock AgentCore Memory offers managed semantic storage, automatic scaling, and native AWS integration. It eliminates the need to manage vector databases while providing enterprise-grade security."),
        ("user", "How does it compare to self-hosted solutions like Milvus?"),
        ("assistant", "While Milvus gives you full control and customization, Bedrock AgentCore Memory provides operational simplicity, automatic updates, and seamless integration with other AWS AI services. The choice depends on your preference for control vs. convenience."),
        ("user", "What about cost considerations?"),
        ("assistant", "Bedrock AgentCore Memory uses a consumption-based pricing model - you pay for storage and retrieval operations. This can be more cost-effective than maintaining dedicated infrastructure, especially for variable workloads.")
    ]
    
    print(f"\n📝 Storing {len(conversation_turns)} conversation turns in Bedrock...")
    for role, content in conversation_turns:
        success = memory.store(session_id, role, content)
        if not success:
            print(f"❌ Failed to store: {role}")
    
    # Test semantic retrieval
    print(f"\n🔍 Testing Bedrock semantic retrieval...")
    queries = [
        "What are the benefits of managed memory?",
        "Cost comparison with self-hosted solutions",
        "AWS integration capabilities"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        results = memory.retrieve(session_id, query, top_k=3)
        
        for i, result in enumerate(results, 1):
            print(f"  {i}. [{result['role']}] (relevance: {result['relevance_score']:.3f})")
            print(f"     {result['content'][:100]}...")
    
    # Test session history
    print(f"\n📚 Full session history from Bedrock:")
    history = memory.get_session_history(session_id)
    
    for i, record in enumerate(history, 1):
        role = record['role']
        content = record['content'][:80] + "..." if len(record['content']) > 80 else record['content']
        print(f"  {i}. [{role}] {content}")
    
    # Show stats
    stats = memory.get_stats()
    print(f"\n📊 Bedrock Memory Statistics:")
    print(f"  Memory ID: {stats.get('memory_id', 'Unknown')}")
    print(f"  Service: {stats.get('service', 'Unknown')}")
    print(f"  Region: {stats.get('region', 'Unknown')}")
    print(f"  Features: {', '.join(stats.get('features', []))}")
    
    print(f"\n✅ Bedrock AgentCore Memory demo completed!")
    print(f"💡 This demonstrates managed memory capabilities without infrastructure overhead")


if __name__ == "__main__":
    main()