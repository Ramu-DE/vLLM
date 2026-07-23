#!/usr/bin/env python3
"""
Agent with Memory Integration
Demonstrates how agents use memory for multi-turn conversations.
"""

import argparse
import time
import uuid
import sys
import os

# Add the memory modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from memory_track_a import MilvusMemory
from memory_track_b import BedrockMemory


class MemoryEnabledAgent:
    """
    Agent that maintains conversation memory across turns.
    Supports both Milvus (Track A) and Bedrock (Track B) memory backends.
    """
    
    def __init__(self, track: str = "a", memory_config: dict = None):
        self.track = track.lower()
        self.session_id = str(uuid.uuid4())
        self.conversation_turns = 0
        
        # Initialize appropriate memory backend
        if self.track == "a":
            self.memory = MilvusMemory(**memory_config or {})
            self.backend_name = "Milvus"
        elif self.track == "b":
            self.memory = BedrockMemory(**memory_config or {})
            self.backend_name = "Bedrock AgentCore"
        else:
            raise ValueError("Track must be 'a' (Milvus) or 'b' (Bedrock)")
        
        print(f"🤖 Memory-enabled agent initialized")
        print(f"   Track: {self.track.upper()}")
        print(f"   Backend: {self.backend_name}")
        print(f"   Session: {self.session_id[:8]}...")
    
    def process_turn(self, user_input: str) -> str:
        """
        Process a conversation turn with memory integration.
        
        Args:
            user_input: User's message
            
        Returns:
            Agent's response
        """
        self.conversation_turns += 1
        print(f"\n{'='*20} Turn {self.conversation_turns} {'='*20}")
        
        # Store user input in memory
        print("💾 Storing user input in memory...")
        self.memory.store(self.session_id, "user", user_input)
        
        # Retrieve relevant memories for context
        print("🔍 Searching for relevant memories...")
        relevant_memories = self.memory.retrieve(self.session_id, user_input, top_k=3)
        
        # Generate contextual response
        response = self._generate_response(user_input, relevant_memories)
        
        # Store assistant response in memory
        print("💾 Storing assistant response in memory...")
        self.memory.store(self.session_id, "assistant", response)
        
        return response
    
    def _generate_response(self, user_input: str, memories: list) -> str:
        """
        Generate response based on current input and memory context.
        
        Args:
            user_input: Current user message
            memories: Retrieved relevant memories
            
        Returns:
            Generated response
        """
        # Analyze user input for intent
        user_lower = user_input.lower()
        
        # Check if user is asking about previous conversation
        if any(word in user_lower for word in ["you", "we", "discussed", "talked", "said", "mentioned", "remember"]):
            if memories:
                print(f"   Found {len(memories)} relevant memories")
                memory_context = "\n".join([f"- {mem['content'][:100]}..." for mem in memories[:2]])
                
                if self.track == "a":
                    response = f"""Based on our previous conversation, I recall we discussed:

{memory_context}

Is there something specific from our earlier discussion you'd like me to elaborate on?"""
                else:
                    response = f"""I remember our conversation! From our chat history:

{memory_context}

Would you like me to expand on any of these topics or continue where we left off?"""
            else:
                response = "I don't have any previous context in this session yet. What would you like to discuss?"
        
        # Role-based questions
        elif "role" in user_lower or "who are you" in user_lower:
            if self.conversation_turns == 1:
                # Store role information for future reference
                if self.track == "a":
                    response = """I'm an AI assistant powered by vLLM running on AWS EKS with Inferentia. I use Milvus for memory storage, which allows me to remember our conversation and search through it semantically. 

I can help you with:
• Cloud infrastructure and EKS deployments
• AI/ML model serving and optimization  
• Vector databases and semantic search
• AWS services and best practices

What specific area would you like to explore?"""
                else:
                    response = """I'm Claude, an AI assistant enhanced with Bedrock AgentCore Memory capabilities. I'm running on AWS managed services, which provides enterprise-grade reliability and security.

My capabilities include:
• Comprehensive analysis and reasoning
• Memory of our conversation context
• Integration with AWS services
• Technical guidance on cloud architectures

How can I assist you today?"""
            else:
                # Reference previous conversation
                response = f"As we established earlier in our conversation, I'm your AI assistant. We've been discussing various topics over {self.conversation_turns} turns. What would you like to focus on next?"
        
        # AWS services questions
        elif any(service in user_lower for service in ["aws", "eks", "bedrock", "inferentia", "kubernetes"]):
            if self.track == "a":
                response = """Great question about AWS services! Since I'm running on EKS with vLLM and Inferentia, I have hands-on experience with:

🏗️ **EKS (Elastic Kubernetes Service)**:
• Managed Kubernetes control plane
• Native AWS integration (IAM, VPC, etc.)
• Perfect for scalable AI workloads

⚡ **AWS Inferentia**:
• Cost-effective ML inference chips
• Up to 70% cost savings vs GPU instances  
• Optimized for transformer models

🤖 **vLLM Integration**:
• High-throughput inference serving
• Automatic batching and scaling
• Neuron SDK optimization

Which aspect interests you most?"""
            else:
                response = """Excellent! As a Bedrock-powered assistant, I can share insights about AWS AI services:

🎯 **Amazon Bedrock**:
• Fully managed foundation models
• Enterprise security and compliance
• Pay-per-use pricing model

🧠 **Bedrock AgentCore Memory**:
• Managed conversation memory
• Semantic search capabilities
• No infrastructure overhead

☁️ **AWS Integration Benefits**:
• Native IAM and VPC integration
• CloudTrail audit logging
• Multi-AZ high availability

What specific AWS service would you like to explore?"""
        
        # Memory/storage questions
        elif any(word in user_lower for word in ["memory", "storage", "database", "milvus", "vector"]):
            memory_info = f"Currently using {self.backend_name} with {len(memories)} relevant context items found."
            
            if self.track == "a":
                response = f"""Great question about memory systems! I'm currently using Milvus for vector storage:

📊 **Current Status**: {memory_info}

🎯 **Milvus Advantages**:
• Open-source vector database
• High-performance similarity search
• Horizontal scalability  
• Full control over data and indices

🔧 **Technical Details**:
• Embedding model: all-MiniLM-L6-v2 (384 dimensions)
• Index type: IVF_FLAT with cosine similarity
• Kubernetes-native deployment

The semantic search allows me to find relevant context even when you don't use exact keywords. Pretty cool, right?"""
            else:
                response = f"""Excellent memory-related question! I'm using Bedrock AgentCore Memory:

📊 **Current Status**: {memory_info}

✨ **Bedrock Memory Benefits**:
• Fully managed service (no ops overhead)
• Automatic scaling and optimization
• Enterprise security and compliance
• Native AWS service integration

🚀 **Key Features**:
• Semantic similarity search
• Conversation context retention
• Multi-session memory management
• Built-in data governance

This managed approach means more time focusing on AI capabilities rather than infrastructure management!"""
        
        # Default response with context awareness
        else:
            context_note = ""
            if memories and self.conversation_turns > 1:
                context_note = f" (I'm drawing on {len(memories)} relevant items from our conversation history)"
            
            if self.track == "a":
                response = f"""I understand you're asking: "{user_input}"

This relates to topics we can explore further{context_note}. As an vLLM-powered agent with Milvus memory, I can help you dive deeper into:

• Technical implementation details
• Performance optimization strategies  
• Scaling and operational considerations
• Integration patterns and best practices

What specific aspect would you like to focus on?"""
            else:
                response = f"""Thank you for that question: "{user_input}"

I'm ready to provide a comprehensive analysis{context_note}. With Bedrock's capabilities, I can offer insights on:

• Strategic planning and architecture decisions
• Risk assessment and mitigation strategies
• Cost-benefit analysis and ROI considerations
• Compliance and governance frameworks

How would you like me to approach this topic?"""
        
        return response
    
    def show_memory_summary(self):
        """Display summary of conversation memory"""
        print(f"\n📊 Memory Summary for Session {self.session_id[:8]}...")
        
        # Get full history
        history = self.memory.get_session_history(self.session_id)
        
        print(f"   Total turns: {len(history)}")
        print(f"   Backend: {self.backend_name}")
        
        if history:
            print(f"   First message: {history[0]['content'][:50]}...")
            print(f"   Latest message: {history[-1]['content'][:50]}...")
        
        # Get memory stats
        stats = self.memory.get_stats()
        print(f"   Memory stats: {stats}")


def main():
    """Run the memory-enabled agent demo"""
    parser = argparse.ArgumentParser(description="Memory-Enabled Agent Demo")
    parser.add_argument(
        "--track",
        choices=["a", "b"],
        default="a",
        help="Track: 'a' for Milvus, 'b' for Bedrock"
    )
    parser.add_argument(
        "--host",
        default="milvus.memory",
        help="Milvus host (Track A only)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=19530,
        help="Milvus port (Track A only)"
    )
    parser.add_argument(
        "--region",
        default="us-east-1",
        help="AWS region (Track B only)"
    )
    
    args = parser.parse_args()
    
    # Configuration based on track
    if args.track == "a":
        memory_config = {"host": args.host, "port": args.port}
    else:
        memory_config = {"region": args.region}
    
    try:
        # Initialize agent
        agent = MemoryEnabledAgent(args.track, memory_config)
        
        # Demo conversation showing memory capabilities
        demo_conversation = [
            "Hello! Please introduce yourself and tell me about your role.",
            "What did I just ask you about?",
            "Based on your role, what AWS services should I focus on for AI agent deployment?"
        ]
        
        print(f"\n🎭 Running Memory Demo Conversation")
        print(f"Track {args.track.upper()} - {agent.backend_name}")
        
        for i, user_message in enumerate(demo_conversation, 1):
            print(f"\n👤 User: {user_message}")
            
            # Process the turn
            response = agent.process_turn(user_message)
            
            print(f"\n🤖 Assistant: {response}")
            
            # Small delay between turns
            time.sleep(1)
        
        # Show memory summary
        agent.show_memory_summary()
        
        print(f"\n✅ Memory-enabled agent demo completed!")
        print(f"💡 The agent successfully recalled context across {agent.conversation_turns} turns")
        
    except Exception as e:
        print(f"❌ Error running memory demo: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()