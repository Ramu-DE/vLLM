#!/usr/bin/env python3
"""
vLLM Inference Test Script
Tests the deployed vLLM server with various prompts and measures performance.
"""

import argparse
import asyncio
import json
import time
from typing import List, Dict, Any
import aiohttp
from openai import OpenAI


class VLLMTester:
    def __init__(self, base_url: str, model: str = "llama-3.1-8b"):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.client = OpenAI(
            api_key="workshop-demo-key",  # vLLM doesn't validate this
            base_url=f"{self.base_url}/v1"
        )
    
    def test_health(self) -> bool:
        """Test if vLLM server is healthy"""
        try:
            import requests
            response = requests.get(f"{self.base_url}/health", timeout=10)
            return response.status_code == 200
        except Exception as e:
            print(f"Health check failed: {e}")
            return False
    
    def test_single_completion(self, prompt: str, max_tokens: int = 150) -> Dict[str, Any]:
        """Test a single completion"""
        start_time = time.time()
        
        try:
            response = self.client.completions.create(
                model=self.model,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.7,
                stop=["\n\n"]
            )
            
            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)
            
            # Extract response text and usage
            text = response.choices[0].text.strip()
            usage = response.usage
            
            return {
                "status": "success",
                "prompt": prompt[:100] + "..." if len(prompt) > 100 else prompt,
                "response": text[:200] + "..." if len(text) > 200 else text,
                "latency_ms": latency_ms,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens
            }
        
        except Exception as e:
            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)
            return {
                "status": "error",
                "prompt": prompt[:100] + "..." if len(prompt) > 100 else prompt,
                "response": f"Error: {str(e)}",
                "latency_ms": latency_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
    
    def test_chat_completion(self, message: str, max_tokens: int = 150) -> Dict[str, Any]:
        """Test chat completion format"""
        start_time = time.time()
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": message}
                ],
                max_tokens=max_tokens,
                temperature=0.7
            )
            
            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)
            
            # Extract response
            text = response.choices[0].message.content.strip()
            usage = response.usage
            
            return {
                "status": "success",
                "prompt": message[:100] + "..." if len(message) > 100 else message,
                "response": text[:200] + "..." if len(text) > 200 else text,
                "latency_ms": latency_ms,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens
            }
        
        except Exception as e:
            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)
            return {
                "status": "error",
                "prompt": message[:100] + "..." if len(message) > 100 else message,
                "response": f"Error: {str(e)}",
                "latency_ms": latency_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
    
    def test_streaming(self, prompt: str, max_tokens: int = 100) -> Dict[str, Any]:
        """Test streaming completion"""
        start_time = time.time()
        tokens = []
        first_token_time = None
        
        try:
            stream = self.client.completions.create(
                model=self.model,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.7,
                stream=True
            )
            
            for chunk in stream:
                if first_token_time is None:
                    first_token_time = time.time()
                
                if chunk.choices[0].text:
                    tokens.append(chunk.choices[0].text)
            
            end_time = time.time()
            total_latency_ms = int((end_time - start_time) * 1000)
            first_token_latency_ms = int((first_token_time - start_time) * 1000) if first_token_time else 0
            
            full_text = "".join(tokens)
            
            return {
                "status": "success",
                "prompt": prompt[:100] + "..." if len(prompt) > 100 else prompt,
                "response": full_text[:200] + "..." if len(full_text) > 200 else full_text,
                "total_latency_ms": total_latency_ms,
                "first_token_latency_ms": first_token_latency_ms,
                "tokens_generated": len(tokens),
                "tokens_per_second": len(tokens) / ((end_time - first_token_time) if first_token_time else 1)
            }
        
        except Exception as e:
            end_time = time.time()
            total_latency_ms = int((end_time - start_time) * 1000)
            return {
                "status": "error",
                "prompt": prompt[:100] + "..." if len(prompt) > 100 else prompt,
                "response": f"Error: {str(e)}",
                "total_latency_ms": total_latency_ms,
                "first_token_latency_ms": 0,
                "tokens_generated": 0,
                "tokens_per_second": 0
            }
    
    def run_comprehensive_test(self):
        """Run comprehensive test suite"""
        print("🧪 vLLM Inference Testing")
        print("=" * 50)
        
        # Test health first
        print("Testing server health...", end=" ")
        if self.test_health():
            print("✅ Healthy")
        else:
            print("❌ Failed")
            return
        
        # Test prompts
        test_prompts = [
            "Explain Amazon EKS in simple terms:",
            "What are the benefits of using AWS Bedrock for AI applications?",
            "How does AWS Inferentia improve machine learning inference performance?",
            "Describe the key features of AI agent architectures:",
            "What is RAG (Retrieval-Augmented Generation) and why is it useful?",
        ]
        
        print(f"\n📝 Testing {len(test_prompts)} completion prompts...")
        print("-" * 80)
        print(f"{'Prompt':<40} {'Status':<10} {'Latency':<10} {'Tokens':<10} {'Response Preview'}")
        print("-" * 80)
        
        results = []
        for prompt in test_prompts:
            result = self.test_single_completion(prompt)
            results.append(result)
            
            status_icon = "✅" if result["status"] == "success" else "❌"
            print(f"{result['prompt']:<40} {status_icon:<10} {result['latency_ms']:>7}ms {result['total_tokens']:>7} {result['response'][:30]}")
        
        # Test chat format
        print(f"\n💬 Testing chat completion format...")
        chat_result = self.test_chat_completion("What makes EKS a good platform for AI workloads?")
        status_icon = "✅" if chat_result["status"] == "success" else "❌"
        print(f"Chat test: {status_icon} {chat_result['latency_ms']}ms - {chat_result['response'][:100]}")
        
        # Test streaming
        print(f"\n🌊 Testing streaming completion...")
        stream_result = self.test_streaming("Write a brief explanation of microservices:")
        status_icon = "✅" if stream_result["status"] == "success" else "❌"
        print(f"Stream test: {status_icon} First token: {stream_result['first_token_latency_ms']}ms, "
              f"Total: {stream_result['total_latency_ms']}ms, "
              f"Speed: {stream_result['tokens_per_second']:.1f} tokens/sec")
        
        # Summary statistics
        successful_results = [r for r in results if r["status"] == "success"]
        if successful_results:
            avg_latency = sum(r["latency_ms"] for r in successful_results) / len(successful_results)
            avg_tokens = sum(r["total_tokens"] for r in successful_results) / len(successful_results)
            min_latency = min(r["latency_ms"] for r in successful_results)
            max_latency = max(r["latency_ms"] for r in successful_results)
            
            print(f"\n📊 Summary Statistics:")
            print("-" * 30)
            print(f"Successful requests: {len(successful_results)}/{len(results)}")
            print(f"Average latency: {avg_latency:.0f}ms")
            print(f"Latency range: {min_latency}ms - {max_latency}ms")
            print(f"Average tokens: {avg_tokens:.0f}")
            
            if stream_result["status"] == "success":
                print(f"Streaming performance: {stream_result['tokens_per_second']:.1f} tokens/sec")
        
        print(f"\n✅ Testing complete!")


def main():
    parser = argparse.ArgumentParser(description="Test vLLM inference server")
    parser.add_argument(
        "--url", 
        default="http://vllm-service.inference:8000",
        help="vLLM server base URL"
    )
    parser.add_argument(
        "--model",
        default="llama-3.1-8b",
        help="Model name to use for testing"
    )
    
    args = parser.parse_args()
    
    tester = VLLMTester(args.url, args.model)
    tester.run_comprehensive_test()


if __name__ == "__main__":
    main()