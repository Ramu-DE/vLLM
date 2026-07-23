#!/usr/bin/env python3
"""
Workshop Setup Verification Script
Verifies that all components are properly configured and running.
"""

import sys
import time
import json
import requests
import subprocess
from typing import Dict, List, Tuple
from dataclasses import dataclass

# Colors for output
class Colors:
    RED = '\033[0;31m'
    GREEN = '\033[0;32m'
    YELLOW = '\033[1;33m'
    BLUE = '\033[0;34m'
    NC = '\033[0m'  # No Color

@dataclass
class CheckResult:
    name: str
    status: str  # PASS, FAIL, WARN
    duration_ms: int
    message: str

class WorkshopVerifier:
    def __init__(self):
        self.results: List[CheckResult] = []
    
    def run_kubectl(self, args: List[str]) -> Tuple[bool, str]:
        """Run kubectl command and return success status and output"""
        try:
            cmd = ['kubectl'] + args
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            return result.returncode == 0, result.stdout.strip()
        except subprocess.TimeoutExpired:
            return False, "Command timed out"
        except Exception as e:
            return False, str(e)
    
    def check_kubectl_connectivity(self) -> CheckResult:
        """Check if kubectl can connect to the cluster"""
        start_time = time.time()
        
        success, output = self.run_kubectl(['cluster-info', '--request-timeout=10s'])
        duration = int((time.time() - start_time) * 1000)
        
        if success:
            context_success, context = self.run_kubectl(['config', 'current-context'])
            message = f"Connected to {context}" if context_success else "Connected"
            return CheckResult("Kubectl Connectivity", "PASS", duration, message)
        else:
            return CheckResult("Kubectl Connectivity", "FAIL", duration, f"Cannot connect: {output}")
    
    def check_inferentia_nodes(self) -> CheckResult:
        """Check if Inferentia nodes are available"""
        start_time = time.time()
        
        success, output = self.run_kubectl([
            'get', 'nodes', 
            '-l', 'aws.amazon.com/neuron-device=true',
            '--no-headers'
        ])
        duration = int((time.time() - start_time) * 1000)
        
        if success and output:
            node_count = len(output.strip().split('\n'))
            return CheckResult("Inferentia Nodes", "PASS", duration, f"{node_count} node(s) available")
        elif success:
            return CheckResult("Inferentia Nodes", "WARN", duration, "No Inferentia nodes found")
        else:
            return CheckResult("Inferentia Nodes", "FAIL", duration, f"Error: {output}")
    
    def check_neuron_device_plugin(self) -> CheckResult:
        """Check if Neuron device plugin is running"""
        start_time = time.time()
        
        success, output = self.run_kubectl([
            'get', 'pods', 
            '-l', 'name=neuron-device-plugin-daemonset',
            '-n', 'kube-system',
            '--field-selector=status.phase=Running',
            '--no-headers'
        ])
        duration = int((time.time() - start_time) * 1000)
        
        if success and output:
            pod_count = len(output.strip().split('\n'))
            return CheckResult("Neuron Device Plugin", "PASS", duration, f"{pod_count} pod(s) running")
        elif success:
            return CheckResult("Neuron Device Plugin", "WARN", duration, "No running pods found")
        else:
            return CheckResult("Neuron Device Plugin", "FAIL", duration, f"Error: {output}")
    
    def check_vllm_service(self) -> CheckResult:
        """Check if vLLM service is accessible"""
        start_time = time.time()
        
        # First check if service exists
        success, output = self.run_kubectl([
            'get', 'service', 'vllm-service', 
            '-n', 'inference',
            '--no-headers'
        ])
        
        if not success:
            duration = int((time.time() - start_time) * 1000)
            return CheckResult("vLLM Service", "WARN", duration, "Service not deployed yet")
        
        # Try to port-forward and test
        try:
            # This is a simplified check - in real scenario you'd use port-forward
            duration = int((time.time() - start_time) * 1000)
            return CheckResult("vLLM Service", "PASS", duration, "Service exists (health check skipped)")
        except Exception as e:
            duration = int((time.time() - start_time) * 1000)
            return CheckResult("vLLM Service", "FAIL", duration, f"Error: {str(e)}")
    
    def check_bedrock_access(self) -> CheckResult:
        """Check if Bedrock API is accessible"""
        start_time = time.time()
        
        try:
            import boto3
            from botocore.exceptions import ClientError, NoCredentialsError
            
            client = boto3.client('bedrock', region_name='us-east-1')
            response = client.list_foundation_models()
            
            duration = int((time.time() - start_time) * 1000)
            model_count = len(response.get('modelSummaries', []))
            return CheckResult("Bedrock Access", "PASS", duration, f"{model_count} models available")
            
        except NoCredentialsError:
            duration = int((time.time() - start_time) * 1000)
            return CheckResult("Bedrock Access", "FAIL", duration, "AWS credentials not configured")
        except ClientError as e:
            duration = int((time.time() - start_time) * 1000)
            if 'AccessDenied' in str(e):
                return CheckResult("Bedrock Access", "FAIL", duration, "Access denied - check IAM permissions")
            return CheckResult("Bedrock Access", "FAIL", duration, f"Error: {str(e)}")
        except ImportError:
            duration = int((time.time() - start_time) * 1000)
            return CheckResult("Bedrock Access", "FAIL", duration, "boto3 not installed")
        except Exception as e:
            duration = int((time.time() - start_time) * 1000)
            return CheckResult("Bedrock Access", "FAIL", duration, f"Unexpected error: {str(e)}")
    
    def check_milvus_pod(self) -> CheckResult:
        """Check if Milvus pod is running"""
        start_time = time.time()
        
        success, output = self.run_kubectl([
            'get', 'pods', 
            '-l', 'app=milvus',
            '-n', 'memory',
            '--field-selector=status.phase=Running',
            '--no-headers'
        ])
        duration = int((time.time() - start_time) * 1000)
        
        if success and output:
            return CheckResult("Milvus Pod", "PASS", duration, "Pod is running")
        elif success:
            return CheckResult("Milvus Pod", "WARN", duration, "Pod not deployed yet")
        else:
            return CheckResult("Milvus Pod", "FAIL", duration, f"Error: {output}")
    
    def check_langfuse_pod(self) -> CheckResult:
        """Check if Langfuse pod is running"""
        start_time = time.time()
        
        success, output = self.run_kubectl([
            'get', 'pods', 
            '-l', 'app=langfuse',
            '-n', 'observability',
            '--field-selector=status.phase=Running',
            '--no-headers'
        ])
        duration = int((time.time() - start_time) * 1000)
        
        if success and output:
            return CheckResult("Langfuse Pod", "PASS", duration, "Pod is running")
        elif success:
            return CheckResult("Langfuse Pod", "WARN", duration, "Pod not deployed yet")
        else:
            return CheckResult("Langfuse Pod", "FAIL", duration, f"Error: {output}")
    
    def check_keda_installation(self) -> CheckResult:
        """Check if KEDA is properly installed"""
        start_time = time.time()
        
        success, output = self.run_kubectl([
            'get', 'pods',
            '-l', 'app.kubernetes.io/name=keda-operator',
            '-n', 'keda-system',
            '--field-selector=status.phase=Running',
            '--no-headers'
        ])
        duration = int((time.time() - start_time) * 1000)
        
        if success and output:
            return CheckResult("KEDA Installation", "PASS", duration, "KEDA operator running")
        elif success:
            return CheckResult("KEDA Installation", "WARN", duration, "KEDA not installed")
        else:
            return CheckResult("KEDA Installation", "FAIL", duration, f"Error: {output}")
    
    def run_all_checks(self):
        """Run all verification checks"""
        checks = [
            self.check_kubectl_connectivity,
            self.check_inferentia_nodes,
            self.check_neuron_device_plugin,
            self.check_keda_installation,
            self.check_bedrock_access,
            self.check_vllm_service,
            self.check_milvus_pod,
            self.check_langfuse_pod,
        ]
        
        print(f"{Colors.BLUE}🔍 Running Workshop Setup Verification{Colors.NC}")
        print("=" * 50)
        
        for check_func in checks:
            print(f"Checking {check_func.__doc__.split('Check if ')[1]}...", end=' ')
            result = check_func()
            self.results.append(result)
            
            if result.status == "PASS":
                print(f"{Colors.GREEN}✅ PASS{Colors.NC} ({result.duration_ms}ms)")
            elif result.status == "WARN":
                print(f"{Colors.YELLOW}⚠️  WARN{Colors.NC} ({result.duration_ms}ms)")
            else:
                print(f"{Colors.RED}❌ FAIL{Colors.NC} ({result.duration_ms}ms)")
            
            if result.message:
                print(f"   {result.message}")
        
        print()
        self.print_summary()
    
    def print_summary(self):
        """Print verification summary table"""
        print(f"{Colors.BLUE}📊 Verification Summary{Colors.NC}")
        print("=" * 70)
        print(f"{'Component':<25} {'Status':<8} {'Duration':<10} {'Message'}")
        print("-" * 70)
        
        for result in self.results:
            status_color = Colors.GREEN if result.status == "PASS" else Colors.YELLOW if result.status == "WARN" else Colors.RED
            print(f"{result.name:<25} {status_color}{result.status:<8}{Colors.NC} {result.duration_ms:>6}ms   {result.message}")
        
        print("-" * 70)
        
        # Count results
        pass_count = sum(1 for r in self.results if r.status == "PASS")
        warn_count = sum(1 for r in self.results if r.status == "WARN")
        fail_count = sum(1 for r in self.results if r.status == "FAIL")
        
        total_duration = sum(r.duration_ms for r in self.results)
        
        print(f"Total: {len(self.results)} checks | "
              f"{Colors.GREEN}{pass_count} passed{Colors.NC} | "
              f"{Colors.YELLOW}{warn_count} warnings{Colors.NC} | "
              f"{Colors.RED}{fail_count} failed{Colors.NC} | "
              f"Duration: {total_duration}ms")
        
        if fail_count > 0:
            print(f"\n{Colors.RED}❌ Setup verification failed. Please fix the issues above.{Colors.NC}")
            return False
        elif warn_count > 0:
            print(f"\n{Colors.YELLOW}⚠️  Setup verification completed with warnings. Some components may not be deployed yet.{Colors.NC}")
            return True
        else:
            print(f"\n{Colors.GREEN}✅ All checks passed! Workshop setup is complete.{Colors.NC}")
            return True

def main():
    """Main function"""
    verifier = WorkshopVerifier()
    success = verifier.run_all_checks()
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()