#!/bin/bash
set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Workshop configuration
WORKSHOP_NAMESPACE="workshop"
TEAM_PREFIX=${TEAM_PREFIX:-"team"}
CLUSTER_NAME="ai-agents-workshop"

echo -e "${BLUE}🚀 AI Agents Workshop Initialization${NC}"
echo "========================================"

# Function to print status
print_status() {
    local status=$1
    local message=$2
    if [[ $status == "OK" ]]; then
        echo -e "${GREEN}✅ ${message}${NC}"
    elif [[ $status == "WARN" ]]; then
        echo -e "${YELLOW}⚠️  ${message}${NC}"
    elif [[ $status == "ERROR" ]]; then
        echo -e "${RED}❌ ${message}${NC}"
        exit 1
    else
        echo -e "${BLUE}ℹ️  ${message}${NC}"
    fi
}

# Check prerequisites
print_status "INFO" "Checking prerequisites..."

# Check kubectl
if ! command -v kubectl &> /dev/null; then
    print_status "ERROR" "kubectl not found. Please install kubectl."
fi
print_status "OK" "kubectl found"

# Check helm
if ! command -v helm &> /dev/null; then
    print_status "ERROR" "helm not found. Please install helm."
fi
print_status "OK" "helm found"

# Check aws cli
if ! command -v aws &> /dev/null; then
    print_status "ERROR" "aws cli not found. Please install aws cli."
fi
print_status "OK" "aws cli found"

# Check python3
if ! command -v python3 &> /dev/null; then
    print_status "ERROR" "python3 not found. Please install python3."
fi
print_status "OK" "python3 found"

# Check cluster connectivity
print_status "INFO" "Checking EKS cluster connectivity..."
if ! kubectl cluster-info &> /dev/null; then
    print_status "ERROR" "Cannot connect to EKS cluster. Run: aws eks update-kubeconfig --name ${CLUSTER_NAME}"
fi
print_status "OK" "Connected to EKS cluster: $(kubectl config current-context)"

# Apply base infrastructure
print_status "INFO" "Applying base Kubernetes manifests..."

# Apply namespaces
kubectl apply -f ../infrastructure/namespaces.yaml
print_status "OK" "Namespaces created"

# Apply RBAC
kubectl apply -f ../infrastructure/rbac.yaml
print_status "OK" "RBAC configured"

# Apply network policies
kubectl apply -f ../infrastructure/network-policies.yaml
print_status "OK" "Network policies applied"

# Install Neuron device plugin
print_status "INFO" "Installing AWS Neuron device plugin..."
kubectl apply -f https://raw.githubusercontent.com/aws-neuron/aws-neuron-sdk/v2.20.2/src/k8/k8s-neuron-device-plugin.yml
sleep 10
kubectl wait --for=condition=ready pod -l name=neuron-device-plugin-daemonset -n kube-system --timeout=120s
print_status "OK" "Neuron device plugin installed"

# Create team namespace if specified
if [[ -n "${TEAM_NAME:-}" ]]; then
    print_status "INFO" "Creating team namespace: ${TEAM_PREFIX}-${TEAM_NAME}"
    kubectl create namespace "${TEAM_PREFIX}-${TEAM_NAME}" --dry-run=client -o yaml | kubectl apply -f -
    kubectl label namespace "${TEAM_PREFIX}-${TEAM_NAME}" app.kubernetes.io/part-of=ai-agents-workshop
    print_status "OK" "Team namespace created"
fi

# Install KEDA for auto-scaling
print_status "INFO" "Installing KEDA..."
helm repo add kedacore https://kedacore.github.io/charts
helm repo update
helm upgrade --install keda kedacore/keda --namespace keda-system --create-namespace \
    --set prometheus.metricServer.enabled=true \
    --set prometheus.operator.enabled=true
kubectl wait --for=condition=ready pod -l app.kubernetes.io/name=keda-operator -n keda-system --timeout=120s
print_status "OK" "KEDA installed"

# Create secrets from AWS SSM parameters (if they exist)
print_status "INFO" "Creating secrets from AWS SSM parameters..."

# Function to create secret from SSM
create_secret_from_ssm() {
    local secret_name=$1
    local namespace=$2
    local ssm_path=$3
    local key_name=${4:-"value"}
    
    if aws ssm get-parameter --name "$ssm_path" --with-decryption &> /dev/null; then
        local value=$(aws ssm get-parameter --name "$ssm_path" --with-decryption --query 'Parameter.Value' --output text)
        kubectl create secret generic "$secret_name" \
            --from-literal="$key_name=$value" \
            --namespace="$namespace" \
            --dry-run=client -o yaml | kubectl apply -f -
        print_status "OK" "Secret $secret_name created in $namespace"
    else
        print_status "WARN" "SSM parameter $ssm_path not found, skipping secret $secret_name"
    fi
}

# Create workshop secrets
create_secret_from_ssm "langfuse-secret" "observability" "/workshop/langfuse/nextauth-secret" "nextauth-secret"
create_secret_from_ssm "langfuse-secret" "observability" "/workshop/langfuse/salt" "salt"
create_secret_from_ssm "milvus-secret" "memory" "/workshop/milvus/root-password" "root-password"
create_secret_from_ssm "workshop-config" "workshop" "/workshop/config/bedrock-region" "bedrock-region"

# Create ConfigMaps
print_status "INFO" "Creating ConfigMaps..."

kubectl create configmap workshop-config \
    --from-literal=vllm-url="http://vllm-service.inference:8000" \
    --from-literal=milvus-host="milvus.memory" \
    --from-literal=milvus-port="19530" \
    --from-literal=langfuse-host="http://langfuse.observability:3000" \
    --from-literal=mcp-endpoint="http://mcp-server.mcp:3000" \
    --namespace=workshop \
    --dry-run=client -o yaml | kubectl apply -f -

print_status "OK" "Workshop ConfigMap created"

# Install dependencies
print_status "INFO" "Installing Python dependencies..."
pip3 install --user requests boto3 kubernetes openai pymilvus sentence-transformers langfuse-python aws-xray-sdk &> /dev/null
print_status "OK" "Python dependencies installed"

# Final verification
print_status "INFO" "Running setup verification..."
python3 verify-setup.py

print_status "OK" "Workshop initialization complete!"
echo ""
echo -e "${GREEN}🎉 Ready to start the workshop!${NC}"
echo ""
echo "Next steps:"
echo "1. cd ../01-vllm && kubectl apply -f ."
echo "2. Follow the module guides in order"
echo "3. Use 'kubectl get pods -A' to monitor deployments"
echo ""
echo "Useful commands:"
echo "- kubectl logs -f deployment/vllm-server -n inference"
echo "- kubectl port-forward svc/langfuse 3000:3000 -n observability"
echo "- kubectl get events --sort-by=.metadata.creationTimestamp"
echo ""