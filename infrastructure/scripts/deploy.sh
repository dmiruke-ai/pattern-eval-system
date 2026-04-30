#!/bin/bash
# Deployment script for Pattern-Eval-System to AWS ECS
# Usage: ./deploy.sh [environment]

set -e

ENVIRONMENT=${1:-production}
AWS_REGION=${AWS_REGION:-us-east-1}
PROJECT_NAME="pattern-eval-system"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Pattern-Eval-System AWS Deployment${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Environment: $ENVIRONMENT"
echo "Region: $AWS_REGION"
echo ""

# Check prerequisites
echo -e "${YELLOW}Checking prerequisites...${NC}"

if ! command -v aws &> /dev/null; then
    echo -e "${RED}ERROR: AWS CLI not installed${NC}"
    exit 1
fi

if ! command -v docker &> /dev/null; then
    echo -e "${RED}ERROR: Docker not installed${NC}"
    exit 1
fi

if ! command -v terraform &> /dev/null; then
    echo -e "${RED}ERROR: Terraform not installed${NC}"
    exit 1
fi

echo -e "${GREEN}✓ All prerequisites met${NC}"
echo ""

# Get AWS account ID
AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
echo "AWS Account ID: $AWS_ACCOUNT_ID"
echo ""

# ECR repository URL
ECR_REPO="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${PROJECT_NAME}"
echo "ECR Repository: $ECR_REPO"
echo ""

# Step 1: Build Docker image
echo -e "${YELLOW}Step 1: Building Docker image...${NC}"
cd ../..
docker build -t ${PROJECT_NAME}:latest .
docker tag ${PROJECT_NAME}:latest ${ECR_REPO}:latest
docker tag ${PROJECT_NAME}:latest ${ECR_REPO}:$(date +%Y%m%d-%H%M%S)
echo -e "${GREEN}✓ Docker image built${NC}"
echo ""

# Step 2: Login to ECR
echo -e "${YELLOW}Step 2: Logging in to ECR...${NC}"
aws ecr get-login-password --region ${AWS_REGION} | \
    docker login --username AWS --password-stdin ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com
echo -e "${GREEN}✓ Logged in to ECR${NC}"
echo ""

# Step 3: Create ECR repository if it doesn't exist
echo -e "${YELLOW}Step 3: Creating ECR repository (if needed)...${NC}"
aws ecr describe-repositories --repository-names ${PROJECT_NAME} --region ${AWS_REGION} 2>/dev/null || \
    aws ecr create-repository \
        --repository-name ${PROJECT_NAME} \
        --image-scanning-configuration scanOnPush=true \
        --encryption-configuration encryptionType=AES256 \
        --region ${AWS_REGION}
echo -e "${GREEN}✓ ECR repository ready${NC}"
echo ""

# Step 4: Push image to ECR
echo -e "${YELLOW}Step 4: Pushing image to ECR...${NC}"
docker push ${ECR_REPO}:latest
docker push ${ECR_REPO}:$(date +%Y%m%d-%H%M%S)
echo -e "${GREEN}✓ Image pushed to ECR${NC}"
echo ""

# Step 5: Initialize Terraform
echo -e "${YELLOW}Step 5: Initializing Terraform...${NC}"
cd infrastructure/terraform
terraform init
echo -e "${GREEN}✓ Terraform initialized${NC}"
echo ""

# Step 6: Plan Terraform changes
echo -e "${YELLOW}Step 6: Planning Terraform changes...${NC}"
terraform plan \
    -var="environment=${ENVIRONMENT}" \
    -var="aws_region=${AWS_REGION}" \
    -var="container_image=${ECR_REPO}:latest" \
    -out=tfplan
echo -e "${GREEN}✓ Terraform plan created${NC}"
echo ""

# Step 7: Apply Terraform
echo -e "${YELLOW}Step 7: Applying Terraform changes...${NC}"
read -p "Do you want to apply these changes? (yes/no): " confirm
if [ "$confirm" = "yes" ]; then
    terraform apply tfplan
    echo -e "${GREEN}✓ Terraform applied${NC}"
else
    echo -e "${YELLOW}Deployment cancelled${NC}"
    exit 0
fi
echo ""

# Step 8: Get deployment information
echo -e "${YELLOW}Step 8: Getting deployment information...${NC}"
ALB_DNS=$(terraform output -raw alb_dns_name)
echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Deployment Complete!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo -e "Dashboard URL: ${GREEN}http://${ALB_DNS}${NC}"
echo ""
echo "Note: It may take a few minutes for the service to become healthy."
echo "Check service status:"
echo "  aws ecs describe-services --cluster ${PROJECT_NAME}-cluster --services ${PROJECT_NAME}-service --region ${AWS_REGION}"
echo ""
echo "View logs:"
echo "  aws logs tail /ecs/${PROJECT_NAME} --follow --region ${AWS_REGION}"
echo ""
