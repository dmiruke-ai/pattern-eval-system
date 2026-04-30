# AWS Deployment Guide - Pattern-Eval-System

Complete guide for deploying the Pattern-Eval-System to AWS using multiple deployment options.

## 📋 Table of Contents

1. [Prerequisites](#prerequisites)
2. [Deployment Options](#deployment-options)
3. [Option 1: ECS Fargate (Recommended)](#option-1-ecs-fargate-recommended)
4. [Option 2: EC2 with Docker](#option-2-ec2-with-docker)
5. [Option 3: Docker Compose (Development)](#option-3-docker-compose-development)
6. [Cost Estimation](#cost-estimation)
7. [Monitoring & Maintenance](#monitoring--maintenance)
8. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### Required Tools

```bash
# AWS CLI
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip awscliv2.zip
sudo ./aws/install

# Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Terraform
wget https://releases.hashicorp.com/terraform/1.7.0/terraform_1.7.0_linux_amd64.zip
unzip terraform_1.7.0_linux_amd64.zip
sudo mv terraform /usr/local/bin/
```

### AWS Configuration

```bash
# Configure AWS credentials
aws configure

# Test connection
aws sts get-caller-identity
```

---

## Deployment Options

| Option | Use Case | Cost/Month | Scalability | Complexity |
|--------|----------|------------|-------------|------------|
| **ECS Fargate** | Production | $50-150 | Auto-scaling | Medium |
| **EC2 + Docker** | Small teams | $30-80 | Manual | Low |
| **Docker Compose** | Development | $0 (local) | None | Very Low |

---

## Option 1: ECS Fargate (Recommended)

### Architecture

```
Internet → Route53 → ALB → ECS Fargate (2+ tasks) → ECR
                     ↓
                CloudWatch Logs
```

### Components

- **VPC**: Isolated network with public/private subnets
- **ALB**: Application Load Balancer for traffic distribution
- **ECS Fargate**: Serverless container orchestration
- **ECR**: Docker image repository
- **CloudWatch**: Logging and monitoring
- **Auto Scaling**: CPU/Memory-based scaling

### Quick Deploy

```bash
cd infrastructure/scripts

# Deploy everything
./deploy.sh production

# This will:
# 1. Build Docker image
# 2. Push to ECR
# 3. Create infrastructure with Terraform
# 4. Deploy ECS service
```

### Manual Steps

#### 1. Build and Push Image

```bash
# Get AWS account ID
AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
AWS_REGION=us-east-1

# Build image
docker build -t pattern-eval-system:latest .

# Tag for ECR
ECR_REPO="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/pattern-eval-system"
docker tag pattern-eval-system:latest ${ECR_REPO}:latest

# Login to ECR
aws ecr get-login-password --region ${AWS_REGION} | \
    docker login --username AWS --password-stdin ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com

# Create repository
aws ecr create-repository --repository-name pattern-eval-system --region ${AWS_REGION}

# Push image
docker push ${ECR_REPO}:latest
```

#### 2. Deploy Infrastructure

```bash
cd infrastructure/terraform

# Initialize Terraform
terraform init

# Review plan
terraform plan \
    -var="container_image=${ECR_REPO}:latest" \
    -var="aws_region=us-east-1" \
    -var="environment=production"

# Apply
terraform apply
```

#### 3. Get Access URL

```bash
# Get ALB DNS name
terraform output alb_dns_name

# Access dashboard
# http://<alb-dns-name>
```

### Configuration Variables

Edit `infrastructure/terraform/main.tf`:

```hcl
variable "container_cpu" {
  default = 1024  # 1 vCPU (256, 512, 1024, 2048, 4096)
}

variable "container_memory" {
  default = 2048  # 2 GB (512, 1024, 2048, 4096, 8192)
}

variable "desired_count" {
  default = 2     # Number of tasks (1-10)
}
```

### Auto Scaling Configuration

Auto-scaling triggers:
- **CPU > 70%**: Scale up
- **Memory > 80%**: Scale up
- **Min tasks**: 1
- **Max tasks**: 4

Modify in `infrastructure/terraform/ecs.tf`.

---

## Option 2: EC2 with Docker

### Launch EC2 Instance

```bash
# Create key pair
aws ec2 create-key-pair \
    --key-name pattern-eval-key \
    --query 'KeyMaterial' \
    --output text > pattern-eval-key.pem
chmod 400 pattern-eval-key.pem

# Launch instance (Amazon Linux 2023)
aws ec2 run-instances \
    --image-id ami-0c55b159cbfafe1f0 \
    --instance-type t3.medium \
    --key-name pattern-eval-key \
    --security-group-ids sg-xxxxxxxx \
    --subnet-id subnet-xxxxxxxx \
    --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=pattern-eval-system}]'
```

### Setup Instance

```bash
# SSH into instance
ssh -i pattern-eval-key.pem ec2-user@<instance-ip>

# Install Docker
sudo yum update -y
sudo yum install -y docker
sudo service docker start
sudo usermod -a -G docker ec2-user

# Clone repository
git clone https://github.com/yourusername/pattern-eval-system.git
cd pattern-eval-system

# Run with Docker Compose
docker-compose up -d

# Access dashboard
# http://<instance-ip>:8501
```

### EC2 Security Group Rules

```
Inbound:
- Port 22 (SSH): Your IP
- Port 8501 (Streamlit): 0.0.0.0/0
- Port 80 (HTTP): 0.0.0.0/0

Outbound:
- All traffic: 0.0.0.0/0
```

---

## Option 3: Docker Compose (Development)

### Local Testing

```bash
# Build and run all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Services Included

- **Dashboard**: Streamlit app (port 8501)
- **Ollama**: Local LLM (port 11434) [optional]
- **ChromaDB**: Vector database (port 8000) [optional]
- **Nginx**: Reverse proxy (port 80) [optional]

### Configuration

Edit `docker-compose.yml`:

```yaml
services:
  dashboard:
    ports:
      - "8501:8501"  # Change external port if needed
    environment:
      - CUSTOM_VAR=value
```

---

## Cost Estimation

### ECS Fargate (Production)

**Monthly Cost Breakdown**:

| Resource | Specs | Cost/Month |
|----------|-------|------------|
| ECS Fargate | 2 tasks × 1vCPU × 2GB | $30 |
| ALB | 1 load balancer | $20 |
| Data Transfer | 100 GB/month | $9 |
| CloudWatch Logs | 10 GB/month | $5 |
| ECR Storage | 5 GB | $0.50 |
| NAT Gateway | 2 AZs | $64 |
| **Total** | | **~$128/month** |

**Cost Optimization**:
- Use 1 NAT Gateway instead of 2: Save $32/month
- Reduce to 1 task (no HA): Save $15/month
- Use t3.medium EC2 instead: ~$30/month total

### EC2 with Docker

**Monthly Cost**:

| Resource | Specs | Cost/Month |
|----------|-------|------------|
| EC2 t3.medium | 2 vCPU, 4 GB RAM | $30 |
| EBS Volume | 30 GB gp3 | $2.40 |
| Elastic IP | 1 IP | $3.60 |
| **Total** | | **~$36/month** |

---

## Monitoring & Maintenance

### CloudWatch Dashboards

Create custom dashboard:

```bash
aws cloudwatch put-dashboard \
    --dashboard-name pattern-eval-system \
    --dashboard-body file://infrastructure/cloudwatch-dashboard.json
```

### Key Metrics to Monitor

1. **ECS Service**:
   - CPU Utilization (Target: <70%)
   - Memory Utilization (Target: <80%)
   - Task Count (Should match desired)

2. **ALB**:
   - Request Count
   - Target Response Time
   - Healthy Target Count

3. **Application**:
   - HTTP 4xx/5xx Errors
   - Response Time
   - LLM Cache Hit Rate

### Alerts

Set up CloudWatch Alarms:

```bash
# High CPU alarm
aws cloudwatch put-metric-alarm \
    --alarm-name pattern-eval-high-cpu \
    --alarm-description "CPU above 80%" \
    --metric-name CPUUtilization \
    --namespace AWS/ECS \
    --statistic Average \
    --period 300 \
    --threshold 80 \
    --comparison-operator GreaterThanThreshold \
    --evaluation-periods 2
```

### Log Access

```bash
# View real-time logs
aws logs tail /ecs/pattern-eval-system --follow

# Search logs
aws logs filter-log-events \
    --log-group-name /ecs/pattern-eval-system \
    --filter-pattern "ERROR"
```

---

## Troubleshooting

### Service Not Starting

**Check task status**:
```bash
aws ecs describe-tasks \
    --cluster pattern-eval-system-cluster \
    --tasks $(aws ecs list-tasks --cluster pattern-eval-system-cluster --query 'taskArns[0]' --output text)
```

**Common issues**:
1. Image pull failed → Check ECR permissions
2. Health check failing → Verify port 8501 exposed
3. Out of memory → Increase task memory

### ALB 502/503 Errors

**Check target health**:
```bash
aws elbv2 describe-target-health \
    --target-group-arn <target-group-arn>
```

**Common causes**:
- Tasks not healthy (check logs)
- Security group blocking traffic
- Health check path incorrect

### High Costs

**Review spending**:
```bash
aws ce get-cost-and-usage \
    --time-period Start=2024-01-01,End=2024-01-31 \
    --granularity MONTHLY \
    --metrics BlendedCost \
    --group-by Type=SERVICE
```

**Optimization**:
- Stop unused tasks
- Use Savings Plans
- Enable auto-scaling to reduce idle capacity

---

## Production Checklist

### Security

- [ ] Enable HTTPS with ACM certificate
- [ ] Configure WAF rules on ALB
- [ ] Enable VPC Flow Logs
- [ ] Implement IAM least privilege
- [ ] Enable encryption at rest (EBS, RDS)
- [ ] Set up AWS Secrets Manager for credentials
- [ ] Enable GuardDuty

### High Availability

- [ ] Deploy across multiple AZs
- [ ] Configure auto-scaling (min 2 tasks)
- [ ] Set up Route53 health checks
- [ ] Enable ALB access logs
- [ ] Configure RDS Multi-AZ

### Monitoring

- [ ] Set up CloudWatch dashboards
- [ ] Configure alarms for critical metrics
- [ ] Enable Container Insights
- [ ] Set up SNS notifications
- [ ] Configure log retention policies

### Backup & Disaster Recovery

- [ ] Automated EBS snapshots
- [ ] RDS automated backups
- [ ] S3 versioning for pattern library
- [ ] Terraform state in S3 with versioning
- [ ] Document recovery procedures

---

## Additional Resources

- [Terraform AWS Provider Docs](https://registry.terraform.io/providers/hashicorp/aws/latest/docs)
- [ECS Best Practices](https://docs.aws.amazon.com/AmazonECS/latest/bestpracticesguide/)
- [Streamlit Deployment](https://docs.streamlit.io/deploy)
- [AWS Well-Architected Framework](https://aws.amazon.com/architecture/well-architected/)

---

## Support

For issues specific to AWS deployment:
1. Check CloudWatch logs first
2. Review Terraform state: `terraform show`
3. Validate security groups and network ACLs
4. Test locally with `docker-compose` to isolate AWS issues

For application issues, see main `README.md`.
