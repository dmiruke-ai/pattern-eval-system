# AWS Deployment Infrastructure - Quick Summary

## 📦 What Was Created

### Files Created:
```
pattern-eval-system/
├── Dockerfile                              # Multi-stage production Docker image
├── .dockerignore                           # Docker build exclusions
├── docker-compose.yml                      # Local development stack
└── infrastructure/
    ├── AWS_DEPLOYMENT_GUIDE.md            # Complete deployment guide
    ├── scripts/
    │   ├── deploy.sh                      # One-click AWS deployment
    │   └── build-and-test.sh              # Local testing script
    └── terraform/
        ├── main.tf                        # Main configuration
        ├── network.tf                     # VPC, subnets, NAT gateways
        ├── ecs.tf                         # ECS cluster, tasks, auto-scaling
        └── alb.tf                         # Load balancer, target groups
```

---

## 🚀 Quick Start

### Option 1: One-Click Deployment (Recommended)

```bash
cd /home/damir/PORTFOLIO/pattern-eval-system/infrastructure/scripts
./deploy.sh production
```

**What it does**:
1. Builds Docker image
2. Pushes to AWS ECR
3. Creates infrastructure (VPC, ECS, ALB, etc.)
4. Deploys application
5. Returns dashboard URL

**Time**: ~15 minutes
**Cost**: ~$128/month

---

### Option 2: Local Testing First

```bash
# Test locally with Docker
cd /home/damir/PORTFOLIO/pattern-eval-system/infrastructure/scripts
./build-and-test.sh

# Then deploy to AWS
./deploy.sh production
```

---

### Option 3: Manual Terraform

```bash
cd /home/damir/PORTFOLIO/pattern-eval-system

# Build and push image
docker build -t pattern-eval-system:latest .
# ... (see AWS_DEPLOYMENT_GUIDE.md for full steps)

# Deploy infrastructure
cd infrastructure/terraform
terraform init
terraform plan
terraform apply
```

---

## 🏗️ Infrastructure Components

### Production Architecture (ECS Fargate)

```
                                    ┌─────────────────┐
                                    │   Route 53      │
                                    │   (Optional)    │
                                    └────────┬────────┘
                                             │
                                    ┌────────▼────────┐
                          ┌─────────┤  Load Balancer  ├─────────┐
                          │         │      (ALB)      │         │
                          │         └─────────────────┘         │
                          │                                     │
                    ┌─────▼─────┐                        ┌─────▼─────┐
                    │  ECS Task  │                        │  ECS Task  │
                    │  (Fargate) │                        │  (Fargate) │
                    │            │                        │            │
                    │  1 vCPU    │                        │  1 vCPU    │
                    │  2 GB RAM  │                        │  2 GB RAM  │
                    └─────┬──────┘                        └─────┬──────┘
                          │                                     │
                          └──────────────┬──────────────────────┘
                                         │
                                ┌────────▼────────┐
                                │   CloudWatch    │
                                │      Logs       │
                                └─────────────────┘
```

### Resources Created by Terraform:

**Networking**:
- 1 VPC (10.0.0.0/16)
- 2 Public Subnets (multi-AZ)
- 2 Private Subnets (multi-AZ)
- 1 Internet Gateway
- 2 NAT Gateways
- Route Tables
- Security Groups

**Compute**:
- ECS Cluster
- ECS Task Definition (1 vCPU, 2 GB)
- ECS Service (2 tasks, auto-scaling 1-4)
- ECR Repository

**Load Balancing**:
- Application Load Balancer
- Target Group (health checks)
- HTTP Listener (port 80)

**Monitoring**:
- CloudWatch Log Group
- Auto-scaling policies (CPU, Memory)
- Container Insights enabled

**IAM**:
- ECS Task Execution Role
- ECS Task Role
- Proper permissions for ECR, CloudWatch

---

## 💰 Cost Breakdown

### Production (ECS Fargate)

| Resource | Monthly Cost |
|----------|--------------|
| ECS Fargate (2 tasks) | $30 |
| Application Load Balancer | $20 |
| NAT Gateways (2) | $64 |
| Data Transfer (100GB) | $9 |
| CloudWatch Logs | $5 |
| **TOTAL** | **~$128/month** |

### Cost Optimization Options:

1. **Single AZ Setup**: Remove 1 NAT Gateway → **Save $32/month**
2. **EC2 Instead**: Use t3.medium → **~$36/month total**
3. **Development**: Local Docker Compose → **$0**

---

## 📋 Prerequisites

### Required:
- AWS Account with admin access
- AWS CLI configured (`aws configure`)
- Docker installed
- Terraform 1.0+ installed

### Installation Commands:

```bash
# AWS CLI
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip awscliv2.zip && sudo ./aws/install

# Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Terraform
wget https://releases.hashicorp.com/terraform/1.7.0/terraform_1.7.0_linux_amd64.zip
unzip terraform_1.7.0_linux_amd64.zip
sudo mv terraform /usr/local/bin/
```

---

## 🔐 Security Features

### Built-in Security:

- ✅ VPC with private/public subnet isolation
- ✅ Tasks run in private subnets (no direct internet access)
- ✅ Security groups restrict traffic
- ✅ Non-root user in Docker containers
- ✅ ECR image scanning enabled
- ✅ Encrypted container logs
- ✅ IAM roles with least privilege

### Production Enhancements (Optional):

- [ ] HTTPS with ACM certificate
- [ ] WAF rules on ALB
- [ ] Secrets Manager for API keys
- [ ] VPC Flow Logs
- [ ] GuardDuty enabled

---

## 📊 Monitoring

### CloudWatch Metrics:

**Automatic**:
- ECS CPU/Memory utilization
- ALB request count, latency, errors
- Target health checks
- Container logs

**Custom Dashboards**: See `AWS_DEPLOYMENT_GUIDE.md`

### View Logs:

```bash
# Real-time logs
aws logs tail /ecs/pattern-eval-system --follow

# Search for errors
aws logs filter-log-events \
    --log-group-name /ecs/pattern-eval-system \
    --filter-pattern "ERROR"
```

---

## 🔄 Auto-Scaling

**Configured Policies**:
- **CPU Utilization > 70%** → Scale up
- **Memory Utilization > 80%** → Scale up
- **Min tasks**: 1
- **Max tasks**: 4

**Manual Scaling**:
```bash
aws ecs update-service \
    --cluster pattern-eval-system-cluster \
    --service pattern-eval-system-service \
    --desired-count 3
```

---

## 🛠️ Common Commands

### Deployment:

```bash
# Full deployment
cd infrastructure/scripts && ./deploy.sh production

# Update only image (no infrastructure changes)
docker build -t pattern-eval-system:latest .
docker push ${ECR_REPO}:latest
aws ecs update-service --cluster pattern-eval-system-cluster \
    --service pattern-eval-system-service --force-new-deployment
```

### Monitoring:

```bash
# Service status
aws ecs describe-services \
    --cluster pattern-eval-system-cluster \
    --services pattern-eval-system-service

# Task list
aws ecs list-tasks --cluster pattern-eval-system-cluster

# View logs
aws logs tail /ecs/pattern-eval-system --follow
```

### Cleanup:

```bash
# Destroy all infrastructure
cd infrastructure/terraform
terraform destroy

# Delete ECR images
aws ecr batch-delete-image \
    --repository-name pattern-eval-system \
    --image-ids imageTag=latest
```

---

## 🚨 Troubleshooting

### Service Won't Start

**Check task logs**:
```bash
aws ecs describe-tasks --cluster pattern-eval-system-cluster \
    --tasks $(aws ecs list-tasks --cluster pattern-eval-system-cluster --query 'taskArns[0]' --output text)
```

**Common Issues**:
1. Image pull failed → Check ECR permissions
2. Health check failing → Port 8501 exposed?
3. Out of memory → Increase task memory in `main.tf`

### ALB Returns 502/503

**Check target health**:
```bash
ALB_ARN=$(terraform output -raw alb_arn)
TG_ARN=$(aws elbv2 describe-target-groups --load-balancer-arn $ALB_ARN --query 'TargetGroups[0].TargetGroupArn' --output text)
aws elbv2 describe-target-health --target-group-arn $TG_ARN
```

---

## 📚 Additional Documentation

- **Complete Guide**: `infrastructure/AWS_DEPLOYMENT_GUIDE.md`
- **Main README**: `README.md`
- **Developer Guide**: `CLAUDE.md`
- **Terraform Docs**: `infrastructure/terraform/*.tf`

---

## ✅ Next Steps

After deployment:

1. **Access Dashboard**: Use ALB DNS name from Terraform output
2. **Configure Domain**: Set up Route53 for custom domain
3. **Enable HTTPS**: Create ACM certificate and update ALB listener
4. **Set up Monitoring**: Create CloudWatch dashboards and alarms
5. **Optimize Costs**: Review usage and adjust resources

---

## 📞 Support

**Infrastructure Issues**:
- Check CloudWatch logs first
- Validate security groups
- Review Terraform state: `terraform show`

**Application Issues**:
- Test locally with `docker-compose up`
- Check main `README.md`
- Review `CLAUDE.md` for development guide

---

**Created**: April 30, 2026
**Status**: Production Ready
**Deployment Time**: ~15 minutes
**Estimated Cost**: $128/month (production) or $36/month (EC2)
