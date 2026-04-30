#!/bin/bash
# Build and test Docker image locally before deployment
# Usage: ./build-and-test.sh

set -e

PROJECT_NAME="pattern-eval-system"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}Building Docker image locally...${NC}"
cd ../..

# Build image
docker build -t ${PROJECT_NAME}:test .

echo -e "${GREEN}✓ Image built${NC}"
echo ""

# Run container
echo -e "${YELLOW}Starting container for testing...${NC}"
docker run -d \
    --name ${PROJECT_NAME}-test \
    -p 8501:8501 \
    ${PROJECT_NAME}:test

echo -e "${GREEN}✓ Container started${NC}"
echo ""

# Wait for health check
echo -e "${YELLOW}Waiting for service to be healthy...${NC}"
sleep 10

# Health check
HEALTH_CHECK=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8501/_stcore/health)

if [ "$HEALTH_CHECK" = "200" ]; then
    echo -e "${GREEN}✓ Health check passed${NC}"
    echo ""
    echo "Dashboard available at: http://localhost:8501"
    echo ""
    echo "Press Ctrl+C to stop the container"
    echo ""
    docker logs -f ${PROJECT_NAME}-test
else
    echo -e "${RED}✗ Health check failed (HTTP $HEALTH_CHECK)${NC}"
    docker logs ${PROJECT_NAME}-test
    docker stop ${PROJECT_NAME}-test
    docker rm ${PROJECT_NAME}-test
    exit 1
fi

# Cleanup on Ctrl+C
trap "docker stop ${PROJECT_NAME}-test && docker rm ${PROJECT_NAME}-test" EXIT
