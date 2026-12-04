#!/bin/bash
set -eu
cd /home/bikimj03/medical-rag-chatbot
docker build -f ci-cd/Dockerfile -t rag-app:latest .
docker rm -f rag-app
docker run -d --name rag-app --restart unless-stopped \
  -p 8501:8501 \
  --env-file /home/bikimj03/medical-rag-chatbot/src/.env \
  -e TRACE_DIR=/data/traces \
  -v rag-uploads:/app/src/uploads \
  -v rag-scorecards:/app/scorecards \
  -v rag-bundles:/app/bundles \
  -v rag-state:/app/state_store \
  -v rag-traces:/data/traces \
  rag-app:latest
ready=0
for _ in $(seq 1 60); do
  if docker exec rag-app python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=5).read()"; then
    ready=1
    break
  fi
  sleep 5
done
if [ "$ready" -ne 1 ]; then
  docker logs --tail 120 rag-app || true
  echo DEPLOY_FAIL
  exit 1
fi
docker exec rag-app python -c "import weaviate; print('weaviate-client', weaviate.__version__)"
docker exec rag-app printenv WEAVIATE_HOST
echo DEPLOY_OK
