#!/bin/bash
set -eu
cd /home/bikimj03/medical-rag-chatbot
docker build -f ci-cd/Dockerfile -t rag-app:latest .
pwfile=/home/bikimj03/.rag_db_password
if [ ! -s "$pwfile" ]; then
  python3 -c "import secrets; print(secrets.token_hex(16))" > "$pwfile"
  chmod 600 "$pwfile"
fi
pw=$(tr -d '\n' < "$pwfile")
docker network inspect rag-net >/dev/null 2>&1 || docker network create rag-net
if ! docker ps -a --format '{{.Names}}' | grep -qx rag-postgres; then
  docker run -d --name rag-postgres --restart unless-stopped \
    --network rag-net \
    -e POSTGRES_USER=rag \
    -e POSTGRES_PASSWORD="$pw" \
    -e POSTGRES_DB=rag_obs \
    -v rag-postgres:/var/lib/postgresql/data \
    postgres:16
else
  docker start rag-postgres >/dev/null 2>&1 || true
  docker network connect rag-net rag-postgres >/dev/null 2>&1 || true
fi
for _ in $(seq 1 30); do
  if docker exec rag-postgres pg_isready -U rag -d rag_obs; then
    break
  fi
  sleep 2
done
docker rm -f rag-app
docker run -d --name rag-app --restart unless-stopped \
  --network rag-net \
  -p 8501:8501 \
  --env-file /home/bikimj03/medical-rag-chatbot/src/.env \
  -e TRACE_DIR=/data/traces \
  -e TRACE_DATABASE_URL="postgresql://rag:${pw}@rag-postgres:5432/rag_obs" \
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
