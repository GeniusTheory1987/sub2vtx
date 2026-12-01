#!/usr/bin/env bash
set -euo pipefail

REPO=https://github.com/GeniusTheory1987/sub2vtx.git
SRC=/opt/sub2vtx/src
ENVDIR=/opt/sub2vtx
DB_CONTAINER=duckburg-vertex-reporting-db-1
APP_DB=sub2api
APP_USER=sub2api_app
SECRETS_DIR=/home/ecs-duckburg_cc/duckburg-vertex-proxy/.gateway-secrets

mkdir -p "$ENVDIR"
if [ -d "$SRC/.git" ]; then
  git -C "$SRC" fetch --depth 1 origin main
  git -C "$SRC" reset --hard origin/main
else
  git clone --depth 1 "$REPO" "$SRC"
fi

APP_PASS=$(openssl rand -hex 16)
JWT=$(openssl rand -hex 32)
ADMIN_PASS=$(openssl rand -hex 12)

docker exec -u postgres "$DB_CONTAINER" psql -d postgres -v ON_ERROR_STOP=1 -c "DO \$\$ BEGIN IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname='$APP_USER') THEN CREATE ROLE $APP_USER LOGIN PASSWORD '$APP_PASS'; ELSE ALTER ROLE $APP_USER PASSWORD '$APP_PASS'; END IF; END \$\$;"
if ! docker exec -u postgres "$DB_CONTAINER" psql -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='$APP_DB'" | grep -q 1; then
  docker exec -u postgres "$DB_CONTAINER" createdb -O "$APP_USER" "$APP_DB"
fi
docker exec "$DB_CONTAINER" sh -c "grep -q 'sub2api_app' /var/lib/postgresql/data/pg_hba.conf || echo 'host all sub2api_app samenet scram-sha-256' >> /var/lib/postgresql/data/pg_hba.conf"
docker exec -u postgres "$DB_CONTAINER" psql -d postgres -c "select pg_reload_conf()" >/dev/null

if ! docker inspect sub2vtx-redis >/dev/null 2>&1; then
  docker run -d --name sub2vtx-redis --restart unless-stopped -p 127.0.0.1:6379:6379 redis:7-alpine >/dev/null
fi

WRITER_PASS=$(cat "$SECRETS_DIR/reporting-writer-password")
cat > "$ENVDIR/app.env" <<ENV
SERVER_HOST=0.0.0.0
SERVER_PORT=3000
SERVER_MODE=release
RUN_MODE=standard
TZ=Asia/Shanghai
DATABASE_HOST=172.16.48.80
DATABASE_PORT=5432
DATABASE_USER=$APP_USER
DATABASE_PASSWORD=$APP_PASS
DATABASE_DBNAME=$APP_DB
DATABASE_SSLMODE=disable
REDIS_HOST=127.0.0.1
REDIS_PORT=6379
JWT_SECRET=$JWT
ADMIN_EMAIL=admin@duckburg.local
ADMIN_PASSWORD=$ADMIN_PASS
CALLS_DATABASE_URL=postgres://usage_writer:$WRITER_PASS@172.16.48.80:5432/vertex_reporting?sslmode=disable
ENV
chmod 600 "$ENVDIR/app.env"
printf '%s\n' "$ADMIN_PASS" > "$ENVDIR/admin.password"
chmod 600 "$ENVDIR/admin.password"

DOCKER_BUILDKIT=1 docker build -t sub2vtx:latest "$SRC"
docker rm -f sub2vtx >/dev/null 2>&1 || true
docker run -d --name sub2vtx --network host --restart unless-stopped \
  --env-file "$ENVDIR/app.env" -v sub2vtx-data:/app/data sub2vtx:latest >/dev/null

for _ in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:3000/health >/dev/null 2>&1; then
    echo READY
    exit 0
  fi
  sleep 2
done
echo "app did not become ready" >&2
docker logs --tail 80 sub2vtx >&2 || true
exit 1
