#!/usr/bin/env bash
set -euo pipefail
set -a
. /opt/sub2vtx/app.env
set +a

python3 - <<'PY'
import json, os, urllib.request, urllib.error

body = {
    "database": {
        "host": os.environ["DATABASE_HOST"],
        "port": int(os.environ["DATABASE_PORT"]),
        "user": os.environ["DATABASE_USER"],
        "password": os.environ["DATABASE_PASSWORD"],
        "dbname": os.environ["DATABASE_DBNAME"],
        "sslmode": os.environ.get("DATABASE_SSLMODE", "disable"),
    },
    "redis": {
        "host": os.environ["REDIS_HOST"],
        "port": int(os.environ["REDIS_PORT"]),
        "username": "",
        "password": "",
        "db": 0,
        "enable_tls": False,
    },
    "admin": {
        "email": os.environ["ADMIN_EMAIL"],
        "password": os.environ["ADMIN_PASSWORD"],
    },
    "server": {
        "host": os.environ.get("SERVER_HOST", "0.0.0.0"),
        "port": int(os.environ.get("SERVER_PORT", "3000")),
        "mode": os.environ.get("SERVER_MODE", "release"),
    },
}
req = urllib.request.Request(
    "http://127.0.0.1:3000/setup/install",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=300) as resp:
        print(resp.status, resp.read().decode()[:500])
except urllib.error.HTTPError as exc:
    print("HTTP", exc.code, exc.read().decode()[:800])
    raise SystemExit(1)
PY
