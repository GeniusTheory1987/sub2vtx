#!/usr/bin/env python3
"""Seed the duckburg deployment: group, upstream account, vendor API key."""
import json, os, sys, urllib.request, urllib.error

BASE = "http://127.0.0.1:3000"
EMAIL = os.environ["ADMIN_EMAIL"]
PASSWORD = os.environ["ADMIN_PASSWORD"]
UPSTREAM_KEY = sys.argv[1]
UPSTREAM_BASE = "http://8.216.20.182:8317/v1"
MODELS = ["gemini-4-argon", "gemini-4-carbon", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-neon-fast"]

def call(method, path, body=None, token=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        print("HTTP", exc.code, path, exc.read().decode()[:400])
        raise

login = call("POST", "/api/v1/auth/login", {"email": EMAIL, "password": PASSWORD})
token = login["data"]["access_token"]

# First-run legal acknowledgement required before any admin API call.
call("POST", "/api/v1/admin/compliance/accept", {
    "phrase": "I have read, understood, and agree to the Sub2API Deployment and Operation Compliance Commitment",
    "language": "en",
}, token=token)

groups = call("GET", "/api/v1/admin/groups?page=1&page_size=100", token=token)["data"]
items = groups.get("items") or groups.get("list") or []
group = next((g for g in items if g.get("name") == "duckburg"), None)
if group is None:
    group = call("POST", "/api/v1/admin/groups", {"name": "duckburg", "platform": "openai", "rate_multiplier": 1.0}, token=token)["data"]
gid = group["id"]

accounts = call("GET", "/api/v1/admin/accounts?page=1&page_size=100", token=token)["data"]
aitems = accounts.get("items") or accounts.get("list") or []
account = next((a for a in aitems if a.get("name") == "vercel-8317"), None)
if account is None:
    account = call("POST", "/api/v1/admin/accounts", {
        "name": "vercel-8317",
        "platform": "openai",
        "type": "apikey",
        "credentials": {
            "api_key": UPSTREAM_KEY,
            "base_url": UPSTREAM_BASE,
            "model_mapping": {m: m for m in MODELS},
        },
        "group_ids": [gid],
        "priority": 1,
    }, token=token)["data"]

key = call("POST", "/api/v1/api-keys", {"name": "duckburg-vendor", "group_id": gid}, token=token)["data"]
print("GROUP_ID", gid)
print("ACCOUNT_ID", account["id"])
print("API_KEY", key.get("key") or key.get("plain_key") or key.get("raw_key") or json.dumps(key))
