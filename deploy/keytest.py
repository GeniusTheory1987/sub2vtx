#!/usr/bin/env python3
import json, os, urllib.request, urllib.error

BASE = "http://127.0.0.1:3000"

def call(method, path, body=None, token=None, extra_headers=None):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(BASE + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()

st, raw = call("POST", "/api/v1/auth/login", {"email": os.environ["ADMIN_EMAIL"], "password": os.environ["ADMIN_PASSWORD"]})
token = json.loads(raw)["data"]["access_token"]
st, raw = call("POST", "/api/v1/keys/1/regenerate", token=token)
print("regen", st, raw[:200])
key = json.loads(raw)["data"]["key"]
with open("/opt/sub2vtx/vendor.key", "w", encoding="utf-8") as fh:
    fh.write(key)
os.chmod("/opt/sub2vtx/vendor.key", 0o600)
print("KEY_SAVED len", len(key))

body = {"contents": [{"parts": [{"text": "hi"}]}], "generationConfig": {"maxOutputTokens": 32}}
st, raw = call("POST", "/v1beta1/publishers/google/models/gemini-4-argon:generateContent", body,
               extra_headers={"x-goog-api-key": key, "X-Request-ID": "duckburg-e2e-004", "x-conversation-id": "duckburg-sess-004"})
print("call", st, raw[:300])
