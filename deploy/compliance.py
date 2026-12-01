#!/usr/bin/env python3
import json, os, urllib.request, urllib.error

BASE = "http://127.0.0.1:3000"

def call(method, path, body=None, token=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()[:600]

st, login = call("POST", "/api/v1/auth/login", {"email": os.environ["ADMIN_EMAIL"], "password": os.environ["ADMIN_PASSWORD"]})
print("login", st)
token = login["data"]["access_token"]
st, status = call("GET", "/api/v1/admin/compliance", token=token)
print("status", st, json.dumps(status)[:600])
phrase = status["data"]["ack_phrase_en"]
st, resp = call("POST", "/api/v1/admin/compliance/accept", {"phrase": phrase, "language": "en"}, token=token)
print("accept", st, json.dumps(resp)[:600])
st, status2 = call("GET", "/api/v1/admin/compliance", token=token)
print("status2", st, json.dumps(status2)[:600])
