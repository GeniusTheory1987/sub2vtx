#!/usr/bin/env bash
set -euo pipefail
KEY=$(cat /opt/sub2vtx/vendor.key)
curl -s -o /tmp/public-e2e.json -w 'HTTP=%{http_code}\n' -X POST \
  'https://duckburg-vercel.mrpoola.asia/v1beta1/publishers/google/models/gemini-4-argon:generateContent' \
  -H "x-goog-api-key: $KEY" -H 'content-type: application/json' \
  -H 'X-Request-ID: duckburg-pub-006' -H 'x-conversation-id: duckburg-pub-sess-006' \
  -d '{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":16}}'
head -c 300 /tmp/public-e2e.json
