-- Alibaba-side cross-correlation fields for usage detail verification.
-- mr_request_id: X-Request-ID / X-Client-Request-Id / X-Request-Id (first non-empty)
-- mr_session_id: x-conversation-id / X-Session-Id (first non-empty)
ALTER TABLE usage_logs ADD COLUMN IF NOT EXISTS mr_request_id VARCHAR(255);
ALTER TABLE usage_logs ADD COLUMN IF NOT EXISTS mr_session_id VARCHAR(255);

CREATE INDEX IF NOT EXISTS idx_usage_logs_mr_request_id
    ON usage_logs (mr_request_id) WHERE mr_request_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_usage_logs_mr_session_id
    ON usage_logs (mr_session_id) WHERE mr_session_id IS NOT NULL;
