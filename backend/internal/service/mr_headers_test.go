package service

import (
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
)

func mrTestContext(headers map[string]string) *gin.Context {
	gin.SetMode(gin.TestMode)
	req := httptest.NewRequest("POST", "/v1beta/models/x:generateContent", nil)
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = req
	return c
}

func TestExtractMRRequestID(t *testing.T) {
	if got := ExtractMRRequestID(mrTestContext(map[string]string{
		"X-Request-ID":        "req-primary",
		"X-Client-Request-Id": "req-client",
	})); got != "req-primary" {
		t.Fatalf("primary header not preferred: %q", got)
	}
	if got := ExtractMRRequestID(mrTestContext(map[string]string{
		"X-Client-Request-Id": "req-client",
	})); got != "req-client" {
		t.Fatalf("client header not used: %q", got)
	}
	// X-Request-Id and X-Request-ID canonicalize to the same Go header name.
	if got := ExtractMRRequestID(mrTestContext(map[string]string{
		"X-Request-Id": "req-id",
	})); got != "req-id" {
		t.Fatalf("canonical X-Request-Id not used: %q", got)
	}
	if got := ExtractMRRequestID(mrTestContext(map[string]string{
		"X-Request-ID": "bad\nvalue",
	})); got != "" {
		t.Fatalf("control character accepted: %q", got)
	}
	if got := ExtractMRRequestID(mrTestContext(map[string]string{
		"X-Request-ID": strings.Repeat("a", maxPersistedSessionIDLength+1),
	})); got != "" {
		t.Fatalf("oversized id accepted: %d chars", len(got))
	}
}

func TestExtractMRSessionID(t *testing.T) {
	if got := ExtractMRSessionID(mrTestContext(map[string]string{
		"X-Conversation-Id": "conv-1",
		"X-Session-Id":      "sess-1",
	})); got != "conv-1" {
		t.Fatalf("conversation header not preferred: %q", got)
	}
	if got := ExtractMRSessionID(mrTestContext(map[string]string{
		"X-Session-Id": "sess-1",
	})); got != "sess-1" {
		t.Fatalf("session header not used: %q", got)
	}
	if got := ExtractMRSessionID(mrTestContext(nil)); got != "" {
		t.Fatalf("missing headers should be empty, got %q", got)
	}
}
