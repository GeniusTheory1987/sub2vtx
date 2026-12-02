package handler

import (
	"encoding/json"
	"testing"

	"github.com/Wei-Shaw/sub2api/internal/service"
)

func TestIsVercelAIGateway(t *testing.T) {
	vercel := &service.Account{
		Platform:    service.PlatformOpenAI,
		Type:        service.AccountTypeAPIKey,
		Credentials: map[string]any{"base_url": "https://ai-gateway.vercel.sh/v1"},
	}
	if !isVercelAIGateway(vercel) {
		t.Fatal("expected Vercel AI Gateway to be detected")
	}
	other := &service.Account{
		Platform:    service.PlatformOpenAI,
		Type:        service.AccountTypeAPIKey,
		Credentials: map[string]any{"base_url": "https://api.openai.com/v1"},
	}
	if isVercelAIGateway(other) {
		t.Fatal("did not expect a non-Vercel upstream")
	}
	if isVercelAIGateway(nil) {
		t.Fatal("nil account must not be treated as Vercel")
	}
}

func TestRestrictVercelToVertex(t *testing.T) {
	in := []byte(`{"model":"google/gemini-4-carbon","messages":[{"role":"user","content":"hi"}],"temperature":0.2}`)
	out, err := restrictVercelToVertex(in)
	if err != nil {
		t.Fatalf("restrictVercelToVertex: %v", err)
	}
	var body map[string]any
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	opts, _ := body["providerOptions"].(map[string]any)
	gateway, _ := opts["gateway"].(map[string]any)
	only, _ := gateway["only"].([]any)
	if len(only) != 1 || only[0] != "vertex" {
		t.Fatalf("providerOptions.gateway.only = %#v, want [vertex]", only)
	}
	if body["model"] != "google/gemini-4-carbon" || body["temperature"] != 0.2 {
		t.Fatalf("request fields were not preserved: %#v", body)
	}
}

func TestValidateVertexThoughtSignatures(t *testing.T) {
	tests := []struct {
		name    string
		payload any
		wantErr bool
	}{
		{"vertex", map[string]any{"thoughtSignature": "AY89abc"}, false},
		{"ai studio", map[string]any{"thoughtSignature": "EuoBCucB"}, true},
		{"empty", map[string]any{"thoughtSignature": ""}, false},
		{"missing", map[string]any{"text": "hi"}, false},
		{
			"nested ai studio",
			map[string]any{"candidates": []any{map[string]any{"content": map[string]any{"parts": []any{map[string]any{"thoughtSignature": "EvMBCvAB"}}}}}},
			true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := validateVertexThoughtSignatures(tc.payload)
			if tc.wantErr && err == nil {
				t.Fatal("expected an error")
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}
