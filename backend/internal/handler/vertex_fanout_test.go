package handler

import (
	"encoding/json"
	"testing"
)

func TestVertexCandidateCount(t *testing.T) {
	for _, tc := range []struct {
		body string
		want int
		ok   bool
	}{
		{`{}`, 1, true},
		{`{"generationConfig":{"candidateCount":2}}`, 2, true},
		{`{"generationConfig":{"candidateCount":8}}`, 8, true},
		{`{"generationConfig":{"candidateCount":9}}`, 0, false},
		{`{"generationConfig":{"candidateCount":0}}`, 0, false},
	} {
		got, err := vertexCandidateCount([]byte(tc.body))
		if tc.ok && (err != nil || got != tc.want) {
			t.Fatalf("%s -> %d, %v; want %d", tc.body, got, err, tc.want)
		}
		if !tc.ok && err == nil {
			t.Fatalf("%s -> no error", tc.body)
		}
	}
}

func TestStripCandidateCount(t *testing.T) {
	out := stripCandidateCount([]byte(`{"model":"m","n":3,"messages":[]}`))
	var body map[string]any
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatal(err)
	}
	if _, ok := body["n"]; ok {
		t.Fatalf("n not stripped: %s", out)
	}
	if body["model"] != "m" {
		t.Fatalf("other fields lost: %s", out)
	}
}

func TestMergeFanoutClientUsage(t *testing.T) {
	usages := []map[string]any{
		{"prompt_tokens": float64(32), "completion_tokens": float64(14), "total_tokens": float64(46),
			"completion_tokens_details": map[string]any{"reasoning_tokens": float64(5)}},
		{"prompt_tokens": float64(32), "completion_tokens": float64(20), "total_tokens": float64(52)},
	}
	got := mergeFanoutClientUsage(usages)
	if got["prompt_tokens"] != 32 {
		t.Fatalf("prompt=%v want 32 (counted once)", got["prompt_tokens"])
	}
	if got["completion_tokens"] != 34 {
		t.Fatalf("completion=%v want 34", got["completion_tokens"])
	}
	if got["total_tokens"] != 66 {
		t.Fatalf("total=%v want 66", got["total_tokens"])
	}
	details := got["completion_tokens_details"].(map[string]any)
	if details["reasoning_tokens"] != 5 {
		t.Fatalf("reasoning=%v want 5", details["reasoning_tokens"])
	}
}

func TestSumOpenAIUsageBillsAllCalls(t *testing.T) {
	usages := []map[string]any{
		{"prompt_tokens": float64(32), "completion_tokens": float64(14), "total_tokens": float64(46)},
		{"prompt_tokens": float64(32), "completion_tokens": float64(20), "total_tokens": float64(52)},
	}
	got := sumOpenAIUsage(usages)
	if got["prompt_tokens"] != 64 || got["completion_tokens"] != 34 || got["total_tokens"] != 98 {
		t.Fatalf("summed usage wrong: %v", got)
	}
}

func TestMergeVertexProviderUsageSumsCandidates(t *testing.T) {
	metas := []map[string]any{
		{
			"promptTokenCount": 32, "candidatesTokenCount": 14, "totalTokenCount": 46,
			"promptTokensDetails":     []any{map[string]any{"modality": "TEXT", "tokenCount": 32}},
			"candidatesTokensDetails": []any{map[string]any{"modality": "TEXT", "tokenCount": 14}},
		},
		{
			"promptTokenCount": 32, "candidatesTokenCount": 20, "totalTokenCount": 52,
			"promptTokensDetails":     []any{map[string]any{"modality": "TEXT", "tokenCount": 32}},
			"candidatesTokensDetails": []any{map[string]any{"modality": "TEXT", "tokenCount": 20}},
		},
	}
	pm := mergeVertexProviderUsage(metas)
	um := vertexMap(vertexMap(pm["vertex"])["usageMetadata"])
	if um["promptTokenCount"] != 32 || um["candidatesTokenCount"] != 34 || um["totalTokenCount"] != 66 {
		t.Fatalf("merged provider usage wrong: %v", um)
	}
	details := um["candidatesTokensDetails"].([]any)
	if len(details) != 1 || vertexMap(details[0])["tokenCount"] != 34 {
		t.Fatalf("candidate details not summed: %v", details)
	}
}
