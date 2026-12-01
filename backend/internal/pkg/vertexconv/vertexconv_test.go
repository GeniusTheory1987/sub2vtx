package vertexconv

import (
	"encoding/json"
	"strings"
	"testing"
)

func mustJSON(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return b
}

func TestSplitModelAction(t *testing.T) {
	model, action := SplitModelAction("/gemini-4-argon:generateContent")
	if model != "gemini-4-argon" || action != "generateContent" {
		t.Fatalf("got %q %q", model, action)
	}
	model, action = SplitModelAction("gemini-4-argon")
	if model != "gemini-4-argon" || action != "" {
		t.Fatalf("got %q %q", model, action)
	}
}

func TestBuildChatRequestBasic(t *testing.T) {
	body := mustJSON(t, map[string]any{
		"systemInstruction": map[string]any{"parts": []any{map[string]any{"text": "be brief"}}},
		"contents": []any{
			map[string]any{"role": "user", "parts": []any{map[string]any{"text": "hello"}}},
		},
		"generationConfig": map[string]any{"temperature": 0.2, "maxOutputTokens": 64, "stopSequences": []any{"END"}},
	})
	out, err := BuildChatRequest(body, "google/gemini-4-argon")
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	var req map[string]any
	if err := json.Unmarshal(out, &req); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if req["model"] != "google/gemini-4-argon" {
		t.Fatalf("model=%v", req["model"])
	}
	if req["max_tokens"] != float64(64) {
		t.Fatalf("max_tokens=%v", req["max_tokens"])
	}
	msgs := req["messages"].([]any)
	if len(msgs) != 2 {
		t.Fatalf("messages=%d", len(msgs))
	}
	if msgs[0].(map[string]any)["role"] != "system" {
		t.Fatalf("system missing: %v", msgs[0])
	}
	if msgs[1].(map[string]any)["content"] != "hello" {
		t.Fatalf("user content=%v", msgs[1])
	}
}

func TestBuildChatRequestToolsAndToolResponse(t *testing.T) {
	body := mustJSON(t, map[string]any{
		"contents": []any{
			map[string]any{"role": "user", "parts": []any{map[string]any{"text": "weather?"}}},
			map[string]any{"role": "model", "parts": []any{map[string]any{
				"functionCall": map[string]any{"name": "get_weather", "args": map[string]any{"city": "Tokyo"}},
			}}},
			map[string]any{"role": "user", "parts": []any{map[string]any{
				"functionResponse": map[string]any{"name": "get_weather", "response": map[string]any{"temp": 21}},
			}}},
		},
		"tools": []any{map[string]any{"functionDeclarations": []any{map[string]any{
			"name":        "get_weather",
			"description": "weather",
			"parameters": map[string]any{
				"$schema": "https://json-schema.org/draft/2020-12/schema",
				"type":    "OBJECT",
				"properties": map[string]any{
					"city": map[string]any{"type": "STRING"},
				},
				"required": []any{"city"},
			},
		}}}},
		"toolConfig": map[string]any{"functionCallingConfig": map[string]any{"mode": "ANY"}},
	})
	out, err := BuildChatRequest(body, "google/gemini-4-argon")
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	var req map[string]any
	if err := json.Unmarshal(out, &req); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	tools, _ := req["tools"].([]any)
	if len(tools) != 1 {
		t.Fatalf("tools=%v", req["tools"])
	}
	fn := tools[0].(map[string]any)["function"].(map[string]any)
	params := fn["parameters"].(map[string]any)
	if _, ok := params["$schema"]; ok {
		t.Fatalf("$schema was not stripped: %v", params)
	}
	if req["tool_choice"] != "required" {
		t.Fatalf("tool_choice=%v", req["tool_choice"])
	}

	var sawToolMsg bool
	for _, m := range req["messages"].([]any) {
		mm := m.(map[string]any)
		if mm["role"] == "tool" {
			sawToolMsg = true
			if mm["content"] != `{"temp":21}` {
				t.Fatalf("tool content=%v", mm["content"])
			}
		}
	}
	if !sawToolMsg {
		t.Fatal("functionResponse was not converted to a tool message")
	}
}

func TestBuildChatRequestRejectsCachedContent(t *testing.T) {
	body := mustJSON(t, map[string]any{"cachedContent": "projects/p/locations/l/cachedContents/1"})
	if _, err := BuildChatRequest(body, "m"); err != ErrCachedContent {
		t.Fatalf("err=%v", err)
	}
}

func TestChatResponseToGeminiUsageAndToolCalls(t *testing.T) {
	up := mustJSON(t, map[string]any{
		"model": "google/gemini-4-argon",
		"choices": []any{map[string]any{
			"message": map[string]any{
				"content": "ok",
				"tool_calls": []any{map[string]any{
					"id":       "call_1",
					"type":     "function",
					"function": map[string]any{"name": "get_weather", "arguments": `{"city":"Tokyo"}`},
				}},
			},
			"finish_reason": "stop",
		}},
		"usage": map[string]any{
			"prompt_tokens":     float64(12),
			"completion_tokens": float64(4),
			"total_tokens":      float64(16),
			"prompt_tokens_details": map[string]any{
				"cached_tokens": float64(3),
			},
		},
	})
	out, err := ChatResponseToGemini(up, "gemini-4-argon")
	if err != nil {
		t.Fatalf("convert: %v", err)
	}
	var resp map[string]any
	if err := json.Unmarshal(out, &resp); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	cand := resp["candidates"].([]any)[0].(map[string]any)
	parts := cand["content"].(map[string]any)["parts"].([]any)
	if len(parts) != 2 {
		t.Fatalf("parts=%v", parts)
	}
	fc := parts[1].(map[string]any)["functionCall"].(map[string]any)
	if fc["name"] != "get_weather" {
		t.Fatalf("functionCall=%v", fc)
	}

	usage := resp["usageMetadata"].(map[string]any)
	for _, key := range []string{"promptTokensDetails", "candidatesTokensDetails", "cacheTokensDetails"} {
		v, ok := usage[key]
		if !ok {
			t.Fatalf("usageMetadata.%s missing", key)
		}
		if v == nil {
			t.Fatalf("usageMetadata.%s is null", key)
		}
		if _, ok := v.([]any); !ok {
			t.Fatalf("usageMetadata.%s is not an array: %T", key, v)
		}
	}
	details := usage["cacheTokensDetails"].([]any)
	if len(details) != 1 || details[0].(map[string]any)["tokenCount"] != float64(3) {
		t.Fatalf("cacheTokensDetails=%v", details)
	}
}

func TestStreamConverter(t *testing.T) {
	sc := NewStreamConverter()
	if got := sc.Consume(map[string]any{
		"choices": []any{map[string]any{"delta": map[string]any{"content": "Hel"}}},
	}); len(got) != 1 {
		t.Fatalf("chunks=%v", got)
	}
	if got := sc.Consume(map[string]any{
		"choices": []any{map[string]any{"delta": map[string]any{"content": "lo"}}},
	}); len(got) != 1 {
		t.Fatalf("chunks=%v", got)
	}
	sc.Consume(map[string]any{
		"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{
			map[string]any{"index": float64(0), "function": map[string]any{"name": "get_weather", "arguments": `{"city":`}},
		}}}},
	})
	sc.Consume(map[string]any{
		"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{
			map[string]any{"index": float64(0), "function": map[string]any{"arguments": `"Tokyo"}`}},
		}}, "finish_reason": "tool_calls"}},
	})
	sc.Consume(map[string]any{
		"choices": []any{},
		"usage":   map[string]any{"prompt_tokens": float64(5), "completion_tokens": float64(2), "total_tokens": float64(7)},
	})
	last := sc.Final()
	cand := last["candidates"].([]any)[0].(map[string]any)
	if cand["finishReason"] != "STOP" {
		t.Fatalf("finishReason=%v", cand["finishReason"])
	}
	parts := cand["content"].(map[string]any)["parts"].([]any)
	if len(parts) != 1 {
		t.Fatalf("parts=%v", parts)
	}
	fc := parts[0].(map[string]any)["functionCall"].(map[string]any)
	args := fc["args"].(map[string]any)
	if args["city"] != "Tokyo" {
		t.Fatalf("args=%v", args)
	}
	usage := last["usageMetadata"].(map[string]any)
	if usage["totalTokenCount"] != 7 {
		t.Fatalf("usage=%v", usage)
	}
}

func TestUsageSplitsReasoningTokens(t *testing.T) {
	u := map[string]any{
		"prompt_tokens":     float64(44),
		"completion_tokens": float64(64),
		"total_tokens":      float64(108),
		"completion_tokens_details": map[string]any{
			"reasoning_tokens": float64(61),
		},
	}
	got := UsageFromOpenAI(u)
	if got["candidatesTokenCount"] != 3 {
		t.Fatalf("candidatesTokenCount=%v want 3", got["candidatesTokenCount"])
	}
	if got["thoughtsTokenCount"] != 61 {
		t.Fatalf("thoughtsTokenCount=%v want 61", got["thoughtsTokenCount"])
	}
	if got["totalTokenCount"] != 108 {
		t.Fatalf("totalTokenCount=%v want 108", got["totalTokenCount"])
	}
}

func TestProviderUsageFallback(t *testing.T) {
	up := mustJSON(t, map[string]any{
		"model": "google/gemini-4-argon",
		"choices": []any{map[string]any{
			"message": map[string]any{
				"content": "hi",
				"provider_metadata": map[string]any{"vertex": map[string]any{
					"usageMetadata": map[string]any{
						"promptTokenCount":     float64(33),
						"candidatesTokenCount": float64(14),
						"thoughtsTokenCount":   float64(7),
						"totalTokenCount":      float64(54),
						"promptTokensDetails":  nil,
					},
				}},
			},
			"finish_reason": "stop",
		}},
	})
	out, err := ChatResponseToGemini(up, "gemini-4-argon")
	if err != nil {
		t.Fatalf("convert: %v", err)
	}
	var resp map[string]any
	if err := json.Unmarshal(out, &resp); err != nil {
		t.Fatal(err)
	}
	usage, ok := resp["usageMetadata"].(map[string]any)
	if !ok {
		t.Fatalf("usageMetadata missing: %v", resp)
	}
	if usage["promptTokensDetails"] == nil || usage["candidatesTokensDetails"] == nil || usage["cacheTokensDetails"] == nil {
		t.Fatalf("detail arrays must not be nil: %v", usage)
	}
	openAI := ProviderUsageFromVertex(usage)
	if openAI["completion_tokens"] != 21 {
		t.Fatalf("completion_tokens=%v want 21 (14+7)", openAI["completion_tokens"])
	}
}

func TestStreamProviderUsageFallback(t *testing.T) {
	sc := NewStreamConverter()
	sc.Consume(map[string]any{
		"choices": []any{map[string]any{
			"delta": map[string]any{
				"provider_metadata": map[string]any{"vertex": map[string]any{
					"usageMetadata": map[string]any{
						"promptTokenCount":     float64(10),
						"candidatesTokenCount": float64(2),
						"thoughtsTokenCount":   float64(5),
						"totalTokenCount":      float64(17),
					},
				}},
			},
		}},
	})
	usage := sc.Usage()
	if usage == nil || usage["completion_tokens"] != 7 {
		t.Fatalf("usage=%v want completion 7", usage)
	}
	last := sc.Final()
	if last["usageMetadata"] == nil {
		t.Fatal("Final must carry provider usageMetadata when OpenAI usage is absent")
	}
}

func TestBuildChatRequestForwardsThoughtSignature(t *testing.T) {
	sig := "sig-abc-123"
	raw := mustJSON(t, map[string]any{
		"contents": []any{
			map[string]any{"role": "user", "parts": []any{map[string]any{"text": "weather?"}}},
			map[string]any{"role": "model", "parts": []any{
				map[string]any{
					"functionCall":     map[string]any{"name": "get_weather", "args": map[string]any{"city": "Paris"}},
					"thoughtSignature": sig,
				},
			}},
			map[string]any{"role": "user", "parts": []any{
				map[string]any{"functionResponse": map[string]any{"name": "get_weather", "response": map[string]any{"temp": "18C"}}},
			}},
		},
	})
	out, err := BuildChatRequest(raw, "google/gemini-4-carbon")
	if err != nil {
		t.Fatal(err)
	}
	var req map[string]any
	if err := json.Unmarshal(out, &req); err != nil {
		t.Fatal(err)
	}
	msgs, _ := req["messages"].([]any)
	var found bool
	for _, m := range msgs {
		mm, _ := m.(map[string]any)
		tcs, _ := mm["tool_calls"].([]any)
		if len(tcs) == 0 {
			continue
		}
		tc, _ := tcs[0].(map[string]any)
		ec, _ := tc["extra_content"].(map[string]any)
		g, _ := ec["google"].(map[string]any)
		if g["thought_signature"] == sig {
			found = true
		}
	}
	if !found {
		t.Fatalf("thought_signature not forwarded: %s", out)
	}
}

func TestChatResponsePreservesThoughtSignature(t *testing.T) {
	sig := "sig-xyz-789"
	up := mustJSON(t, map[string]any{
		"choices": []any{map[string]any{
			"message": map[string]any{
				"role":    "assistant",
				"content": nil,
				"tool_calls": []any{map[string]any{
					"id":   "call_1",
					"type": "function",
					"function": map[string]any{
						"name":      "get_weather",
						"arguments": `{"city":"Paris"}`,
					},
					"extra_content": map[string]any{"google": map[string]any{"thought_signature": sig}},
				}},
			},
			"finish_reason": "stop",
		}},
	})
	out, err := ChatResponseToGemini(up, "gemini-4-carbon")
	if err != nil {
		t.Fatal(err)
	}
	var resp map[string]any
	if err := json.Unmarshal(out, &resp); err != nil {
		t.Fatal(err)
	}
	parts := resp["candidates"].([]any)[0].(map[string]any)["content"].(map[string]any)["parts"].([]any)
	part := parts[0].(map[string]any)
	if part["thoughtSignature"] != sig {
		t.Fatalf("thoughtSignature=%v want %s", part["thoughtSignature"], sig)
	}
	if part["functionCall"] == nil {
		t.Fatalf("functionCall missing: %v", part)
	}
}

func TestStreamFinalCarriesThoughtSignature(t *testing.T) {
	sig := "sig-stream-42"
	sc := NewStreamConverter()
	sc.Consume(map[string]any{
		"choices": []any{map[string]any{
			"delta": map[string]any{
				"tool_calls": []any{map[string]any{
					"index":         0,
					"id":            "call_1",
					"function":      map[string]any{"name": "get_weather", "arguments": `{"city":"`},
					"extra_content": map[string]any{"google": map[string]any{"thought_signature": sig}},
				}},
			},
			"finish_reason": "tool_calls",
		}},
	})
	sc.Consume(map[string]any{
		"choices": []any{map[string]any{
			"delta": map[string]any{
				"tool_calls": []any{map[string]any{
					"index":    0,
					"function": map[string]any{"arguments": `Paris"}`},
				}},
			},
		}},
	})
	last := sc.Final()
	parts := last["candidates"].([]any)[0].(map[string]any)["content"].(map[string]any)["parts"].([]any)
	part := parts[0].(map[string]any)
	if part["thoughtSignature"] != sig {
		t.Fatalf("thoughtSignature=%v want %s", part["thoughtSignature"], sig)
	}
}

func TestBuildChatRequestSkipsThoughtPartsAndMapsFileData(t *testing.T) {
	raw := mustJSON(t, map[string]any{
		"contents": []any{map[string]any{"role": "model", "parts": []any{
			map[string]any{"text": "internal reasoning", "thought": true},
			map[string]any{"text": "visible answer"},
			map[string]any{"fileData": map[string]any{"mimeType": "image/png", "fileUri": "https://example.com/a.png"}},
		}}},
	})
	out, err := BuildChatRequest(raw, "google/gemini-4-carbon")
	if err != nil {
		t.Fatal(err)
	}
	var req map[string]any
	if err := json.Unmarshal(out, &req); err != nil {
		t.Fatal(err)
	}
	msgs := req["messages"].([]any)
	first := msgs[0].(map[string]any)
	content := first["content"].([]any)
	if len(content) != 2 {
		t.Fatalf("content parts=%d want 2 (answer + image): %s", len(content), out)
	}
	if content[0].(map[string]any)["text"] != "visible answer" {
		t.Fatalf("thought text leaked into content: %s", out)
	}
	img := content[1].(map[string]any)["image_url"].(map[string]any)["url"]
	if img != "https://example.com/a.png" {
		t.Fatalf("fileData not mapped: %v", img)
	}
	for _, m := range msgs {
		mm, _ := m.(map[string]any)
		if s, _ := mm["content"].(string); strings.Contains(s, "internal reasoning") {
			t.Fatalf("thought text leaked as string content: %s", out)
		}
	}
}

func TestChatResponseEmitsThoughtPartsAndIds(t *testing.T) {
	up := mustJSON(t, map[string]any{
		"choices": []any{map[string]any{
			"message": map[string]any{
				"role":              "assistant",
				"content":           "answer",
				"reasoning_content": "thinking...",
				"tool_calls": []any{map[string]any{
					"id":       "call_42",
					"type":     "function",
					"function": map[string]any{"name": "f", "arguments": `{}`},
				}},
			},
			"finish_reason": "stop",
		}},
	})
	out, err := ChatResponseToGemini(up, "gemini-4-carbon")
	if err != nil {
		t.Fatal(err)
	}
	var resp map[string]any
	if err := json.Unmarshal(out, &resp); err != nil {
		t.Fatal(err)
	}
	parts := resp["candidates"].([]any)[0].(map[string]any)["content"].(map[string]any)["parts"].([]any)
	if parts[0].(map[string]any)["thought"] != true || parts[0].(map[string]any)["text"] != "thinking..." {
		t.Fatalf("thought part missing: %v", parts[0])
	}
	last := parts[len(parts)-1].(map[string]any)
	fc := last["functionCall"].(map[string]any)
	if fc["id"] != "call_42" {
		t.Fatalf("functionCall id=%v want call_42", fc["id"])
	}
}

func TestStreamEmitsThoughtChunk(t *testing.T) {
	sc := NewStreamConverter()
	out := sc.Consume(map[string]any{"choices": []any{map[string]any{
		"delta": map[string]any{"reasoning_content": "pondering"},
	}}})
	if len(out) != 1 {
		t.Fatalf("chunks=%d want 1", len(out))
	}
	parts := out[0]["candidates"].([]any)[0].(map[string]any)["content"].(map[string]any)["parts"].([]any)
	part := parts[0].(map[string]any)
	if part["text"] != "pondering" || part["thought"] != true {
		t.Fatalf("thought chunk wrong: %v", part)
	}
}

func TestTextThoughtSignatureRoundTrip(t *testing.T) {
	sig := "AY89textsig"
	// response -> Vertex text part carries thoughtSignature
	up := mustJSON(t, map[string]any{
		"choices": []any{map[string]any{
			"message": map[string]any{
				"role":    "assistant",
				"content": "hello",
				"reasoning_details": []any{map[string]any{
					"type": "reasoning.encrypted", "data": sig, "format": "google-gemini-v1",
				}},
			},
			"finish_reason": "stop",
		}},
	})
	out, err := ChatResponseToGemini(up, "gemini-4-carbon")
	if err != nil {
		t.Fatal(err)
	}
	var resp map[string]any
	if err := json.Unmarshal(out, &resp); err != nil {
		t.Fatal(err)
	}
	part := resp["candidates"].([]any)[0].(map[string]any)["content"].(map[string]any)["parts"].([]any)[0].(map[string]any)
	if part["thoughtSignature"] != sig || part["text"] != "hello" {
		t.Fatalf("text part signature missing: %v", part)
	}

	// request -> signature goes back as reasoning_details
	reqRaw := mustJSON(t, map[string]any{
		"contents": []any{
			map[string]any{"role": "user", "parts": []any{map[string]any{"text": "hi"}}},
			map[string]any{"role": "model", "parts": []any{map[string]any{"text": "hello", "thoughtSignature": sig}}},
		},
	})
	reqOut, err := BuildChatRequest(reqRaw, "google/gemini-4-carbon")
	if err != nil {
		t.Fatal(err)
	}
	var req map[string]any
	if err := json.Unmarshal(reqOut, &req); err != nil {
		t.Fatal(err)
	}
	msgs := req["messages"].([]any)
	assistant := msgs[len(msgs)-1].(map[string]any)
	rd := assistant["reasoning_details"].([]any)[0].(map[string]any)
	if rd["data"] != sig || rd["type"] != "reasoning.encrypted" {
		t.Fatalf("reasoning_details not forwarded: %v", assistant)
	}
}

func TestStreamFinalCarriesTextSignature(t *testing.T) {
	sig := "AY89streamtext"
	sc := NewStreamConverter()
	sc.Consume(map[string]any{"choices": []any{map[string]any{
		"delta": map[string]any{"content": "hello"},
	}}})
	sc.Consume(map[string]any{"choices": []any{map[string]any{
		"delta": map[string]any{"reasoning_details": []any{map[string]any{
			"type": "reasoning.encrypted", "data": sig,
		}}},
		"finish_reason": "stop",
	}}})
	last := sc.Final()
	parts := last["candidates"].([]any)[0].(map[string]any)["content"].(map[string]any)["parts"].([]any)
	part := parts[0].(map[string]any)
	if part["thoughtSignature"] != sig {
		t.Fatalf("stream text signature missing: %v", part)
	}
}

func TestChatResponseSignatureWithoutTextUsesThoughtPart(t *testing.T) {
	sig := "AY89noText"
	up := mustJSON(t, map[string]any{
		"choices": []any{map[string]any{
			"message": map[string]any{
				"role":    "assistant",
				"content": "",
				"reasoning_details": []any{map[string]any{
					"type": "reasoning.encrypted", "data": sig, "format": "google-gemini-v1",
				}},
			},
			"finish_reason": "stop",
		}},
	})
	out, err := ChatResponseToGemini(up, "gemini-4-carbon")
	if err != nil {
		t.Fatal(err)
	}
	var resp map[string]any
	if err := json.Unmarshal(out, &resp); err != nil {
		t.Fatal(err)
	}
	parts := resp["candidates"].([]any)[0].(map[string]any)["content"].(map[string]any)["parts"].([]any)
	if len(parts) != 1 {
		t.Fatalf("parts=%d want 1: %s", len(parts), out)
	}
	part := parts[0].(map[string]any)
	if part["thought"] != true || part["thoughtSignature"] != sig {
		t.Fatalf("signature-only part wrong: %v", part)
	}
	if _, ok := part["text"]; ok {
		t.Fatalf("empty text part should not be emitted: %v", part)
	}
}

func TestBuildChatRequestReplaysThoughtPartSignature(t *testing.T) {
	sig := "AY89thoughtOnly"
	raw := mustJSON(t, map[string]any{"contents": []any{
		map[string]any{"role": "user", "parts": []any{map[string]any{"text": "hi"}}},
		map[string]any{"role": "model", "parts": []any{
			map[string]any{"text": "", "thought": true, "thoughtSignature": sig},
		}},
		map[string]any{"role": "user", "parts": []any{map[string]any{"text": "continue"}}},
	}})
	out, err := BuildChatRequest(raw, "google/gemini-4-carbon")
	if err != nil {
		t.Fatal(err)
	}
	var req map[string]any
	if err := json.Unmarshal(out, &req); err != nil {
		t.Fatal(err)
	}
	var found bool
	for _, m := range req["messages"].([]any) {
		mm := m.(map[string]any)
		if mm["role"] != "assistant" {
			continue
		}
		rd, _ := mm["reasoning_details"].([]any)
		if len(rd) == 1 && rd[0].(map[string]any)["data"] == sig {
			found = true
		}
	}
	if !found {
		t.Fatalf("thought-part signature not replayed: %s", out)
	}
}

func TestResponseNormalizesModelVersionAndCarriesID(t *testing.T) {
	up := mustJSON(t, map[string]any{
		"id":    "gen_01TEST",
		"model": "google/gemini-4-carbon",
		"choices": []any{map[string]any{
			"message":       map[string]any{"role": "assistant", "content": "hi"},
			"finish_reason": "stop",
		}},
	})
	out, err := ChatResponseToGemini(up, "gemini-4-carbon")
	if err != nil {
		t.Fatal(err)
	}
	var resp map[string]any
	if err := json.Unmarshal(out, &resp); err != nil {
		t.Fatal(err)
	}
	if resp["modelVersion"] != "gemini-4-carbon" {
		t.Fatalf("modelVersion=%v want gemini-4-carbon", resp["modelVersion"])
	}
	if resp["responseId"] != "gen_01TEST" {
		t.Fatalf("responseId=%v want gen_01TEST", resp["responseId"])
	}
}

func TestStreamFinalCarriesModelAndResponseID(t *testing.T) {
	sc := NewStreamConverter()
	sc.Consume(map[string]any{
		"id":    "gen_02TEST",
		"model": "google/gemini-4-carbon",
		"choices": []any{map[string]any{
			"delta": map[string]any{"content": "hi"},
		}},
	})
	last := sc.Final()
	if last["modelVersion"] != "gemini-4-carbon" {
		t.Fatalf("modelVersion=%v want gemini-4-carbon", last["modelVersion"])
	}
	if last["responseId"] != "gen_02TEST" {
		t.Fatalf("responseId=%v want gen_02TEST", last["responseId"])
	}
}

func TestChatResponseMultipleCandidates(t *testing.T) {
	up := mustJSON(t, map[string]any{
		"id":    "gen_multi",
		"model": "google/gemini-4-carbon",
		"choices": []any{
			map[string]any{"index": 0, "message": map[string]any{"role": "assistant", "content": "a"}, "finish_reason": "stop"},
			map[string]any{"index": 1, "message": map[string]any{"role": "assistant", "content": "b"}, "finish_reason": "length"},
		},
		"usage": map[string]any{"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
	})
	out, err := ChatResponseToGemini(up, "gemini-4-carbon")
	if err != nil {
		t.Fatal(err)
	}
	var resp map[string]any
	if err := json.Unmarshal(out, &resp); err != nil {
		t.Fatal(err)
	}
	cands := resp["candidates"].([]any)
	if len(cands) != 2 {
		t.Fatalf("candidates=%d want 2", len(cands))
	}
	for i, want := range []struct {
		idx    float64
		text   string
		finish string
	}{{0, "a", "STOP"}, {1, "b", "MAX_TOKENS"}} {
		c := cands[i].(map[string]any)
		if c["index"].(float64) != want.idx {
			t.Fatalf("candidate %d index=%v", i, c["index"])
		}
		if c["finishReason"] != want.finish {
			t.Fatalf("candidate %d finish=%v want %s", i, c["finishReason"], want.finish)
		}
		part := c["content"].(map[string]any)["parts"].([]any)[0].(map[string]any)
		if part["text"] != want.text {
			t.Fatalf("candidate %d text=%v", i, part["text"])
		}
	}
}

func TestStreamMultipleCandidates(t *testing.T) {
	sc := NewStreamConverter()
	chunks := sc.Consume(map[string]any{
		"id":    "gen_stream_multi",
		"model": "google/gemini-4-carbon",
		"choices": []any{
			map[string]any{"index": 0, "delta": map[string]any{"content": "a"}},
			map[string]any{"index": 1, "delta": map[string]any{"content": "b"}},
		},
	})
	if len(chunks) != 2 {
		t.Fatalf("chunks=%d want 2", len(chunks))
	}
	for i, want := range []int{0, 1} {
		cand := chunks[i]["candidates"].([]any)[0].(map[string]any)
		if cand["index"].(int) != want {
			t.Fatalf("chunk %d index=%v", i, cand["index"])
		}
	}
	sc.Consume(map[string]any{"choices": []any{
		map[string]any{"index": 0, "finish_reason": "stop"},
		map[string]any{"index": 1, "finish_reason": "length"},
	}})
	last := sc.Final()
	cands := last["candidates"].([]any)
	if len(cands) != 2 {
		t.Fatalf("final candidates=%d want 2", len(cands))
	}
	for i, want := range []struct {
		idx    int
		finish string
	}{{0, "STOP"}, {1, "MAX_TOKENS"}} {
		c := cands[i].(map[string]any)
		if c["index"].(int) != want.idx || c["finishReason"] != want.finish {
			t.Fatalf("candidate %d=%v", i, c)
		}
	}
}

func TestStreamToolCallsPerCandidate(t *testing.T) {
	sc := NewStreamConverter()
	sc.Consume(map[string]any{"choices": []any{
		map[string]any{"index": 0, "delta": map[string]any{"tool_calls": []any{map[string]any{
			"index": 0, "id": "call_a", "function": map[string]any{"name": "fa", "arguments": `{"x":1}`},
		}}}},
		map[string]any{"index": 1, "delta": map[string]any{"tool_calls": []any{map[string]any{
			"index": 0, "id": "call_b", "function": map[string]any{"name": "fb", "arguments": `{"y":2}`},
		}}}},
	}})
	cands := sc.Final()["candidates"].([]any)
	if len(cands) != 2 {
		t.Fatalf("candidates=%d want 2", len(cands))
	}
	for i, want := range []string{"fa", "fb"} {
		part := cands[i].(map[string]any)["content"].(map[string]any)["parts"].([]any)[0].(map[string]any)
		if fc := part["functionCall"].(map[string]any); fc["name"] != want {
			t.Fatalf("candidate %d tool=%v want %s", i, fc["name"], want)
		}
	}
}

func TestUsageOverlaysProviderModalityDetails(t *testing.T) {
	up := mustJSON(t, map[string]any{
		"id":    "gen_modal",
		"model": "google/gemini-4-carbon",
		"choices": []any{map[string]any{
			"index": 0,
			"message": map[string]any{
				"role":    "assistant",
				"content": "ok",
				"provider_metadata": map[string]any{"vertex": map[string]any{"usageMetadata": map[string]any{
					"promptTokenCount":     1123,
					"candidatesTokenCount": 32,
					"totalTokenCount":      1155,
					"promptTokensDetails": []any{
						map[string]any{"modality": "TEXT", "tokenCount": 34},
						map[string]any{"modality": "IMAGE", "tokenCount": 1089},
					},
					"candidatesTokensDetails": []any{map[string]any{"modality": "TEXT", "tokenCount": 32}},
				}}},
			},
			"finish_reason": "stop",
		}},
		"usage": map[string]any{"prompt_tokens": 1123, "completion_tokens": 32, "total_tokens": 1155},
	})
	out, err := ChatResponseToGemini(up, "gemini-4-carbon")
	if err != nil {
		t.Fatal(err)
	}
	var resp map[string]any
	if err := json.Unmarshal(out, &resp); err != nil {
		t.Fatal(err)
	}
	um := resp["usageMetadata"].(map[string]any)
	details := um["promptTokensDetails"].([]any)
	if len(details) != 2 {
		t.Fatalf("promptTokensDetails=%v want 2 modalities", details)
	}
	if details[1].(map[string]any)["modality"] != "IMAGE" || details[1].(map[string]any)["tokenCount"].(float64) != 1089 {
		t.Fatalf("image modality not preserved: %v", details[1])
	}
	if um["promptTokenCount"].(float64) != 1123 {
		t.Fatalf("promptTokenCount=%v", um["promptTokenCount"])
	}
}

func TestStreamUsageOverlaysProviderModalityDetails(t *testing.T) {
	sc := NewStreamConverter()
	sc.Consume(map[string]any{
		"choices": []any{map[string]any{
			"index": 0,
			"delta": map[string]any{
				"content": "ok",
				"provider_metadata": map[string]any{"vertex": map[string]any{"usageMetadata": map[string]any{
					"promptTokensDetails": []any{
						map[string]any{"modality": "TEXT", "tokenCount": 3},
						map[string]any{"modality": "IMAGE", "tokenCount": 9},
					},
					"candidatesTokensDetails": []any{map[string]any{"modality": "TEXT", "tokenCount": 2}},
				}}},
			},
		}},
	})
	sc.Consume(map[string]any{"usage": map[string]any{"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}})
	last := sc.Final()
	um := last["usageMetadata"].(map[string]any)
	details := um["promptTokensDetails"].([]any)
	if len(details) != 2 || details[1].(map[string]any)["modality"] != "IMAGE" {
		t.Fatalf("stream modality details not overlaid: %v", details)
	}
}
