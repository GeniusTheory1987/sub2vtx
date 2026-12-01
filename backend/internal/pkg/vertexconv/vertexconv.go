// Package vertexconv translates between the Vertex AI (Gemini) wire format and
// OpenAI Chat Completions, so the gateway can expose a Vertex-compatible facade
// on top of OpenAI-compatible upstream accounts.
package vertexconv

import (
	"encoding/json"
	"errors"
	"sort"
	"strings"
)

// ErrCachedContent is returned when a request references a cached content
// resource, which OpenAI-compatible upstreams cannot serve.
var ErrCachedContent = errors.New("cachedContent is not supported by this upstream")

const (
	// ActionGenerate is the non-streaming generate action.
	ActionGenerate = "generateContent"
	// ActionStream is the streaming generate action.
	ActionStream = "streamGenerateContent"
	// ActionCountTokens is the token counting action.
	ActionCountTokens = "countTokens"
)

// SplitModelAction splits "model:action". A trailing action is optional for
// model metadata requests.
func SplitModelAction(s string) (model, action string) {
	s = strings.TrimPrefix(strings.TrimSpace(s), "/")
	if i := strings.LastIndex(s, ":"); i > 0 {
		return s[:i], s[i+1:]
	}
	return s, ""
}

// BuildChatRequest converts a Vertex generateContent request body into an
// OpenAI chat/completions request body.
func BuildChatRequest(raw []byte, upstreamModel string) ([]byte, error) {
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		return nil, err
	}
	if v, ok := body["cachedContent"].(string); ok && strings.TrimSpace(v) != "" {
		return nil, ErrCachedContent
	}

	messages := make([]any, 0, 4)
	if sys := partsText(body["systemInstruction"]); sys != "" {
		messages = append(messages, map[string]any{"role": "system", "content": sys})
	}

	callIDByName := map[string]string{}
	seq := 0

	for _, c := range asSlice(body["contents"]) {
		cm := asMap(c)
		var texts, images []any
		var toolCalls, toolMsgs []any
		var textSig string
		for _, p := range asSlice(cm["parts"]) {
			pm := asMap(p)
			if t, ok := pm["text"].(string); ok {
				// thought=true 的 part 是模型的思考过程，不是答案；回传上游会污染
				// assistant 内容，Gemini 也只要求回传签名，不要求回传思考文本。
				// 签名必须保留：它既可能挂在可见文本上，也可能挂在空文本/思考 part 上。
				if sig := thoughtSignatureOf(pm); sig != "" {
					textSig = sig
				}
				if th, _ := pm["thought"].(bool); th || t == "" {
					continue
				}
				texts = append(texts, t)
				continue
			}
			if inline := asMap(pm["inlineData"]); inline != nil {
				if data, ok := inline["data"].(string); ok && data != "" {
					mime, _ := inline["mimeType"].(string)
					if mime == "" {
						mime = "application/octet-stream"
					}
					images = append(images, "data:"+mime+";base64,"+data)
				}
				continue
			}
			if fd := asMap(pm["fileData"]); fd != nil {
				// OpenAI Chat Completions 只接受 image_url；HTTP(S) 图片 URI 直接透传。
				uri, _ := fd["fileUri"].(string)
				mime, _ := fd["mimeType"].(string)
				if uri != "" && strings.HasPrefix(mime, "image/") &&
					(strings.HasPrefix(uri, "https://") || strings.HasPrefix(uri, "http://")) {
					images = append(images, uri)
				}
				continue
			}
			if fc := asMap(pm["functionCall"]); fc != nil {
				name, _ := fc["name"].(string)
				id, _ := fc["id"].(string)
				if id == "" {
					seq++
					id = "call_" + itoa(seq)
				}
				callIDByName[name] = id
				args := fc["args"]
				if args == nil {
					args = map[string]any{}
				}
				rawArgs, _ := json.Marshal(args)
				tc := map[string]any{
					"id":   id,
					"type": "function",
					"function": map[string]any{
						"name":      name,
						"arguments": string(rawArgs),
					},
				}
				// Gemini 思考模型的 thoughtSignature 必须原样回传；OpenAI 兼容层
				// 把它放在 tool_calls[].extra_content.google.thought_signature。
				if sig := thoughtSignatureOf(pm); sig != "" {
					tc["extra_content"] = map[string]any{
						"google": map[string]any{"thought_signature": sig},
					}
				}
				toolCalls = append(toolCalls, tc)
				continue
			}
			if fr := asMap(pm["functionResponse"]); fr != nil {
				name, _ := fr["name"].(string)
				id, _ := fr["id"].(string)
				if id == "" {
					id = callIDByName[name]
				}
				if id == "" {
					seq++
					id = "call_" + itoa(seq)
				}
				resp := fr["response"]
				if resp == nil {
					resp = map[string]any{}
				}
				rawResp, _ := json.Marshal(resp)
				toolMsgs = append(toolMsgs, map[string]any{
					"role":         "tool",
					"tool_call_id": id,
					"content":      string(rawResp),
				})
			}
		}

		messages = append(messages, toolMsgs...)
		if len(texts) == 0 && len(images) == 0 && len(toolCalls) == 0 && textSig == "" {
			continue
		}

		role := "user"
		if r, _ := cm["role"].(string); r == "model" {
			role = "assistant"
		}
		msg := map[string]any{"role": role}
		switch {
		case len(images) > 0:
			content := make([]any, 0, len(texts)+len(images))
			for _, t := range texts {
				content = append(content, map[string]any{"type": "text", "text": t})
			}
			for _, u := range images {
				content = append(content, map[string]any{"type": "image_url", "image_url": map[string]any{"url": u}})
			}
			msg["content"] = content
		case len(texts) > 0:
			var b strings.Builder
			for _, t := range texts {
				b.WriteString(t.(string))
			}
			msg["content"] = b.String()
		default:
			msg["content"] = nil
		}
		if len(toolCalls) > 0 {
			msg["tool_calls"] = toolCalls
		}
		// 文本 part 的思考签名对称映射回 OpenAI 兼容层的 encrypted reasoning。
		if textSig != "" {
			msg["reasoning_details"] = []any{map[string]any{
				"type":   "reasoning.encrypted",
				"data":   textSig,
				"format": "google-gemini-v1",
			}}
		}
		messages = append(messages, msg)
	}

	req := map[string]any{"model": upstreamModel, "messages": messages}

	if gc := asMap(body["generationConfig"]); gc != nil {
		copyIfPresent(req, "temperature", gc, "temperature")
		copyIfPresent(req, "top_p", gc, "topP")
		copyIfPresent(req, "top_k", gc, "topK")
		copyIfPresent(req, "max_tokens", gc, "maxOutputTokens")
		copyIfPresent(req, "n", gc, "candidateCount")
		copyIfPresent(req, "presence_penalty", gc, "presencePenalty")
		copyIfPresent(req, "frequency_penalty", gc, "frequencyPenalty")
		copyIfPresent(req, "seed", gc, "seed")
		if stops := asSlice(gc["stopSequences"]); len(stops) > 0 {
			req["stop"] = stops
		}
		if mime, _ := gc["responseMimeType"].(string); mime == "application/json" {
			req["response_format"] = map[string]any{"type": "json_object"}
		}
	}

	var decls []any
	for _, t := range asSlice(body["tools"]) {
		decls = append(decls, asSlice(asMap(t)["functionDeclarations"])...)
	}
	if len(decls) > 0 {
		tools := make([]any, 0, len(decls))
		for _, d := range decls {
			dm := asMap(d)
			params := dm["parameters"]
			if params == nil {
				params = map[string]any{"type": "object", "properties": map[string]any{}}
			}
			tools = append(tools, map[string]any{
				"type": "function",
				"function": map[string]any{
					"name":        dm["name"],
					"description": dm["description"],
					"parameters":  stripSchema(params),
				},
			})
		}
		req["tools"] = tools

		mode := ""
		var allowed []any
		if tc := asMap(body["toolConfig"]); tc != nil {
			if fcc := asMap(tc["functionCallingConfig"]); fcc != nil {
				mode, _ = fcc["mode"].(string)
				allowed = asSlice(fcc["allowedFunctionNames"])
			}
		}
		switch mode {
		case "NONE":
			req["tool_choice"] = "none"
		case "ANY":
			if len(allowed) == 1 {
				if name, _ := allowed[0].(string); name != "" {
					req["tool_choice"] = map[string]any{"type": "function", "function": map[string]any{"name": name}}
				} else {
					req["tool_choice"] = "required"
				}
			} else {
				req["tool_choice"] = "required"
			}
		default:
			req["tool_choice"] = "auto"
		}
	}

	return json.Marshal(req)
}

// ChatResponseToGemini converts a non-streaming OpenAI chat/completions
// response into a Vertex generateContent response.
func ChatResponseToGemini(raw []byte, model string) ([]byte, error) {
	var up map[string]any
	if err := json.Unmarshal(raw, &up); err != nil {
		return nil, err
	}
	choices := asSlice(up["choices"])
	candidates := make([]any, 0, len(choices))
	var providerUsage map[string]any
	for i, c := range choices {
		choice := asMap(c)
		candidates = append(candidates, candidateFromChoice(choice, i))
		if providerUsage == nil {
			providerUsage = VertexUsageOrNil(asMap(asMap(choice["message"])["provider_metadata"]))
		}
	}
	if len(candidates) == 0 {
		candidates = append(candidates, emptyCandidate(0))
	}

	out := map[string]any{"candidates": candidates}
	if m, _ := up["model"].(string); m != "" {
		out["modelVersion"] = stripPublisherPrefix(m)
	} else {
		out["modelVersion"] = model
	}
	if id, _ := up["id"].(string); id != "" {
		out["responseId"] = id
	}
	if usage := UsageFromOpenAI(asMap(up["usage"])); usage != nil {
		out["usageMetadata"] = mergeProviderUsageDetails(usage, providerUsage)
	} else if providerUsage != nil {
		out["usageMetadata"] = providerUsage
	}
	return json.Marshal(out)
}

// candidateFromChoice builds one Vertex candidate from one OpenAI choice.
// pos is the array position, used when the upstream omits choice.index.
func candidateFromChoice(choice map[string]any, pos int) map[string]any {
	msg := asMap(choice["message"])
	parts := make([]any, 0, 2)
	if r := reasoningText(msg); r != "" {
		parts = append(parts, map[string]any{"text": r, "thought": true})
	}
	if s, ok := msg["content"].(string); ok && s != "" {
		parts = append(parts, map[string]any{"text": s})
	} else {
		for _, c := range asSlice(msg["content"]) {
			cm := asMap(c)
			if t, _ := cm["text"].(string); t != "" {
				parts = append(parts, map[string]any{"text": t})
				continue
			}
			if img := asMap(cm["image_url"]); img != nil {
				if u, _ := img["url"].(string); u != "" {
					if inline := inlineDataFromDataURL(u); inline != nil {
						parts = append(parts, inline)
					}
				}
			}
		}
	}
	for _, tc := range asSlice(msg["tool_calls"]) {
		tcm := asMap(tc)
		fn := asMap(tcm["function"])
		name, _ := fn["name"].(string)
		args := map[string]any{}
		if raw, ok := fn["arguments"].(string); ok && raw != "" {
			_ = json.Unmarshal([]byte(raw), &args)
		}
		fc := map[string]any{"name": name, "args": args}
		if id, _ := tcm["id"].(string); id != "" {
			fc["id"] = id
		}
		part := map[string]any{"functionCall": fc}
		if sig := thoughtSignatureOf(tcm); sig != "" {
			part["thoughtSignature"] = sig
		}
		parts = append(parts, part)
	}
	// 文本回复的思考签名：上游放在 reasoning_details[].type=reasoning.encrypted，
	// Vertex 侧对应首个可见 text part 的 thoughtSignature。
	if sig := encryptedReasoningSignature(msg); sig != "" {
		attached := false
		for _, p := range parts {
			pm := asMap(p)
			if _, ok := pm["text"]; !ok {
				continue
			}
			if th, _ := pm["thought"].(bool); th {
				continue
			}
			pm["thoughtSignature"] = sig
			attached = true
			break
		}
		if !attached {
			// 没有可见文本/工具调用可挂载时，用 thought part 承载签名；
			// 空 text part 会被部分 SDK 拒绝，也会让签名看起来挂在空串上。
			parts = append(parts, map[string]any{"thought": true, "thoughtSignature": sig})
		}
	}
	if len(parts) == 0 {
		parts = append(parts, map[string]any{"text": ""})
	}
	index := pos
	if v, ok := choice["index"]; ok {
		index = intOf(v)
	}
	return map[string]any{
		"content":      map[string]any{"role": "model", "parts": parts},
		"finishReason": finishReason(choice["finish_reason"]),
		"index":        index,
	}
}

// emptyCandidate preserves the previous behavior for responses without any
// choices: one empty candidate so clients always get a content object.
func emptyCandidate(index int) map[string]any {
	return map[string]any{
		"content":      map[string]any{"role": "model", "parts": []any{map[string]any{"text": ""}}},
		"finishReason": finishReason(nil),
		"index":        index,
	}
}

// mergeProviderUsageDetails overlays native modality breakdowns that gateways
// such as Vercel expose under provider_metadata.vertex.usageMetadata. Counts
// stay OpenAI-derived so billing and the client-facing total agree.
func mergeProviderUsageDetails(base, provider map[string]any) map[string]any {
	if base == nil || provider == nil {
		return base
	}
	for _, k := range []string{"promptTokensDetails", "cacheTokensDetails", "candidatesTokensDetails", "toolUsePromptTokensDetails"} {
		if v := asSlice(provider[k]); len(v) > 0 {
			base[k] = v
		}
	}
	for _, k := range []string{"thoughtsTokenCount", "toolUsePromptTokenCount", "cachedContentTokenCount"} {
		if v, ok := provider[k]; ok && v != nil {
			base[k] = v
		}
	}
	return base
}

// UsageFromOpenAI maps OpenAI usage to Vertex usageMetadata. Detail fields are
// always arrays (never null): proto JSON parsers reject null for repeated
// fields.
func UsageFromOpenAI(u map[string]any) map[string]any {
	if u == nil {
		return nil
	}
	p := intOf(u["prompt_tokens"])
	c := intOf(u["completion_tokens"])
	t := intOf(u["total_tokens"])
	if t == 0 {
		t = p + c
	}
	cached := 0
	if details := asMap(u["prompt_tokens_details"]); details != nil {
		cached = intOf(details["cached_tokens"])
	}
	reasoning := 0
	if details := asMap(u["completion_tokens_details"]); details != nil {
		reasoning = intOf(details["reasoning_tokens"])
	}
	cacheDetails := []any{}
	if cached > 0 {
		cacheDetails = append(cacheDetails, map[string]any{"modality": "TEXT", "tokenCount": cached})
	}
	// Gemini keeps thinking tokens out of candidatesTokenCount and reports them
	// as thoughtsTokenCount; OpenAI folds them into completion_tokens.
	candidates := c - reasoning
	if candidates < 0 {
		candidates = 0
	}
	out := map[string]any{
		"promptTokenCount":        p,
		"candidatesTokenCount":    candidates,
		"totalTokenCount":         t,
		"cachedContentTokenCount": cached,
		"promptTokensDetails":     []any{map[string]any{"modality": "TEXT", "tokenCount": p}},
		"candidatesTokensDetails": []any{map[string]any{"modality": "TEXT", "tokenCount": candidates}},
		"cacheTokensDetails":      cacheDetails,
	}
	if reasoning > 0 {
		out["thoughtsTokenCount"] = reasoning
	}
	return out
}

// ProviderUsageFromVertex converts the Gemini-native usageMetadata that some
// OpenAI-compatible gateways (Vercel AI Gateway) attach under
// provider_metadata.vertex.usageMetadata into OpenAI-style usage counts, so it
// can serve as a billing fallback when the upstream omits the usage object.
func ProviderUsageFromVertex(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}
	p := intOf(m["promptTokenCount"])
	c := intOf(m["candidatesTokenCount"])
	th := intOf(m["thoughtsTokenCount"])
	cached := intOf(m["cachedContentTokenCount"])
	total := intOf(m["totalTokenCount"])
	if total == 0 {
		total = p + c + th
	}
	u := map[string]any{
		"prompt_tokens":     p,
		"completion_tokens": c + th,
		"total_tokens":      total,
	}
	if cached > 0 {
		u["prompt_tokens_details"] = map[string]any{"cached_tokens": cached}
	}
	if th > 0 {
		u["completion_tokens_details"] = map[string]any{"reasoning_tokens": th}
	}
	return u
}

// VertexUsageOrNil returns the Gemini-native usageMetadata carried by an
// OpenAI-compatible response's provider_metadata.vertex block, with detail
// arrays guaranteed non-nil.
func VertexUsageOrNil(providerMeta map[string]any) map[string]any {
	vertex := asMap(providerMeta["vertex"])
	if vertex == nil {
		return nil
	}
	u := asMap(vertex["usageMetadata"])
	if u == nil {
		return nil
	}
	if v, ok := u["promptTokensDetails"]; !ok || v == nil {
		u["promptTokensDetails"] = []any{}
	}
	if v, ok := u["candidatesTokensDetails"]; !ok || v == nil {
		u["candidatesTokensDetails"] = []any{}
	}
	if v, ok := u["cacheTokensDetails"]; !ok || v == nil {
		u["cacheTokensDetails"] = []any{}
	}
	return u
}

// StreamConverter turns OpenAI chat/completions SSE events into Vertex
// generateContent response chunks.
type StreamConverter struct {
	cands         map[int]*candidateState
	usage         map[string]any
	providerUsage map[string]any
	responseID    string
	model         string
}

// candidateState accumulates the per-candidate output of one OpenAI stream.
// OpenAI streams interleave candidates by choice.index; Vertex expects one
// candidate object per index.
type candidateState struct {
	toolAcc map[int]*toolCall
	textSig string
	finish  string
}

type toolCall struct {
	id   string
	name string
	sig  string
	args strings.Builder
}

// encryptedReasoningSignature returns the Gemini thought signature carried in
// OpenAI-compatible reasoning_details (type=reasoning.encrypted).
func encryptedReasoningSignature(m map[string]any) string {
	for _, rd := range asSlice(m["reasoning_details"]) {
		r := asMap(rd)
		typ, _ := r["type"].(string)
		if typ != "reasoning.encrypted" {
			continue
		}
		if s, _ := r["data"].(string); s != "" {
			return s
		}
	}
	return ""
}

// reasoningText returns OpenAI-compatible reasoning text if the upstream
// exposes it (reasoning_content is the AI Gateway/DeepSeek spelling).
func reasoningText(m map[string]any) string {
	for _, key := range []string{"reasoning_content", "reasoning"} {
		if s, _ := m[key].(string); s != "" {
			return s
		}
	}
	return ""
}

// inlineDataFromDataURL converts a data: URL into a Vertex inlineData part.
func inlineDataFromDataURL(u string) map[string]any {
	if !strings.HasPrefix(u, "data:") {
		return nil
	}
	rest := strings.TrimPrefix(u, "data:")
	comma := strings.Index(rest, ",")
	if comma < 0 {
		return nil
	}
	meta := rest[:comma]
	if !strings.Contains(meta, ";base64") {
		return nil
	}
	mime := strings.SplitN(meta, ";", 2)[0]
	data := rest[comma+1:]
	if mime == "" || data == "" {
		return nil
	}
	return map[string]any{"inlineData": map[string]any{"mimeType": mime, "data": data}}
}

// thoughtSignatureOf returns a Gemini thought signature from either the Vertex
// shape (part.thoughtSignature) or the OpenAI-compatible shape used by the
// upstream (extra_content.google.thought_signature / thought_signature).
func thoughtSignatureOf(m map[string]any) string {
	if m == nil {
		return ""
	}
	if sig, _ := m["thoughtSignature"].(string); sig != "" {
		return sig
	}
	if sig, _ := m["thought_signature"].(string); sig != "" {
		return sig
	}
	if ec := asMap(m["extra_content"]); ec != nil {
		if g := asMap(ec["google"]); g != nil {
			if sig, _ := g["thought_signature"].(string); sig != "" {
				return sig
			}
		}
	}
	return ""
}

// stripPublisherPrefix removes the gateway's publisher prefix ("google/") so
// modelVersion matches the native Vertex shape.
func stripPublisherPrefix(m string) string {
	return strings.TrimPrefix(m, "google/")
}

// NewStreamConverter returns a converter for one stream.
func NewStreamConverter() *StreamConverter {
	return &StreamConverter{cands: map[int]*candidateState{}}
}

func (s *StreamConverter) state(index int) *candidateState {
	st := s.cands[index]
	if st == nil {
		st = &candidateState{toolAcc: map[int]*toolCall{}}
		s.cands[index] = st
	}
	return st
}

// Consume handles one OpenAI SSE event and returns zero or more Vertex chunks.
func (s *StreamConverter) Consume(ev map[string]any) []map[string]any {
	if id, _ := ev["id"].(string); id != "" {
		s.responseID = id
	}
	if m, _ := ev["model"].(string); m != "" {
		s.model = m
	}
	if u := asMap(ev["usage"]); u != nil {
		s.usage = u
	}
	var out []map[string]any
	for _, c := range asSlice(ev["choices"]) {
		choice := asMap(c)
		if choice == nil {
			continue
		}
		index := intOf(choice["index"])
		st := s.state(index)
		delta := asMap(choice["delta"])
		if meta := asMap(delta["provider_metadata"]); meta != nil {
			if provider := VertexUsageOrNil(meta); provider != nil {
				s.providerUsage = provider
			}
		}
		if delta != nil {
			if text, ok := delta["content"].(string); ok && text != "" {
				out = append(out, textChunk(index, text, false))
			}
			if r := reasoningText(delta); r != "" {
				out = append(out, textChunk(index, r, true))
			}
			if sig := encryptedReasoningSignature(delta); sig != "" {
				st.textSig = sig
			}
			for _, tc := range asSlice(delta["tool_calls"]) {
				tcm := asMap(tc)
				tidx := intOf(tcm["index"])
				acc := st.toolAcc[tidx]
				if acc == nil {
					acc = &toolCall{}
					st.toolAcc[tidx] = acc
				}
				if id, _ := tcm["id"].(string); id != "" {
					acc.id = id
				}
				if fn := asMap(tcm["function"]); fn != nil {
					if name, _ := fn["name"].(string); name != "" {
						acc.name = name
					}
					if args, _ := fn["arguments"].(string); args != "" {
						acc.args.WriteString(args)
					}
				}
				if sig := thoughtSignatureOf(tcm); sig != "" {
					acc.sig = sig
				}
			}
		}
		if fr, ok := choice["finish_reason"].(string); ok && fr != "" {
			st.finish = fr
		}
	}
	return out
}

// textChunk builds one streamed content chunk for a specific candidate.
func textChunk(index int, text string, thought bool) map[string]any {
	part := map[string]any{"text": text}
	if thought {
		part["thought"] = true
	}
	return map[string]any{
		"candidates": []any{map[string]any{
			"content": map[string]any{"role": "model", "parts": []any{part}},
			"index":   index,
		}},
	}
}

// Final emits the closing chunk with tool calls, finish reasons and usage.
func (s *StreamConverter) Final() map[string]any {
	indexes := make([]int, 0, len(s.cands))
	for idx := range s.cands {
		indexes = append(indexes, idx)
	}
	sort.Ints(indexes)
	candidates := make([]any, 0, len(indexes))
	for _, idx := range indexes {
		candidates = append(candidates, candidateFinal(idx, s.cands[idx]))
	}
	if len(candidates) == 0 {
		candidates = append(candidates, map[string]any{
			"content":      map[string]any{"role": "model", "parts": []any{}},
			"finishReason": finishReason(nil),
			"index":        0,
		})
	}
	last := map[string]any{"candidates": candidates}
	if usage := UsageFromOpenAI(s.usage); usage != nil {
		last["usageMetadata"] = mergeProviderUsageDetails(usage, s.providerUsage)
	} else if s.providerUsage != nil {
		last["usageMetadata"] = s.providerUsage
	}
	if s.model != "" {
		last["modelVersion"] = stripPublisherPrefix(s.model)
	}
	if s.responseID != "" {
		last["responseId"] = s.responseID
	}
	return last
}

// candidateFinal builds the closing candidate object for one stream index.
func candidateFinal(index int, st *candidateState) map[string]any {
	parts := make([]any, 0, len(st.toolAcc))
	toolIndexes := make([]int, 0, len(st.toolAcc))
	for idx := range st.toolAcc {
		toolIndexes = append(toolIndexes, idx)
	}
	sort.Ints(toolIndexes)
	for _, idx := range toolIndexes {
		acc := st.toolAcc[idx]
		args := map[string]any{}
		if raw := acc.args.String(); raw != "" {
			_ = json.Unmarshal([]byte(raw), &args)
		}
		fc := map[string]any{"name": acc.name, "args": args}
		if acc.id != "" {
			fc["id"] = acc.id
		}
		part := map[string]any{"functionCall": fc}
		if acc.sig != "" {
			part["thoughtSignature"] = acc.sig
		}
		parts = append(parts, part)
	}
	if st.textSig != "" {
		if len(parts) > 0 {
			asMap(parts[0])["thoughtSignature"] = st.textSig
		} else {
			parts = append(parts, map[string]any{"thoughtSignature": st.textSig})
		}
	}
	return map[string]any{
		"content":      map[string]any{"role": "model", "parts": parts},
		"finishReason": finishReason(st.finish),
		"index":        index,
	}
}

// ResponseID returns the upstream response id captured from the stream (may
// be empty when the upstream omitted it).
func (s *StreamConverter) ResponseID() string { return s.responseID }

// SetUsage overrides the client-facing usage, used when several fan-out
// streams are merged into one response.
func (s *StreamConverter) SetUsage(u map[string]any) { s.usage = u }

// SetProviderUsage overrides the native modality details used for the
// client-facing usageMetadata.
func (s *StreamConverter) SetProviderUsage(u map[string]any) { s.providerUsage = u }

// Usage returns the last upstream usage seen on the stream, normalized to
// OpenAI-style counts. It falls back to the Gemini-native provider usage when
// the gateway omits the OpenAI usage object (otherwise billing would see zero).
func (s *StreamConverter) Usage() map[string]any {
	if s.usage != nil {
		return s.usage
	}
	if s.providerUsage != nil {
		return ProviderUsageFromVertex(s.providerUsage)
	}
	return nil
}

// ProviderUsage returns the raw Gemini-native usageMetadata seen on the stream
// (may be nil), used for the client-facing response when OpenAI usage is absent.
func (s *StreamConverter) ProviderUsage() map[string]any { return s.providerUsage }

// ---- helpers ------------------------------------------------------------

func firstChoice(ev map[string]any) map[string]any {
	choices := asSlice(ev["choices"])
	if len(choices) == 0 {
		return nil
	}
	return asMap(choices[0])
}

func finishReason(v any) string {
	s, _ := v.(string)
	switch s {
	case "length":
		return "MAX_TOKENS"
	case "content_filter":
		return "SAFETY"
	default:
		return "STOP"
	}
}

func partsText(v any) string {
	inst := asMap(v)
	if inst == nil {
		return ""
	}
	var b strings.Builder
	for _, p := range asSlice(inst["parts"]) {
		if t, ok := asMap(p)["text"].(string); ok {
			b.WriteString(t)
		}
	}
	return b.String()
}

func copyIfPresent(dst map[string]any, dstKey string, src map[string]any, srcKey string) {
	if v, ok := src[srcKey]; ok && v != nil {
		dst[dstKey] = v
	}
}

func stripSchema(v any) any {
	switch t := v.(type) {
	case []any:
		out := make([]any, len(t))
		for i, item := range t {
			out[i] = stripSchema(item)
		}
		return out
	case map[string]any:
		out := make(map[string]any, len(t))
		for k, item := range t {
			if k == "$schema" {
				continue
			}
			out[k] = stripSchema(item)
		}
		return out
	default:
		return v
	}
}

func asMap(v any) map[string]any {
	m, _ := v.(map[string]any)
	return m
}

func asSlice(v any) []any {
	s, _ := v.([]any)
	return s
}

func intOf(v any) int {
	switch n := v.(type) {
	case float64:
		return int(n)
	case int:
		return n
	case json.Number:
		i, _ := n.Int64()
		return int(i)
	default:
		return 0
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
