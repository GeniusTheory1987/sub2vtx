package handler

import (
	"bufio"
	"bytes"
	"context"
	"crypto/md5"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/pkg/vertexconv"
	"github.com/Wei-Shaw/sub2api/internal/server/middleware"
	"github.com/Wei-Shaw/sub2api/internal/service"

	"github.com/gin-gonic/gin"
)

// Vertex AI protocol facade.
//
// Clients speak Vertex (projects/{project}/locations/{location}/publishers/
// {publisher}/models/{model}:{action}, or the Express form without
// project/location). Accounts in the selected group are OpenAI-compatible
// upstreams (for example the Vercel AI Gateway); requests are translated to
// /v1/chat/completions and responses back to the Vertex wire format.

const vertexUpstreamTimeout = 5 * time.Minute

func vertexGoogleError(c *gin.Context, code int, message, reason string) {
	if reason == "" {
		reason = "ERROR"
	}
	c.JSON(code, gin.H{
		"error": gin.H{
			"code":    code,
			"message": message,
			"status":  vertexGoogleStatus(code),
			"details": []any{
				gin.H{
					"@type":  "type.googleapis.com/google.rpc.ErrorInfo",
					"reason": reason,
					"domain": "aiplatform.googleapis.com",
				},
			},
		},
	})
}

func vertexGoogleStatus(code int) string {
	switch code {
	case 400:
		return "INVALID_ARGUMENT"
	case 401:
		return "UNAUTHENTICATED"
	case 403:
		return "PERMISSION_DENIED"
	case 404:
		return "NOT_FOUND"
	case 408, 504:
		return "DEADLINE_EXCEEDED"
	case 409:
		return "ABORTED"
	case 413:
		return "OUT_OF_RANGE"
	case 429:
		return "RESOURCE_EXHAUSTED"
	case 499:
		return "CANCELLED"
	case 501:
		return "UNIMPLEMENTED"
	case 503:
		return "UNAVAILABLE"
	default:
		return "INTERNAL"
	}
}

func vertexModelResource(c *gin.Context, model string) string {
	project := strings.TrimSpace(c.Param("project"))
	location := strings.TrimSpace(c.Param("location"))
	publisher := strings.TrimSpace(c.Param("publisher"))
	if publisher == "" {
		publisher = "google"
	}
	base := "publishers/" + publisher + "/models"
	if project != "" && location != "" {
		base = "projects/" + project + "/locations/" + location + "/" + base
	}
	return base + "/" + model
}

func vertexServedModels() []string {
	return []string{"gemini-4-argon", "gemini-4-carbon", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-neon-fast"}
}

// VertexListModels serves GET .../publishers/{publisher}/models.
func (h *GatewayHandler) VertexListModels(c *gin.Context) {
	models := make([]any, 0, 8)
	for _, m := range vertexServedModels() {
		models = append(models, gin.H{
			"name":                       vertexModelResource(c, m),
			"displayName":                m,
			"supportedGenerationMethods": []string{"generateContent", "streamGenerateContent"},
		})
	}
	c.JSON(http.StatusOK, gin.H{"models": models})
}

// VertexGenerate serves POST .../models/{model}:{action}.
func (h *GatewayHandler) VertexGenerate(c *gin.Context) {
	apiKey, ok := middleware.GetAPIKeyFromContext(c)
	if !ok || apiKey == nil {
		vertexGoogleError(c, http.StatusUnauthorized, "Invalid API key", "UNAUTHENTICATED")
		return
	}
	if apiKey.Group == nil || apiKey.Group.Platform != service.PlatformOpenAI {
		vertexGoogleError(c, http.StatusBadRequest, "API key group platform is not openai", "FAILED_PRECONDITION")
		return
	}

	model, action := vertexconv.SplitModelAction(c.Param("modelAction"))
	if model == "" || action == "" {
		vertexGoogleError(c, http.StatusNotFound, "Missing model action", "NOT_FOUND")
		return
	}
	switch action {
	case vertexconv.ActionGenerate:
	case vertexconv.ActionStream:
	case "countTokens":
		vertexGoogleError(c, http.StatusNotImplemented, "countTokens is not supported by this endpoint", "UNIMPLEMENTED")
		return
	default:
		vertexGoogleError(c, http.StatusNotImplemented, "Action "+action+" is not supported", "UNIMPLEMENTED")
		return
	}

	body, err := io.ReadAll(c.Request.Body)
	if err != nil || len(body) == 0 {
		vertexGoogleError(c, http.StatusBadRequest, "Request body is empty", "INVALID_ARGUMENT")
		return
	}

	// 计费准入：与其它网关入口一致，避免未授权/超额用户继续消耗上游。
	subscription, _ := middleware.GetSubscriptionFromContext(c)
	if h.billingCacheService != nil {
		if err := h.billingCacheService.CheckBillingEligibility(c.Request.Context(), apiKey.User, apiKey, apiKey.Group, subscription, service.PlatformOpenAI); err != nil {
			vertexGoogleError(c, http.StatusPaymentRequired, err.Error(), "BILLING_REQUIRED")
			return
		}
	}

	account, err := h.gatewayService.SelectAccountForModel(c.Request.Context(), apiKey.GroupID, "", model)
	if err != nil {
		vertexGoogleError(c, http.StatusServiceUnavailable, "No available OpenAI-compatible accounts: "+err.Error(), "UNAVAILABLE")
		return
	}

	upstreamModel := model
	if mapping := account.GetModelMapping(); len(mapping) > 0 {
		if mapped, ok := mapping[model]; ok && strings.TrimSpace(mapped) != "" {
			upstreamModel = strings.TrimSpace(mapped)
		}
	}
	// 兼容按“上游模型名”配置的映射（分组白名单只看到客户端模型名）。
	if upstreamModel == model {
		if resolved, ok := service.ResolvedUpstreamModelFromContext(c.Request.Context()); ok && strings.TrimSpace(resolved) != "" {
			upstreamModel = strings.TrimSpace(resolved)
		}
	}

	chatBody, err := vertexconv.BuildChatRequest(body, upstreamModel)
	if err != nil {
		if err == vertexconv.ErrCachedContent {
			vertexGoogleError(c, http.StatusBadRequest, err.Error(), "INVALID_ARGUMENT")
			return
		}
		vertexGoogleError(c, http.StatusBadRequest, "Invalid request body: "+err.Error(), "INVALID_ARGUMENT")
		return
	}

	// Vercel AI Gateway 默认会在 Vertex 503 时回退到 Google AI Studio。
	// AI Studio 的 thoughtSignature 不是 AY89 开头，客户明确不接受。
	// 对 Vercel 上游强制 only=vertex：Vertex 不可用时直接失败，不降级。
	if isVercelAIGateway(account) {
		restricted, restrictErr := restrictVercelToVertex(chatBody)
		if restrictErr != nil {
			vertexGoogleError(c, http.StatusInternalServerError, "Failed to apply Vertex-only routing: "+restrictErr.Error(), "INTERNAL")
			return
		}
		chatBody = restricted
	}

	candidateCount, err := vertexCandidateCount(body)
	if err != nil {
		vertexGoogleError(c, http.StatusBadRequest, err.Error(), "INVALID_ARGUMENT")
		return
	}

	call := newVertexCall(apiKey, account, model, upstreamModel, action, service.ExtractMRRequestID(c), service.ExtractMRSessionID(c))
	defer func() { call.finish(c.Request.Context().Err() != nil) }()

	stream := action == vertexconv.ActionStream || c.Query("alt") == "sse"
	result, err := h.forwardVertexRequest(c.Request.Context(), c, account, chatBody, model, upstreamModel, stream, candidateCount)
	if err != nil {
		var ue *vertexUpstreamError
		if errorsAs(err, &ue) {
			vertexGoogleError(c, ue.code, ue.message, ue.reason)
			return
		}
		vertexGoogleError(c, http.StatusBadGateway, err.Error(), "UPSTREAM_ERROR")
		return
	}

	if result != nil {
		call.succeed(result)
	}
	if h.gatewayService != nil && result != nil && apiKey.User != nil {
		if recErr := h.gatewayService.RecordUsage(c.Request.Context(), &service.RecordUsageInput{
			Result:           result,
			APIKey:           apiKey,
			User:             apiKey.User,
			Account:          account,
			Subscription:     subscription,
			InboundEndpoint:  c.Request.URL.Path,
			UpstreamEndpoint: "/v1/chat/completions",
			UserAgent:        c.Request.UserAgent(),
			IPAddress:        c.ClientIP(),
			MRRequestID:      service.ExtractMRRequestID(c),
			MRSessionID:      service.ExtractMRSessionID(c),
			OnUsageLog:       call.onUsageLog,
		}); recErr != nil {
			// 计费记录失败不影响已完成的响应；保留日志便于对账。
			c.Error(recErr) //nolint:errcheck // gin 收集错误供访问日志输出
		}
	}
}

type vertexUpstreamError struct {
	code    int
	message string
	reason  string
}

func (e *vertexUpstreamError) Error() string { return e.message }

func errorsAs(err error, target **vertexUpstreamError) bool {
	ue, ok := err.(*vertexUpstreamError)
	if ok {
		*target = ue
	}
	return ok
}

// forwardVertexRequest sends the translated request upstream and writes either
// a Vertex JSON response or a Vertex SSE stream. It returns usage for billing.
func (h *GatewayHandler) forwardVertexRequest(ctx context.Context, c *gin.Context, account *service.Account, chatBody []byte, model, upstreamModel string, stream bool, candidateCount int) (*service.ForwardResult, error) {
	if _, _, err := vertexUpstreamCredentials(account); err != nil {
		return nil, err
	}
	if candidateCount > 1 {
		if stream {
			return h.forwardVertexFanoutStream(ctx, c, account, chatBody, model, upstreamModel, candidateCount)
		}
		return h.forwardVertexFanoutNonStream(ctx, c, account, chatBody, model, upstreamModel, candidateCount)
	}
	if stream {
		chatBody = injectStreamUsage(chatBody)
	}

	reqCtx := ctx
	var cancel context.CancelFunc
	if !stream {
		reqCtx, cancel = context.WithTimeout(ctx, vertexUpstreamTimeout)
		defer cancel()
	}

	resp, err := h.doVertexUpstream(reqCtx, account, chatBody)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if !stream {
		raw, err := io.ReadAll(resp.Body)
		if err != nil {
			return nil, &vertexUpstreamError{code: http.StatusBadGateway, message: "Failed to read upstream response", reason: "INTERNAL"}
		}
		out, err := vertexconv.ChatResponseToGemini(raw, model)
		if err != nil {
			return nil, &vertexUpstreamError{code: http.StatusBadGateway, message: "Failed to convert upstream response", reason: "INTERNAL"}
		}
		if sigErr := validateVertexThoughtSignatureJSON(out); sigErr != nil {
			return nil, &vertexUpstreamError{code: http.StatusBadGateway, message: sigErr.Error(), reason: "UPSTREAM_ERROR"}
		}
		var up map[string]any
		_ = json.Unmarshal(raw, &up)
		result := vertexForwardResult(up, model, upstreamModel, false)
		c.Data(http.StatusOK, "application/json", out)
		return result, nil
	}

	c.Header("Content-Type", "text/event-stream")
	c.Header("Cache-Control", "no-cache")
	c.Header("Connection", "keep-alive")
	c.Header("X-Accel-Buffering", "no")
	c.Status(http.StatusOK)
	c.Writer.Flush()

	converter := vertexconv.NewStreamConverter()
	reader := bufio.NewReader(resp.Body)
	for {
		line, readErr := reader.ReadString('\n')
		if len(line) > 0 {
			trimmed := strings.TrimSpace(line)
			if strings.HasPrefix(trimmed, "data:") {
				payload := strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
				if payload != "" && payload != "[DONE]" {
					var ev map[string]any
					if json.Unmarshal([]byte(payload), &ev) == nil {
						for _, chunk := range converter.Consume(ev) {
							if sigErr := validateVertexThoughtSignatures(chunk); sigErr != nil {
								writeVertexSignatureError(c, sigErr)
								return nil, nil
							}
							writeVertexSSE(c, chunk)
						}
					}
				}
			}
		}
		if readErr != nil {
			break
		}
	}
	final := converter.Final()
	if sigErr := validateVertexThoughtSignatures(final); sigErr != nil {
		writeVertexSignatureError(c, sigErr)
		return nil, nil
	}
	writeVertexSSE(c, final)

	var up map[string]any
	if usage := converter.Usage(); usage != nil {
		up = map[string]any{"usage": usage}
	}
	return vertexForwardResult(up, model, upstreamModel, true), nil
}

// vertexUpstreamCredentials validates and returns the account's upstream
// endpoint and API key.
func vertexUpstreamCredentials(account *service.Account) (string, string, error) {
	baseURL := strings.TrimRight(strings.TrimSpace(account.GetOpenAIBaseURL()), "/")
	if baseURL == "" {
		return "", "", &vertexUpstreamError{code: http.StatusBadRequest, message: "Account has no base_url configured", reason: "FAILED_PRECONDITION"}
	}
	apiKey := strings.TrimSpace(account.GetCredential("api_key"))
	if apiKey == "" {
		return "", "", &vertexUpstreamError{code: http.StatusBadRequest, message: "Account has no api_key configured", reason: "FAILED_PRECONDITION"}
	}
	return baseURL, apiKey, nil
}

// isVercelAIGateway reports whether the account points at the Vercel AI
// Gateway. Only that upstream understands the providerOptions extension.
func isVercelAIGateway(account *service.Account) bool {
	if account == nil {
		return false
	}
	base := strings.ToLower(strings.TrimSpace(account.GetOpenAIBaseURL()))
	return strings.Contains(base, "ai-gateway.vercel.sh")
}

// restrictVercelToVertex hard-filters a Vercel AI Gateway request to the
// Vertex provider. Vercel otherwise falls back to Google AI Studio when
// Vertex returns 503; AI Studio signatures do not start with AY89 and the
// customer explicitly rejects them.
func restrictVercelToVertex(chatBody []byte) ([]byte, error) {
	var body map[string]any
	if err := json.Unmarshal(chatBody, &body); err != nil {
		return nil, err
	}
	opts, _ := body["providerOptions"].(map[string]any)
	if opts == nil {
		opts = map[string]any{}
		body["providerOptions"] = opts
	}
	gateway, _ := opts["gateway"].(map[string]any)
	if gateway == nil {
		gateway = map[string]any{}
		opts["gateway"] = gateway
	}
	gateway["only"] = []any{"vertex"}
	return json.Marshal(body)
}

// writeVertexSignatureError terminates a streaming response with a Vertex
// error event instead of forwarding an AI Studio signature to the client.
func writeVertexSignatureError(c *gin.Context, err error) {
	writeVertexSSE(c, map[string]any{"error": map[string]any{
		"code":    http.StatusBadGateway,
		"message": err.Error(),
		"status":  "UPSTREAM_ERROR",
	}})
}

// validateVertexThoughtSignatureJSON checks a converted Vertex response.
func validateVertexThoughtSignatureJSON(out []byte) error {
	var payload any
	if err := json.Unmarshal(out, &payload); err != nil {
		// The conversion already succeeded; don't turn a parse issue into a
		// response failure.
		return nil
	}
	return validateVertexThoughtSignatures(payload)
}

// validateVertexThoughtSignatures rejects any non-empty thoughtSignature
// that does not carry the Vertex prefix. Empty signatures are allowed:
// Vertex may omit them for responses that did not produce thinking.
func validateVertexThoughtSignatures(v any) error {
	switch x := v.(type) {
	case map[string]any:
		if sig, ok := x["thoughtSignature"].(string); ok && sig != "" && !strings.HasPrefix(sig, "AY89") {
			prefix := sig
			if len(prefix) > 8 {
				prefix = prefix[:8]
			}
			return fmt.Errorf("upstream returned a non-Vertex thoughtSignature (prefix %q)", prefix)
		}
		for _, child := range x {
			if err := validateVertexThoughtSignatures(child); err != nil {
				return err
			}
		}
	case []any:
		for _, child := range x {
			if err := validateVertexThoughtSignatures(child); err != nil {
				return err
			}
		}
	}
	return nil
}

// doVertexUpstream performs one OpenAI-compatible chat/completions call.
func (h *GatewayHandler) doVertexUpstream(ctx context.Context, account *service.Account, chatBody []byte) (*http.Response, error) {
	baseURL, apiKey, err := vertexUpstreamCredentials(account)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/chat/completions", bytes.NewReader(chatBody))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+apiKey)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, &vertexUpstreamError{code: http.StatusGatewayTimeout, message: "Upstream request failed: " + err.Error(), reason: "UNAVAILABLE"}
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		resp.Body.Close()
		msg, reason := upstreamVertexErrorMessage(raw, resp.StatusCode)
		return nil, &vertexUpstreamError{code: resp.StatusCode, message: msg, reason: reason}
	}
	return resp, nil
}

// vertexCandidateCount reads generationConfig.candidateCount. Gemini allows
// 1..8; the upstream Chat Completions API has no n support on the gateway, so
// counts above 1 are served by fan-out.
func vertexCandidateCount(raw []byte) (int, error) {
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		return 0, err
	}
	gc := vertexMap(body["generationConfig"])
	if v, ok := gc["candidateCount"]; ok {
		n := intOfAny(v)
		if n < 1 || n > 8 {
			return 0, fmt.Errorf("candidateCount must be between 1 and 8")
		}
		return n, nil
	}
	return 1, nil
}

func vertexMap(v any) map[string]any {
	m, _ := v.(map[string]any)
	return m
}

func vertexSlice(v any) []any {
	s, _ := v.([]any)
	return s
}

// stripCandidateCount removes n so one fan-out call generates one candidate.
func stripCandidateCount(chatBody []byte) []byte {
	var body map[string]any
	if json.Unmarshal(chatBody, &body) != nil {
		return chatBody
	}
	if _, ok := body["n"]; !ok {
		return chatBody
	}
	delete(body, "n")
	out, err := json.Marshal(body)
	if err != nil {
		return chatBody
	}
	return out
}

// forwardVertexFanoutNonStream runs candidateCount upstream calls and merges
// their choices into one Vertex response.
func (h *GatewayHandler) forwardVertexFanoutNonStream(ctx context.Context, c *gin.Context, account *service.Account, chatBody []byte, model, upstreamModel string, n int) (*service.ForwardResult, error) {
	ctx, cancel := context.WithTimeout(ctx, vertexUpstreamTimeout)
	defer cancel()
	body := stripCandidateCount(chatBody)

	ups := make([]map[string]any, n)
	errs := make([]error, n)
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			resp, err := h.doVertexUpstream(ctx, account, body)
			if err != nil {
				errs[i] = err
				return
			}
			defer resp.Body.Close()
			raw, err := io.ReadAll(resp.Body)
			if err != nil {
				errs[i] = &vertexUpstreamError{code: http.StatusBadGateway, message: "Failed to read upstream response", reason: "INTERNAL"}
				return
			}
			var up map[string]any
			if err := json.Unmarshal(raw, &up); err != nil {
				errs[i] = &vertexUpstreamError{code: http.StatusBadGateway, message: "Failed to convert upstream response", reason: "INTERNAL"}
				return
			}
			ups[i] = up
		}(i)
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}

	merged := map[string]any{}
	choices := make([]any, 0, n)
	usages := make([]map[string]any, 0, n)
	providers := make([]map[string]any, 0, n)
	for i, up := range ups {
		if i == 0 {
			merged["id"] = up["id"]
			merged["model"] = up["model"]
		}
		usages = append(usages, vertexMap(up["usage"]))
		ups_ := vertexSlice(up["choices"])
		if len(ups_) == 0 {
			continue
		}
		choice := vertexMap(ups_[0])
		choice["index"] = i
		choices = append(choices, choice)
		providers = append(providers, vertexconv.VertexUsageOrNil(vertexMap(vertexMap(choice["message"])["provider_metadata"])))
	}
	merged["choices"] = choices
	merged["usage"] = mergeFanoutClientUsage(usages)
	if len(choices) > 0 {
		if provider := mergeVertexProviderUsage(providers); provider != nil {
			msg := vertexMap(vertexMap(choices[0])["message"])
			if msg != nil {
				msg["provider_metadata"] = provider
			}
		}
	}
	raw, err := json.Marshal(merged)
	if err != nil {
		return nil, err
	}
	out, err := vertexconv.ChatResponseToGemini(raw, model)
	if err != nil {
		return nil, &vertexUpstreamError{code: http.StatusBadGateway, message: "Failed to convert upstream response", reason: "INTERNAL"}
	}
	if sigErr := validateVertexThoughtSignatureJSON(out); sigErr != nil {
		return nil, &vertexUpstreamError{code: http.StatusBadGateway, message: sigErr.Error(), reason: "UPSTREAM_ERROR"}
	}
	c.Data(http.StatusOK, "application/json", out)
	billing := map[string]any{}
	if u := sumOpenAIUsage(usages); u != nil {
		billing["usage"] = u
	}
	return vertexForwardResult(billing, model, upstreamModel, false), nil
}

// forwardVertexFanoutStream multiplexes candidateCount upstream streams into
// one Vertex SSE stream, rewriting each upstream choice.index to its candidate.
func (h *GatewayHandler) forwardVertexFanoutStream(ctx context.Context, c *gin.Context, account *service.Account, chatBody []byte, model, upstreamModel string, n int) (*service.ForwardResult, error) {
	body := injectStreamUsage(stripCandidateCount(chatBody))

	c.Header("Content-Type", "text/event-stream")
	c.Header("Cache-Control", "no-cache")
	c.Header("Connection", "keep-alive")
	c.Header("X-Accel-Buffering", "no")
	c.Status(http.StatusOK)
	c.Writer.Flush()

	converter := vertexconv.NewStreamConverter()
	usages := make([]map[string]any, n)
	providers := make([]map[string]any, n)
	errs := make([]error, n)
	var mu sync.Mutex
	var wg sync.WaitGroup

	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			resp, err := h.doVertexUpstream(ctx, account, body)
			if err != nil {
				errs[i] = err
				return
			}
			defer resp.Body.Close()
			reader := bufio.NewReader(resp.Body)
			for {
				line, readErr := reader.ReadString('\n')
				if len(line) > 0 {
					trimmed := strings.TrimSpace(line)
					if strings.HasPrefix(trimmed, "data:") {
						payload := strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
						if payload != "" && payload != "[DONE]" {
							var ev map[string]any
							if json.Unmarshal([]byte(payload), &ev) == nil {
								if u := vertexMap(ev["usage"]); u != nil {
									usages[i] = u
								}
								for _, rawChoice := range vertexSlice(ev["choices"]) {
									choice := vertexMap(rawChoice)
									choice["index"] = i
									if meta := vertexMap(vertexMap(choice["delta"])["provider_metadata"]); meta != nil {
										if provider := vertexconv.VertexUsageOrNil(meta); provider != nil {
											providers[i] = provider
										}
									}
								}
								mu.Lock()
								for _, chunk := range converter.Consume(ev) {
									writeVertexSSE(c, chunk)
								}
								mu.Unlock()
							}
						}
					}
				}
				if readErr != nil {
					break
				}
			}
		}(i)
	}
	wg.Wait()

	mu.Lock()
	if usage := mergeFanoutClientUsage(usages); usage != nil {
		converter.SetUsage(usage)
	}
	if provider := mergeVertexProviderUsage(providers); provider != nil {
		converter.SetProviderUsage(provider)
	}
	writeVertexSSE(c, converter.Final())
	c.Writer.Flush()
	mu.Unlock()

	for _, err := range errs {
		if err != nil {
			log.Printf("vertex fanout stream: %v", err)
		}
	}
	billing := map[string]any{}
	if u := sumOpenAIUsage(usages); u != nil {
		billing["usage"] = u
	}
	return vertexForwardResult(billing, model, upstreamModel, true), nil
}

// mergeFanoutClientUsage builds the client-facing usage: the prompt is
// processed once, candidate tokens are summed across fan-out calls.
func mergeFanoutClientUsage(usages []map[string]any) map[string]any {
	var first map[string]any
	candidates, reasoning, cached := 0, 0, 0
	for _, u := range usages {
		if u == nil {
			continue
		}
		if first == nil {
			first = u
			if d := vertexMap(u["prompt_tokens_details"]); d != nil {
				cached = intOfAny(d["cached_tokens"])
			}
		}
		candidates += intOfAny(u["completion_tokens"])
		if d := vertexMap(u["completion_tokens_details"]); d != nil {
			reasoning += intOfAny(d["reasoning_tokens"])
		}
	}
	if first == nil {
		return nil
	}
	prompt := intOfAny(first["prompt_tokens"])
	out := map[string]any{
		"prompt_tokens":     prompt,
		"completion_tokens": candidates,
		"total_tokens":      prompt + candidates,
	}
	if cached > 0 {
		out["prompt_tokens_details"] = map[string]any{"cached_tokens": cached}
	}
	if reasoning > 0 {
		out["completion_tokens_details"] = map[string]any{"reasoning_tokens": reasoning}
	}
	return out
}

// sumOpenAIUsage sums actual upstream usage across fan-out calls for billing.
func sumOpenAIUsage(usages []map[string]any) map[string]any {
	prompt, candidates, total, cached, reasoning := 0, 0, 0, 0, 0
	seen := false
	for _, u := range usages {
		if u == nil {
			continue
		}
		seen = true
		prompt += intOfAny(u["prompt_tokens"])
		candidates += intOfAny(u["completion_tokens"])
		total += intOfAny(u["total_tokens"])
		if d := vertexMap(u["prompt_tokens_details"]); d != nil {
			cached += intOfAny(d["cached_tokens"])
		}
		if d := vertexMap(u["completion_tokens_details"]); d != nil {
			reasoning += intOfAny(d["reasoning_tokens"])
		}
	}
	if !seen {
		return nil
	}
	if total == 0 {
		total = prompt + candidates
	}
	out := map[string]any{"prompt_tokens": prompt, "completion_tokens": candidates, "total_tokens": total}
	if cached > 0 {
		out["prompt_tokens_details"] = map[string]any{"cached_tokens": cached}
	}
	if reasoning > 0 {
		out["completion_tokens_details"] = map[string]any{"reasoning_tokens": reasoning}
	}
	return out
}

// mergeVertexProviderUsage rebuilds the native modality breakdown for a
// multi-candidate response: prompt from the first call, candidates summed per
// modality across calls.
func mergeVertexProviderUsage(metas []map[string]any) map[string]any {
	var first map[string]any
	order := make([]string, 0, 4)
	byModality := map[string]int{}
	candidates, thoughts, cached := 0, 0, 0
	for _, m := range metas {
		if m == nil {
			continue
		}
		if first == nil {
			first = m
			cached = intOfAny(m["cachedContentTokenCount"])
		}
		thoughts += intOfAny(m["thoughtsTokenCount"])
		candidates += intOfAny(m["candidatesTokenCount"])
		for _, rawDetail := range vertexSlice(m["candidatesTokensDetails"]) {
			detail := vertexMap(rawDetail)
			modality, _ := detail["modality"].(string)
			if modality == "" {
				continue
			}
			if _, ok := byModality[modality]; !ok {
				order = append(order, modality)
			}
			byModality[modality] += intOfAny(detail["tokenCount"])
		}
	}
	if first == nil {
		return nil
	}
	details := make([]any, 0, len(order))
	for _, modality := range order {
		details = append(details, map[string]any{"modality": modality, "tokenCount": byModality[modality]})
	}
	prompt := intOfAny(first["promptTokenCount"])
	usage := map[string]any{
		"promptTokenCount":        prompt,
		"candidatesTokenCount":    candidates,
		"totalTokenCount":         prompt + candidates + thoughts,
		"promptTokensDetails":     vertexSlice(first["promptTokensDetails"]),
		"candidatesTokensDetails": details,
		"cacheTokensDetails":      []any{},
	}
	if cached > 0 {
		usage["cachedContentTokenCount"] = cached
	}
	if thoughts > 0 {
		usage["thoughtsTokenCount"] = thoughts
	}
	return map[string]any{"vertex": map[string]any{"usageMetadata": usage}}
}

// vertexCall mirrors one proxied request into vertex_reporting.calls for the
// vendor's usage reconciliation.
type vertexCall struct {
	id          string
	started     time.Time
	keyID       string
	groupID     string
	alias       string
	model       string
	operation   string
	mrRequestID string
	mrSessionID string

	mu           sync.Mutex
	generationID string
	status       string
	cost         int64
	inputTokens  int64
	outputTokens int64
	written      bool
}

func newVertexCall(apiKey *service.APIKey, account *service.Account, alias, upstreamModel, operation, mrRequestID, mrSessionID string) *vertexCall {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		copy(b[:], []byte(fmt.Sprintf("%d", time.Now().UnixNano())))
	}
	keyMaterial := ""
	if apiKey != nil {
		keyMaterial = fmt.Sprintf("%d:%s", apiKey.ID, apiKey.Key)
	}
	groupID := ""
	if apiKey != nil {
		groupID = fmt.Sprint(apiKey.GroupID)
	}
	return &vertexCall{
		id:          hex.EncodeToString(b[:]),
		started:     time.Now(),
		keyID:       md5hex("key:" + keyMaterial),
		groupID:     md5hex("group:" + groupID),
		alias:       alias,
		model:       upstreamModel,
		operation:   operation,
		mrRequestID: mrRequestID,
		mrSessionID: mrSessionID,
	}
}

func md5hex(s string) string {
	sum := md5.Sum([]byte(s))
	return hex.EncodeToString(sum[:])
}

func (vc *vertexCall) succeed(result *service.ForwardResult) {
	vc.mu.Lock()
	defer vc.mu.Unlock()
	vc.status = "success"
	if result != nil {
		vc.generationID = result.ResponseID
	}
}

func (vc *vertexCall) onUsageLog(log *service.UsageLog) {
	if log == nil {
		vc.finish(false)
		return
	}
	vc.mu.Lock()
	vc.inputTokens = int64(log.InputTokens)
	vc.outputTokens = int64(log.OutputTokens)
	vc.cost = int64(math.Round(log.TotalCost * 1e9))
	if vc.status == "" {
		vc.status = "success"
	}
	vc.mu.Unlock()
	vc.finish(false)
}

func (vc *vertexCall) finish(interrupted bool) {
	vc.mu.Lock()
	if vc.written {
		vc.mu.Unlock()
		return
	}
	vc.written = true
	status := vc.status
	if status == "" {
		status = "failed"
	}
	if interrupted && status != "success" {
		status = "interrupted"
	}
	billing := "verified"
	if status != "success" {
		billing = "review"
	}
	generationID := vc.generationID
	supplierSeed := generationID
	if supplierSeed == "" {
		supplierSeed = vc.id
	}
	report := &service.CallReport{
		ID:           vc.id,
		StartedAt:    vc.started.UnixMilli(),
		FinishedAt:   time.Now().UnixMilli(),
		KeyID:        vc.keyID,
		VersionID:    md5hex("model:" + vc.model),
		SupplierID:   md5hex("supplier:" + supplierSeed),
		GroupID:      vc.groupID,
		Alias:        vc.alias,
		Model:        vc.model,
		Operation:    vc.operation,
		Status:       status,
		GenerationID: generationID,
		Billing:      billing,
		Cost:         vc.cost,
		InputTokens:  vc.inputTokens,
		OutputTokens: vc.outputTokens,
		MRRequestID:  vc.mrRequestID,
		MRSessionID:  vc.mrSessionID,
	}
	vc.mu.Unlock()
	service.ReportCall(report)
}

func writeVertexSSE(c *gin.Context, payload map[string]any) {
	raw, err := json.Marshal(payload)
	if err != nil {
		return
	}
	c.Writer.WriteString("data: " + string(raw) + "\n\n")
	c.Writer.Flush()
}

func injectStreamUsage(chatBody []byte) []byte {
	var body map[string]any
	if err := json.Unmarshal(chatBody, &body); err != nil {
		return chatBody
	}
	body["stream"] = true
	body["stream_options"] = map[string]any{"include_usage": true}
	out, err := json.Marshal(body)
	if err != nil {
		return chatBody
	}
	return out
}

func upstreamVertexErrorMessage(raw []byte, status int) (string, string) {
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err == nil {
		if e, ok := body["error"].(map[string]any); ok {
			msg, _ := e["message"].(string)
			reason, _ := e["code"].(string)
			if reason == "" {
				reason, _ = e["type"].(string)
			}
			if msg != "" {
				return msg, reason
			}
		}
	}
	msg := strings.TrimSpace(string(raw))
	if len(msg) > 500 {
		msg = msg[:500]
	}
	if msg == "" {
		msg = http.StatusText(status)
	}
	return msg, "UPSTREAM_ERROR"
}

func vertexForwardResult(up map[string]any, model, upstreamModel string, stream bool) *service.ForwardResult {
	usage := service.ClaudeUsage{}
	u := upstreamUsage(up)
	if u != nil {
		usage.InputTokens = intOfAny(u["prompt_tokens"])
		usage.OutputTokens = intOfAny(u["completion_tokens"])
		if d, ok := u["prompt_tokens_details"].(map[string]any); ok {
			usage.CacheReadInputTokens = intOfAny(d["cached_tokens"])
		}
	} else {
		// 上游既没有 OpenAI usage 也没有 provider usage：记录会变成 0，
		// 必须留下可检索的痕迹，避免静默少计费。
		log.Printf("vertex: upstream returned no usage (model=%s upstream_model=%s stream=%v)", model, upstreamModel, stream)
	}
	return &service.ForwardResult{
		Usage:         usage,
		Model:         model,
		UpstreamModel: upstreamModel,
		Stream:        stream,
	}
}

// upstreamUsage prefers the OpenAI usage object and falls back to the
// Gemini-native usageMetadata that Vercel attaches under
// provider_metadata.vertex (with thinking tokens folded back into output).
func upstreamUsage(up map[string]any) map[string]any {
	if up == nil {
		return nil
	}
	if u, ok := up["usage"].(map[string]any); ok && u != nil {
		return u
	}
	choices, _ := up["choices"].([]any)
	if len(choices) == 0 {
		return nil
	}
	choice, _ := choices[0].(map[string]any)
	msg, _ := choice["message"].(map[string]any)
	meta, _ := msg["provider_metadata"].(map[string]any)
	if meta == nil {
		return nil
	}
	return vertexconv.ProviderUsageFromVertex(vertexconv.VertexUsageOrNil(meta))
}

func intOfAny(v any) int {
	switch n := v.(type) {
	case float64:
		return int(n)
	case int:
		return n
	default:
		return 0
	}
}
