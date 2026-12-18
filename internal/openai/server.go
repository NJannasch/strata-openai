package openai

import (
	"crypto/subtle"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"net/http"
	"os"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/NJannasch/strata-openai/internal/engine"
	"github.com/NJannasch/strata-openai/internal/tekken"
)

var (
	errStopMatched  = errors.New("stop sequence matched")
	trailingCommaRe = regexp.MustCompile(`,\s*([}\]])`)
)

// ModelAlias advertises an extra model ID in /v1/models that forwards custom Strata --serve parameters.
type ModelAlias struct {
	ID     string            `json:"id"`
	Params map[string]string `json:"params,omitempty"`
}

// Config configures the OpenAI-compatible HTTP server.
type Config struct {
	ModelID         string
	DefaultParams   map[string]string // default Strata --serve key=value options on the primary ModelID
	Aliases         []ModelAlias      // additional model IDs advertised in /v1/models with per-alias params
	Dialect         string            // "auto", "nemochonk", or "qwen4"
	ReasoningEffort string
	APIKey          string
}

// Server serves OpenAI-compatible endpoints backed by Strata (--serve).
type Server struct {
	eng engine.Runner
	tok *tekken.Tokenizer
	cfg Config
	seq atomic.Uint64

	// turnCache preserves exact raw assistant tokens (including <think>...</think>
	// and exact tool_call formatting) so multi-turn agent loops achieve bit-exact
	// KV + GDN prefix reuse in Strata even when clients omit reasoning_content.
	turnMu    sync.Mutex
	turnCache map[uint64][]int
	turnOrder []uint64
}

const maxTurnCacheEntries = 128

// NewServer constructs an HTTP server handler.
func NewServer(eng engine.Runner, tok *tekken.Tokenizer, cfg Config) *Server {
	if cfg.ModelID == "" {
		cfg.ModelID = "nemochonk-nano-95b"
	}
	if cfg.ReasoningEffort == "" {
		cfg.ReasoningEffort = "low"
	}
	if cfg.Dialect == "" || cfg.Dialect == "auto" {
		if tok != nil && tok.DialectHint != "" {
			cfg.Dialect = tok.DialectHint
		} else {
			cfg.Dialect = "nemochonk"
		}
	}
	return &Server{
		eng:       eng,
		tok:       tok,
		cfg:       cfg,
		turnCache: make(map[uint64][]int),
	}
}

func turnCacheKey(prefixIDs []int, content string, toolCalls []tekken.ToolCallSpec) uint64 {
	h := fnv.New64a()
	var buf [8]byte
	for _, id := range prefixIDs {
		binary.LittleEndian.PutUint64(buf[:], uint64(id))
		_, _ = h.Write(buf[:])
	}
	_, _ = h.Write([]byte{0xff})
	_, _ = h.Write([]byte(strings.TrimSpace(content)))
	for _, tc := range toolCalls {
		_, _ = h.Write([]byte{0xfe})
		_, _ = h.Write([]byte(tc.Name))
		_, _ = h.Write([]byte{0xfd})
		// Normalize JSON arguments whitespace so key-equivalent tool calls match.
		var norm any
		if json.Unmarshal([]byte(tc.Arguments), &norm) == nil {
			if nb, err := json.Marshal(norm); err == nil {
				_, _ = h.Write(nb)
				continue
			}
		}
		_, _ = h.Write([]byte(strings.TrimSpace(tc.Arguments)))
	}
	return h.Sum64()
}

func (s *Server) lookupTurnReplay(prefixIDs []int, msg tekken.ChatMessage) ([]int, bool) {
	key := turnCacheKey(prefixIDs, msg.Content, msg.ToolCalls)
	s.turnMu.Lock()
	toks, ok := s.turnCache[key]
	s.turnMu.Unlock()
	return toks, ok
}

func (s *Server) recordTurnReplay(prefixIDs []int, content string, apiCalls []apiToolCall, rawBodyTokens []int) {
	if len(rawBodyTokens) == 0 {
		return
	}
	specs := make([]tekken.ToolCallSpec, len(apiCalls))
	for i, tc := range apiCalls {
		specs[i] = tekken.ToolCallSpec{
			ID:        tc.ID,
			Name:      tc.Function.Name,
			Arguments: tc.Function.Arguments,
		}
	}
	key := turnCacheKey(prefixIDs, content, specs)
	cp := make([]int, len(rawBodyTokens))
	copy(cp, rawBodyTokens)

	s.turnMu.Lock()
	if _, exists := s.turnCache[key]; !exists {
		if len(s.turnOrder) >= maxTurnCacheEntries {
			evict := s.turnOrder[0]
			s.turnOrder = s.turnOrder[1:]
			delete(s.turnCache, evict)
		}
		s.turnOrder = append(s.turnOrder, key)
	}
	s.turnCache[key] = cp
	s.turnMu.Unlock()
}

// Handler returns the http.Handler with CORS and optional Bearer auth.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", s.handleHealth)
	mux.HandleFunc("GET /v1/models", s.withAuth(s.handleModels))
	mux.HandleFunc("POST /v1/chat/completions", s.withAuth(s.handleChatCompletions))
	return withCORS(mux)
}

func withCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Headers", "Authorization, Content-Type")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (s *Server) withAuth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.cfg.APIKey != "" {
			got := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
			if subtle.ConstantTimeCompare([]byte(got), []byte(s.cfg.APIKey)) != 1 {
				writeOpenAIError(w, http.StatusUnauthorized, "invalid_api_key", "invalid or missing bearer token")
				return
			}
		}
		next(w, r)
	}
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	status := "ok"
	code := http.StatusOK
	if !s.eng.Ready() {
		status = "unavailable"
		code = http.StatusServiceUnavailable
	}
	resp := map[string]any{
		"status":  status,
		"model":   s.cfg.ModelID,
		"dialect": s.cfg.Dialect,
		"engine":  s.eng.Info(),
	}
	if len(s.cfg.Aliases) > 0 {
		ids := make([]string, 0, len(s.cfg.Aliases))
		for _, a := range s.cfg.Aliases {
			if a.ID != "" {
				ids = append(ids, a.ID)
			}
		}
		resp["aliases"] = ids
	}
	writeJSON(w, code, resp)
}

func (s *Server) handleModels(w http.ResponseWriter, _ *http.Request) {
	now := time.Now().Unix()
	models := []map[string]any{
		{
			"id":       s.cfg.ModelID,
			"object":   "model",
			"created":  now,
			"owned_by": "strata-openai",
		},
	}
	for _, a := range s.cfg.Aliases {
		if a.ID == "" || strings.EqualFold(a.ID, s.cfg.ModelID) {
			continue
		}
		models = append(models, map[string]any{
			"id":       a.ID,
			"object":   "model",
			"created":  now,
			"owned_by": "strata-openai",
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   models,
	})
}

type chatRequest struct {
	Model               string            `json:"model"`
	Messages            []apiMessage      `json:"messages"`
	Tools               []tekken.ToolDef  `json:"tools"`
	ToolChoice          json.RawMessage   `json:"tool_choice"`
	Stop                json.RawMessage   `json:"stop"`
	MaxTokens           int               `json:"max_tokens"`
	MaxCompletionTokens int               `json:"max_completion_tokens"`
	Temperature         *float64          `json:"temperature"`
	TopP                *float64          `json:"top_p"`
	MinP                *float64          `json:"min_p"`
	TopK                *int              `json:"top_k"`
	RepeatPenalty       *float64          `json:"repeat_penalty"`
	FrequencyPenalty    *float64          `json:"frequency_penalty"`
	PresencePenalty     *float64          `json:"presence_penalty"`
	Stream              bool              `json:"stream"`
	Seed                *uint64           `json:"seed"`
	ReasoningEffort    string            `json:"reasoning_effort"`
	EnableThinking     *bool             `json:"enable_thinking"`
	EngineParams       map[string]any    `json:"engine_params"`
	ChatTemplateKwargs *struct {
		EnableThinking *bool `json:"enable_thinking"`
	} `json:"chat_template_kwargs"`
}

type apiMessage struct {
	Role             string          `json:"role"`
	Content          json.RawMessage `json:"content"`
	ReasoningContent string          `json:"reasoning_content"`
	ToolCallID       string          `json:"tool_call_id"`
	ToolCalls        []apiToolCall   `json:"tool_calls"`
}

type apiToolCall struct {
	Index    *int            `json:"index,omitempty"`
	ID       string          `json:"id,omitempty"`
	Type     string          `json:"type,omitempty"`
	Function apiToolFunction `json:"function"`
}

type apiToolFunction struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments"`
}

// extractContentAndImages parses OpenAI string or multimodal content arrays,
// writing any data:image/...;base64,... payloads to temp files that the caller must remove.
func extractContentAndImages(raw json.RawMessage) (string, []string, []string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil, nil, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, nil, nil, nil
	}
	var parts []struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		ImageURL *struct {
			URL string `json:"url"`
		} `json:"image_url"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", nil, nil, nil
	}
	var b strings.Builder
	var imgPaths []string
	var tempPaths []string
	for _, p := range parts {
		switch p.Type {
		case "text":
			b.WriteString(p.Text)
		case "image_url":
			if p.ImageURL == nil || p.ImageURL.URL == "" {
				continue
			}
			u := strings.TrimSpace(p.ImageURL.URL)
			if strings.HasPrefix(u, "file://") {
				imgPaths = append(imgPaths, strings.TrimPrefix(u, "file://"))
				continue
			}
			if strings.HasPrefix(u, "data:image/") {
				tmpPath, err := writeDataURLToTemp(u)
				if err != nil {
					for _, tp := range tempPaths {
						_ = os.Remove(tp)
					}
					return "", nil, nil, err
				}
				imgPaths = append(imgPaths, tmpPath)
				tempPaths = append(tempPaths, tmpPath)
			}
		}
	}
	return b.String(), imgPaths, tempPaths, nil
}

func writeDataURLToTemp(dataURL string) (string, error) {
	// Format: data:image/png;base64,<payload>
	semi := strings.IndexByte(dataURL, ';')
	comma := strings.IndexByte(dataURL, ',')
	if semi < 0 || comma < semi || !strings.Contains(dataURL[semi:comma], "base64") {
		return "", errors.New("image_url data URI must be base64-encoded")
	}
	ext := strings.TrimPrefix(dataURL[:semi], "data:image/")
	switch ext {
	case "jpeg":
		ext = "jpg"
	case "png", "jpg", "webp", "gif", "bmp":
	default:
		ext = "img"
	}
	decoded, err := base64.StdEncoding.DecodeString(strings.TrimSpace(dataURL[comma+1:]))
	if err != nil {
		return "", fmt.Errorf("decode base64 image: %w", err)
	}
	f, err := os.CreateTemp("", "strata-img-*."+ext)
	if err != nil {
		return "", err
	}
	if _, err := f.Write(decoded); err != nil {
		_ = f.Close()
		_ = os.Remove(f.Name())
		return "", err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(f.Name())
		return "", err
	}
	return f.Name(), nil
}

// parseToolChoice returns (disableTools, forcedFuncName).
func parseToolChoice(raw json.RawMessage) (bool, string) {
	if len(raw) == 0 || string(raw) == "null" {
		return false, ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		if strings.EqualFold(strings.TrimSpace(s), "none") {
			return true, ""
		}
		return false, ""
	}
	var obj struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if json.Unmarshal(raw, &obj) == nil && obj.Type == "function" && obj.Function.Name != "" {
		return false, obj.Function.Name
	}
	return false, ""
}

func parseStopSequences(raw json.RawMessage) []string {
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	var single string
	if json.Unmarshal(raw, &single) == nil {
		if single != "" {
			return []string{single}
		}
		return nil
	}
	var list []string
	if json.Unmarshal(raw, &list) == nil {
		out := make([]string, 0, len(list))
		for _, s := range list {
			if s != "" {
				out = append(out, s)
			}
		}
		return out
	}
	return nil
}

func findStopMatch(s string, stops []string) int {
	earliest := -1
	for _, st := range stops {
		if idx := strings.Index(s, st); idx >= 0 && (earliest == -1 || idx < earliest) {
			earliest = idx
		}
	}
	return earliest
}

// stopStreamFilter buffers trailing partial prefixes of stop sequences across SSE token chunks
// so stop strings never leak over the stream before matching.
type stopStreamFilter struct {
	stops   []string
	pending string
}

func (f *stopStreamFilter) Feed(delta string) (emit string, matched bool) {
	if len(f.stops) == 0 || (delta == "" && f.pending == "") {
		return delta, false
	}
	buf := f.pending + delta
	if idx := findStopMatch(buf, f.stops); idx >= 0 {
		f.pending = ""
		return buf[:idx], true
	}
	hold := 0
	for _, st := range f.stops {
		maxN := len(st) - 1
		if len(buf) < maxN {
			maxN = len(buf)
		}
		for n := maxN; n > hold; n-- {
			if strings.HasSuffix(buf, st[:n]) {
				hold = n
				break
			}
		}
	}
	f.pending = buf[len(buf)-hold:]
	return buf[:len(buf)-hold], false
}

func (f *stopStreamFilter) Flush() string {
	rem := f.pending
	f.pending = ""
	return rem
}

func qwenThinkingBudget(effort string, maxTokens int) int {
	var budget int
	switch strings.ToLower(strings.TrimSpace(effort)) {
	case "low":
		// Generous anti-runaway safety ceiling: Qwen4 naturally keeps <think> brief via
		// "Reasoning effort is set to low.", while 2048 avoids cutting complex writer/translator plans mid-sentence.
		budget = 2048
	case "medium":
		budget = 3072
	case "high", "max", "xhigh":
		budget = 6144
	default:
		return 0
	}
	// Always reserve at least 25% (or 128 tokens) of maxTokens for the actual tool call / answer.
	if maxTokens >= 256 {
		capBudget := (maxTokens * 3) / 4
		if budget > capBudget {
			budget = capBudget
		}
	} else if maxTokens > 64 && budget > maxTokens-64 {
		budget = maxTokens - 64
	}
	if budget < 32 {
		return 0
	}
	return budget
}

func (s *Server) qwenThinkEndTokenID() (int, bool) {
	if id, ok := s.tok.SpecialID("</think>"); ok {
		return id, true
	}
	ids := s.tok.EncodePlain("</think>")
	if len(ids) == 1 {
		return ids[0], true
	}
	return -1, false
}

func (s *Server) qwenCloseThinkTokens() []int {
	var out []int
	out = append(out, s.tok.EncodePlain("\n")...)
	if id, ok := s.tok.SpecialID("</think>"); ok {
		out = append(out, id)
	} else {
		out = append(out, s.tok.EncodePlain("</think>")...)
	}
	out = append(out, s.tok.EncodePlain("\n\n")...)
	return out
}

type parseState int

const (
	stateContent parseState = iota
	stateThink
	stateToolName
	stateToolArgs
)

// v15Parser decodes a stream of Mistral v15 token IDs into reasoning, content, and tool calls.
type v15Parser struct {
	tok         *tekken.Tokenizer
	state       parseState
	pendingUTF8 []byte

	reasoning strings.Builder
	content   strings.Builder
	toolCalls []apiToolCall
	curName   strings.Builder
	curArgs   strings.Builder
}

func newV15Parser(tok *tekken.Tokenizer) *v15Parser {
	return &v15Parser{tok: tok, state: stateContent}
}

func (p *v15Parser) flushToolCall() {
	name := strings.TrimSpace(p.curName.String())
	if name == "" {
		return
	}
	args := strings.TrimSpace(p.curArgs.String())
	if args == "" {
		args = "{}"
	}
	idx := len(p.toolCalls)
	p.toolCalls = append(p.toolCalls, apiToolCall{
		ID:   fmt.Sprintf("call_%d", idx+1),
		Type: "function",
		Function: apiToolFunction{
			Name:      name,
			Arguments: args,
		},
	})
	p.curName.Reset()
	p.curArgs.Reset()
}

// Feed processes one token ID and returns any newly completed UTF-8 text deltas.
func (p *v15Parser) Feed(id int) (contentDelta, reasoningDelta string, done bool) {
	switch id {
	case tekken.IDEos:
		p.flushToolCall()
		return "", "", true
	case tekken.IDThink:
		p.pendingUTF8 = nil
		p.state = stateThink
		return "", "", false
	case tekken.IDThinkEnd:
		p.pendingUTF8 = nil
		p.state = stateContent
		return "", "", false
	case tekken.IDToolCalls:
		p.pendingUTF8 = nil
		p.flushToolCall()
		p.state = stateToolName
		return "", "", false
	case tekken.IDArgs:
		p.pendingUTF8 = nil
		p.state = stateToolArgs
		return "", "", false
	case tekken.IDCallID:
		// Ignore optional [CALL_ID] token in v15 output; arguments follow [ARGS].
		return "", "", false
	}

	raw := p.tok.DecodeToken(id)
	if len(raw) == 0 {
		return "", "", false
	}
	p.pendingUTF8 = append(p.pendingUTF8, raw...)
	validLen := validUTF8Prefix(p.pendingUTF8)
	if validLen == 0 {
		return "", "", false
	}
	chunk := string(p.pendingUTF8[:validLen])
	p.pendingUTF8 = append(p.pendingUTF8[:0], p.pendingUTF8[validLen:]...)

	switch p.state {
	case stateThink:
		p.reasoning.WriteString(chunk)
		return "", chunk, false
	case stateContent:
		p.content.WriteString(chunk)
		return chunk, "", false
	case stateToolName:
		p.curName.WriteString(chunk)
		return "", "", false
	case stateToolArgs:
		p.curArgs.WriteString(chunk)
		return "", "", false
	}
	return "", "", false
}

// streamParser abstracts Mistral v15 (nemochonk) and Qwen4 ChatML token stream parsing.
type streamParser interface {
	Feed(id int) (contentDelta, reasoningDelta string, done bool)
	Finish()
	Content() string
	Reasoning() string
	ToolCalls() []apiToolCall
}

func (p *v15Parser) Content() string          { return p.content.String() }
func (p *v15Parser) Reasoning() string        { return p.reasoning.String() }
func (p *v15Parser) ToolCalls() []apiToolCall { return p.toolCalls }

// qwen4Parser decodes Qwen4 ChatML token streams (<think>...</think>, <tool_call>{...}</tool_call>, <|im_end|>).
type qwen4Parser struct {
	tok         *tekken.Tokenizer
	eosIDs      map[int]bool
	paramTypes  map[string]map[string]string // toolName -> paramName -> JSON Schema type ("string", "integer", etc.)
	pendingUTF8 []byte
	tagBuf      string
	inThink     bool
	inToolCall  bool

	reasoning strings.Builder
	content   strings.Builder
	curTool   strings.Builder
	toolCalls []apiToolCall
}

func buildToolParamTypes(tools []tekken.ToolDef) map[string]map[string]string {
	if len(tools) == 0 {
		return nil
	}
	out := make(map[string]map[string]string, len(tools))
	for _, td := range tools {
		if td.Function.Name == "" || len(td.Function.Parameters) == 0 {
			continue
		}
		var schema struct {
			Properties map[string]struct {
				Type json.RawMessage `json:"type"`
			} `json:"properties"`
		}
		if json.Unmarshal(td.Function.Parameters, &schema) != nil || len(schema.Properties) == 0 {
			continue
		}
		pm := make(map[string]string, len(schema.Properties))
		for k, prop := range schema.Properties {
			var tStr string
			if json.Unmarshal(prop.Type, &tStr) == nil && tStr != "" {
				pm[k] = tStr
			}
		}
		out[td.Function.Name] = pm
	}
	return out
}

func newQwen4Parser(tok *tekken.Tokenizer, engineEOS int, tools ...[]tekken.ToolDef) *qwen4Parser {
	eos := map[int]bool{engineEOS: true}
	for _, label := range []string{"<|im_end|>", "<|endoftext|>"} {
		if id, ok := tok.SpecialID(label); ok {
			eos[id] = true
		}
	}
	var pt map[string]map[string]string
	if len(tools) > 0 {
		pt = buildToolParamTypes(tools[0])
	}
	return &qwen4Parser{tok: tok, eosIDs: eos, paramTypes: pt}
}

func (p *qwen4Parser) Content() string          { return p.content.String() }
func (p *qwen4Parser) Reasoning() string        { return p.reasoning.String() }
func (p *qwen4Parser) ToolCalls() []apiToolCall { return p.toolCalls }

func repairToolJSON(raw string) string {
	s := strings.TrimSpace(raw)
	if strings.HasPrefix(s, "```") {
		if nl := strings.IndexByte(s, '\n'); nl >= 0 {
			s = s[nl+1:]
		}
		s = strings.TrimSuffix(strings.TrimSpace(s), "```")
		s = strings.TrimSpace(s)
	}
	s = trailingCommaRe.ReplaceAllString(s, "$1")
	return s
}

func (p *qwen4Parser) parseToolJSON(raw string) {
	raw = repairToolJSON(raw)
	if raw == "" {
		return
	}
	// Primary: JSON format {"name": "...", "arguments": {...}}
	var call struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal([]byte(raw), &call); err == nil && call.Name != "" {
		args := "{}"
		if len(call.Arguments) > 0 {
			var s string
			if err := json.Unmarshal(call.Arguments, &s); err == nil {
				args = s
			} else {
				args = string(call.Arguments)
			}
		}
		idx := len(p.toolCalls)
		p.toolCalls = append(p.toolCalls, apiToolCall{
			ID:   fmt.Sprintf("call_%d", idx+1),
			Type: "function",
			Function: apiToolFunction{
				Name:      call.Name,
				Arguments: args,
			},
		})
		return
	}
	// Fallback: Qwen3.5/Qwen4 XML format <function=name><parameter=k>v</parameter></function>
	if name, args, ok := parseQwenXMLToolCall(raw, p.paramTypes); ok {
		idx := len(p.toolCalls)
		p.toolCalls = append(p.toolCalls, apiToolCall{
			ID:   fmt.Sprintf("call_%d", idx+1),
			Type: "function",
			Function: apiToolFunction{
				Name:      name,
				Arguments: args,
			},
		})
	}
}

// parseQwenXMLToolCall parses Qwen3.5/Qwen4 native XML tool call syntax:
// <function=tool_name>\n<parameter=arg1>value1</parameter>\n</function>
// It respects declared JSON Schema parameter types (e.g. keeping "string" values as strings
// even when the string content itself is a JSON document written via write_file).
func parseQwenXMLToolCall(raw string, paramTypes map[string]map[string]string) (string, string, bool) {
	const fnPrefix = "<function="
	fnStart := strings.Index(raw, fnPrefix)
	if fnStart < 0 {
		return "", "", false
	}
	rest := raw[fnStart+len(fnPrefix):]
	fnEnd := strings.IndexByte(rest, '>')
	if fnEnd <= 0 {
		return "", "", false
	}
	name := strings.TrimSpace(rest[:fnEnd])
	if name == "" {
		return "", "", false
	}
	body := rest[fnEnd+1:]
	if closeFn := strings.LastIndex(body, "</function>"); closeFn >= 0 {
		body = body[:closeFn]
	}

	var fnSchema map[string]string
	if paramTypes != nil {
		fnSchema = paramTypes[name]
	}

	params := make(map[string]any)
	const pPrefix = "<parameter="
	const pClose = "</parameter>"
	for {
		ps := strings.Index(body, pPrefix)
		if ps < 0 {
			break
		}
		body = body[ps+len(pPrefix):]
		pe := strings.IndexByte(body, '>')
		if pe <= 0 {
			break
		}
		key := strings.TrimSpace(body[:pe])
		body = body[pe+1:]
		pc := strings.Index(body, pClose)
		if pc < 0 {
			break
		}
		rawVal := body[:pc]
		body = body[pc+len(pClose):]

		wantType := ""
		if fnSchema != nil {
			wantType = fnSchema[key]
		}
		if wantType == "string" {
			valStr := strings.TrimPrefix(rawVal, "\n")
			valStr = strings.TrimSuffix(valStr, "\n")
			params[key] = valStr
			continue
		}

		valStr := strings.TrimSpace(rawVal)
		// Preserve native JSON values (numbers, booleans, arrays, objects) when valid and not typed as string.
		var parsed any
		if json.Unmarshal([]byte(valStr), &parsed) == nil && (valStr == "true" || valStr == "false" || valStr == "null" || (len(valStr) > 0 && (valStr[0] == '{' || valStr[0] == '[' || (valStr[0] >= '0' && valStr[0] <= '9') || valStr[0] == '-'))) {
			params[key] = parsed
		} else {
			params[key] = valStr
		}
	}
	b, err := json.Marshal(params)
	if err != nil {
		return name, "{}", true
	}
	return name, string(b), true
}

func (p *qwen4Parser) Feed(id int) (contentDelta, reasoningDelta string, done bool) {
	if p.eosIDs[id] {
		p.Finish()
		return "", "", true
	}
	// Handle special token forms of <think> / </think> / <tool_call> / </tool_call> if present.
	if sp, ok := p.tok.SpecialText[id]; ok {
		switch sp {
		case "<think>":
			p.inThink = true
			return "", "", false
		case "</think>":
			p.inThink = false
			return "", "", false
		case "<tool_call>":
			p.inToolCall = true
			p.curTool.Reset()
			return "", "", false
		case "</tool_call>":
			p.inToolCall = false
			p.parseToolJSON(p.curTool.String())
			p.curTool.Reset()
			return "", "", false
		}
		return "", "", false
	}

	raw := p.tok.DecodeToken(id)
	if len(raw) == 0 {
		return "", "", false
	}
	p.pendingUTF8 = append(p.pendingUTF8, raw...)
	validLen := validUTF8Prefix(p.pendingUTF8)
	if validLen == 0 {
		return "", "", false
	}
	p.tagBuf += string(p.pendingUTF8[:validLen])
	p.pendingUTF8 = append(p.pendingUTF8[:0], p.pendingUTF8[validLen:]...)

	var cOut, rOut strings.Builder
	for len(p.tagBuf) > 0 {
		if strings.HasPrefix(p.tagBuf, "<think>") {
			p.inThink = true
			p.tagBuf = p.tagBuf[len("<think>"):]
			continue
		}
		if strings.HasPrefix(p.tagBuf, "</think>") {
			p.inThink = false
			p.tagBuf = p.tagBuf[len("</think>"):]
			continue
		}
		if strings.HasPrefix(p.tagBuf, "<tool_call>") {
			p.inToolCall = true
			p.curTool.Reset()
			p.tagBuf = p.tagBuf[len("<tool_call>"):]
			continue
		}
		if strings.HasPrefix(p.tagBuf, "</tool_call>") {
			p.inToolCall = false
			p.parseToolJSON(p.curTool.String())
			p.curTool.Reset()
			p.tagBuf = p.tagBuf[len("</tool_call>"):]
			continue
		}

		// Find next '<' that could start a tag.
		lt := strings.IndexByte(p.tagBuf, '<')
		if lt == -1 {
			p.emit(p.tagBuf, &cOut, &rOut)
			p.tagBuf = ""
			break
		}
		if lt > 0 {
			p.emit(p.tagBuf[:lt], &cOut, &rOut)
			p.tagBuf = p.tagBuf[lt:]
			continue
		}
		// Starts with '<': check if it's a prefix of any known tag; if so, wait for more tokens.
		if isTagPrefix(p.tagBuf) {
			break
		}
		// Not a tag; emit '<' and continue.
		p.emit("<", &cOut, &rOut)
		p.tagBuf = p.tagBuf[1:]
	}
	return cOut.String(), rOut.String(), false
}

func (p *qwen4Parser) emit(s string, cOut, rOut *strings.Builder) {
	if p.inToolCall {
		p.curTool.WriteString(s)
	} else if p.inThink {
		p.reasoning.WriteString(s)
		rOut.WriteString(s)
	} else {
		p.content.WriteString(s)
		cOut.WriteString(s)
	}
}

func (p *qwen4Parser) Finish() {
	if p.tagBuf != "" {
		if p.inToolCall {
			p.curTool.WriteString(p.tagBuf)
		} else if p.inThink {
			p.reasoning.WriteString(p.tagBuf)
		} else {
			p.content.WriteString(p.tagBuf)
		}
		p.tagBuf = ""
	}
	if p.curTool.Len() > 0 {
		p.parseToolJSON(p.curTool.String())
		p.curTool.Reset()
	}
}

func isTagPrefix(s string) bool {
	for _, tag := range []string{"<think>", "</think>", "<tool_call>", "</tool_call>"} {
		if len(s) < len(tag) && strings.HasPrefix(tag, s) {
			return true
		}
	}
	return false
}

func (p *v15Parser) Finish() {
	p.flushToolCall()
}

func validUTF8Prefix(b []byte) int {
	n := len(b)
	for n > 0 {
		if utf8.Valid(b[:n]) {
			return n
		}
		// Only trim up to 3 trailing incomplete UTF-8 lead/continuation bytes.
		if len(b)-n >= 3 {
			return len(b)
		}
		n--
	}
	return 0
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	var req chatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid JSON body: "+err.Error())
		return
	}
	if len(req.Messages) == 0 {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "messages must not be empty")
		return
	}

	msgs := make([]tekken.ChatMessage, 0, len(req.Messages))
	var allImages []string
	var tempImages []string
	defer func() {
		for _, tp := range tempImages {
			_ = os.Remove(tp)
		}
	}()
	for _, m := range req.Messages {
		text, imgs, tmps, err := extractContentAndImages(m.Content)
		if err != nil {
			writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid image_url: "+err.Error())
			return
		}
		allImages = append(allImages, imgs...)
		tempImages = append(tempImages, tmps...)
		cm := tekken.ChatMessage{
			Role:             m.Role,
			Content:          text,
			ReasoningContent: m.ReasoningContent,
			ToolCallID:       m.ToolCallID,
			ImageCount:       len(imgs),
		}
		for _, tc := range m.ToolCalls {
			cm.ToolCalls = append(cm.ToolCalls, tekken.ToolCallSpec{
				ID:        tc.ID,
				Name:      tc.Function.Name,
				Arguments: tc.Function.Arguments,
			})
		}
		msgs = append(msgs, cm)
	}

	disableTools, forcedTool := parseToolChoice(req.ToolChoice)
	tools := req.Tools
	if disableTools {
		tools = nil
		forcedTool = ""
	}
	stopSeqs := parseStopSequences(req.Stop)

	effort := req.ReasoningEffort
	if effort == "" {
		effort = s.cfg.ReasoningEffort
	}
	enableThinking := true
	if strings.EqualFold(effort, "none") || strings.EqualFold(effort, "off") {
		enableThinking = false
	}
	if req.EnableThinking != nil {
		enableThinking = *req.EnableThinking
	}
	if req.ChatTemplateKwargs != nil && req.ChatTemplateKwargs.EnableThinking != nil {
		enableThinking = *req.ChatTemplateKwargs.EnableThinking
	}

	var promptIDs []int
	var sysPrefixLen int
	var parser streamParser
	var qwenPrefixBeforeBody []int
	var qwenBodyPrefix []int
	if s.cfg.Dialect == "qwen4" {
		promptIDs, sysPrefixLen = s.tok.FormatChatQwen4(msgs, tools, enableThinking, effort, forcedTool, s.lookupTurnReplay)
		qp := newQwen4Parser(s.tok, s.eng.Info().EOSID, tools)
		if forcedTool != "" {
			// Prefill-forced `<think></think><tool_call>\n<function=<forcedTool>>\n`
			qp.inToolCall = true
			qp.curTool.WriteString("<function=" + forcedTool + ">\n")
		} else if enableThinking {
			// Qwen4 generation prompt ends with `<think>` (248068), so decoding begins inside <think>.
			qp.inThink = true
		}
		parser = qp
		if forcedTool == "" {
			var openToks []int
			if tid, ok := s.tok.SpecialID("<think>"); ok {
				openToks = append(openToks, tid)
			} else {
				openToks = append(openToks, s.tok.EncodePlain("<think>")...)
			}
			if !enableThinking {
				if eid, ok := s.tok.SpecialID("</think>"); ok {
					openToks = append(openToks, eid)
				} else {
					openToks = append(openToks, s.tok.EncodePlain("</think>")...)
				}
			}
			if len(promptIDs) >= len(openToks) {
				qwenPrefixBeforeBody = promptIDs[:len(promptIDs)-len(openToks)]
				qwenBodyPrefix = openToks
			}
		}
	} else {
		promptIDs = s.tok.FormatChatV15(msgs, tools, effort)
		parser = newV15Parser(s.tok)
	}

	// Context-overflow guard: return clean 400 context_length_exceeded so agents trigger compaction.
	if maxCtx := s.eng.Info().MaxCtx; maxCtx > 0 && len(promptIDs) >= maxCtx {
		writeOpenAIError(w, http.StatusBadRequest, "context_length_exceeded",
			fmt.Sprintf("prompt has %d tokens, which exceeds engine max_context of %d", len(promptIDs), maxCtx))
		return
	}

	maxTokens := req.MaxTokens
	if req.MaxCompletionTokens > 0 {
		maxTokens = req.MaxCompletionTokens
	}
	if maxTokens <= 0 {
		maxTokens = 16384
	}
	if maxCtx := s.eng.Info().MaxCtx; maxCtx > 0 && len(promptIDs)+maxTokens >= maxCtx {
		maxTokens = maxCtx - len(promptIDs) - 1
	}
	// Note: temperature=0.0 enables strata-nemochonk's Adaptive MTP path!
	temp := 0.0
	if req.Temperature != nil {
		temp = *req.Temperature
	}
	topP := 1.0
	if req.TopP != nil {
		topP = *req.TopP
	}
	minP := 0.005
	if req.MinP != nil {
		minP = *req.MinP
	}
	topK := 0
	if req.TopK != nil {
		topK = *req.TopK
	}
	var seed uint64 = 42
	if req.Seed != nil {
		seed = *req.Seed
	}
	repeatPen := 1.0
	if req.RepeatPenalty != nil {
		repeatPen = *req.RepeatPenalty
	}
	freqPen := 0.0
	if req.FrequencyPenalty != nil {
		freqPen = *req.FrequencyPenalty
	}
	presPen := 0.0
	if req.PresencePenalty != nil {
		presPen = *req.PresencePenalty
	}

	modelName := s.cfg.ModelID
	if req.Model != "" {
		modelName = req.Model
	}
	reqID := fmt.Sprintf("chatcmpl-strata-%d", s.seq.Add(1))
	created := time.Now().Unix()

	holdTokens := 0
	holdTokenID := -1
	engInfo := s.eng.Info()
	if s.cfg.Dialect == "qwen4" && enableThinking && forcedTool == "" && engInfo.SupportsHold {
		if tid, ok := s.qwenThinkEndTokenID(); ok {
			if b := qwenThinkingBudget(effort, maxTokens); b > 0 {
				holdTokens = b
				holdTokenID = tid
			}
		}
	}

	var extraParams map[string]string
	if len(s.cfg.DefaultParams) > 0 || len(s.cfg.Aliases) > 0 || len(req.EngineParams) > 0 {
		merged := make(map[string]string, len(s.cfg.DefaultParams)+len(req.EngineParams))
		for k, v := range s.cfg.DefaultParams {
			merged[k] = v
		}
		for _, a := range s.cfg.Aliases {
			if strings.EqualFold(strings.TrimSpace(req.Model), a.ID) {
				for k, v := range a.Params {
					merged[k] = v
				}
				break
			}
		}
		for k, rawVal := range req.EngineParams {
			var sv string
			switch v := rawVal.(type) {
			case string:
				sv = strings.TrimSpace(v)
			case bool:
				if v {
					sv = "1"
				} else {
					sv = "0"
				}
			case float64:
				sv = strings.TrimRight(strings.TrimRight(fmt.Sprintf("%f", v), "0"), ".")
			default:
				writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("engine_params[%q] must be string, number, or bool", k))
				return
			}
			if err := engine.ValidateParam(k, sv); err != nil {
				writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
				return
			}
			merged[k] = sv
		}
		if len(merged) > 0 {
			extraParams = merged
		}
	}

	params := engine.GenParams{
		PromptIDs:       promptIDs,
		Images:          allImages,
		PinTokens:       sysPrefixLen,
		HoldTokens:      holdTokens,
		HoldTokenID:     holdTokenID,
		ExtraParams:     extraParams,
		MaxTokens:       maxTokens,
		Temperature:     temp,
		TopP:            topP,
		MinP:            minP,
		TopK:            topK,
		Seed:            seed,
		RepeatPenalty:   repeatPen,
		FreqPenalty:     freqPen,
		PresencePenalty: presPen,
	}

	runGenerate := func(onTok func(int) error, rawGen *[]int) (engine.GenStats, error) {
		st, err := s.eng.Generate(r.Context(), params, onTok)
		if err != nil || st.FinishReason != "hold" {
			return st, err
		}
		// Thinking budget reached without emitting </think>: close <think> cleanly and continue decoding!
		for _, cid := range s.qwenCloseThinkTokens() {
			if cerr := onTok(cid); cerr != nil {
				return st, cerr
			}
		}
		contPrompt := make([]int, 0, len(params.PromptIDs)+len(*rawGen))
		contPrompt = append(contPrompt, params.PromptIDs...)
		contPrompt = append(contPrompt, (*rawGen)...)
		rem := maxTokens - st.GenTokens
		if rem < 128 {
			rem = 128
		}
		if engInfo.MaxCtx > 0 && len(contPrompt)+rem >= engInfo.MaxCtx {
			rem = engInfo.MaxCtx - len(contPrompt) - 1
		}
		if rem <= 0 {
			return st, nil
		}
		contParams := params
		contParams.PromptIDs = contPrompt
		contParams.Images = nil
		contParams.HoldTokens = 0
		contParams.MaxTokens = rem
		st2, err2 := s.eng.Generate(r.Context(), contParams, onTok)
		st.GenTokens += st2.GenTokens
		st.GenMs += st2.GenMs
		st.FinishReason = st2.FinishReason
		return st, err2
	}

	if !req.Stream {
		var rawGen []int
		stopHit := false
		stats, err := runGenerate(func(id int) error {
			_, _, done := parser.Feed(id)
			if !done {
				rawGen = append(rawGen, id)
			}
			if len(stopSeqs) > 0 && findStopMatch(parser.Content(), stopSeqs) >= 0 {
				stopHit = true
				return errStopMatched
			}
			return nil
		}, &rawGen)
		if err != nil && !errors.Is(err, errStopMatched) {
			writeOpenAIError(w, http.StatusInternalServerError, "engine_error", err.Error())
			return
		}
		parser.Finish()

		content := parser.Content()
		if len(stopSeqs) > 0 {
			if idx := findStopMatch(content, stopSeqs); idx >= 0 {
				content = content[:idx]
				stopHit = true
			}
		}

		toolCalls := parser.ToolCalls()
		if !stopHit && s.cfg.Dialect == "qwen4" && len(qwenPrefixBeforeBody) > 0 && len(rawGen) > 0 {
			body := make([]int, 0, len(qwenBodyPrefix)+len(rawGen))
			body = append(body, qwenBodyPrefix...)
			body = append(body, rawGen...)
			s.recordTurnReplay(qwenPrefixBeforeBody, content, toolCalls, body)
		}
		finishReason := "stop"
		if len(toolCalls) > 0 {
			finishReason = "tool_calls"
		} else if !stopHit && stats.GenTokens >= maxTokens {
			finishReason = "length"
		}

		msgObj := map[string]any{
			"role":    "assistant",
			"content": nilIfEmpty(content, len(toolCalls) > 0),
		}
		if rc := parser.Reasoning(); rc != "" {
			msgObj["reasoning_content"] = rc
		}
		if len(toolCalls) > 0 {
			msgObj["tool_calls"] = toolCalls
		}

		writeJSON(w, http.StatusOK, map[string]any{
			"id":      reqID,
			"object":  "chat.completion",
			"created": created,
			"model":   modelName,
			"choices": []map[string]any{
				{
					"index":         0,
					"message":       msgObj,
					"finish_reason": finishReason,
				},
			},
			"usage":   buildUsage(stats),
			"timings": buildTimings(stats),
		})
		return
	}

	// Streaming SSE response.
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeOpenAIError(w, http.StatusInternalServerError, "streaming_unsupported", "response writer does not support flushing")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	sendChunk := func(delta map[string]any, finishReason any, extra map[string]any) {
		payload := map[string]any{
			"id":      reqID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   modelName,
			"choices": []map[string]any{
				{
					"index":         0,
					"delta":         delta,
					"finish_reason": finishReason,
				},
			},
		}
		for k, v := range extra {
			payload[k] = v
		}
		b, _ := json.Marshal(payload)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
		flusher.Flush()
	}

	sendChunk(map[string]any{"role": "assistant"}, nil, nil)

	var rawGen []int
	stopHit := false
	stopFilter := stopStreamFilter{stops: stopSeqs}
	stats, err := runGenerate(func(id int) error {
		cDelta, rDelta, done := parser.Feed(id)
		if !done {
			rawGen = append(rawGen, id)
		}
		if rDelta != "" {
			sendChunk(map[string]any{"reasoning_content": rDelta}, nil, nil)
		}
		if cDelta != "" {
			safe, matched := stopFilter.Feed(cDelta)
			if safe != "" {
				sendChunk(map[string]any{"content": safe}, nil, nil)
			}
			if matched {
				stopHit = true
				return errStopMatched
			}
		}
		return nil
	}, &rawGen)
	if err != nil && !errors.Is(err, errStopMatched) {
		b, _ := json.Marshal(map[string]any{"error": map[string]any{"message": err.Error()}})
		_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
		flusher.Flush()
		return
	}
	if !stopHit {
		if rem := stopFilter.Flush(); rem != "" {
			sendChunk(map[string]any{"content": rem}, nil, nil)
		}
	}
	parser.Finish()

	content := parser.Content()
	if stopHit && len(stopSeqs) > 0 {
		if idx := findStopMatch(content, stopSeqs); idx >= 0 {
			content = content[:idx]
		}
	}

	toolCalls := parser.ToolCalls()
	if !stopHit && s.cfg.Dialect == "qwen4" && len(qwenPrefixBeforeBody) > 0 && len(rawGen) > 0 {
		body := make([]int, 0, len(qwenBodyPrefix)+len(rawGen))
		body = append(body, qwenBodyPrefix...)
		body = append(body, rawGen...)
		s.recordTurnReplay(qwenPrefixBeforeBody, content, toolCalls, body)
	}
	finishReason := "stop"
	if len(toolCalls) > 0 {
		finishReason = "tool_calls"
		streamCalls := make([]apiToolCall, len(toolCalls))
		for i, tc := range toolCalls {
			idx := i
			tc.Index = &idx
			streamCalls[i] = tc
		}
		sendChunk(map[string]any{"tool_calls": streamCalls}, nil, nil)
	} else if !stopHit && stats.GenTokens >= maxTokens {
		finishReason = "length"
	}

	sendChunk(map[string]any{}, finishReason, map[string]any{
		"usage":   buildUsage(stats),
		"timings": buildTimings(stats),
	})
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	flusher.Flush()
}

func nilIfEmpty(s string, hasToolCalls bool) any {
	if s == "" && hasToolCalls {
		return nil
	}
	return s
}

func buildUsage(st engine.GenStats) map[string]any {
	u := map[string]any{
		"prompt_tokens":     st.PromptTokens,
		"completion_tokens": st.GenTokens,
		"total_tokens":      st.PromptTokens + st.GenTokens,
	}
	if st.CachedTokens > 0 {
		u["prompt_tokens_details"] = map[string]any{
			"cached_tokens": st.CachedTokens,
		}
	}
	return u
}

func buildTimings(st engine.GenStats) map[string]any {
	ppTps := 0.0
	if st.PromptMs > 0 {
		evaluated := st.PromptTokens - st.CachedTokens
		if evaluated < 0 {
			evaluated = st.PromptTokens
		}
		ppTps = float64(evaluated) / (st.PromptMs / 1000.0)
	}
	tgTps := 0.0
	if st.GenMs > 0 {
		tgTps = float64(st.GenTokens) / (st.GenMs / 1000.0)
	}
	return map[string]any{
		"prompt_n":             st.PromptTokens,
		"cache_n":              st.CachedTokens,
		"prompt_ms":            st.PromptMs,
		"prompt_per_second":    ppTps,
		"predicted_n":          st.GenTokens,
		"predicted_ms":         st.GenMs,
		"predicted_per_second": tgTps,
		"slot":                 st.Slot,
		"solo_fast":            st.UsedSoloFast,
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeOpenAIError(w http.ResponseWriter, status int, code, msg string) {
	writeJSON(w, status, map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    code,
			"code":    code,
		},
	})
}
