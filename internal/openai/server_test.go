package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/NJannasch/strata-openai/internal/engine"
	"github.com/NJannasch/strata-openai/internal/tekken"
)

type fakeRunner struct {
	tokens       []int
	secondTokens []int
	finishReason string
	supportsHold bool
	cached       int
	calls        int
	last         engine.GenParams
	seenExtras   []map[string]string
}

func (f *fakeRunner) Info() engine.Info {
	return engine.Info{
		MaxCtx:       8704,
		EOSID:        tekken.IDEos,
		SupportsHold: f.supportsHold,
		Fields:       map[string]string{"engine": "mock"},
	}
}

func (f *fakeRunner) Ready() bool { return true }

func (f *fakeRunner) Generate(_ context.Context, params engine.GenParams, onToken func(int) error) (engine.GenStats, error) {
	f.calls++
	f.last = params
	cp := make(map[string]string, len(params.ExtraParams))
	for k, v := range params.ExtraParams {
		cp[k] = v
	}
	f.seenExtras = append(f.seenExtras, cp)
	toks := f.tokens
	reason := f.finishReason
	if f.calls > 1 && len(f.secondTokens) > 0 {
		toks = f.secondTokens
		reason = "stop"
	}
	for _, id := range toks {
		if err := onToken(id); err != nil {
			return engine.GenStats{
				PromptTokens: len(params.PromptIDs),
				GenTokens:    len(toks),
			}, err
		}
	}
	return engine.GenStats{
		PromptTokens: len(params.PromptIDs),
		CachedTokens: f.cached,
		PromptMs:     100,
		GenTokens:    len(toks),
		GenMs:        50,
		FinishReason: reason,
	}, nil
}

func makeTestTokenizer() *tekken.Tokenizer {
	tok := &tekken.Tokenizer{
		NumSpecial:  1000,
		VocabBytes:  make([][]byte, 1256),
		BytesToRank: make(map[string]int, 256),
		SpecialText: map[int]string{},
	}
	for b := 0; b < 256; b++ {
		tok.VocabBytes[1000+b] = []byte{byte(b)}
		tok.BytesToRank[string([]byte{byte(b)})] = b
	}
	return tok
}

func TestChatCompletionsReasoningAndToolCalls(t *testing.T) {
	tok := makeTestTokenizer()
	var out []int
	out = append(out, tekken.IDThink)
	out = append(out, tok.EncodePlain("need host status")...)
	out = append(out, tekken.IDThinkEnd)
	out = append(out, tekken.IDToolCalls)
	out = append(out, tok.EncodePlain("get_vm_status")...)
	out = append(out, tekken.IDArgs)
	out = append(out, tok.EncodePlain(`{"vmid":105}`)...)
	out = append(out, tekken.IDEos)

	fr := &fakeRunner{tokens: out}
	srv := NewServer(fr, tok, Config{ModelID: "nemochonk-nano-95b"})

	body := `{
		"model": "nemochonk-nano-95b",
		"messages": [{"role":"user","content":"Check VM 105"}],
		"tools": [{"type":"function","function":{"name":"get_vm_status","description":"Get status","parameters":{"type":"object"}}}]
	}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}

	var resp struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				ReasoningContent string        `json:"reasoning_content"`
				ToolCalls        []apiToolCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(resp.Choices) != 1 {
		t.Fatalf("expected 1 choice, got %d", len(resp.Choices))
	}
	c := resp.Choices[0]
	if c.FinishReason != "tool_calls" {
		t.Fatalf("expected finish_reason=tool_calls, got %q", c.FinishReason)
	}
	if c.Message.ReasoningContent != "need host status" {
		t.Fatalf("unexpected reasoning_content: %q", c.Message.ReasoningContent)
	}
	if len(c.Message.ToolCalls) != 1 || c.Message.ToolCalls[0].Function.Name != "get_vm_status" || c.Message.ToolCalls[0].Function.Arguments != `{"vmid":105}` {
		t.Fatalf("unexpected tool_calls: %+v", c.Message.ToolCalls)
	}
}

func TestChatCompletionsStreamingSSE(t *testing.T) {
	tok := makeTestTokenizer()
	var out []int
	out = append(out, tekken.IDThink)
	out = append(out, tok.EncodePlain("ok")...)
	out = append(out, tekken.IDThinkEnd)
	out = append(out, tok.EncodePlain("Hello!")...)
	out = append(out, tekken.IDEos)

	fr := &fakeRunner{tokens: out}
	srv := NewServer(fr, tok, Config{ModelID: "nemochonk-nano-95b"})

	body := `{"messages":[{"role":"user","content":"Hi"}],"stream":true}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body))
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d", rec.Code)
	}
	s := rec.Body.String()
	if !strings.Contains(s, `"reasoning_content":"o"`) || !strings.Contains(s, `"content":"H"`) || !strings.Contains(s, "data: [DONE]") {
		t.Fatalf("unexpected SSE stream:\n%s", s)
	}
}

func TestQwen4DialectThinkAndToolCalls(t *testing.T) {
	tok := makeTestTokenizer()
	tok.DialectHint = "qwen4"
	tok.SpecialText[151644] = "<|im_start|>"
	tok.SpecialText[151645] = "<|im_end|>"
	tok.SpecialByText = map[string]int{"<|im_start|>": 151644, "<|im_end|>": 151645}

	var out []int
	out = append(out, tok.EncodePlain("<think>check host</think><tool_call>\n{\"name\":\"get_vm_status\",\"arguments\":{\"vmid\":100}}\n</tool_call>")...)
	out = append(out, 151645)

	fr := &fakeRunner{tokens: out}
	srv := NewServer(fr, tok, Config{ModelID: "qwen4-35b-a3b", Dialect: "auto"})

	body := `{
		"model": "qwen4-35b-a3b",
		"messages": [{"role":"user","content":"Check VM 100"}],
		"tools": [{"type":"function","function":{"name":"get_vm_status","description":"Get status","parameters":{"type":"object"}}}]
	}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				ReasoningContent string        `json:"reasoning_content"`
				ToolCalls        []apiToolCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	c := resp.Choices[0]
	if c.FinishReason != "tool_calls" {
		t.Fatalf("expected finish_reason=tool_calls, got %q", c.FinishReason)
	}
	if c.Message.ReasoningContent != "check host" {
		t.Fatalf("unexpected reasoning_content: %q", c.Message.ReasoningContent)
	}
	if len(c.Message.ToolCalls) != 1 || c.Message.ToolCalls[0].Function.Name != "get_vm_status" || c.Message.ToolCalls[0].Function.Arguments != `{"vmid":100}` {
		t.Fatalf("unexpected tool_calls: %+v", c.Message.ToolCalls)
	}
}

func TestQwen4XMLToolCallsAndDisableThinking(t *testing.T) {
	tok := makeTestTokenizer()
	tok.DialectHint = "qwen4"
	tok.SpecialText[151644] = "<|im_start|>"
	tok.SpecialText[151645] = "<|im_end|>"
	tok.SpecialByText = map[string]int{"<|im_start|>": 151644, "<|im_end|>": 151645}

	var out []int
	out = append(out, tok.EncodePlain("<tool_call>\n<function=read_file>\n<parameter=path>/etc/hosts</parameter>\n<parameter=limit>20</parameter>\n</function>\n</tool_call>")...)
	out = append(out, 151645)

	fr := &fakeRunner{tokens: out, cached: 42}
	srv := NewServer(fr, tok, Config{ModelID: "qwen4-35b-a3b", Dialect: "qwen4"})

	body := `{
		"model": "qwen4-35b-a3b",
		"messages": [{"role":"user","content":"Read hosts"}],
		"chat_template_kwargs": {"enable_thinking": false},
		"repeat_penalty": 1.05
	}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}
	// Verify empty <think></think> was appended to prompt when enable_thinking=false.
	var decoded strings.Builder
	for _, id := range fr.last.PromptIDs {
		if id >= 1000 && id < 1256 {
			decoded.WriteByte(byte(id - 1000))
		}
	}
	if !strings.HasSuffix(decoded.String(), "assistant\n<think></think>") {
		t.Fatalf("expected prompt to end with empty think block, got %q", decoded.String())
	}
	if fr.last.RepeatPenalty != 1.05 {
		t.Fatalf("expected repeat_penalty=1.05, got %v", fr.last.RepeatPenalty)
	}

	var resp struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				ToolCalls []apiToolCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokensDetails struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
		} `json:"usage"`
		Timings struct {
			CacheN int `json:"cache_n"`
		} `json:"timings"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(resp.Choices[0].Message.ToolCalls) != 1 {
		t.Fatalf("expected 1 XML tool call, got %+v", resp.Choices[0].Message.ToolCalls)
	}
	tc := resp.Choices[0].Message.ToolCalls[0]
	if tc.Function.Name != "read_file" || tc.Function.Arguments != `{"limit":20,"path":"/etc/hosts"}` {
		t.Fatalf("unexpected XML tool call: %+v", tc)
	}
	if resp.Usage.PromptTokensDetails.CachedTokens != 42 || resp.Timings.CacheN != 42 {
		t.Fatalf("expected cached_tokens=42 & cache_n=42, got %d / %d", resp.Usage.PromptTokensDetails.CachedTokens, resp.Timings.CacheN)
	}
}

func TestQwen4TurnReplayPreservesExactPrefix(t *testing.T) {
	tok := makeTestTokenizer()
	tok.DialectHint = "qwen4"
	tok.SpecialText[151644] = "<|im_start|>"
	tok.SpecialText[151645] = "<|im_end|>"
	tok.SpecialByText = map[string]int{"<|im_start|>": 151644, "<|im_end|>": 151645}

	// Turn 1 generates <think>...</think> + tool_call + <|im_end|>
	genTurn1 := tok.EncodePlain("<think>need to list files</think>\n<tool_call>\n{\"name\":\"ls\",\"arguments\":{\"dir\":\".\"}}\n</tool_call>")
	out1 := append(append([]int{}, genTurn1...), 151645)

	fr := &fakeRunner{tokens: out1}
	srv := NewServer(fr, tok, Config{ModelID: "qwen4-35b-a3b", Dialect: "qwen4"})

	turn1Body := `{
		"model": "qwen4-35b-a3b",
		"messages": [
			{"role":"system","content":"You are nono."},
			{"role":"user","content":"List files"}
		],
		"tools": [{"type":"function","function":{"name":"ls","description":"List","parameters":{"type":"object"}}}]
	}`
	rec1 := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec1, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(turn1Body)))
	if rec1.Code != http.StatusOK {
		t.Fatalf("turn1 status=%d body=%s", rec1.Code, rec1.Body.String())
	}
	expectedResident := append(append([]int{}, fr.last.PromptIDs...), genTurn1...)

	// Turn 2: nono-agent sends assistant tool_call WITHOUT reasoning_content, plus tool result.
	fr.tokens = append(tok.EncodePlain("Done."), 151645)
	turn2Body := `{
		"model": "qwen4-35b-a3b",
		"messages": [
			{"role":"system","content":"You are nono."},
			{"role":"user","content":"List files"},
			{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"ls","arguments":"{\"dir\": \".\"}"}}]},
			{"role":"tool","tool_call_id":"call_1","content":"main.go"}
		],
		"tools": [{"type":"function","function":{"name":"ls","description":"List","parameters":{"type":"object"}}}]
	}`
	rec2 := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec2, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(turn2Body)))
	if rec2.Code != http.StatusOK {
		t.Fatalf("turn2 status=%d body=%s", rec2.Code, rec2.Body.String())
	}

	// Turn 2's prompt MUST start with the exact bit-identical token sequence of Turn 1 + generated <think> + tool_call!
	if len(fr.last.PromptIDs) <= len(expectedResident) {
		t.Fatalf("turn2 prompt (%d) should be longer than turn1 resident (%d)", len(fr.last.PromptIDs), len(expectedResident))
	}
	for i, want := range expectedResident {
		if fr.last.PromptIDs[i] != want {
			t.Fatalf("prefix mismatch at token %d: got %d, want %d (KV+GDN prefix reuse would break!)", i, fr.last.PromptIDs[i], want)
		}
	}
}

func TestContextOverflowGuardToolChoiceStopRepairAndVision(t *testing.T) {
	tok := makeTestTokenizer()
	tok.DialectHint = "qwen4"
	tok.SpecialText[151644] = "<|im_start|>"
	tok.SpecialText[151645] = "<|im_end|>"
	tok.SpecialByText = map[string]int{"<|im_start|>": 151644, "<|im_end|>": 151645}

	// 1. Context overflow returns HTTP 400 context_length_exceeded.
	fr := &fakeRunner{tokens: []int{151645}}
	srv := NewServer(fr, tok, Config{ModelID: "qwen4-35b-a3b", Dialect: "qwen4"})
	hugeMsg := strings.Repeat("a", 9000)
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"messages":[{"role":"user","content":"`+hugeMsg+`"}]}`)))
	if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "context_length_exceeded") {
		t.Fatalf("expected 400 context_length_exceeded, got %d: %s", rec.Code, rec.Body.String())
	}

	// 2. Forced tool_choice prefill (Qwen4 XML format).
	fr.tokens = append(tok.EncodePlain("<parameter=vmid>\n100\n</parameter>\n</function>\n</tool_call>"), 151645)
	rec2 := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec2, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{
		"messages": [{"role":"user","content":"Check VM"}],
		"tools": [{"type":"function","function":{"name":"check_vm","description":"Check","parameters":{"type":"object"}}}],
		"tool_choice": {"type":"function","function":{"name":"check_vm"}}
	}`)))
	if rec2.Code != http.StatusOK || !strings.Contains(rec2.Body.String(), `"name":"check_vm"`) {
		t.Fatalf("expected forced check_vm tool call, got %d: %s", rec2.Code, rec2.Body.String())
	}

	// 3. Stop sequence truncates cleanly.
	fr.tokens = append(tok.EncodePlain("Hello world STOP_HERE trailing"), 151645)
	rec3 := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec3, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{
		"messages": [{"role":"user","content":"Say hi"}],
		"enable_thinking": false,
		"stop": ["STOP_HERE"]
	}`)))
	if rec3.Code != http.StatusOK || !strings.Contains(rec3.Body.String(), `"content":"Hello world "`) {
		t.Fatalf("expected truncated stop output, got %d: %s", rec3.Code, rec3.Body.String())
	}

	// 4. Multimodal base64 image_url writes temp file, passes path to engine, and removes temp file after request.
	fr.tokens = append(tok.EncodePlain("A 1x1 pixel."), 151645)
	rec4 := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec4, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{
		"enable_thinking": false,
		"messages": [{"role":"user","content":[
			{"type":"text","text":"What is this?"},
			{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}
		]}]
	}`)))
	if rec4.Code != http.StatusOK || len(fr.last.Images) != 1 {
		t.Fatalf("expected 1 image passed to engine, got status=%d images=%v body=%s", rec4.Code, fr.last.Images, rec4.Body.String())
	}

	// 5. Streaming SSE stop sequence across multi-byte token boundaries must NEVER leak partial stop prefix.
	fr5 := &fakeRunner{tokens: append(tok.EncodePlain("Answer</obs"+"ervation>extra"), 151645)}
	srv5 := NewServer(fr5, tok, Config{ModelID: "qwen4-35b-a3b", Dialect: "qwen4"})
	rec5 := httptest.NewRecorder()
	srv5.Handler().ServeHTTP(rec5, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{
		"messages": [{"role":"system","content":"sys"},{"role":"user","content":"go"}],
		"enable_thinking": false,
		"stop": ["</observation>"],
		"stream": true
	}`)))
	if strings.Contains(rec5.Body.String(), "</obs") || strings.Contains(rec5.Body.String(), "extra") {
		t.Fatalf("SSE stream leaked partial stop sequence:\n%s", rec5.Body.String())
	}
	if fr5.last.PinTokens <= 0 {
		t.Fatalf("expected PinTokens > 0 for system message, got %d", fr5.last.PinTokens)
	}

	// 6. Hold thinking-budget wrap-up: closes </think> automatically and continues to emit tool_call!
	tok.SpecialText[151668] = "</think>"
	tok.SpecialByText["</think>"] = 151668
	fr6 := &fakeRunner{
		supportsHold: true,
		finishReason: "hold",
		tokens:       tok.EncodePlain("<think>long runaway thought"),
		secondTokens: append(tok.EncodePlain(`<tool_call>{"name":"ping","arguments":{}}</tool_call>`), 151645),
	}
	srv6 := NewServer(fr6, tok, Config{ModelID: "qwen4-35b-a3b", Dialect: "qwen4"})
	rec6 := httptest.NewRecorder()
	srv6.Handler().ServeHTTP(rec6, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{
		"messages": [{"role":"system","content":"sys"},{"role":"user","content":"ping"}],
		"reasoning_effort": "low",
		"tools": [{"type":"function","function":{"name":"ping","description":"Ping","parameters":{"type":"object"}}}]
	}`)))
	if rec6.Code != http.StatusOK || fr6.calls != 2 || !strings.Contains(rec6.Body.String(), `"name":"ping"`) {
		t.Fatalf("expected 2 calls & recovered ping tool_call after hold, calls=%d status=%d body=%s", fr6.calls, rec6.Code, rec6.Body.String())
	}

	// 7. Schema-aware XML tool call: write_file with "content" typed as "string" containing valid JSON must remain a string!
	fr7 := &fakeRunner{
		tokens: append(tok.EncodePlain("<tool_call>\n<function=write_file>\n<parameter=path>\n./outbox/dortmund-daily.json\n</parameter>\n<parameter=content>\n{\"schema\":\"jando-edition/v1\"}\n</parameter>\n</function>\n</tool_call>"), 151645),
	}
	srv7 := NewServer(fr7, tok, Config{ModelID: "qwen4-35b-a3b", Dialect: "qwen4"})
	rec7 := httptest.NewRecorder()
	srv7.Handler().ServeHTTP(rec7, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{
		"enable_thinking": false,
		"messages": [{"role":"user","content":"write json"}],
		"tools": [{"type":"function","function":{"name":"write_file","description":"Write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}]
	}`)))
	var resp7 struct {
		Choices []struct {
			Message struct {
				ToolCalls []apiToolCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	_ = json.Unmarshal(rec7.Body.Bytes(), &resp7)
	var parsedArgs struct {
		Path    string `json:"path"`
		Content string `json:"content"`
	}
	if len(resp7.Choices) != 1 || len(resp7.Choices[0].Message.ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %s", rec7.Body.String())
	}
	if err := json.Unmarshal([]byte(resp7.Choices[0].Message.ToolCalls[0].Function.Arguments), &parsedArgs); err != nil {
		t.Fatalf("expected Content to unmarshal cleanly into Go string (not object!), err=%v raw=%s", err, resp7.Choices[0].Message.ToolCalls[0].Function.Arguments)
	}
	if parsedArgs.Content != `{"schema":"jando-edition/v1"}` {
		t.Fatalf("unexpected Content string: %q", parsedArgs.Content)
	}

	// 8. Generic --default-params, repeatable --alias forwarding, per-request engine_params, and injection validation.
	fr8 := &fakeRunner{
		tokens: append(tok.EncodePlain("ok"), 151645),
	}
	srv8 := NewServer(fr8, tok, Config{
		ModelID:       "qwen4-35b-a3b",
		DefaultParams: map[string]string{"draft": "dflash2"},
		Aliases: []ModelAlias{
			{ID: "qwen4-35b-a3b-mtp", Params: map[string]string{"draft": "mtp"}},
		},
		Dialect: "qwen4",
	})
	recModels := httptest.NewRecorder()
	srv8.Handler().ServeHTTP(recModels, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if !strings.Contains(recModels.Body.String(), `"qwen4-35b-a3b"`) || !strings.Contains(recModels.Body.String(), `"qwen4-35b-a3b-mtp"`) {
		t.Fatalf("expected both model aliases in /v1/models, got %s", recModels.Body.String())
	}
	for _, body := range []string{
		`{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}]}`,
		`{"model":"qwen4-35b-a3b-mtp","messages":[{"role":"user","content":"hi"}]}`,
		`{"model":"qwen4-35b-a3b","engine_params":{"draft":"mtp","ckpt":false},"messages":[{"role":"user","content":"hi"}]}`,
	} {
		rec := httptest.NewRecorder()
		srv8.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
		if rec.Code != http.StatusOK {
			t.Fatalf("engine_params request failed: %d %s", rec.Code, rec.Body.String())
		}
	}
	if len(fr8.seenExtras) != 3 ||
		fr8.seenExtras[0]["draft"] != "dflash2" ||
		fr8.seenExtras[1]["draft"] != "mtp" ||
		fr8.seenExtras[2]["draft"] != "mtp" ||
		fr8.seenExtras[2]["ckpt"] != "0" {
		t.Fatalf("unexpected forwarded engine_params: %+v", fr8.seenExtras)
	}
	// Unsafe characters in engine_params must return HTTP 400.
	recBad := httptest.NewRecorder()
	srv8.Handler().ServeHTTP(recBad, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"qwen4-35b-a3b","engine_params":{"draft":"mtp\nQUIT"},"messages":[{"role":"user","content":"hi"}]}`)))
	if recBad.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for unsafe engine_params, got %d %s", recBad.Code, recBad.Body.String())
	}
}
