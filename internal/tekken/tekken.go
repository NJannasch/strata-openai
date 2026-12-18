package tekken

import (
	"bufio"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"unicode/utf8"
)

// Mistral v15 / Tekken special token IDs.
const (
	IDUnk               = 0
	IDBos               = 1  // <s>
	IDEos               = 2  // </s>
	IDInst              = 3  // [INST]
	IDInstEnd           = 4  // [/INST]
	IDAvailableTools    = 5  // [AVAILABLE_TOOLS]
	IDAvailableToolsEnd = 6  // [/AVAILABLE_TOOLS]
	IDToolResults       = 7  // [TOOL_RESULTS]
	IDToolResultsEnd    = 8  // [/TOOL_RESULTS]
	IDToolCalls         = 9  // [TOOL_CALLS]
	IDImg               = 10 // [IMG]
	IDPad               = 11 // <pad>
	IDSys               = 17 // [SYSTEM_PROMPT]
	IDSysEnd            = 18 // [/SYSTEM_PROMPT]
	IDToolContent       = 19 // [TOOL_CONTENT]
	IDArgs              = 32 // [ARGS]
	IDCallID            = 33 // [CALL_ID]
	IDThink             = 34 // [THINK]
	IDThinkEnd          = 35 // [/THINK]
	IDSettings          = 36 // [MODEL_SETTINGS]
	IDSettingsEnd       = 37 // [/MODEL_SETTINGS]
)

const (
	encCacheShards     = 16
	encCacheMaxPerSlot = 256
	encCacheMaxTextLen = 32768
)

type encodeShard struct {
	mu    sync.RWMutex
	items map[string][]int
	order []string
}

// Tokenizer implements byte-level BPE encoding and decoding for Tekken v15 (Mistral 5) and Qwen4 GGUF vocabularies.
type Tokenizer struct {
	NumSpecial    int
	VocabBytes    [][]byte       // id -> raw bytes (for non-special tokens)
	BytesToRank   map[string]int // raw bytes -> BPE rank (id - NumSpecial)
	SpecialText   map[int]string // id -> text label
	SpecialByText map[string]int // text label -> id (e.g. "<|im_start|>", "<|im_end|>")
	TokenType     []int32        // optional GGUF tokenizer.ggml.token_type (3 = control/special)
	DialectHint   string         // "nemochonk" or "qwen4"

	encShards [encCacheShards]encodeShard
}

// Load opens a tokenizer from either a .gguf file or a directory containing tekken.json.
func Load(modelPath string) (*Tokenizer, error) {
	info, err := os.Stat(modelPath)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() && strings.HasSuffix(strings.ToLower(modelPath), ".gguf") {
		return loadFromGGUF(modelPath)
	}
	p := modelPath
	if info.IsDir() {
		p = filepath.Join(modelPath, "tekken.json")
	}
	return loadFromTekkenJSON(p)
}

func loadFromTekkenJSON(path string) (*Tokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read tekken.json: %w", err)
	}
	var raw struct {
		Config struct {
			DefaultNumSpecialTokens int `json:"default_num_special_tokens"`
			DefaultVocabSize        int `json:"default_vocab_size"`
		} `json:"config"`
		Vocab []struct {
			Rank       int    `json:"rank"`
			TokenBytes string `json:"token_bytes"`
		} `json:"vocab"`
		SpecialTokens []struct {
			Rank     int    `json:"rank"`
			TokenStr string `json:"token_str"`
		} `json:"special_tokens"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parse tekken.json: %w", err)
	}
	numSpecial := raw.Config.DefaultNumSpecialTokens
	if numSpecial <= 0 {
		numSpecial = 1000
	}
	vocabSize := raw.Config.DefaultVocabSize
	if vocabSize < numSpecial+len(raw.Vocab) {
		vocabSize = numSpecial + len(raw.Vocab)
	}
	t := &Tokenizer{
		NumSpecial:    numSpecial,
		VocabBytes:    make([][]byte, vocabSize),
		BytesToRank:   make(map[string]int, len(raw.Vocab)),
		SpecialText:   make(map[int]string, len(raw.SpecialTokens)),
		SpecialByText: make(map[string]int, len(raw.SpecialTokens)),
		DialectHint:   "nemochonk",
	}
	for _, sp := range raw.SpecialTokens {
		if sp.Rank >= 0 && sp.Rank < numSpecial {
			t.SpecialText[sp.Rank] = sp.TokenStr
			t.SpecialByText[sp.TokenStr] = sp.Rank
		}
	}
	for _, v := range raw.Vocab {
		b, err := base64.StdEncoding.DecodeString(v.TokenBytes)
		if err != nil {
			continue
		}
		id := numSpecial + v.Rank
		if id >= len(t.VocabBytes) {
			continue
		}
		t.VocabBytes[id] = b
		if _, exists := t.BytesToRank[string(b)]; !exists {
			t.BytesToRank[string(b)] = v.Rank
		}
	}
	return t, nil
}

// GGUF value type IDs.
const (
	ggufUint8   = 0
	ggufInt8    = 1
	ggufUint16  = 2
	ggufInt16   = 3
	ggufUint32  = 4
	ggufInt32   = 5
	ggufFloat32 = 6
	ggufBool    = 7
	ggufString  = 8
	ggufArray   = 9
	ggufUint64  = 10
	ggufInt64   = 11
	ggufFloat64 = 12
)

func loadFromGGUF(path string) (*Tokenizer, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := bufio.NewReaderSize(f, 1<<20)

	var magic [4]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return nil, fmt.Errorf("read gguf magic: %w", err)
	}
	if string(magic[:]) != "GGUF" {
		return nil, fmt.Errorf("not a GGUF file: %q", string(magic[:]))
	}
	var version uint32
	var nTensors, nKV uint64
	if err := binary.Read(r, binary.LittleEndian, &version); err != nil {
		return nil, err
	}
	if err := binary.Read(r, binary.LittleEndian, &nTensors); err != nil {
		return nil, err
	}
	if err := binary.Read(r, binary.LittleEndian, &nKV); err != nil {
		return nil, err
	}
	_ = nTensors

	readStr := func() (string, error) {
		var n uint64
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			return "", err
		}
		buf := make([]byte, n)
		if _, err := io.ReadFull(r, buf); err != nil {
			return "", err
		}
		return string(buf), nil
	}

	var skipVal func(vtype uint32) error
	skipVal = func(vtype uint32) error {
		switch vtype {
		case ggufUint8, ggufInt8, ggufBool:
			_, err := r.Discard(1)
			return err
		case ggufUint16, ggufInt16:
			_, err := r.Discard(2)
			return err
		case ggufUint32, ggufInt32, ggufFloat32:
			_, err := r.Discard(4)
			return err
		case ggufUint64, ggufInt64, ggufFloat64:
			_, err := r.Discard(8)
			return err
		case ggufString:
			var n uint64
			if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
				return err
			}
			_, err := r.Discard(int(n))
			return err
		case ggufArray:
			var etype uint32
			var count uint64
			if err := binary.Read(r, binary.LittleEndian, &etype); err != nil {
				return err
			}
			if err := binary.Read(r, binary.LittleEndian, &count); err != nil {
				return err
			}
			for i := uint64(0); i < count; i++ {
				if err := skipVal(etype); err != nil {
					return err
				}
			}
			return nil
		default:
			return fmt.Errorf("unknown gguf value type %d", vtype)
		}
	}

	var tokens []string
	var tokenTypes []int32
	for i := uint64(0); i < nKV; i++ {
		key, err := readStr()
		if err != nil {
			return nil, err
		}
		var vtype uint32
		if err := binary.Read(r, binary.LittleEndian, &vtype); err != nil {
			return nil, err
		}
		if key == "tokenizer.ggml.tokens" && vtype == ggufArray {
			var etype uint32
			var count uint64
			if err := binary.Read(r, binary.LittleEndian, &etype); err != nil {
				return nil, err
			}
			if err := binary.Read(r, binary.LittleEndian, &count); err != nil {
				return nil, err
			}
			if etype != ggufString {
				return nil, fmt.Errorf("unexpected token array element type %d", etype)
			}
			tokens = make([]string, count)
			for j := uint64(0); j < count; j++ {
				s, err := readStr()
				if err != nil {
					return nil, err
				}
				tokens[j] = s
			}
			if len(tokenTypes) > 0 {
				break
			}
			continue
		}
		if key == "tokenizer.ggml.token_type" && vtype == ggufArray {
			var etype uint32
			var count uint64
			if err := binary.Read(r, binary.LittleEndian, &etype); err != nil {
				return nil, err
			}
			if err := binary.Read(r, binary.LittleEndian, &count); err != nil {
				return nil, err
			}
			if etype == ggufInt32 || etype == ggufUint32 {
				tokenTypes = make([]int32, count)
				for j := uint64(0); j < count; j++ {
					if err := binary.Read(r, binary.LittleEndian, &tokenTypes[j]); err != nil {
						return nil, err
					}
				}
				if len(tokens) > 0 {
					break
				}
				continue
			}
			for j := uint64(0); j < count; j++ {
				if err := skipVal(etype); err != nil {
					return nil, err
				}
			}
			continue
		}
		if err := skipVal(vtype); err != nil {
			return nil, err
		}
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("tokenizer.ggml.tokens not found in GGUF")
	}

	// Detect Tekken v15 (Mistral 5: [INST] at ID 3, 1000 leading specials) vs Qwen4/ChatML (<|im_start|>).
	isTekken := len(tokens) > 37 && tokens[3] == "[INST]" && tokens[34] == "[THINK]"
	numSpecial := 0
	dialect := "qwen4"
	if isTekken {
		numSpecial = 1000
		dialect = "nemochonk"
	}

	gpt2Dec := buildGPT2UnicodeDecoder()
	t := &Tokenizer{
		NumSpecial:    numSpecial,
		VocabBytes:    make([][]byte, len(tokens)),
		BytesToRank:   make(map[string]int, len(tokens)),
		SpecialText:   make(map[int]string, 1024),
		SpecialByText: make(map[string]int, 1024),
		TokenType:     tokenTypes,
		DialectHint:   dialect,
	}
	for id, tokStr := range tokens {
		isCtrl := (isTekken && id < numSpecial) ||
			(id < len(tokenTypes) && tokenTypes[id] == 3) ||
			(!isTekken && (strings.HasPrefix(tokStr, "<|") && strings.HasSuffix(tokStr, "|>")))
		if isCtrl {
			t.SpecialText[id] = tokStr
			t.SpecialByText[tokStr] = id
			continue
		}
		raw := decodeGPT2Token(tokStr, gpt2Dec)
		t.VocabBytes[id] = raw
		rank := id - numSpecial
		if _, exists := t.BytesToRank[string(raw)]; !exists {
			t.BytesToRank[string(raw)] = rank
		}
	}
	return t, nil
}

// buildGPT2UnicodeDecoder maps GPT-2 byte-level BPE unicode codepoints back to raw bytes.
func buildGPT2UnicodeDecoder() map[rune]byte {
	dec := make(map[rune]byte, 256)
	isPrintable := func(b int) bool {
		return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)
	}
	extra := 0
	for b := 0; b < 256; b++ {
		if isPrintable(b) {
			dec[rune(b)] = byte(b)
		} else {
			dec[rune(256+extra)] = byte(b)
			extra++
		}
	}
	return dec
}

func decodeGPT2Token(tok string, dec map[rune]byte) []byte {
	out := make([]byte, 0, len(tok))
	for _, r := range tok {
		if b, ok := dec[r]; ok {
			out = append(out, b)
		} else {
			var buf [4]byte
			n := utf8.EncodeRune(buf[:], r)
			out = append(out, buf[:n]...)
		}
	}
	return out
}

// SpecialID looks up a special token ID by its exact text label (e.g. "<|im_start|>").
func (t *Tokenizer) SpecialID(label string) (int, bool) {
	id, ok := t.SpecialByText[label]
	return id, ok
}

// TurnReplayLookup optionally returns the exact raw token IDs previously generated
// for an assistant turn (excluding <|im_end|>) given the prefix token IDs up to
// `<|im_start|>assistant\n` and the assistant message. Returning exact tokens preserves
// bit-exact KV + GDN prefix reuse across multi-turn agent loops even when clients omit
// reasoning_content or reformat tool_call JSON.
type TurnReplayLookup func(prefixIDs []int, msg ChatMessage) ([]int, bool)

// normalizeQwen4Effort maps OpenAI reasoning_effort + enableThinking to Qwen4's native effort levels ("off", "low", "high", "xhigh").
func normalizeQwen4Effort(effort string, enableThinking bool) string {
	if !enableThinking {
		return "off"
	}
	switch strings.ToLower(strings.TrimSpace(effort)) {
	case "none", "off":
		return "off"
	case "low", "minimal":
		return "low"
	case "medium":
		return "low"
	case "xhigh", "max":
		return "xhigh"
	default:
		return "high"
	}
}

// FormatChatQwen4 encodes an OpenAI conversation + tools into Qwen4 ChatML token IDs
// matching Qwen4's official chat_template.jinja, also returning sysPrefixLen (for Strata `pin=N`).
func (t *Tokenizer) FormatChatQwen4(messages []ChatMessage, tools []ToolDef, enableThinking bool, reasoningEffort string, forcedToolName string, replay TurnReplayLookup) ([]int, int) {
	imStart, hasStart := t.SpecialID("<|im_start|>")
	imEnd, hasEnd := t.SpecialID("<|im_end|>")
	thinkStart, hasThinkStart := t.SpecialID("<think>")
	thinkEnd, hasThinkEnd := t.SpecialID("</think>")
	tcStart, hasTCStart := t.SpecialID("<tool_call>")
	tcEnd, hasTCEnd := t.SpecialID("</tool_call>")
	visStart, hasVisStart := t.SpecialID("<|vision_start|>")
	imgPad, hasImgPad := t.SpecialID("<|image_pad|>")
	visEnd, hasVisEnd := t.SpecialID("<|vision_end|>")
	var ids []int
	appendSpecial := func(id int, ok bool, fallback string) {
		if ok {
			ids = append(ids, id)
		} else {
			ids = append(ids, t.EncodePlain(fallback)...)
		}
	}

	effort := normalizeQwen4Effort(reasoningEffort, enableThinking)

	// Block 1 (always emitted by Qwen4 chat_template.jinja): Reasoning effort + optional # Tools.
	var hdrBuf strings.Builder
	hdrBuf.WriteString("system\nReasoning effort is set to ")
	hdrBuf.WriteString(effort)
	hdrBuf.WriteByte('.')
	if len(tools) > 0 {
		hdrBuf.WriteString("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
		for _, td := range tools {
			b, _ := json.Marshal(td)
			hdrBuf.Write(b)
			hdrBuf.WriteByte('\n')
		}
		hdrBuf.WriteString("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>")
	}
	appendSpecial(imStart, hasStart, "<|im_start|>")
	ids = append(ids, t.EncodePlain(hdrBuf.String())...)
	appendSpecial(imEnd, hasEnd, "<|im_end|>")
	ids = append(ids, t.EncodePlain("\n")...)

	// Leading system/developer messages from conversation (also included in sysPrefixLen for pin=N).
	msgIdx := 0
	for msgIdx < len(messages) && (messages[msgIdx].Role == "system" || messages[msgIdx].Role == "developer") {
		appendSpecial(imStart, hasStart, "<|im_start|>")
		ids = append(ids, t.EncodePlain("system\n"+messages[msgIdx].Content)...)
		appendSpecial(imEnd, hasEnd, "<|im_end|>")
		ids = append(ids, t.EncodePlain("\n")...)
		msgIdx++
	}
	sysPrefixLen := len(ids)

	for ; msgIdx < len(messages); msgIdx++ {
		m := messages[msgIdx]
		switch m.Role {
		case "system", "developer":
			appendSpecial(imStart, hasStart, "<|im_start|>")
			ids = append(ids, t.EncodePlain("system\n"+m.Content)...)
			appendSpecial(imEnd, hasEnd, "<|im_end|>")
			ids = append(ids, t.EncodePlain("\n")...)
		case "user":
			appendSpecial(imStart, hasStart, "<|im_start|>")
			ids = append(ids, t.EncodePlain("user\n")...)
			for i := 0; i < m.ImageCount; i++ {
				appendSpecial(visStart, hasVisStart, "<|vision_start|>")
				appendSpecial(imgPad, hasImgPad, "<|image_pad|>")
				appendSpecial(visEnd, hasVisEnd, "<|vision_end|>")
			}
			ids = append(ids, t.EncodePlain(m.Content)...)
			appendSpecial(imEnd, hasEnd, "<|im_end|>")
			ids = append(ids, t.EncodePlain("\n")...)
		case "assistant":
			appendSpecial(imStart, hasStart, "<|im_start|>")
			ids = append(ids, t.EncodePlain("assistant\n")...)
			if replay != nil {
				if rawToks, ok := replay(ids, m); ok && len(rawToks) > 0 {
					ids = append(ids, rawToks...)
					appendSpecial(imEnd, hasEnd, "<|im_end|>")
					ids = append(ids, t.EncodePlain("\n")...)
					continue
				}
			}
			appendSpecial(thinkStart, hasThinkStart, "<think>")
			if rc := strings.TrimSpace(m.ReasoningContent); rc != "" {
				ids = append(ids, t.EncodePlain(rc)...)
			}
			appendSpecial(thinkEnd, hasThinkEnd, "</think>")
			if c := strings.TrimSpace(m.Content); c != "" {
				ids = append(ids, t.EncodePlain(c)...)
			}
			for _, tc := range m.ToolCalls {
				appendSpecial(tcStart, hasTCStart, "<tool_call>")
				var xmlBuf strings.Builder
				xmlBuf.WriteString("\n<function=")
				xmlBuf.WriteString(tc.Name)
				xmlBuf.WriteString(">\n")
				var argMap map[string]any
				if tc.Arguments != "" && json.Unmarshal([]byte(tc.Arguments), &argMap) == nil {
					for k, v := range argMap {
						xmlBuf.WriteString("<parameter=")
						xmlBuf.WriteString(k)
						xmlBuf.WriteString(">\n")
						if sv, ok := v.(string); ok {
							xmlBuf.WriteString(sv)
						} else {
							vb, _ := json.Marshal(v)
							xmlBuf.Write(vb)
						}
						xmlBuf.WriteString("\n</parameter>\n")
					}
				}
				xmlBuf.WriteString("</function>\n")
				ids = append(ids, t.EncodePlain(xmlBuf.String())...)
				appendSpecial(tcEnd, hasTCEnd, "</tool_call>")
			}
			appendSpecial(imEnd, hasEnd, "<|im_end|>")
			ids = append(ids, t.EncodePlain("\n")...)
		case "tool":
			appendSpecial(imStart, hasStart, "<|im_start|>")
			ids = append(ids, t.EncodePlain("tool\n"+m.Content+"\n")...)
			appendSpecial(imEnd, hasEnd, "<|im_end|>")
			ids = append(ids, t.EncodePlain("\n")...)
		}
	}

	// Open assistant turn (Qwen4 chat_template.jinja always opens with `<|im_start|>assistant\n<think>`).
	appendSpecial(imStart, hasStart, "<|im_start|>")
	ids = append(ids, t.EncodePlain("assistant\n")...)
	appendSpecial(thinkStart, hasThinkStart, "<think>")
	if effort == "off" || forcedToolName != "" {
		appendSpecial(thinkEnd, hasThinkEnd, "</think>")
	}
	if forcedToolName != "" {
		appendSpecial(tcStart, hasTCStart, "<tool_call>")
		ids = append(ids, t.EncodePlain("\n<function="+forcedToolName+">\n")...)
	}
	return ids, sysPrefixLen
}
func (t *Tokenizer) DecodeToken(id int) []byte {
	if id < t.NumSpecial || id >= len(t.VocabBytes) {
		return nil
	}
	return t.VocabBytes[id]
}

// EncodePlain encodes plain UTF-8 text into token IDs using byte-level BPE with a sharded string cache.
func (t *Tokenizer) EncodePlain(text string) []int {
	if text == "" {
		return nil
	}
	cacheable := len(text) <= encCacheMaxTextLen
	var shard *encodeShard
	if cacheable {
		h := fnv.New32a()
		_, _ = h.Write([]byte(text))
		shard = &t.encShards[h.Sum32()%encCacheShards]
		shard.mu.RLock()
		if cached, ok := shard.items[text]; ok {
			shard.mu.RUnlock()
			return cached
		}
		shard.mu.RUnlock()
	}

	out := t.encodePlainUncached(text)
	if cacheable {
		cp := make([]int, len(out))
		copy(cp, out)
		shard.mu.Lock()
		if shard.items == nil {
			shard.items = make(map[string][]int, encCacheMaxPerSlot)
		}
		if _, exists := shard.items[text]; !exists {
			if len(shard.order) >= encCacheMaxPerSlot {
				evict := shard.order[0]
				shard.order = shard.order[1:]
				delete(shard.items, evict)
			}
			shard.order = append(shard.order, text)
		}
		shard.items[text] = cp
		shard.mu.Unlock()
	}
	return out
}

func (t *Tokenizer) encodePlainUncached(text string) []int {
	var out []int
	b := []byte(text)
	n := len(b)
	i := 0
	for i < n {
		start := i
		c := b[i]
		if c == '\r' || c == '\n' {
			for i < n && (b[i] == '\r' || b[i] == '\n') {
				i++
			}
		} else if c == ' ' || c == '\t' {
			// Attach leading single space to following word/number if possible (matches GPT-2/Tekken).
			if c == ' ' && i+1 < n && b[i+1] != ' ' && b[i+1] != '\t' && b[i+1] != '\r' && b[i+1] != '\n' {
				i++
				if isAlpha(b[i]) {
					for i < n && isAlpha(b[i]) {
						i++
					}
				} else if isDigit(b[i]) {
					cnt := 0
					for i < n && isDigit(b[i]) && cnt < 3 {
						i++
						cnt++
					}
				} else {
					for i < n && !isAlpha(b[i]) && !isDigit(b[i]) && !isSpace(b[i]) {
						i++
					}
				}
			} else {
				for i < n && (b[i] == ' ' || b[i] == '\t') {
					i++
				}
			}
		} else if isAlpha(c) {
			for i < n && isAlpha(b[i]) {
				i++
			}
		} else if isDigit(c) {
			cnt := 0
			for i < n && isDigit(b[i]) && cnt < 3 {
				i++
				cnt++
			}
		} else {
			for i < n && !isAlpha(b[i]) && !isDigit(b[i]) && !isSpace(b[i]) {
				i++
			}
		}
		out = t.bpeEncodePiece(b[start:i], out)
	}
	return out
}

func isAlpha(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80
}

func isDigit(c byte) bool {
	return c >= '0' && c <= '9'
}

func isSpace(c byte) bool {
	return c == ' ' || c == '\t' || c == '\r' || c == '\n'
}

func (t *Tokenizer) bpeEncodePiece(piece []byte, out []int) []int {
	if len(piece) == 0 {
		return out
	}
	// Fast path: whole piece in vocab.
	if rank, ok := t.BytesToRank[string(piece)]; ok {
		return append(out, t.NumSpecial+rank)
	}
	if len(piece) == 1 {
		return append(out, IDUnk)
	}

	// Standard lowest-rank adjacent pair BPE merge.
	parts := make([][]byte, len(piece))
	for i := range piece {
		parts[i] = piece[i : i+1]
	}
	for len(parts) > 1 {
		bestRank := math.MaxInt
		bestIdx := -1
		for i := 0; i < len(parts)-1; i++ {
			merged := make([]byte, len(parts[i])+len(parts[i+1]))
			copy(merged, parts[i])
			copy(merged[len(parts[i]):], parts[i+1])
			if r, ok := t.BytesToRank[string(merged)]; ok && r < bestRank {
				bestRank = r
				bestIdx = i
			}
		}
		if bestIdx < 0 {
			break
		}
		merged := make([]byte, len(parts[bestIdx])+len(parts[bestIdx+1]))
		copy(merged, parts[bestIdx])
		copy(merged[len(parts[bestIdx]):], parts[bestIdx+1])
		parts[bestIdx] = merged
		parts = append(parts[:bestIdx+1], parts[bestIdx+2:]...)
	}
	for _, p := range parts {
		if r, ok := t.BytesToRank[string(p)]; ok {
			out = append(out, t.NumSpecial+r)
		} else {
			out = append(out, IDUnk)
		}
	}
	return out
}

// ChatMessage is a minimal OpenAI-compatible chat message for Mistral v15 formatting.
type ChatMessage struct {
	Role             string
	Content          string
	ReasoningContent string
	ToolCallID       string
	ToolCalls        []ToolCallSpec
	ImageCount       int
}

// ToolCallSpec represents an assistant function call.
type ToolCallSpec struct {
	ID        string
	Name      string
	Arguments string
}

// ToolDef represents an OpenAI tool definition.
type ToolDef struct {
	Type     string          `json:"type"`
	Function ToolFunctionDef `json:"function"`
}

// ToolFunctionDef describes a callable function tool.
type ToolFunctionDef struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

// FormatChatV15 encodes an OpenAI conversation + tools into exact Mistral v15 token IDs.
func (t *Tokenizer) FormatChatV15(messages []ChatMessage, tools []ToolDef, reasoningEffort string) []int {
	if reasoningEffort == "" {
		reasoningEffort = "low"
	}
	ids := []int{IDBos}
	firstUser := true

	for i, msg := range messages {
		first := i == 0 || messages[i-1].Role != msg.Role
		last := i == len(messages)-1 || messages[i+1].Role != msg.Role

		switch msg.Role {
		case "system":
			ids = append(ids, IDSys)
			ids = append(ids, t.EncodePlain(msg.Content)...)
			ids = append(ids, IDSysEnd)

		case "user":
			if firstUser {
				firstUser = false
				if len(tools) > 0 {
					ids = append(ids, IDAvailableTools)
					normalized := make([]ToolDef, len(tools))
					for j, td := range tools {
						params := td.Function.Parameters
						if len(params) == 0 {
							params = json.RawMessage(`{}`)
						}
						normalized[j] = ToolDef{
							Type: "function",
							Function: ToolFunctionDef{
								Name:        td.Function.Name,
								Description: td.Function.Description,
								Parameters:  params,
							},
						}
					}
					b, _ := json.Marshal(normalized)
					ids = append(ids, t.EncodePlain(string(b))...)
					ids = append(ids, IDAvailableToolsEnd)
				}
				ids = append(ids, IDSettings)
				settings := fmt.Sprintf(`{"reasoning_effort":%q}`, reasoningEffort)
				ids = append(ids, t.EncodePlain(settings)...)
				ids = append(ids, IDSettingsEnd)
			}
			if first {
				ids = append(ids, IDInst)
			} else if msg.Content != "" {
				ids = append(ids, t.EncodePlain("\n\n")...)
			}
			ids = append(ids, t.EncodePlain(msg.Content)...)
			if last {
				ids = append(ids, IDInstEnd)
			}

		case "assistant":
			if msg.ReasoningContent != "" {
				ids = append(ids, IDThink)
				ids = append(ids, t.EncodePlain(msg.ReasoningContent)...)
				ids = append(ids, IDThinkEnd)
			}
			if msg.Content != "" {
				ids = append(ids, t.EncodePlain(msg.Content)...)
			}
			for _, tc := range msg.ToolCalls {
				args := tc.Arguments
				if args == "" {
					args = "{}"
				}
				ids = append(ids, IDToolCalls)
				ids = append(ids, t.EncodePlain(tc.Name)...)
				ids = append(ids, IDArgs)
				ids = append(ids, t.EncodePlain(args)...)
			}
			if last {
				ids = append(ids, IDEos)
			}

		case "tool":
			ids = append(ids, IDToolResults)
			ids = append(ids, t.EncodePlain(msg.Content)...)
			ids = append(ids, IDToolResultsEnd)
		}
	}
	return ids
}
