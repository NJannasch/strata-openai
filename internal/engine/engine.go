package engine

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Info describes the loaded Strata engine reported at startup.
type Info struct {
	RawLine           string            `json:"raw_line"`
	Fields            map[string]string `json:"fields"`
	MaxCtx            int               `json:"max_ctx"`
	EOSID             int               `json:"eos_id"`
	BatchSlots        int               `json:"batch_slots"`
	IsQ4Lite          bool              `json:"is_q4_lite"`
	SupportsStop      bool              `json:"supports_stop"`
	SupportsHold      bool              `json:"supports_hold"`
	SupportsHoldBatch bool              `json:"supports_hold_batch"`
}

// GenParams configures a single generation request sent to Strata --serve.
type GenParams struct {
	PromptIDs       []int
	Images          []string          // local image file paths (q4_lite --vision, runs solo on slot 0)
	PinTokens       int               // pin=N: shared system+tools prefix tokens to pin in Strata ConversationCache
	HoldTokens      int               // hold=N:ID: max thinking tokens before forced wrap-up (0 = off)
	HoldTokenID     int               // token ID (e.g. </think>) that clears the hold early
	ExtraParams     map[string]string // arbitrary validated key=value flags forwarded to Strata --serve
	MaxTokens       int
	Temperature     float64
	TopP            float64
	MinP            float64
	TopK            int
	Seed            uint64
	RepeatPenalty   float64
	FreqPenalty     float64
	PresencePenalty float64
	RepeatLastN     int
}

// GenStats holds engine-reported prompt, cache reuse, and generation timings.
type GenStats struct {
	PromptTokens int     `json:"prompt_n"`
	CachedTokens int     `json:"cache_n"`
	PromptMs     float64 `json:"prompt_ms"`
	GenTokens    int     `json:"predicted_n"`
	GenMs        float64 `json:"predicted_ms"`
	FinishReason string  `json:"finish_reason,omitempty"`
	Slot         int     `json:"slot"`
	UsedSoloFast bool    `json:"solo_fast,omitempty"`
}

// Runner is the minimal interface used by the HTTP layer (mockable in unit tests).
type Runner interface {
	Info() Info
	Ready() bool
	Generate(ctx context.Context, params GenParams, onToken func(tokenID int) error) (GenStats, error)
}

// Options configures how Process manages the Strata child process.
type Options struct {
	BatchSlots   int           // <=0: auto-detect from INFO batch_slots (default 1)
	SoloFastPath string        // "auto", "true", or "false"
	SoloCoalesce time.Duration // wait briefly before committing an idle multi-slot engine to exclusive solo GEN (0 = immediate)
	AutoRestart  bool          // respawn child process automatically if it exits unexpectedly
}

type slotState struct {
	busy     bool
	lastSeq  []int
	lastUse  uint64
	paramSig string
}

type activeJob struct {
	slot         int
	solo         bool
	paramSig     string
	ctx          context.Context
	promptIDs    []int
	generatedIDs []int
	onToken      func(int) error
	cbErr        error
	stats        GenStats
	tStart       time.Time
	done         chan error
	cancelSent   bool
}

// Process manages a running strata-nemochonk or strata-q4-lite --serve child process.
// It supports:
//   - Both strata-nemochonk (TOK / DONE) and strata-q4-lite (RESUME / PP / T / STAT / DONE / BADM / BT / BDONE)
//   - Prefix-affinity + LRU slot scheduling so multi-turn agents hit KV + GDN prefix caches
//   - Optional hybrid solo fast-path (GEN on slot 0 when idle for MTP/DFlash speed, BGEN when concurrent)
//   - Live request cancellation via STOP / BSTOP <slot>
type Process struct {
	binPath   string
	modelPath string
	extraArgs []string
	opts      Options

	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout *bufio.Scanner

	writeMu sync.Mutex // serializes writes to stdin

	mu           sync.Mutex
	cond         *sync.Cond
	info         Info
	ready        bool
	closed       bool
	batchSlots   int
	soloFastPath bool
	slots        []slotState
	useClock     uint64
	active       map[int]*activeJob
	soloJob      *activeJob
	soloPending  bool
	waiters      int
	readerErr    error
}

// Start launches a Strata engine binary with --serve and waits for INFO + READY.
func Start(binPath, modelPath string, extraArgs []string, opts Options) (*Process, error) {
	p := &Process{
		binPath:   binPath,
		modelPath: modelPath,
		extraArgs: append([]string(nil), extraArgs...),
		opts:      opts,
		info:      Info{Fields: map[string]string{}, BatchSlots: 1},
	}
	p.cond = sync.NewCond(&p.mu)
	if err := p.spawnAndWaitReady(); err != nil {
		return nil, err
	}
	return p, nil
}

func (p *Process) spawnAndWaitReady() error {
	args := make([]string, 0, len(p.extraArgs)+4)
	if p.modelPath != "" {
		args = append(args, "--model", p.modelPath)
	}
	args = append(args, p.extraArgs...)
	args = append(args, "--serve")

	cmd := exec.Command(p.binPath, args...)
	cmd.Stderr = os.Stderr

	stdin, err := cmd.StdinPipe()
	if err != nil {
		return fmt.Errorf("stdin pipe: %w", err)
	}
	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		return fmt.Errorf("stdout pipe: %w", err)
	}
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start %s: %w", p.binPath, err)
	}

	sc := bufio.NewScanner(stdoutPipe)
	sc.Buffer(make([]byte, 64*1024), 8*1024*1024)

	info := Info{Fields: map[string]string{}, BatchSlots: 1}
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "INFO ") {
			info.RawLine = line
			for _, kv := range strings.Fields(line[5:]) {
				if k, v, ok := strings.Cut(kv, "="); ok {
					info.Fields[k] = v
				}
			}
			if bs, err := strconv.Atoi(info.Fields["batch_slots"]); err == nil && bs > 0 {
				info.BatchSlots = bs
			}
			if strings.Contains(info.Fields["engine"], "q4-lite") || info.Fields["session_reuse"] == "1" {
				info.IsQ4Lite = true
			}
			log.Printf("[engine] %s", line)
			continue
		}
		if strings.HasPrefix(line, "READY ") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				info.MaxCtx, _ = strconv.Atoi(fields[1])
			}
			if len(fields) >= 3 {
				if id, err := strconv.Atoi(fields[2]); err == nil {
					info.EOSID = id
				} else {
					info.IsQ4Lite = true
					for _, capTok := range fields[2:] {
						switch capTok {
						case "stop":
							info.SupportsStop = true
						case "hold":
							info.SupportsHold = true
						case "holdb":
							info.SupportsHoldBatch = true
						}
					}
				}
			}

			slots := p.opts.BatchSlots
			if slots <= 0 {
				slots = info.BatchSlots
				if slots <= 1 {
					for i := 0; i+1 < len(p.extraArgs); i++ {
						if p.extraArgs[i] == "--batch" || p.extraArgs[i] == "--slots" || p.extraArgs[i] == "--parallel" {
							if n, err := strconv.Atoi(p.extraArgs[i+1]); err == nil && n > 1 {
								slots = n
							}
						}
					}
				}
			}
			if slots < 1 {
				slots = 1
			}

			var soloFast bool
			switch strings.ToLower(strings.TrimSpace(p.opts.SoloFastPath)) {
			case "true", "1", "on":
				soloFast = true
			case "false", "0", "off":
				soloFast = false
			default:
				spec := info.Fields["spec"]
				soloFast = spec != "" && spec != "off"
				if !soloFast {
					for _, a := range p.extraArgs {
						if a == "--draft" || a == "--mtp" || a == "--spec" {
							soloFast = true
							break
						}
					}
				}
			}

			p.mu.Lock()
			if p.closed {
				p.mu.Unlock()
				_, _ = io.WriteString(stdin, "QUIT\n")
				_ = stdin.Close()
				_ = cmd.Wait()
				return errors.New("engine closed during startup")
			}
			p.cmd = cmd
			p.stdin = stdin
			p.stdout = sc
			p.info = info
			p.batchSlots = slots
			p.soloFastPath = soloFast
			p.slots = make([]slotState, slots)
			p.active = make(map[int]*activeJob, slots)
			p.soloJob = nil
			p.soloPending = false
			p.ready = true
			p.readerErr = nil
			p.cond.Broadcast()
			p.mu.Unlock()

			go p.readLoop()
			log.Printf("[engine] READY max_ctx=%d eos_id=%d batch_slots=%d q4_lite=%v solo_fast=%v solo_coalesce=%s",
				info.MaxCtx, info.EOSID, slots, info.IsQ4Lite, soloFast, p.opts.SoloCoalesce)
			return nil
		}
		if strings.HasPrefix(line, "ERR ") {
			_ = stdin.Close()
			_ = cmd.Wait()
			return fmt.Errorf("engine startup error: %s", line)
		}
	}

	err = sc.Err()
	_ = stdin.Close()
	_ = cmd.Wait()
	if err != nil {
		return fmt.Errorf("read engine startup: %w", err)
	}
	return errors.New("strata engine exited before emitting READY")
}

func (p *Process) respawnLoop() {
	backoff := 1 * time.Second
	for {
		p.mu.Lock()
		closed := p.closed
		p.mu.Unlock()
		if closed {
			return
		}
		log.Printf("[engine] watchdog: respawning engine in %s...", backoff)
		time.Sleep(backoff)
		p.mu.Lock()
		closed = p.closed
		p.mu.Unlock()
		if closed {
			return
		}
		if err := p.spawnAndWaitReady(); err != nil {
			log.Printf("[engine] watchdog: respawn failed: %v", err)
			if backoff < 15*time.Second {
				backoff *= 2
			}
			continue
		}
		log.Printf("[engine] watchdog: engine recovered and READY")
		return
	}
}

// readLoop reads all protocol lines from the engine stdout and routes them to the active solo or batched job.
func (p *Process) readLoop() {
	// Admission staging state for q4_serve_batch (T / STAT / DONE precede BADM <slot> <goes_on> atomically).
	var (
		hasPendingTok   bool
		pendingTok      int
		pendingPromptN  int
		pendingPromptMs float64
		pendingCached   int
		pendingMade     int
	)

	resetPending := func() {
		hasPendingTok = false
		pendingTok = 0
		pendingPromptN = 0
		pendingPromptMs = 0
		pendingCached = 0
		pendingMade = 0
	}

	for p.stdout.Scan() {
		line := strings.TrimSpace(p.stdout.Text())
		if line == "" {
			continue
		}

		p.mu.Lock()
		solo := p.soloJob
		p.mu.Unlock()

		// ---- Solo GEN path (both single-slot servers and hybrid solo fast-path) ----
		if solo != nil {
			switch {
			case strings.HasPrefix(line, "RESUME "), strings.HasPrefix(line, "REUSED "):
				if n, err := strconv.Atoi(strings.TrimSpace(line[7:])); err == nil && n > solo.stats.CachedTokens {
					solo.stats.CachedTokens = n
				}
			case strings.HasPrefix(line, "PP "):
				fields := strings.Fields(line)
				if len(fields) >= 4 {
					// q4_lite: PP <done> <total> <ms> <tps>
					solo.stats.PromptTokens, _ = strconv.Atoi(fields[2])
					solo.stats.PromptMs, _ = strconv.ParseFloat(fields[3], 64)
				} else if len(fields) >= 3 {
					// nemochonk: PP <prompt_n> <prompt_ms>
					solo.stats.PromptTokens, _ = strconv.Atoi(fields[1])
					solo.stats.PromptMs, _ = strconv.ParseFloat(fields[2], 64)
				}
			case strings.HasPrefix(line, "T "), strings.HasPrefix(line, "TOK "):
				rawID := strings.TrimSpace(line[2:])
				if strings.HasPrefix(line, "TOK ") {
					rawID = strings.TrimSpace(line[4:])
				}
				if id, err := strconv.Atoi(rawID); err == nil {
					p.deliverToken(solo, id)
				}
			case strings.HasPrefix(line, "DONE "):
				fields := strings.Fields(line)
				if len(fields) >= 9 {
					// q4_lite / strata: DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <reason> <acc> <off> <reused> ...
					solo.stats.GenTokens, _ = strconv.Atoi(fields[1])
					solo.stats.PromptTokens, _ = strconv.Atoi(fields[2])
					solo.stats.PromptMs, _ = strconv.ParseFloat(fields[3], 64)
					solo.stats.GenMs, _ = strconv.ParseFloat(fields[4], 64)
					solo.stats.FinishReason = fields[5]
					if reused, err := strconv.Atoi(fields[8]); err == nil && reused > solo.stats.CachedTokens {
						solo.stats.CachedTokens = reused
					}
				} else if len(fields) >= 3 {
					// nemochonk: DONE <made> <decode_ms>
					solo.stats.GenTokens, _ = strconv.Atoi(fields[1])
					solo.stats.GenMs, _ = strconv.ParseFloat(fields[2], 64)
				}
				p.finishJob(solo, solo.cbErr)
			case strings.HasPrefix(line, "ERR "):
				p.finishJob(solo, fmt.Errorf("engine error: %s", strings.TrimSpace(line[4:])))
			}
			continue
		}

		// ---- Continuous-batching BGEN path ----
		switch {
		case strings.HasPrefix(line, "RESUME "), strings.HasPrefix(line, "REUSED "):
			if n, err := strconv.Atoi(strings.TrimSpace(line[7:])); err == nil && n > pendingCached {
				pendingCached = n
			}
		case strings.HasPrefix(line, "T "):
			if id, err := strconv.Atoi(strings.TrimSpace(line[2:])); err == nil {
				pendingTok = id
				hasPendingTok = true
			}
		case strings.HasPrefix(line, "DONE "):
			// q4_serve_batch emits DONE right before BADM <slot> <goes_on>
			fields := strings.Fields(line)
			if len(fields) >= 9 {
				pendingMade, _ = strconv.Atoi(fields[1])
				pendingPromptN, _ = strconv.Atoi(fields[2])
				pendingPromptMs, _ = strconv.ParseFloat(fields[3], 64)
				if reused, err := strconv.Atoi(fields[8]); err == nil && reused > 0 {
					pendingCached = reused
				}
			}
		case strings.HasPrefix(line, "BADM "):
			// Format: BADM <slot> <0|1>
			fields := strings.Fields(line)
			if len(fields) >= 3 {
				slot, err1 := strconv.Atoi(fields[1])
				goesOn, err2 := strconv.Atoi(fields[2])
				if err1 == nil && err2 == nil {
					p.mu.Lock()
					job := p.active[slot]
					p.mu.Unlock()
					if job != nil {
						if pendingPromptN > 0 {
							job.stats.PromptTokens = pendingPromptN
						}
						job.stats.PromptMs = pendingPromptMs
						job.stats.CachedTokens = pendingCached
						if hasPendingTok {
							p.deliverToken(job, pendingTok)
						}
						if goesOn == 0 {
							if pendingMade > 0 {
								job.stats.GenTokens = pendingMade
							}
							p.finishJob(job, job.cbErr)
						}
					}
				}
			}
			resetPending()
		case strings.HasPrefix(line, "BT "):
			// Format: BT <slot> <token_id>
			fields := strings.Fields(line)
			if len(fields) >= 3 {
				slot, err1 := strconv.Atoi(fields[1])
				tid, err2 := strconv.Atoi(fields[2])
				if err1 == nil && err2 == nil {
					p.mu.Lock()
					job := p.active[slot]
					p.mu.Unlock()
					if job != nil {
						p.deliverToken(job, tid)
					}
				}
			}
		case strings.HasPrefix(line, "BDONE "):
			// Format: BDONE <slot> <made> <reason> <decode_ms>
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				slot, err := strconv.Atoi(fields[1])
				if err == nil {
					p.mu.Lock()
					job := p.active[slot]
					p.mu.Unlock()
					if job != nil {
						if len(fields) >= 3 {
							if made, err := strconv.Atoi(fields[2]); err == nil && made > 0 {
								job.stats.GenTokens = made
							}
						}
						if len(fields) >= 4 {
							job.stats.FinishReason = fields[3]
						}
						if len(fields) >= 5 {
							if ms, err := strconv.ParseFloat(fields[4], 64); err == nil && ms >= 0 {
								job.stats.GenMs = ms
							}
						}
						p.finishJob(job, job.cbErr)
					}
				}
			}
		case strings.HasPrefix(line, "ERR "):
			log.Printf("[engine] %s", line)
		}
	}

	err := p.stdout.Err()
	if err == nil {
		err = errors.New("engine process exited unexpectedly")
	}
	p.mu.Lock()
	p.readerErr = err
	p.ready = false
	shouldRespawn := p.opts.AutoRestart && !p.closed
	oldCmd := p.cmd
	if p.soloJob != nil {
		j := p.soloJob
		p.soloJob = nil
		p.slots[0].busy = false
		j.done <- err
	}
	for slot, job := range p.active {
		delete(p.active, slot)
		p.slots[slot].busy = false
		job.done <- err
	}
	p.cond.Broadcast()
	p.mu.Unlock()

	if shouldRespawn {
		if oldCmd != nil {
			_ = oldCmd.Wait()
		}
		go p.respawnLoop()
	}
}

func (p *Process) deliverToken(job *activeJob, id int) {
	job.generatedIDs = append(job.generatedIDs, id)
	job.stats.GenTokens = len(job.generatedIDs)
	if job.cbErr != nil {
		return
	}
	if err := job.ctx.Err(); err != nil {
		job.cbErr = err
		p.sendCancel(job)
		return
	}
	if err := job.onToken(id); err != nil {
		job.cbErr = err
		p.sendCancel(job)
	}
}

func (p *Process) sendCancel(job *activeJob) {
	p.mu.Lock()
	if job.cancelSent || p.closed || !p.ready {
		p.mu.Unlock()
		return
	}
	job.cancelSent = true
	isSolo := job.solo
	slot := job.slot
	p.mu.Unlock()

	cmd := "STOP\n"
	if !isSolo {
		cmd = fmt.Sprintf("BSTOP %d\n", slot)
	}
	p.writeMu.Lock()
	_, _ = io.WriteString(p.stdin, cmd)
	p.writeMu.Unlock()
}

func (p *Process) finishJob(job *activeJob, err error) {
	if job.stats.GenMs == 0 && job.stats.GenTokens > 0 {
		elapsed := float64(time.Since(job.tStart).Milliseconds()) - job.stats.PromptMs
		if elapsed > 0 {
			job.stats.GenMs = elapsed
		}
	}

	p.mu.Lock()
	if job.solo {
		p.soloJob = nil
	} else {
		delete(p.active, job.slot)
	}
	p.slots[job.slot].busy = false
	p.useClock++
	p.slots[job.slot].lastUse = p.useClock
	if err == nil {
		// Record the exact token sequence now resident in this slot's KV + GDN state.
		seq := make([]int, 0, len(job.promptIDs)+len(job.generatedIDs))
		seq = append(seq, job.promptIDs...)
		seq = append(seq, job.generatedIDs...)
		p.slots[job.slot].lastSeq = seq
		p.slots[job.slot].paramSig = job.paramSig
	} else {
		// On error/cancel, be conservative about resident sequence length.
		p.slots[job.slot].lastSeq = nil
	}
	p.cond.Broadcast()
	p.mu.Unlock()

	job.done <- err
}

// commonPrefixLen returns the number of leading token IDs identical between a and b.
func commonPrefixLen(a, b []int) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}

// isPrefixHit reports whether promptIDs can reuse slotSeq in Strata's recurrent+KV cache.
// In q4_serve_batch, a slot reuses its resident state when common >= fed && fed < len(promptIDs),
// where fed is len(slotSeq)-1 (last generated token wasn't fed yet) or len(slotSeq).
func isPrefixHit(slotSeq, promptIDs []int) (hit bool, matchLen int) {
	if len(slotSeq) == 0 || len(promptIDs) == 0 {
		return false, 0
	}
	common := commonPrefixLen(slotSeq, promptIDs)
	fed := len(slotSeq) - 1
	if fed <= 0 {
		return false, 0
	}
	if common >= fed && fed < len(promptIDs) {
		return true, fed
	}
	return false, 0
}

// canonicalParamSig returns a deterministic key=val signature for slot KV affinity.
func canonicalParamSig(params map[string]string) string {
	if len(params) == 0 {
		return ""
	}
	keys := make([]string, 0, len(params))
	for k := range params {
		keys = append(keys, k)
	}
	// Simple insertion sort (tiny map, avoids importing sort just for this).
	for i := 1; i < len(keys); i++ {
		for j := i; j > 0 && keys[j] < keys[j-1]; j-- {
			keys[j], keys[j-1] = keys[j-1], keys[j]
		}
	}
	var b strings.Builder
	for i, k := range keys {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(k)
		b.WriteByte('=')
		b.WriteString(params[k])
	}
	return b.String()
}

// ValidateParam checks that a forwarded --serve key=value token is safe for the line protocol.
func ValidateParam(k, v string) error {
	if k == "" || v == "" {
		return errors.New("engine parameter key and value must be non-empty")
	}
	for i := 0; i < len(k); i++ {
		c := k[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') {
			return fmt.Errorf("invalid engine parameter key %q", k)
		}
	}
	switch k {
	case "temperature", "top_p", "min_p", "top_k", "seed", "penalty_repeat", "penalty_freq", "penalty_present", "penalty_last_n", "pin", "hold", "image", "slot_read":
		return fmt.Errorf("engine parameter %q is managed by standard OpenAI fields", k)
	}
	for i := 0; i < len(v); i++ {
		c := v[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-' || c == ':') {
			return fmt.Errorf("invalid engine parameter value %q for key %q", v, k)
		}
	}
	return nil
}

// pickSlotLocked chooses the best free slot using prefix-affinity first, then empty, then LRU.
// If forceSolo is true (e.g. vision requests), waits until all slots are idle and runs GEN on slot 0.
// Must be called with p.mu held.
func (p *Process) pickSlotLocked(promptIDs []int, forceSolo bool, paramSig string) (slot int, useSolo bool, ok bool) {
	if p.soloJob != nil || p.soloPending {
		return -1, false, false
	}
	if forceSolo {
		if len(p.active) > 0 {
			return -1, false, false
		}
		return 0, true, true
	}

	bestHitSlot := -1
	bestHitLen := -1
	emptySlot := -1
	lruSlot := -1
	var lruTime uint64 = ^uint64(0)

	for i := 0; i < p.batchSlots; i++ {
		if p.slots[i].busy {
			continue
		}
		if p.slots[i].paramSig == paramSig {
			if hit, mlen := isPrefixHit(p.slots[i].lastSeq, promptIDs); hit && mlen > bestHitLen {
				bestHitSlot = i
				bestHitLen = mlen
			}
		}
		if len(p.slots[i].lastSeq) == 0 && emptySlot == -1 {
			emptySlot = i
		}
		if p.slots[i].lastUse < lruTime {
			lruTime = p.slots[i].lastUse
			lruSlot = i
		}
	}

	if bestHitSlot != -1 {
		slot = bestHitSlot
	} else if emptySlot != -1 {
		slot = emptySlot
	} else if lruSlot != -1 {
		slot = lruSlot
	} else {
		return -1, false, false
	}

	// Single-slot servers always use GEN.
	if p.batchSlots == 1 {
		return 0, true, true
	}

	// Hybrid solo fast-path: if no slots are busy, no other request is queued behind us,
	// and either slot 0 was chosen or no other slot had a KV prefix hit, run GEN on slot 0
	// so the engine activates MTP/DFlash speculative decoding!
	if p.soloFastPath && len(p.active) == 0 && p.waiters == 0 {
		if slot == 0 || bestHitSlot == -1 {
			return 0, true, true
		}
	}

	return slot, false, true
}

// Info returns startup metadata reported by the engine.
func (p *Process) Info() Info {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.info
}

// Ready reports whether the engine is alive and ready for requests.
func (p *Process) Ready() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.ready && !p.closed
}

// Generate dispatches a request using prefix-affinity slot selection and streams token IDs.
func (p *Process) Generate(ctx context.Context, params GenParams, onToken func(tokenID int) error) (GenStats, error) {
	if len(params.PromptIDs) == 0 {
		return GenStats{}, errors.New("empty prompt")
	}
	if params.MaxTokens <= 0 {
		params.MaxTokens = 512
	}
	if params.TopP <= 0 {
		params.TopP = 1.0
	}
	if params.MinP <= 0 {
		params.MinP = 0.005
	}
	if params.Seed == 0 {
		params.Seed = 42
	}

	paramSig := canonicalParamSig(params.ExtraParams)
	for k, v := range params.ExtraParams {
		if err := ValidateParam(k, v); err != nil {
			return GenStats{}, err
		}
	}

	// Acquire a slot (waiting cleanly if all slots are busy or solo GEN is running).
	p.mu.Lock()
	p.waiters++
	if p.soloPending {
		// Another request is waiting in the solo burst-coalescing window; wake it
		// immediately so simultaneous requests enter concurrent BGEN together.
		p.cond.Broadcast()
	}
	stopWatch := context.AfterFunc(ctx, func() {
		p.mu.Lock()
		p.cond.Broadcast()
		p.mu.Unlock()
	})
	forceSolo := len(params.Images) > 0
	var slot int
	var useSolo bool
	var coalesced bool
	for {
		if p.closed || !p.ready {
			p.waiters--
			p.mu.Unlock()
			stopWatch()
			return GenStats{}, errors.New("engine is not ready")
		}
		if err := ctx.Err(); err != nil {
			p.waiters--
			p.mu.Unlock()
			stopWatch()
			return GenStats{}, err
		}
		var ok bool
		// Temporarily exclude ourselves from waiters when evaluating soloFastPath.
		p.waiters--
		slot, useSolo, ok = p.pickSlotLocked(params.PromptIDs, forceSolo, paramSig)
		if ok {
			if useSolo && !forceSolo && !coalesced && p.batchSlots > 1 && p.opts.SoloCoalesce > 0 {
				// Hold briefly before committing an idle multi-slot engine to exclusive
				// solo GEN so simultaneous multi-agent bursts enter concurrent BGEN
				// instead of head-of-line stalling behind request #1.
				coalesced = true
				p.waiters++
				p.soloPending = true
				var timerFired bool
				timer := time.AfterFunc(p.opts.SoloCoalesce, func() {
					p.mu.Lock()
					timerFired = true
					p.cond.Broadcast()
					p.mu.Unlock()
				})
				for !timerFired && p.waiters <= 1 && !p.closed && p.ready && ctx.Err() == nil {
					p.cond.Wait()
				}
				timer.Stop()
				p.soloPending = false
				p.cond.Broadcast()
				continue
			}
			break
		}
		p.waiters++
		p.cond.Wait()
	}
	stopWatch()

	job := &activeJob{
		slot:      slot,
		solo:      useSolo,
		paramSig:  paramSig,
		ctx:       ctx,
		promptIDs: params.PromptIDs,
		onToken:   onToken,
		stats: GenStats{
			PromptTokens: len(params.PromptIDs),
			Slot:         slot,
			UsedSoloFast: useSolo,
		},
		tStart: time.Now(),
		done:   make(chan error, 1),
	}
	p.slots[slot].busy = true
	if useSolo {
		p.soloJob = job
	} else {
		p.active[slot] = job
	}
	info := p.info
	p.mu.Unlock()

	// Build GEN or BGEN command line.
	var b strings.Builder
	b.Grow(len(params.PromptIDs)*6 + 192)
	if useSolo {
		fmt.Fprintf(&b, "GEN %d ", params.MaxTokens)
	} else {
		fmt.Fprintf(&b, "BGEN %d %d ", slot, params.MaxTokens)
		if info.SupportsHold {
			b.WriteString("slot_read=1 ")
		}
	}

	hasPenalty := (params.RepeatPenalty > 0 && params.RepeatPenalty != 1.0) || params.FreqPenalty != 0 || params.PresencePenalty != 0
	if !info.SupportsHold || params.Temperature > 0 || hasPenalty {
		fmt.Fprintf(&b, "temperature=%.4f top_p=%.4f min_p=%.4f ", params.Temperature, params.TopP, params.MinP)
		if params.TopK > 0 {
			tk := params.TopK
			if info.IsQ4Lite && tk > 64 {
				tk = 64
			}
			fmt.Fprintf(&b, "top_k=%d ", tk)
		} else if !info.IsQ4Lite {
			b.WriteString("top_k=0 ")
		}
		fmt.Fprintf(&b, "seed=%d ", params.Seed)
	}
	if params.RepeatPenalty > 0 && params.RepeatPenalty != 1.0 {
		fmt.Fprintf(&b, "penalty_repeat=%.4f ", params.RepeatPenalty)
	}
	if params.FreqPenalty != 0 {
		fmt.Fprintf(&b, "penalty_freq=%.4f ", params.FreqPenalty)
	}
	if params.PresencePenalty != 0 {
		fmt.Fprintf(&b, "penalty_present=%.4f ", params.PresencePenalty)
	}
	if params.RepeatLastN > 0 {
		fmt.Fprintf(&b, "penalty_last_n=%d ", params.RepeatLastN)
	}
	if len(params.ExtraParams) > 0 {
		keys := make([]string, 0, len(params.ExtraParams))
		for k := range params.ExtraParams {
			keys = append(keys, k)
		}
		for i := 1; i < len(keys); i++ {
			for j := i; j > 0 && keys[j] < keys[j-1]; j-- {
				keys[j], keys[j-1] = keys[j-1], keys[j]
			}
		}
		for _, k := range keys {
			fmt.Fprintf(&b, "%s=%s ", k, params.ExtraParams[k])
		}
	}
	if info.SupportsHold && params.PinTokens > 0 && params.PinTokens < len(params.PromptIDs) {
		fmt.Fprintf(&b, "pin=%d ", params.PinTokens)
	}
	if params.HoldTokens > 0 && params.HoldTokenID >= 0 && ((useSolo && info.SupportsHold) || (!useSolo && info.SupportsHoldBatch)) {
		fmt.Fprintf(&b, "hold=%d:%d ", params.HoldTokens, params.HoldTokenID)
	}
	for _, img := range params.Images {
		fmt.Fprintf(&b, "image=%s ", pctEncodePath(img))
	}
	for i, id := range params.PromptIDs {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(id))
	}
	b.WriteByte('\n')

	// Cancel watcher while the request is in flight on the GPU.
	cancelWatch := context.AfterFunc(ctx, func() {
		p.sendCancel(job)
	})
	defer cancelWatch()

	p.writeMu.Lock()
	_, werr := io.WriteString(p.stdin, b.String())
	p.writeMu.Unlock()
	if werr != nil {
		p.mu.Lock()
		p.ready = false
		if useSolo {
			p.soloJob = nil
		} else {
			delete(p.active, slot)
		}
		p.slots[slot].busy = false
		p.cond.Broadcast()
		p.mu.Unlock()
		return GenStats{}, fmt.Errorf("write engine command: %w", werr)
	}

	err := <-job.done
	return job.stats, err
}

func pctEncodePath(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == ' ' || c == '%' || c == '=' || c == '\t' || c == '\n' || c == '\r' {
			fmt.Fprintf(&b, "%%%02X", c)
		} else {
			b.WriteByte(c)
		}
	}
	return b.String()
}

// Close sends QUIT and waits for the engine process to exit.
func (p *Process) Close() error {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil
	}
	p.closed = true
	p.ready = false
	cmd := p.cmd
	stdin := p.stdin
	p.cond.Broadcast()
	p.mu.Unlock()

	if stdin != nil {
		p.writeMu.Lock()
		_, _ = io.WriteString(stdin, "QUIT\n")
		_ = stdin.Close()
		p.writeMu.Unlock()
	}
	if cmd != nil {
		return cmd.Wait()
	}
	return nil
}
