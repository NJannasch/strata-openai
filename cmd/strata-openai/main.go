package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/NJannasch/strata-openai/internal/engine"
	"github.com/NJannasch/strata-openai/internal/openai"
	"github.com/NJannasch/strata-openai/internal/tekken"
)

type aliasList []openai.ModelAlias

func (a *aliasList) String() string { return "" }

func (a *aliasList) Set(spec string) error {
	id, rawParams, ok := strings.Cut(spec, ":")
	id = strings.TrimSpace(id)
	if !ok || id == "" {
		return fmt.Errorf("alias must be formatted as model-id:k=v[,k2=v2], got %q", spec)
	}
	params, err := parseParamPairs(rawParams)
	if err != nil {
		return fmt.Errorf("alias %q: %w", id, err)
	}
	*a = append(*a, openai.ModelAlias{ID: id, Params: params})
	return nil
}

func parseParamPairs(spec string) (map[string]string, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nil, nil
	}
	out := make(map[string]string)
	for _, pair := range strings.Split(spec, ",") {
		pair = strings.TrimSpace(pair)
		if pair == "" {
			continue
		}
		k, v, ok := strings.Cut(pair, "=")
		k = strings.TrimSpace(k)
		v = strings.TrimSpace(v)
		if !ok {
			return nil, fmt.Errorf("expected key=value, got %q", pair)
		}
		if err := engine.ValidateParam(k, v); err != nil {
			return nil, err
		}
		out[k] = v
	}
	return out, nil
}

func main() {
	listenAddr := flag.String("listen", ":8080", "HTTP listen address (e.g. :8080 or 127.0.0.1:8080)")
	binPath := flag.String("bin", "strata-nemochonk", "Path to strata-nemochonk binary")
	modelPath := flag.String("model", "", "Path to GGUF model file or HF checkpoint directory")
	modelID := flag.String("model-id", "nemochonk-nano-95b", "Model ID exposed in /v1/models")
	defaultParamsRaw := flag.String("default-params", "", "Optional comma-separated Strata --serve key=value params forwarded by default (e.g. draft=dflash2)")
	var aliases aliasList
	flag.Var(&aliases, "alias", "Repeatable model alias forwarding extra --serve params: model-id:k=v[,k2=v2]")
	dialect := flag.String("dialect", "auto", "Chat/tool dialect: auto, nemochonk (Mistral v15), or qwen4 (ChatML)")
	batchSlots := flag.Int("batch-slots", 0, "Concurrent BGEN batch slots (0 = auto-detect from engine INFO batch_slots)")
	soloFast := flag.String("solo-fast-path", "auto", "Use GEN on slot 0 when idle for MTP/DFlash speed: auto, true, or false")
	soloCoalesce := flag.Duration("solo-coalesce", 10*time.Millisecond, "Hold an idle request briefly before entering exclusive solo GEN so simultaneous bursts batch via BGEN (0 disables)")
	autoRestart := flag.Bool("auto-restart", true, "Automatically respawn the Strata engine process if it exits unexpectedly")
	passModel := flag.Bool("pass-model-flag", true, "Pass --model <path> to engine binary (set false for strata --pack/--native)")
	effort := flag.String("reasoning-effort", "low", "Default Mistral v15 reasoning_effort (low, high, max)")
	apiKey := flag.String("api-key", "", "Optional Bearer API key for /v1/* endpoints")
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "Usage: strata-openai --bin PATH --model PATH [options] [-- <strata-nemochonk flags...>]\n\nOptions:\n")
		flag.PrintDefaults()
	}
	flag.Parse()

	if *modelPath == "" {
		flag.Usage()
		os.Exit(2)
	}
	extraArgs := flag.Args()

	t0 := time.Now()
	tok, err := tekken.Load(*modelPath)
	if err != nil {
		log.Fatalf("load Tekken v15 tokenizer: %v", err)
	}
	numSpec := tok.NumSpecial
	if len(tok.SpecialText) > numSpec {
		numSpec = len(tok.SpecialText)
	}
	log.Printf("[tokenizer] loaded %d tokens (%d special) in %s", len(tok.VocabBytes), numSpec, time.Since(t0).Round(time.Millisecond))

	engModel := *modelPath
	if !*passModel {
		engModel = ""
	}
	proc, err := engine.Start(*binPath, engModel, extraArgs, engine.Options{
		BatchSlots:   *batchSlots,
		SoloFastPath: *soloFast,
		SoloCoalesce: *soloCoalesce,
		AutoRestart:  *autoRestart,
	})
	if err != nil {
		log.Fatalf("start strata-nemochonk: %v", err)
	}
	defer func() {
		log.Printf("[engine] shutting down...")
		_ = proc.Close()
	}()

	defaultParams, err := parseParamPairs(*defaultParamsRaw)
	if err != nil {
		log.Fatalf("invalid --default-params: %v", err)
	}

	srv := openai.NewServer(proc, tok, openai.Config{
		ModelID:         *modelID,
		DefaultParams:   defaultParams,
		Aliases:         aliases,
		Dialect:         *dialect,
		ReasoningEffort: *effort,
		APIKey:          *apiKey,
	})

	httpSrv := &http.Server{
		Addr:              *listenAddr,
		Handler:           srv.Handler(),
		ReadHeaderTimeout: 15 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	go func() {
		<-ctx.Done()
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = httpSrv.Shutdown(shutCtx)
	}()

	log.Printf("[http] listening on %s (model=%s, default reasoning_effort=%s)", *listenAddr, *modelID, *effort)
	if err := httpSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("http server: %v", err)
	}
}
