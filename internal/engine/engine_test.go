package engine

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

// TestHelperQ4LiteServer is invoked as a subprocess by TestQ4LiteWireProtocol to emulate
// strata-q4-lite --serve --parallel 4 over real stdin/stdout pipes.
func TestHelperQ4LiteServer(t *testing.T) {
	if os.Getenv("STRATA_FAKE_Q4LITE") != "1" {
		return
	}
	fmt.Println("INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite session_reuse=1 spec=mtp batch_slots=4")
	fmt.Println("READY 65536 stop")

	sc := bufio.NewScanner(os.Stdin)
	var lastSlot0 []int
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		switch {
		case line == "QUIT":
			os.Exit(0)
		case strings.HasPrefix(line, "GEN "):
			fields := strings.Fields(line)
			ids := parseCSV(fields[len(fields)-1])
			reused := 0
			if len(lastSlot0) > 0 && commonPrefixLen(lastSlot0, ids) >= len(lastSlot0)-1 && len(lastSlot0)-1 < len(ids) {
				reused = len(lastSlot0) - 1
				fmt.Printf("RESUME %d\n", reused)
			}
			fmt.Printf("PP %d %d 12.5 4000.0\n", len(ids), len(ids))
			fmt.Println("T 42")
			fmt.Println("T 99")
			fmt.Printf("DONE 2 %d 12.5 8.0 stop 0 0 %d 0 0\n", len(ids), reused)
			lastSlot0 = append(append([]int{}, ids...), 42, 99)
		case strings.HasPrefix(line, "BGEN "):
			fields := strings.Fields(line)
			slot, _ := strconv.Atoi(fields[1])
			ids := parseCSV(fields[len(fields)-1])
			if dms, _ := strconv.Atoi(os.Getenv("STRATA_FAKE_BGEN_DELAY_MS")); dms > 0 {
				time.Sleep(time.Duration(dms) * time.Millisecond)
			}
			fmt.Printf("PP %d %d 10.0 5000.0\n", len(ids), len(ids))
			fmt.Printf("T %d\n", 100+slot)
			fmt.Printf("DONE 1 %d 10.0 0.0 stop 0 0 0 0 0\n", len(ids))
			fmt.Printf("BADM %d 1\n", slot)
			fmt.Printf("BT %d %d\n", slot, 200+slot)
			fmt.Printf("BDONE %d 2 stop 5.5\n", slot)
		}
	}
	os.Exit(0)
}

func parseCSV(s string) []int {
	parts := strings.Split(s, ",")
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		if v, err := strconv.Atoi(p); err == nil {
			out = append(out, v)
		}
	}
	return out
}

func TestQ4LiteWireProtocolSoloPrefixReuseAndBatch(t *testing.T) {
	t.Setenv("STRATA_FAKE_Q4LITE", "1")
	proc, err := Start(os.Args[0], "", []string{"-test.run=TestHelperQ4LiteServer", "--"}, Options{
		BatchSlots:   0, // auto-detect batch_slots=4 from INFO
		SoloFastPath: "auto",
	})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer proc.Close()

	info := proc.Info()
	if !info.IsQ4Lite || info.BatchSlots != 4 || info.MaxCtx != 65536 {
		t.Fatalf("unexpected Info: %+v", info)
	}

	// Turn 1: solo fast-path GEN on slot 0.
	var toks1 []int
	st1, err := proc.Generate(context.Background(), GenParams{
		PromptIDs: []int{1, 2, 3, 4},
		MaxTokens: 16,
	}, func(id int) error {
		toks1 = append(toks1, id)
		return nil
	})
	if err != nil {
		t.Fatalf("Turn 1 Generate: %v", err)
	}
	if !st1.UsedSoloFast || st1.CachedTokens != 0 || len(toks1) != 2 || toks1[0] != 42 || toks1[1] != 99 {
		t.Fatalf("unexpected Turn 1: stats=%+v toks=%v", st1, toks1)
	}

	// Turn 2: extends Turn 1 (1,2,3,4,42,99 + 5,6) -> MUST hit KV+GDN prefix cache (RESUME 5)!
	var toks2 []int
	st2, err := proc.Generate(context.Background(), GenParams{
		PromptIDs: []int{1, 2, 3, 4, 42, 99, 5, 6},
		MaxTokens: 16,
	}, func(id int) error {
		toks2 = append(toks2, id)
		return nil
	})
	if err != nil {
		t.Fatalf("Turn 2 Generate: %v", err)
	}
	if !st2.UsedSoloFast || st2.CachedTokens != 5 {
		t.Fatalf("expected solo fast-path with CachedTokens=5, got %+v", st2)
	}

	// Force BGEN path (disable soloFastPath) and verify T + DONE + BADM + BT + BDONE!
	proc.mu.Lock()
	proc.soloFastPath = false
	proc.mu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	var btoks []int
	stb, err := proc.Generate(ctx, GenParams{
		PromptIDs: []int{9, 8, 7},
		MaxTokens: 16,
	}, func(id int) error {
		btoks = append(btoks, id)
		return nil
	})
	if err != nil {
		t.Fatalf("BGEN Generate: %v", err)
	}
	if stb.UsedSoloFast || len(btoks) != 2 || btoks[0] != 100+stb.Slot || btoks[1] != 200+stb.Slot || stb.GenMs != 5.5 {
		t.Fatalf("unexpected BGEN result: stats=%+v toks=%v", stb, btoks)
	}
}

func TestPickSlotPrefixAffinityAndLRU(t *testing.T) {
	p := &Process{
		batchSlots:   3,
		soloFastPath: true,
		slots:        make([]slotState, 3),
		active:       make(map[int]*activeJob),
	}

	// Initially empty -> slot 0, solo fast-path active.
	slot, solo, ok := p.pickSlotLocked([]int{1, 2, 3, 4}, false, "")
	if !ok || slot != 0 || !solo {
		t.Fatalf("expected (0, true, true), got (%d, %v, %v)", slot, solo, ok)
	}

	// Simulate slot 0 holding convo A (len 5 -> fed 4) and slot 1 holding convo B (len 6 -> fed 5).
	p.slots[0] = slotState{lastSeq: []int{1, 2, 3, 4, 99}, lastUse: 2}
	p.slots[1] = slotState{lastSeq: []int{10, 20, 30, 40, 50, 88}, lastUse: 1, paramSig: "draft=dflash2"}
	p.slots[2] = slotState{lastSeq: []int{7, 8, 9, 10}, lastUse: 3}

	// Turn 2 of convo B extends slot 1 with matching paramSig -> MUST pick slot 1 (preserving slot 1's KV cache!).
	slot, solo, ok = p.pickSlotLocked([]int{10, 20, 30, 40, 50, 88, 60, 70}, false, "draft=dflash2")
	if !ok || slot != 1 || solo {
		t.Fatalf("expected prefix hit on slot 1 (solo=false), got (%d, %v, %v)", slot, solo, ok)
	}

	// Same prefix with a different paramSig MUST NOT hit slot 1 -> uses solo fast-path on slot 0.
	slot, solo, ok = p.pickSlotLocked([]int{10, 20, 30, 40, 50, 88, 60, 70}, false, "draft=mtp")
	if !ok || slot != 0 || !solo {
		t.Fatalf("expected paramSig mismatch to skip slot 1 hit and use solo slot 0, got (%d, %v, %v)", slot, solo, ok)
	}

	// Turn 2 of convo A extends slot 0 -> picks slot 0 AND uses solo fast-path (MTP/DFlash)!
	slot, solo, ok = p.pickSlotLocked([]int{1, 2, 3, 4, 99, 100}, false, "")
	if !ok || slot != 0 || !solo {
		t.Fatalf("expected prefix hit on slot 0 (solo=true), got (%d, %v, %v)", slot, solo, ok)
	}

	// Brand new convo C while slot 0 is busy -> should evict LRU free slot (slot 1, lastUse=1 < slot 2 lastUse=3).
	p.slots[0].busy = true
	p.active[0] = &activeJob{slot: 0}
	slot, solo, ok = p.pickSlotLocked([]int{500, 501, 502}, false, "")
	if !ok || slot != 1 || solo {
		t.Fatalf("expected LRU slot 1 (solo=false), got (%d, %v, %v)", slot, solo, ok)
	}

	// Vision request (forceSolo=true) must wait while any batch slot is active.
	_, _, ok = p.pickSlotLocked([]int{500, 501}, true, "")
	if ok {
		t.Fatalf("expected forceSolo=true to wait while slot 0 is active")
	}
}

func TestSoloCoalesceBurstAndSoloAndCancel(t *testing.T) {
	t.Setenv("STRATA_FAKE_Q4LITE", "1")
	t.Setenv("STRATA_FAKE_BGEN_DELAY_MS", "20")
	proc, err := Start(os.Args[0], "", []string{"-test.run=TestHelperQ4LiteServer", "--"}, Options{
		BatchSlots:   0, // auto-detect batch_slots=4 from INFO
		SoloFastPath: "auto",
		SoloCoalesce: 100 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer proc.Close()

	// 1) A genuinely solo request waits ~SoloCoalesce and runs via solo GEN.
	stSolo, err := proc.Generate(context.Background(), GenParams{
		PromptIDs: []int{1, 2, 3},
		MaxTokens: 8,
	}, func(int) error { return nil })
	if err != nil {
		t.Fatalf("solo Generate: %v", err)
	}
	if !stSolo.UsedSoloFast {
		t.Fatalf("expected lone request to use solo fast-path, got %+v", stSolo)
	}

	// 2) A 3-request burst arriving within the coalesce window must wake early
	//    and dispatch ALL requests via concurrent BGEN (zero solo head-of-line stall).
	tBurstStart := time.Now()
	var wg sync.WaitGroup
	stats := make([]GenStats, 3)
	errs := make([]error, 3)
	for i := 0; i < 3; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			if idx > 0 {
				time.Sleep(time.Duration(idx*3) * time.Millisecond)
			}
			stats[idx], errs[idx] = proc.Generate(context.Background(), GenParams{
				PromptIDs: []int{100 + idx, 200 + idx, 300 + idx},
				MaxTokens: 8,
			}, func(int) error { return nil })
		}(i)
	}
	wg.Wait()
	burstElapsed := time.Since(tBurstStart)
	for i := 0; i < 3; i++ {
		if errs[i] != nil {
			t.Fatalf("burst[%d] Generate: %v", i, errs[i])
		}
		if stats[i].UsedSoloFast {
			t.Fatalf("burst[%d] unexpectedly fell into solo GEN (head-of-line stall): %+v", i, stats[i])
		}
	}
	if burstElapsed >= 95*time.Millisecond {
		t.Fatalf("expected burst to wake immediately on 2nd arrival without waiting full coalesce window, took %s", burstElapsed)
	}

	// 3) Canceling a request during the coalesce window must fail promptly and
	//    leave soloPending clean so the next request succeeds normally.
	cctx, cancel := context.WithTimeout(context.Background(), 15*time.Millisecond)
	defer cancel()
	_, err = proc.Generate(cctx, GenParams{
		PromptIDs: []int{9, 9, 9},
		MaxTokens: 8,
	}, func(int) error { return nil })
	if err == nil {
		t.Fatalf("expected canceled request during coalesce window to return error")
	}

	stAfter, err := proc.Generate(context.Background(), GenParams{
		PromptIDs: []int{5, 6, 7},
		MaxTokens: 8,
	}, func(int) error { return nil })
	if err != nil {
		t.Fatalf("post-cancel Generate: %v", err)
	}
	if !stAfter.UsedSoloFast {
		t.Fatalf("expected post-cancel solo request to use solo fast-path, got %+v", stAfter)
	}
}
