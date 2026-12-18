# strata-openai

[![CI](https://github.com/NJannasch/strata-openai/actions/workflows/ci.yml/badge.svg)](https://github.com/NJannasch/strata-openai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Binary](https://img.shields.io/badge/binary-5.4%20MiB%20Go-f97316)](cmd/strata-openai)
[![Zero Deps](https://img.shields.io/badge/dependencies-Go%20stdlib%20only-10b981)](go.mod)
[![Blog](https://img.shields.io/badge/deep%20dive-njannasch.dev-38bdf8)](https://njannasch.dev/blog/strata-qwen4-35b-a3b-rtx5090-923tps/)

> **Drop-in OpenAI API & SSE server for bare-metal [Strata](https://github.com/NJannasch/Strata) CUDA engines — in one `5.4 MiB` zero-dependency Go binary.**

Single static Go binary. Zero Python at runtime. Zero Node.js. Zero VRAM overhead. Point any OpenAI SDK or coding agent (`nono-agent`, OpenCode, Codex, Cursor) straight at Strata's fastest CUDA kernels for **Qwen4-35B-A3B** (`256–923 tok/s`) and **Mistral 5 Nano 95B** (`132 tok/s`).

![strata-openai Architecture](docs/architecture.drawio.png)

---

## Why Does This Exist?

Strata compiles dedicated CUDA binaries tuned for specific model architectures (pushing **Qwen4-35B-A3B** to **`256.1 tok/s` at 256K context** on a 16 GB RTX 5060 Ti and **`923.3 tok/s` across 16 agents** on an RTX 5090).

However, **Strata's C++ binaries do not include an HTTP server.** When you pass `--serve`, the engine talks over a raw stdin/stdout pipe (`GEN` / `BGEN` comma-separated token IDs in, `T` / `BT` / `DONE` token IDs out), and Strata's official UI stack bundles a full Node.js desktop host.

**`strata-openai`** gives you a clean, `llama-server`-style HTTP endpoint (`/v1/chat/completions`, `/v1/models`, `/health`) in a **`5.4 MiB` static Go binary**:

- **No extra tokenizers to install:** Reads the BPE vocabulary directly from your existing `.gguf` file (or `tekken.json`).
- **Built for multi-turn agents (98.3% cache reuse):** Most OpenAI agent frameworks strip `<think>...</think>` (`reasoning_content`) on Turn 2+. Because 30 of Qwen4's 40 layers use recurrent GDN state, missing `<think>` tokens break prefix matching and force slow full re-prefills. `strata-openai`'s **Turn Replay Cache** remembers exact generated assistant tokens and replays them transparently so multi-turn tool loops hit **`98%+` KV+GDN cache reuse**.
- **Reliable tool calling (even when writing `.json` files):** Formats prompts byte-for-byte with Qwen4's `chat_template.jinja` and Mistral Tekken v15, and uses **JSON-Schema-aware XML parsing** so string arguments (like `write_file` writing a 12 KB JSON file) never accidentally parse into nested objects.
- **Peak solo speed + parallel swarms automatically:** Uses Strata's `GEN` fast-path when one request is active (so **RadixArk DFlash 2** or **MTP** speculative decoding runs at full speed) and seamlessly fans out across `BGEN <slot>` continuous-batching slots when multiple agents arrive together.

---

## Real-World Speed (Strata + `strata-openai`)

| GPU | Model & Quant | Mode & Context | Speed |
| --- | --- | --- | ---: |
| **RTX 5090 (32 GB)** | `Qwen4-35B-A3B` (`UD-Q4_K_XL`) | `16` parallel agents (`--batch 16`) | **`923.3 tok/s`** (`57.7 tok/s` / agent) |
| **RTX 5090 (32 GB)** | `Qwen4-35B-A3B` (`UD-Q4_K_XL`) | Solo + RadixArk DFlash 2 | **`557.5 tok/s`** (`+81%` vs `llama.cpp` MTP) |
| **RTX 5060 Ti (16 GB)** | `Qwen4-35B-A3B` (`UD-IQ2_S`) | `8` parallel agents (`--batch 8`) | **`414.3 tok/s`** (`51.8 tok/s` / agent) |
| **RTX 5060 Ti (16 GB)** | `Qwen4-35B-A3B` (`UD-IQ2_S`) | **Solo `256K` context (`--kv-grow`) + DFlash 2** | **`256.1 tok/s`** (peaks to `348 tok/s` on JSON/code) |
| **RTX 5090 (32 GB)** | `Mistral 5 Nano 95B-A7B` (`MXFP4`) | Solo + Adaptive MTP (`depth=3`) | **`132.4 tok/s`** |

---

## Quickstart in 3 Steps (with `NJannasch/Strata`)

Already have an Unsloth `Qwen4-35B-A3B` 2-shard GGUF (for example `UD-IQ2_S` for 16 GB GPUs or `UD-Q4_K_XL` for 32 GB GPUs)? You can keep your existing `.gguf` files in place—no re-downloading required.

### Step 1: Build `strata` and `strata-openai`

Use the [`NJannasch/Strata`](https://github.com/NJannasch/Strata) fork:
- On **CUDA 12.1 / 12.4 / 12.8+**, build from `main`.
- On **Ubuntu 24.04 stock CUDA 12.0 (`nvcc 12.0`)**, switch to branch [`fix/cuda12-build`](https://github.com/NJannasch/Strata/tree/fix/cuda12-build), which adds header shims for CUDA 12.0.

```bash
mkdir -p ~/strata-qwen4 && cd ~/strata-qwen4

# 1a. Clone & build the Strata C++ CUDA engine (set 89 for Ada, 86 for Ampere, 90/120 for Hopper/Blackwell)
git clone https://github.com/NJannasch/Strata.git src
# Optional if your system nvcc is CUDA 12.0:  git -C src checkout fix/cuda12-build
cmake -S src/engine -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build --target strata -j"$(nproc)"

# 1b. Build strata-openai (Go 1.22+, zero external dependencies)
git clone https://github.com/NJannasch/strata-openai.git
(cd strata-openai && CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o ~/strata-qwen4/strata-openai ./cmd/strata-openai)
```

### Step 2: Prepare the Model Index Once (~35 Seconds)

Strata reads your original Shard 2 (`00002-of-00002.gguf`, the 11 GiB PLE table) directly as-is, and creates a lightweight index directory (`model/pack`), a 40-layer trunk view (`model/trunk40.gguf`), and a neutral expert profile (`model/profile.bin`) from Shard 1 without re-quantizing any weights:

```bash
cd ~/strata-qwen4 && mkdir -p model
SHARD1=~/.cache/llama.cpp/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf

python3 src/terminal/tools/qwen4_split_gguf.py --gguf "$SHARD1" --out model/trunk40.gguf
python3 src/terminal/tools/iq_pack.py          --gguf "$SHARD1" --out model/pack
python3 src/terminal/tools/qwen4_neutral_profile.py model/profile.bin
```

*(Optional, recommended for 2x solo speed)* Pack the tiny ~213 MB **RadixArk DFlash 2** neural drafter (`tjm8874/Qwen4-35B-A3B-DFlash2` on Hugging Face) with `src/terminal/tools/dflash2_pack.py` into `model/qwen4-dflash2.pack`.

### Step 3: Start the OpenAI Server

Everything **before `--`** configures `strata-openai`; everything **after `--`** is passed straight to `strata`:

```bash
SHARD1=~/.cache/llama.cpp/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf
SHARD2=~/.cache/llama.cpp/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf

~/strata-qwen4/strata-openai \
  --listen :11433 \
  --bin ~/strata-qwen4/build/strata \
  --model "$SHARD1" \
  --pass-model-flag=false \
  --dialect qwen4 \
  --model-id qwen4-35b-a3b \
  --reasoning-effort low \
  -- \
  --pack ~/strata-qwen4/model/pack \
  --native ~/strata-qwen4/model/trunk40.gguf \
  --native-dense-gguf ~/strata-qwen4/model/trunk40.gguf \
  --ple-gguf "$SHARD2" --ple-io ram \
  --expert-cache auto --expert-profile ~/strata-qwen4/model/profile.bin --mmap-experts \
  --kv q4_0 --max-context 262144 --kv-grow --prefill 2048 \
  --conversation-cache-mib 10240 --conversation-cache-slots 8 --conversation-cache-min-free-mib 1024 \
  --spec 8 --vram-reserve-mib 256 \
  --draft dflash2 --draft-model ~/strata-qwen4/model/qwen4-dflash2.pack \
  --draft-tap block-input --draft-conf 0.15 --draft-cap 8 \
  --mtp-draft-vocab ~/strata-qwen4/src/terminal/data/draft_vocab_en.bin
```

Test it with `curl` or any OpenAI SDK:

```bash
curl http://localhost:11433/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Explain why 30 GDN + 10 attention layers keep 256K KV cache tiny."}],
    "stream": true
  }'
```

> **RAM tip for multi-agent setups:** If you run 4–8 agents taking turns on one 16 GB GPU, giving your Linux host/VM `32–36 GiB` of system RAM lets `--ple-io ram` (`11 GiB`) and `--conversation-cache-mib 10240` keep every agent's 30K+ token brain parked in DDR5 RAM (`~61 ms` swap time, zero NVMe swap wear). If your machine has `16 GiB` RAM, switch `--ple-io ram` to `--ple-io direct` (read-only from NVMe) and lower `--conversation-cache-mib`.

---

## More Engine Recipes

<details>
<summary><b>Qwen4-35B-A3B: 16-Agent Continuous Batching on 32 GB RTX 5090 (923 tok/s)</b></summary>

```bash
./strata-openai \
  --listen :8080 \
  --bin /path/to/strata \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --pass-model-flag=false \
  --dialect qwen4 \
  --model-id qwen4-35b-a3b \
  --batch-slots 16 \
  -- \
  --pack /path/to/pack \
  --native /path/to/trunk40.gguf \
  --native-dense-gguf /path/to/trunk40.gguf \
  --ple-gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --ple-io ram --expert-cache auto --expert-profile /path/to/profile.bin \
  --kv int8 --max-context 4096 --prefill 4096 --spec 2 --batch 16
```
</details>

<details>
<summary><b>Mistral 5 Nano 95B (strata-nemochonk): Solo Adaptive MTP on 32 GB RTX 5090 (132 tok/s)</b></summary>

Built from branch [`mistral5-nano-sm86`](https://github.com/NJannasch/Strata/tree/mistral5-nano-sm86) of `NJannasch/Strata`:

```bash
./strata-openai \
  --listen :8080 \
  --bin /path/to/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --dialect nemochonk \
  --model-id nemochonk-nano-95b \
  --reasoning-effort low \
  -- \
  --ctx 8704 --dense-quant q6all --stable --tp-wy 1 \
  --placement split --split-fast --cpu-q8 --cpu-threads 6 \
  --chunk 256 --stage-min 128 --stage-batch 4 --vram-reserve-gb 0.35 \
  --tp-mx-q8 0 --route-packet --split-early-cpu \
  --gpus 1 --cache-warm 64 --cache-budget 16 \
  --mtp 1 --mtp-depth 3 --mtp-floor 0.65
```
</details>

---

## CLI Reference

| Flag | Default | What It Does |
| --- | --- | --- |
| `--listen` | `:8080` | HTTP bind address (e.g. `:11433` or `127.0.0.1:8080`) |
| `--bin` | `strata-nemochonk` | Path to compiled Strata engine binary (`strata`, `strata-q4-lite`, or `strata-nemochonk`) |
| `--model` | *(required)* | Path to `.gguf` Shard 1 (used to load BPE vocabulary) or folder containing `tekken.json` |
| `--pass-model-flag` | `true` | Pass `--model <path>` to engine (`false` for Qwen4 `--pack` / `--native` mode) |
| `--model-id` | `nemochonk-nano-95b` | Model name returned by `GET /v1/models` |
| `--default-params` | `""` | Optional comma-separated Strata `--serve` `key=value` params forwarded on every request (e.g. `draft=dflash2`) |
| `--alias` | *(repeatable)* | Advertise an extra `/v1/models` alias forwarding custom `--serve` params (`model-id:k=v[,k2=v2]`, e.g. `qwen4-mtp:draft=mtp`) |
| `--dialect` | `auto` | Chat & tool template: `auto`, `qwen4` (ChatML + XML tools), or `nemochonk` (Mistral v15) |
| `--reasoning-effort` | `low` | Default thinking budget (`none`/`off`, `low`, `medium`, `high`, `max`/`xhigh`) |
| `--batch-slots` | `0` | Concurrent `BGEN` slots (`0` auto-detects from engine `INFO batch_slots`) |
| `--solo-fast-path` | `auto` | Dispatch single requests via `GEN` so DFlash 2 / MTP runs (`auto`, `true`, `false`) |
| `--solo-coalesce` | `10ms` | Hold an idle request briefly on multi-slot servers before exclusive solo `GEN` so simultaneous bursts batch via `BGEN` (`0` disables) |
| `--auto-restart` | `true` | Automatically respawn the Strata C++ subprocess if it exits unexpectedly |
| `--api-key` | `""` | Optional Bearer token required on `/v1/*` routes (`/health` stays unauthenticated) |

## Supported OpenAI Capabilities

- **Endpoints:** `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`
- **Streaming & Cancellation:** Full SSE (`stream: true`) with multi-byte UTF-8 safety, zero partial stop-token leakage, and instant `STOP` / `BSTOP` cancellation on client disconnect
- **Tools & Structured Outputs:** Parallel `tools`, `tool_choice` (`"auto"`, `"none"`, or forced function prefill), schema-aware XML parameter typing, and markdown-fence / trailing-comma JSON repair
- **Vision (`image_url`):** Base64 `data:image/...` URIs and local file paths staged automatically to Strata's `image=<path>` pipe parameter
- **Thinking Controls:** OpenAI `reasoning_effort` and `chat_template_kwargs.enable_thinking`, returning `reasoning_content` cleanly separate from `content`, with graceful `hold=<budget>` wrap-up so long reasoning never truncates the final answer
- **Cache Telemetry:** Reports reused KV+GDN tokens in both OpenAI `usage.prompt_tokens_details.cached_tokens` and `llama.cpp`-compatible `timings.cache_n`
- **Generic Engine Parameter Forwarding:** Forward arbitrary validated Strata `--serve` `key=value` options via `--default-params`, repeatable `--alias <id>:<k=v,...>` model aliases, or per-request `"engine_params": {...}` (with automatic KV slot separation per parameter set)

## Development & Tests

```bash
go vet ./...
go test -race -v ./...
```

## License

[MIT](LICENSE)
