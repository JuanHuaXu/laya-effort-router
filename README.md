# laya-effort-router

Pre-prefill thinking-level (`off` vs `medium`) router and transparent OpenAI-compatible proxy powered by **Qwen3.8 PLE n-gram embeddings** (read-only GGUF `mmap`, ~4–8 ms/prompt on CPU) and optional frozen **Laya** (`mmBERT`) hidden states (**0% GPU VRAM**, **0 / 2,717** Laya native retention loss).

## Architecture & Inference Engines

- **Upstream LLM Inference Engine**: Any OpenAI-compatible server exposing `/v1/chat/completions` and accepting `reasoning_effort` (`"off"` / `"medium"`). Built and verified with **Strata** serving **Qwen3.8-Flash-Next** (GGUF with an IQ4_NL `per_layer_token_embd.weight` PLE table), and compatible with `llama.cpp` (`llama-server`) or any other OpenAI-compatible backend that honors `reasoning_effort`.
- **Router Runtime**: **PyTorch (CPU FP32)** for `convaiinnovations/laya` (`mmBERT` encoder) + pure NumPy / read-only `mmap` IQ4_NL lookups into the local GGUF PLE table, served via Python's stdlib `ThreadingHTTPServer` (**0 GB GPU VRAM**, no web-framework dependencies).

## Features

- **Pre-prefill routing**: Decides `reasoning_effort` *before* prefill starts using read-only `mmap` lookups into Qwen3.8's `per_layer_token_embd.weight` (IQ4_NL GGUF) + optional frozen Laya encoder states.
- **Two operating modes**:
  - `blend` (default): 50/50 ensemble of Multi-Scale PLE MLP + 4-head Attention-Pooled PLE + Laya 768-D (~44–71 ms on CPU). Matches `always_medium` downstream accuracy on blind evals while cutting ~41–59% of completion tokens.
  - `ple_only`: Multi-Scale PLE MLP alone (~1–8 ms on CPU, ~350 MB RAM, zero Laya forward pass, ~75% completion token savings).
- **256K-context safe**: Handles OpenAI `messages` lists in O(1) time by routing on the active user turn (with short follow-up context), and pre-slices giant raw strings (head + tail) before tokenization.
- **Transparent always-auto OpenAI proxy**: Point any OpenAI-compatible client at `http://<host>:<port>/v1`. Supports `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE + non-streaming, chunked & gzip bodies, CORS), `POST /v1/route/effort`, and `POST /v1/decide`.

## Installation

```bash
pip install -e .
# For blend mode (requires Python >=3.10 and Laya):
pip install -e ".[laya]"
```

**What `pip` installs vs. what you bring separately:**
- **Installed by `pip`**: the `laya-effort-router` package/CLI and its Python runtime (`numpy`, `torch`, `tokenizers`, plus `laya` and its Hugging Face dependencies with `.[laya]`).
- **Installed/provided separately**:
  1. Your upstream LLM inference engine (**Strata** or `llama.cpp` `llama-server`) running on `LAYA_ROUTER_UPSTREAM`.
  2. The local **Qwen3.8-Flash-Next GGUF** file containing `per_layer_token_embd.weight` and its tokenizer directory (`vocab.json`, `merges.txt`).
  3. Saved router artifact weights (`LAYA_ROUTER_BLEND_DIR` / `LAYA_ROUTER_PLE_DIR`), trained via `EffortRouter.fit(...)` or downloaded separately.

## Running the Proxy

Download the pre-trained router artifacts from [Release `v0.1.0`](https://github.com/JuanHuaXu/laya-effort-router/releases/tag/v0.1.0):

```bash
gh release download v0.1.0 --repo JuanHuaXu/laya-effort-router --dir ./artifacts
(cd ./artifacts && shasum -a 256 -c SHA256SUMS.txt && tar -xzf h13d-router-artifact.tar.gz && tar -xzf h13a-ple-only-artifact.tar.gz)
```

Configure paths via environment variables or CLI flags (no config files committed):

```bash
export LAYA_ROUTER_GGUF=/path/to/Qwen3.8-Flash-Next-00002-of-00004.gguf
export LAYA_ROUTER_TOKENIZER_DIR=/path/to/tokenizer
export LAYA_ROUTER_PLE_DIR=/path/to/h13a-ple-only-artifact
export LAYA_ROUTER_BLEND_DIR=/path/to/h13d-router-artifact
export LAYA_ROUTER_UPSTREAM=http://127.0.0.1:11434

laya-effort-router --host 127.0.0.1 --port 11435 --mode blend --threads 16
```

### Endpoints

| Method & Path | Description |
| --- | --- |
| `GET /health` | Status, mode, thresholds, and process RSS |
| `GET /v1/models` | Pass-through to upstream OpenAI server |
| `POST /v1/chat/completions` | Always-auto proxy: sets `reasoning_effort` to Laya's decision and streams from upstream |
| `POST /v1/route/effort` | Sidecar decision API (`{"messages": [...]}` or `{"prompt": "..."}`) |
| `POST /v1/decide` | General Laya `Agent.predict` API (available when `blend` mode loads Laya) |

Every proxied response includes `X-Laya-Effort`, `X-Laya-Prob-Medium`, `X-Laya-Route-Ms`, and `X-Laya-Mode` headers.

## Training Your Own Router Artifact

```python
from pathlib import Path
import laya
from laya_effort_router import EffortRouter, PLEExtractor

agent = laya.load("multilingual", device="cpu")
with PLEExtractor(Path("/path/to/model.gguf"), Path("/path/to/tokenizer")) as ple:
    router = EffortRouter.fit(train_prompts, train_labels, ple, laya_agent=agent, mode="blend")
    router.save(Path("./artifacts/blend-router"))
```
