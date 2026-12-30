# Run Book: llm-vllm

This deployment serves text models with vLLM 0.33.0. One process serves the
OpenAI chat surface and the log-probability surface on one
port. The full-vocabulary tap is version-pinned, so the server refuses to
start on any other vllm version.

## Score output

`GET /info` advertises `compact_format` as `compact-v3`. To retain N tokens
per prefill or decode position, send `"compact_format":"compact-v3"` and
`"top_k_logprobs":N` in `POST /score`. N must be an integer from 1 through
the model vocabulary size. Omit both fields for the full float32 matrix.
Sampling `top_k` has no effect on the output layout.

Each compact row stores N int32 token IDs ranked by decreasing score,
N original float32 log probabilities, the omitted probability mass and
the full vocabulary mean log probability. Ties prefer smaller token IDs.
The row takes `8*N + 8` bytes.

The engine still returns all scores to the adapter for the mean and
omitted mass. The adapter reduces blocks before writing. The prefill tap
can still hold full prompt tensors in host memory.

## Model parameters

The table holds the launch parameters per model. Every value not named stays
at the deployment default. Read a model's row against the same row in the
other engine run books. A mismatch between engines is the first suspect when
a comparison fails.

| model | revision | cards | `SERVE_VLLM_GPU_MEM` | `SERVE_VLLM_MAX_BATCHED_TOKENS` | `SERVE_VLLM_MAX_MODEL_LEN` | dtype | sampling (recommended) |
|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` | 1 | 0.35 | 2048 | unset | bfloat16 | temperature 0.6, top_p 0.95, top_k 20 |
| deepseek-ai/DeepSeek-V2-Lite | `604d5664dddd88a0433dbae533b7fe9472482de0` | 2 | 0.60 | 1024 | unset | bfloat16 | temperature 0.3, top_p 0.95 |
| state-spaces/mamba-2.8b-hf | `96c48e0292b63f5346b6d30061af2551f7101e26` | 1 | 0.35 | 2048 | unset | bfloat16 | temperature 0.7, top_p 0.9, repetition_penalty 1.2 |

One stack serves every model: CPython 3.12, vLLM 0.33.0, the torch build that
carries sm_120, and the transformers line the vLLM 0.33.0 resolver takes. The
seed arrives with the request; 42 is the convention.

## Server: NVIDIA RTX 5090 (sm_120)

### Environment

CPython 3.12.

```bash
# networked host
uv venv /scratch/serve-vllm-venv --python 3.12
uv pip install --python /scratch/serve-vllm-venv/bin/python "vllm==0.33.0"

# offline host: rebuild the closure, then install from it
./make_wheels.sh
/scratch/serve-vllm-venv/bin/pip install --no-index --no-cache-dir \
  --find-links ./wheels "vllm==0.33.0"
```

Verify: `/scratch/serve-vllm-venv/bin/python -c "import vllm; print(vllm.__version__)"` prints `0.33.0`.

Run long installs inside tmux; an ssh drop then costs nothing. Export
`UV_CACHE_DIR=/workspace/uvcache` and `UV_HTTP_TIMEOUT=600` in the same
shell and verify with `ls -d /workspace/uvcache` after the first download.
Where PyPI stalls, retry with
`--index-url https://mirrors.aliyun.com/pypi/simple/`.

The torch build must carry sm_120. The vLLM 0.33.0 resolver pairs one on its
own. A torch without Blackwell support dies at the first prefill on these
cards.

### Layout

```text
/opt/engines/llm-vllm     this directory
/models/<model>           weights; the tokenizer is read from here and nowhere else
```

### Transfer

Push and pull over the provider-mapped ssh port. rsync makes no parent
directories and drops execute bits; `--partial` resumes an interrupted
transfer. The excludes keep `__pycache__` and `.DS_Store` off the box.

```bash
mkdir -p /opt/engines/llm-vllm
rsync -a --partial -e "ssh -p $PORT" \
  --exclude __pycache__ --exclude .DS_Store --exclude wheels \
  ./llm-vllm/ user@$HOST:/opt/engines/llm-vllm/
ssh -p $PORT user@$HOST 'chmod +x /opt/engines/llm-vllm/*.sh'
rsync -a --partial -e "ssh -p $PORT" user@$HOST:/outputs/ ./outputs/
```

The engine push leaves the wheel closure out. A networked host builds
its venv from the index and never reads it. Push the closure only to a
host that must install offline; `serve.sh` fills a missing venv from
it on first start:

```bash
rsync -a --partial -e "ssh -p $PORT" ./llm-vllm/wheels/ \
  user@$HOST:/opt/engines/llm-vllm/wheels/
```

A networked host downloads the model itself. On vast, huggingface.co
times out, so the download goes through the mirror endpoint. Otherwise
push the snapshot from the local hub cache; `--copy-links` resolves the
cache's blob symlinks into real files:

```bash
HF_HUB_DISABLE_TELEMETRY=1 \
HF_ENDPOINT=https://hf-mirror.com \
  hf download <org>/<model> --revision <rev> --local-dir /models/<model>
rsync -a --partial --copy-links -e "ssh -p $PORT" \
  ~/.cache/huggingface/hub/models--<org>--<model>/snapshots/<rev>/ \
  user@$HOST:/models/<model>/
```

Verify: the revision matches the model table's pin and the file list
matches the source.

### Start

```bash
SERVE_PYTHON=/scratch/serve-vllm-venv/bin/python \
  ./serve.sh --port 8090 --model /models/Qwen3-0.6B --device cuda
```

Prefix caching is disabled in the server. A cache hit would leave the
requested rows of the cached prefix never computed.

### Parameters

| variable | default | effect |
|---|---|---|
| `SERVE_PYTHON` | ambient python3 | interpreter that has vllm. Set it when the venv is not at the default path. |
| `SERVE_VENV` | `/scratch/serve-vllm-venv` | offline venv location. |
| `SERVE_VLLM_GPU_MEM` | `0.35` | `gpu_memory_utilization`. Headroom is needed for the log-probability pass. |
| `SERVE_VLLM_MAX_BATCHED_TOKENS` | `2048` | caps the per-step transient of that pass. |
| `SERVE_VLLM_MAX_MODEL_LEN` | engine config | caps `max_model_len`, and with it the reserved KV cache. |
| `SERVE_VLLM_DTYPE` | engine auto | compute dtype, for example `float32` for a cross-check. |
| `SERVE_VLLM_MOE_BACKEND` | `triton` | MoE backend. `auto` picks flashinfer's cutlass MoE on Blackwell, whose JIT needs nvcc and dies at init on hosts without it. |
| `SERVE_MODEL_ID` / `SERVE_MODEL_REVISION` | derived | override the reported identity. |
| `VLLM_NO_USAGE_STATS` | `1`, set by the server | vLLM's usage report to its developers, and its local copy in `~/.config/vllm/usage_stats.json`. `1` turns both off. The server replaces any other value. |

## Models

### Qwen/Qwen3-0.6B

One card. The default parameters need nothing.

### deepseek-ai/DeepSeek-V2-Lite

bf16, 29.3 GB. It needs both cards; the engine opens tensor parallel over
every visible card.

```bash
SERVE_VLLM_GPU_MEM=0.60 SERVE_VLLM_MAX_BATCHED_TOKENS=1024 \
SERVE_VLLM_MAX_MODEL_LEN=16384 \
  ./serve.sh --port 8090 --model /models/DeepSeek-V2-Lite --device cuda
```

Both directions fail. A higher memory setting fills the card and the
full-vocabulary top-k of the log-probability pass dies out of memory
(verified on the 0.32 line: 0.70 leaves 803 MB free where the top-k over
a 1024-token chunk needs about 1 GB). A lower setting falls under the
per-card weights, 14.65 GB. `SERVE_VLLM_MAX_MODEL_LEN=16384` shrinks the
engine's KV floor from 163,840 tokens to a few hundred MB, and every
workload here stays under 16k tokens. The same memory setting serves every
launch of this model:

```bash
SERVE_VLLM_GPU_MEM=0.60 SERVE_VLLM_MAX_MODEL_LEN=16384 \
  ./serve.sh --port 8090 --model /models/DeepSeek-V2-Lite --device cuda
```

### state-spaces/mamba-2.8b-hf

One card. The mamba backend caps the total context of a decode; the
measured limit is about 2046 tokens (prompt plus generated), whatever
`max_model_len` says. Keep prompt plus generation under 2040.

## Check

One curl per model, each carrying its table row's sampling.

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3-0.6B",
       "messages": [{"role": "user", "content": "ping"}],
       "max_tokens": 50,
       "temperature": 0.6, "top_p": 0.95, "top_k": 20}' \
  | python3 -m json.tool

curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "deepseek-ai/DeepSeek-V2-Lite",
       "messages": [{"role": "user", "content": "ping"}],
       "max_tokens": 50,
       "temperature": 0.3, "top_p": 0.95}' \
  | python3 -m json.tool

curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "state-spaces/mamba-2.8b-hf",
       "messages": [{"role": "user", "content": "ping"}],
       "max_tokens": 50,
       "temperature": 0.7, "top_p": 0.9,
       "repetition_penalty": 1.2}' \
  | python3 -m json.tool
```

The `model` field must equal one of the aliases the server prints in its
log (`/info` names them: the checkpoint id and the weights path).
