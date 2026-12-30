# Run Book: llm-sglang

This deployment serves text models with SGLang 0.5.23. One process serves the
OpenAI chat surface and the log-probability surface on one
port. A patch layer (`sitecustomize.py`) stashes full or compact
log-softmax rows of the raw logits at engine-internal entry points, so the
reported rows are pre-sampler. The launcher installs the patch layer into the
engine venv, so every engine worker loads it.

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

The scheduler reduces scores on the device before writing the stash.
One score request owns the stash directory at a time. Start one server
per stash directory. Restart with the updated launcher and patch together.

## Model parameters

The table holds the launch parameters per model. Read a model's row against
the same row in the other engine run books. A mismatch between engines is the
first suspect when a comparison fails.

| model | revision | cards | `SERVE_SGLANG_MEM_FRACTION` | `SERVE_SGLANG_MAX_PREFILL_TOKENS` | sampling (recommended) |
|---|---|---|---|---|---|
| Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` | 1 | 0.45 | 8192 | temperature 0.6, top_p 0.95, top_k 20 |
| deepseek-ai/DeepSeek-V2-Lite | `604d5664dddd88a0433dbae533b7fe9472482de0` | 2 | 0.70 | 12288 | temperature 0.3, top_p 0.95 |
| state-spaces/mamba-2.8b-hf | `96c48e0292b63f5346b6d30061af2551f7101e26` | 1 | default | default | temperature 0.7, top_p 0.9, repetition_penalty 1.2 |

One stack serves every model: CPython 3.12, sglang 0.5.23, torch 2.14.1,
sglang-kernel 0.4.10, flashinfer-python 0.7.2 and transformers 5.19.0, the
lines the sglang 0.5.23 resolver pairs. The seed arrives with the request.
42 is the convention.

## A100 CUDA 13 environment

LLM and OCR use the same SGLang environment. Start with the SGLang 0.5.23
Python 3.12 environment described below. Select its interpreter with
`SERVE_SGLANG_PYTHON`. Install the CUDA 13.0 compiler in that environment
once, and repeat this step if you recreate the environment.

```bash
: "${SERVE_SGLANG_PYTHON:?Set this to the Python executable in your SGLang environment}"
uv pip install --python "$SERVE_SGLANG_PYTHON" 'cuda-toolkit[nvcc,cccl]==13.0.3.0'
export CUDA_HOME="$("$SERVE_SGLANG_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13"
test -r "$CUDA_HOME/lib/libcudart.so.13" &&
  { test -e "$CUDA_HOME/lib/libcudart.so" || ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"; }
export PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
```

The wheel installs `libcudart.so.13`. The link supplies the name `-lcudart`
uses during compilation. Verify the environment before launching the server:

```bash
"$SERVE_SGLANG_PYTHON" -c 'import sglang; print(sglang.__version__)'
"$CUDA_HOME/bin/nvcc" --version
test "$CUDA_HOME/lib/libcudart.so" -ef "$CUDA_HOME/lib/libcudart.so.13"
```

## Server: NVIDIA RTX 5090 (sm_120)

### Environment

The interpreter is CPython 3.12. Both sglang deployments share one venv,
/root/serve-venv-sglang-ocr.

```bash
uv venv /root/serve-venv-sglang-ocr --python 3.12
uv pip install --python /root/serve-venv-sglang-ocr/bin/python "sglang==0.5.23" "flash-attn-4>=4.0.0b18"
```

Verify: `/root/serve-venv-sglang-ocr/bin/python -c "import sglang; print(sglang.__version__)"` prints `0.5.23`.

Run long installs inside tmux; an ssh drop then costs nothing. Export
`UV_CACHE_DIR=/workspace/uvcache` and `UV_HTTP_TIMEOUT=600` in the same
shell and verify with `ls -d /workspace/uvcache` after the first download.
Where PyPI stalls, retry with
`--index-url https://mirrors.aliyun.com/pypi/simple/`.

The resolver pairs the whole line at once. sglang requires a flash-attn-4
prerelease, which uv takes only as a direct requirement; `--prerelease=allow`
would pull other prereleases too. The flashinfer requirement carries
the cu13 extra, so the stack is CUDA 13. The torch wheel carries
sm_120. A torch without Blackwell support dies at the first prefill on these
cards. The kernel wheels link against this torch line and do not load against
another. The patch layer taps this line's internal entry points. They move
between lines, and a different line fails the log-probability requests while
the server keeps running.

### Layout

```text
/opt/engines/llm-sglang       this directory
/models/<model>               weights; the engine reads the tokenizer from here
/root/serve-venv-sglang-ocr      the engine venv, shared with ocr-sglang
<venv>/site-packages          the launcher refreshes the patch layer here on every start
```

### Transfer

Push and pull over the provider-mapped ssh port. rsync makes no parent
directories and drops execute bits; `--partial` resumes an interrupted
transfer. The excludes keep `__pycache__` and `.DS_Store` off the box.

```bash
mkdir -p /opt/engines/llm-sglang
rsync -a --partial -e "ssh -p $PORT" \
  --exclude __pycache__ --exclude .DS_Store \
  ./llm-sglang/ user@$HOST:/opt/engines/llm-sglang/
ssh -p $PORT user@$HOST 'chmod +x /opt/engines/llm-sglang/*.sh'
rsync -a --partial -e "ssh -p $PORT" user@$HOST:/outputs/ ./outputs/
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
SERVE_SGLANG_PYTHON=/root/serve-venv-sglang-ocr/bin/python \
  ./serve.sh --port 8090 --model /models/Qwen3-0.6B --device cuda
```

The patch layer must load in every engine process. The launcher ships it into
the venv's site-packages on every start: `sitecustomize.py` as itself, a copy
as `serve_sglang_patch.py`, and `serve_sglang_patch.pth` whose single line is
`import serve_sglang_patch`. A `.pth` file runs in every process the venv
starts, whatever the environment says, and that route reaches the scheduler
workers, whose environment the engine curates. A distribution-level
`sitecustomize.py` in the stdlib directory precedes any venv's site-packages
on `sys.path`, so site.py may import the distribution's file instead of the
venv's. The `.pth` route does not depend on winning that race. The launcher
refuses to overwrite a `sitecustomize.py` it does not recognize.

The launcher sets `SGLANG_ENABLE_JIT_DEEPGEMM=false`. The deep-gemm JIT needs
a build toolchain, and a serving host carries none. The triton kernels are
the supported path on this GPU. The launcher also sets
`SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0`, which disables DeepGEMM
for batch-invariant matrix multiplication. It raises the
soft file-descriptor limit to 65535, because the engine holds zmq sockets
plus one descriptor per queued connection and the 1024 default dies with
EMFILE mid-serve. It sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
The weights are local, and the engine must not reach for the hub.

CUDA generation and scoring share one engine with Triton attention,
scheduler overlap enabled and deterministic inference off. The server
forwards the seed, but this sampler does not guarantee per-request
reproducibility. Compare scores on identical frozen inputs.

Chunked prefill stays off because each intermediate chunk samples a
discarded token. During scored decode, the server verifies each row's
sequence length and sampled ID against the returned sequence. It permits
one extra forward at the next position when overlap schedules ahead.
The engine opens tensor parallel over every visible card, so
expose one card for the one-card models. The server binds 127.0.0.1 only. One
tiny warmup generation runs before the server listens, so the first real
request pays no compile and graph costs.

### Parameters

| variable | default | effect |
|---|---|---|
| `SERVE_SGLANG_PYTHON` | ambient python3 | interpreter that has sglang. The launcher tries it first, then a PATH python3. |
| `SERVE_SGLANG_DTYPE` | engine auto | compute dtype. `auto` maps a float32 checkpoint to float16; set `bfloat16` to match a bfloat16 reference. |
| `SERVE_SGLANG_MEM_FRACTION` | `0.45` | engine `mem_fraction_static`. Set it explicitly. The engine's own heuristic can go negative with chunked prefill off, and the fraction must cover the per-card weights. |
| `SERVE_SGLANG_MAX_PREFILL_TOKENS` | `8192` | engine `max_prefill_tokens`. The engine rejects a prompt longer than the window. |
| `SERVE_SGLANG_STASH_DIR` | `/scratch/serve-sglang-stash`, else `/tmp/serve-sglang-stash` | where the patch layer writes the requested score rows. The server collects and deletes them per request. |

## Models

### Qwen/Qwen3-0.6B

This model runs on one card. The launch parameters stay at the deployment
defaults. The sampling column holds the checkpoint's own `generation_config.json`
values.

### deepseek-ai/DeepSeek-V2-Lite

The weights are bf16, 29.3 GB in total. The model needs both cards, and the
engine opens tensor parallel over every visible card.

```bash
SERVE_SGLANG_MEM_FRACTION=0.70 SERVE_SGLANG_MAX_PREFILL_TOKENS=12288 \
  ./serve.sh --port 8090 --model /models/DeepSeek-V2-Lite --device cuda
```

Both variables are required. A lower memory fraction leaves the KV pool below
the per-card weight size, 14.65 GB, and the engine refuses to start. A
smaller prefill window rejects the longest workload prompt, about 8.5k ids.
The same variables serve every launch of this model:

```bash
SERVE_SGLANG_MEM_FRACTION=0.70 SERVE_SGLANG_MAX_PREFILL_TOKENS=12288 \
  ./serve.sh --port 8090 --model /models/DeepSeek-V2-Lite --device cuda
```

### state-spaces/mamba-2.8b-hf

This model runs on one card at the deployment defaults. The 0.5.23 line
needs no kernel build: the mamba kernels are in-tree triton, and the model
chain imports no `mamba_ssm` or `causal-conv1d`. The patch layer caps the
persistent matmul's pipeline stages on sm_120 (commit 4639952); the
uncapped kernel needs more shared memory than the card has.

One wall stayed open when the last box's rent ended: the warmup generation
died with a device-side assert at the embedding (`unquant.py`), the
sampler drawing a token id from the padded vocab region. The cause sits
engine-side; no deployment knob reaches it. Retry on the current box
before trusting this engine for the model.

## Check

One curl per model, each carrying its table row's sampling.

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen3-0.6B",
       "messages": [{"role": "user", "content": "ping"}],
       "max_tokens": 50,
       "temperature": 0.6, "top_p": 0.95, "top_k": 20}' \
  | python3 -m json.tool

curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "DeepSeek-V2-Lite",
       "messages": [{"role": "user", "content": "ping"}],
       "max_tokens": 50,
       "temperature": 0.3, "top_p": 0.95}' \
  | python3 -m json.tool

curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "mamba-2.8b-hf",
       "messages": [{"role": "user", "content": "ping"}],
       "max_tokens": 50,
       "temperature": 0.7, "top_p": 0.9,
       "repetition_penalty": 1.2}' \
  | python3 -m json.tool
```

The request's `model` field is ignored. The response names the identity the
server derived from the weights path. A hub-cache snapshot gives `org/name`.
A flat directory gives its basename.
