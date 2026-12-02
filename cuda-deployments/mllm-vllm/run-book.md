# Run Book: mllm-vllm

For A100 precision settings and measured kernel limits, see the [CUDA precision runbook](../precision-a100.md).

This deployment serves Qwen/Qwen3.8-27B with vLLM 0.33.0. The model runs the
native `qwen3_5` architecture; the units are short videos. One process serves
the full-vocabulary log-probability surface over both cards, one request at a
time.

## Model parameters

| model | revision | cards | dtype | sampling |
|---|---|---|---|---|
| Qwen/Qwen3.8-27B | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` | 2 (TP=2) | bfloat16 | temperature 1.0, top_p 0.95, top_k 20 |

The sampling values are the checkpoint's own `generation_config.json`. The
seed arrives with the request; 42 is the convention.

## Environment

The stack runs on CPython 3.12. An existing venv with these pins works;
point `SERVE_PYTHON` at it.

```bash
# networked host
uv venv /scratch/serve-vllm-venv --python 3.12
uv pip install --python /scratch/serve-vllm-venv/bin/python "vllm==0.33.0"
uv pip install --python /scratch/serve-vllm-venv/bin/python --no-deps \
  "torchvision==0.29.0" --index-url https://download.pytorch.org/whl/cu130
uv pip install --python /scratch/serve-vllm-venv/bin/python --no-deps torchcodec

# offline host: build the closure, then install from it
./make_wheels.sh
uv venv --seed /scratch/serve-vllm-venv --python 3.12
/scratch/serve-vllm-venv/bin/pip install --no-index --no-cache-dir \
  --find-links ./wheels "vllm==0.33.0" "torchvision==0.29.0+cu130" "torchcodec==0.17.0"
```

vllm 0.33.0 pairs with torch 2.14.0+cu130; torchvision 0.29.x pairs with
torch 2.14. torchcodec decodes the videos; the host needs FFmpeg 6 shared
libraries, and the closure does not carry them. The video processor (the HF
Qwen3VLProcessor, transformers 5.20.2) resolves in this venv.

`make_wheels.sh` builds the vllm 0.33.0 closure into `wheels/` for linux
x86_64, cp312. The exact pins live in `wheels-requirements.txt`, the same
closure as `llm-vllm`; only torchvision comes from the PyTorch cu130 index, the
build the networked recipe installs. The script downloads one wheel per pin,
eight in parallel, each with `--no-deps`. Files already present are skipped,
so a rerun resumes. Rerun the script until the two counts it prints match. The
repository does not carry `wheels/`.

Without `SERVE_PYTHON`, and with no ambient vllm, the launcher runs the offline
install itself, into `SERVE_VENV`.

### Layout

```text
/opt/engines/mllm-vllm           this directory
/models/Qwen/Qwen3.8-27B         the weights; a hub snapshot directory
```

### Transfer

```bash
rsync -a --partial -e "ssh -p $PORT" \
  --exclude __pycache__ --exclude .DS_Store \
  ./mllm-vllm/ root@$HOST:/opt/engines/mllm-vllm/
ssh -p $PORT root@$HOST 'chmod +x /opt/engines/mllm-vllm/*.sh'
```

### Start

```bash
SERVE_PYTHON=/scratch/serve-vllm-venv/bin/python \
  ./serve.sh --port 8090 --model /models/Qwen/Qwen3.8-27B --device cuda
```

The first boot compiles the engine; minutes. A warm compile cache makes the
second boot faster.

One launch profile serves both surfaces. Under the V2 runner the score path
has no full-vocab gather, so the capture surfaces no longer need a small
chunk: the API-server default (2048) fits the replay's memory budget with
the same margin as 128 did, and capture and speed share chunk shapes.
Measured at 2048: the 64-row probe replay completes in ~2.8 s engine time,
the 4,096-row segmented replay in ~118 s wall, byte-identical across runs.

The chunk size is part of the numerics: a chunked prefill splits the
attention and GatedDeltaNet state passes at chunk boundaries, so rows
produced at one size need not be bit-identical to rows produced at another.
`/info` reports `max_num_batched_tokens` and `replay_segment_rows`.

### Parameters

| variable | default | effect |
|---|---|---|
| `SERVE_PYTHON` | unset | the interpreter carrying vllm; set it on a provisioned host |
| `SERVE_VENV` | `/scratch/serve-vllm-venv` | where the launcher builds the offline venv; it falls back to `/tmp/serve-vllm-venv` |
| `SERVE_VLLM_GPU_MEM` | `0.91` | `gpu_memory_utilization`; the weights take 82% of each card and the V2 runner's accounting is tighter than V1's - 0.89 leaves the KV 20 MiB under even a 20,480-token window and the engine refuses to boot. 0.91 sizes 38,229 KV tokens with ~2.4 GiB still free beside the pool |
| `SERVE_VLLM_MAX_MODEL_LEN` | `24576` | the window: a video prompt up to the pixel budget (12,288 video tokens plus the template) plus the 8192-token decode. vLLM checks only the prompt against it and caps the output at the window without an error; the server then refuses a decode with `allow_eos` false that is short of `max_new_tokens` |
| `SERVE_VLLM_MAX_BATCHED_TOKENS` | `2048` | the chunk size of every prefill, shared by capture and speed. The size is part of the numerics and is reported in `/info` |
| `SERVE_VLLM_REPLAY_SEGMENT_ROWS` | `256` | the rows per replay segment; a long tail arrives as several requests (an 8,192-row tail is 32 segments). Fixed, not derived: segment boundaries change the last chunk's shapes, so rows are reproducible only at a fixed size. Reported in `/info` |
| `SERVE_VLLM_MAX_NUM_SEQS` | `4` | the CUDA-graph profiling KV and the capture sizes scale with the concurrent-request count; the 256 API-server default on 32G cards OOMs boot |
| `SERVE_VLLM_REQUEST_TIMEOUT` | `1800` | a prefill the engine does not answer within this many seconds: every thread's stack is dumped to the log and the process exits - a dead server with a named culprit beats a hung one |
| `SERVE_VLLM_MOE_BACKEND` | `triton` | flashinfer's cutlass MoE dies on sm_120 without nvcc |
| `SERVE_VLLM_DTYPE` | unset | numeric cross-check override |
| `SERVE_VLLM_COMPILATION` | unset | `eager` disables CUDA graphs |
| `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` | `0`, set by the launcher | vLLM's limit on the media one request may decode. It fails a 1080p clip longer than about 57 s on chat only, not on `/score`, so the launcher turns it off and both routes take the same clips |
| `VLLM_NO_USAGE_STATS` | `1`, set by the server | vLLM's usage report to its developers, and its local copy in `~/.config/vllm/usage_stats.json`. `1` turns both off. The server replaces any other value |

### Host memory

The V2 runner removed the V1 floor: no full-prompt pinned buffer, no
full-prompt message, no top-k. The measured host peak during a 4,096-row
replay was 56.5 GiB against the container's 120.7 GiB limit (V1 needed
~122 GiB at the final relay and the cgroup OOM-killed the server). The
server holds one block of 256 decode steps, or one replay segment, at a
time. Each one goes into `log_probs.npy` through a memmap at the final
shape, and then the server releases it.

### The V2 runner

The launcher pins `VLLM_USE_V2_MODEL_RUNNER=1`. The replay scores only the
tail rows against fixed token ids (`prompt_logprob_token_ids` +
`prompt_logprob_start`): the engine keeps `[rows, vocab]` ids, mask and
scores on the GPU at ~3.08 MiB per row from the first chunk to the last,
so a long tail arrives as segments of at most `SERVE_VLLM_REPLAY_SEGMENT_ROWS`
(default 256: the measured 2,431 MiB free with a request in flight shrinks
by ~3.08 MiB per tail row, and the video encoder asks up to ~1.2 GiB more
during the prefill - 640 rows OOMs it, measured; a 4,096-row tail is 16
segments). Each segment re-feeds the prompt and the video, cut off right after its last scored token -
causality makes the cut exact. Segment boundaries change the last chunk's
shapes, so replay rows are reproducible only at a fixed segment size;
`/info` reports both the chunk size and the segment size. The 64-row probe replay completes in ~6 s end to
end. The deployment computes the expanded prompt length through the
checkpoint's own HF processor (cached per video, the same pins including
the per-frame pixel cap) and verifies the engine's expansion against it,
so the absolute start index cannot drift. The rows arrive already
scattered, `[rows, vocab]` float32 in token-id order. The scores come from
a Triton fp32 kernel, not torch `log_softmax`: expect different low-order
bits from the V1 mechanism.

## Video contract

Video requests may omit input IDs. The deployment renders the pinned chat
prompt (the checkpoint's chat template, `enable_thinking` false, the prompt
text "Describe what you see in the video.") and consumes ids verbatim from
that render: the raw form (one video placeholder) on a decode, the raw form
plus the generated tail on a replay, the head asserted.

Chat and the score path load the video with the same vLLM `VideoMediaIO`, built
from one value in the server (`MEDIA_IO_KWARGS`): the `qwen3_vl` loader, the
torchcodec codec and fps 2.0. That loader's arithmetic and decoder settings are
the HF sampler's, so the frame selection matches the reference's. The video
rides to the engine as `(frames, metadata)`, under the reference per-frame pixel
cap (`cap_pixels_per_frame`) and `do_sample_frames=False` - the frames ARE the
sampled ones, the timestamps come from the metadata. vLLM's processor expands
the placeholder into the per-frame timestamp structure.

The chat surface is vLLM's own app, so its prompt comes through
`default_chat_template_kwargs` with `enable_thinking` false. A `video_url` is a
`file://` path or a base64 data URI. The server allows any local path, and it
binds only to 127.0.0.1.

A video unit costs ~12.4k tokens (the checkpoint's own pixel budget:
`longest_edge 25165824` per video). The stored rows are the pre-sampling
distributions: the log-softmax of the raw logits, float32, over the full
248,320-wide vocabulary.

## Check

The identity surface answers with the engine's own facts:

```bash
curl -s http://127.0.0.1:8090/info | python3 -m json.tool
```

The generation surface takes a video and writes its answer to `out_dir`:

```bash
curl -s http://127.0.0.1:8090/infer \
  -H 'Content-Type: application/json' \
  -d '{"prompt_id": "probe", "out_dir": "/tmp/serve-probe",
       "attachments": {"video": "/inputs/video.mp4"}}' \
  | python3 -m json.tool
cat /tmp/serve-probe/text.txt
```

The answer's text lands in `out_dir` and describes the video.

The chat surface takes a plain OpenAI request, with the checkpoint's own
sampling from `generation_config.json`:

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen3.8-27B",
       "messages": [{"role": "user", "content": "ping"}],
       "max_tokens": 50,
       "temperature": 1.0, "top_p": 0.95, "top_k": 20}' \
  | python3 -m json.tool
```

A video request has two parts: the video, then the text part.
`data:video/mp4;base64,...` works as the `url` too.

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen3.8-27B",
       "messages": [{"role": "user", "content": [
         {"type": "video_url", "video_url": {"url": "file:///inputs/video.mp4"}},
         {"type": "text", "text": "Describe what you see in the video."}]}],
       "max_completion_tokens": 64, "seed": 42,
       "temperature": 1.0, "top_p": 0.95, "top_k": 20}' \
  | python3 -m json.tool
```

The answer describes the video, and `usage.prompt_tokens` equals the count the
score path computes for the same clip:

```bash
cd /opt/engines/mllm-vllm && /scratch/serve-vllm-venv/bin/python -c '
import serve
serve._MODEL_DIR = "/models/Qwen/Qwen3.8-27B"
print(len(serve._expanded_template_ids("/inputs/video.mp4")))'
```

The default boot OOMed engine init on 2x RTX 5090 until the
`SERVE_VLLM_MAX_NUM_SEQS` pin landed (issue #24): the temporary KV of the
CUDA-graph profiling scales with the concurrent-request count, not with the
window, and the 256 API-server default asked for 6.12 GiB beside the weights.
The engine boots without `eager`. `/info` reads the vocab size through
the engine's own resolver (issue #25): the multimodal wrapper configs nest it
in their text config, and the flat read crashed the boot after init.
