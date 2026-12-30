"""Serve inference and token scores with vLLM.

    serve.py --port P --model /path/to/weights --device cuda

  GET  /info   provenance: the running engine, its dtype, the vocab width
  POST /score  writes log_probs.npy + input_ids.npy into out_dir; a decode
                   answers in JSON lines, one per 256-row block, so a long
                   generation streams instead of answering at the end

Numerics, the whole point of this deployment:

  * ids are consumed verbatim: the request carries token ids and the engine
    sees exactly those, no BOS, no template, no truncation.
  * the score path asks the engine for `prompt_logprobs` / `logprobs` at
    k = vocab_size (with --max-logprobs raised accordingly). vLLM's V1 sampler
    computes those as log_softmax of the RAW logits, in float32, before
    temperature scaling, penalties or any logit processor (see
    vllm/v1/sample/sampler.py, "Use the original logits ... for the top-k
    logprobs"). That is exactly the contract's pre-sampling distribution.
  * k = vocab_size makes the "top-k" the whole vocabulary, so the returned
    [rows, k+1] tensors are scattered back into token-id order and every row
    covers every id exactly once. Verified per request; a padded-vocab engine
    cannot sneak pad rows past that check.
  * decode applies the request's sampling object exactly as given
    (temperature, top_p, top_k, min_p; all four are native SamplingParams
    knobs) with the request's seed and no penalties. allow_eos false, the
    default, sets min_tokens = max_new_tokens so the reply has exactly
    max_new_tokens rows (same convention as the reference server: EOS
    suppressed for the whole generation, raw logprobs unaffected). True stops
    at EOS, at most that many, and the EOS id stays in output_ids with its row.
  * prefix caching is OFF: with prompt_logprobs requested, a cache hit would
    leave the rows of the cached prefix never computed. Off, there is no such
    state at all.

The one patch: vLLM pythonizes those full-vocab tensors into ~vocab_size
Logprob objects per position on the frontend (78M objects for a 512-token
prompt). The tap below keeps the raw tensors instead and leaves cheap
placeholders in vLLM's own lists, so its invariants hold and nothing else
changes."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Only "1" turns off vLLM's usage report, so an ambient value must not win.
os.environ["VLLM_NO_USAGE_STATS"] = "1"
# The V2 model runner's prompt-logprob path accumulates the whole prompt's
# full-vocabulary top-k on the GPU - over 10 GB for an 8.5k-token prompt,
# which dies out of memory beside the KV cache whatever the utilization.
# The V1 runner streams the per-step tensors the tap consumes. Pin the
# runner the tap is written against.
os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
# torch 2.14's triton refuses the non-constexpr globals vLLM's kernels read
# (LOG2E et al.); triton's own documented escape hatch for exactly this.
os.environ.setdefault("TRITON_ALLOW_NON_CONSTEXPR_GLOBALS", "1")
# FlashInfer's backend table claims sm_120 support but its JIT's own arch
# check rejects Blackwell ("requires sm75 or higher"), so the V1 sampler's
# flashinfer path dies at engine init on 5090s. Native sampling runs fine.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402
import vllm  # noqa: E402

VLLM_PIN = "0.33.0"
if not vllm.__version__.startswith(VLLM_PIN):
    sys.exit(
        f"this deployment is written against vllm {VLLM_PIN} (its logprobs tap "
        f"touches V1 internals); found {vllm.__version__}"
    )

from fastapi import Request  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
import torch  # noqa: E402
from vllm import SamplingParams  # noqa: E402
from vllm.entrypoints.common.cli_args import make_arg_parser  # noqa: E402
from vllm.entrypoints.launchers.api_server.app_state import init_app_state  # noqa: E402
from vllm.entrypoints.launchers.api_server.entry import build_async_engine_client  # noqa: E402
from vllm.entrypoints.launchers.app import build_app  # noqa: E402
from vllm.entrypoints.launchers.launcher import serve_http  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402
from vllm.v1.engine.logprobs import LogprobsProcessor  # noqa: E402

INFO = "/info"
SCORE = "/score"
CONTRACT_VERSION = 1
SCORE_PREFIX = "serve-score-"
# This server mounts completions and chat; generate is the only task it
# serves. Passing it explicitly keeps vLLM's deprecation warning away and
# pins the value a future vllm line will demand.
SUPPORTED_TASKS = ("generate",)
UTF8 = "utf-8"
BLOCK_ROWS = 256  # one streamed line per block of decode rows: bounded memory, visible progress

# request_id -> the LogprobsProcessor vLLM built for it, carrying our stashed
# raw tensors. Only score requests (SCORE_PREFIX) are registered.
SINKS: dict[str, LogprobsProcessor] = {}


COMPACT_FORMAT = "compact-v3"


def _top_k_logprobs(body: dict, vocab_size: int) -> int | None:
    if "compact_format" not in body and "top_k_logprobs" not in body:
        return None
    if body.get("compact_format") != COMPACT_FORMAT:
        raise ValueError(f"compact scores require compact_format={COMPACT_FORMAT}")
    count = body.get("top_k_logprobs")
    if type(count) is not int or not 1 <= count <= vocab_size:
        raise ValueError(f"top_k_logprobs must be an integer in [1, {vocab_size}]")
    return count


def _score_dtype(count: int | None) -> np.dtype:
    if count is None:
        return np.dtype("<f4")
    return np.dtype([
        ("ids", "<i4", count),
        ("log_probs", "<f4", count),
        ("tail", "<f4"),
        ("mean", "<f4"),
    ])


def _compact_rows(rows: np.ndarray, count: int) -> np.ndarray:
    """Keep the lowest IDs on ties, including ties at the cutoff."""
    result = np.empty(len(rows), dtype=_score_dtype(count))
    for row, target in zip(rows, result):
        cutoff = np.partition(row, -count)[-count]
        above = np.flatnonzero(row > cutoff)
        tied = np.flatnonzero(row == cutoff)
        ids = np.concatenate((above, tied[:count - len(above)]))
        ids = ids[np.argsort(-row[ids], kind="stable")]
        target["ids"] = ids
        target["log_probs"] = row[ids]
        target["mean"] = row.mean()
        omitted = np.exp(row)
        omitted[ids] = 0
        target["tail"] = omitted.sum()
    return result


def _install_logprobs_tap() -> None:
    """Stash raw logprob tensors per request instead of building Logprob dicts.

    vLLM's update_from_output pythonizes [rows, vocab+1] tensors into one
    Logprob object per token per position. We keep the tensors (the actual
    numbers we need) and append empty dicts to vLLM's lists so every
    length-based consumer downstream sees consistent shapes. The values those
    placeholders would have carried are exactly the tensors we stash.
    """
    original_from_new_request = LogprobsProcessor.from_new_request.__func__

    def from_new_request(cls, tokenizer, request):
        processor = original_from_new_request(cls, tokenizer, request)
        processor.serve_prompt_tensors = []
        processor.serve_sample_lists = []
        # vLLM randomizes request_id (8 characters appended) and moves the
        # caller's id to external_req_id; the tap keys on the caller's id,
        # which the score handlers look up. Older lines have no such field.
        rid = getattr(request, "external_req_id", None) or request.request_id
        if rid.startswith(SCORE_PREFIX):
            SINKS[rid] = processor
        return processor

    def update_from_output(self, output):
        if output.new_prompt_logprobs_tensors is not None:
            tensors = output.new_prompt_logprobs_tensors
            self.serve_prompt_tensors.append(tensors)
            self.prompt_logprobs.extend(
                [{} for _ in range(tensors.logprob_token_ids.shape[0])]
            )
        if output.new_logprobs is not None:
            lists = output.new_logprobs
            self.serve_sample_lists.append(lists)
            self.logprobs.extend([{} for _ in range(len(lists.logprobs))])

    LogprobsProcessor.from_new_request = classmethod(from_new_request)
    LogprobsProcessor.update_from_output = update_from_output


def _scatter_full_vocab(token_ids, logprobs, vocab_size: int) -> np.ndarray:
    """[rows, k+1] top-k tensors -> [rows, vocab_size] in token-id order.

    Column 0 of each row is the prompt/sampled token's own logprob; columns
    1..k are the top-k. With k = vocab_size the top-k is the whole vocabulary
    (a padded engine emits pad logits as -inf, so pad ids sort behind every
    real id and cannot enter the top-k). The permutation check makes that a
    hard fact rather than an assumption.
    """
    ids = np.asarray(token_ids[:, 1:], dtype=np.int64)
    values = np.asarray(logprobs[:, 1:], dtype=np.float32)
    expected = np.tile(np.arange(vocab_size, dtype=np.int64), (ids.shape[0], 1))
    if not np.array_equal(np.sort(ids, axis=1), expected):
        raise ValueError(
            "the engine's top-k is not a full permutation of the configured "
            f"vocabulary ({ids.shape[1]} of {vocab_size}); refusing to write "
            "misaligned log-probs"
        )
    out = np.empty((ids.shape[0], vocab_size), dtype=np.float32)
    np.put_along_axis(out, ids, values, axis=1)
    return out


def _score_file(out_dir: Path, rows: int, vocab_size: int, count: int | None) -> np.memmap:
    shape = (rows, vocab_size) if count is None else (rows,)
    return np.lib.format.open_memmap(
        out_dir / "log_probs.npy", mode="w+", dtype=_score_dtype(count), shape=shape
    )


def _write_block(target: np.ndarray, offset: int, rows: np.ndarray, count: int | None) -> int:
    _check_well_formed(rows)
    stop = offset + len(rows)
    target[offset:stop] = rows if count is None else _compact_rows(rows, count)
    return stop


def _write_prompt(processor, out_dir: Path, expected: int, vocab_size: int, count: int | None):
    """Write the requested layout in blocks without assembling another full prompt."""
    tensors = processor.serve_prompt_tensors
    rows = sum(len(chunk.logprob_token_ids) for chunk in tensors)
    if rows != expected or not rows:
        raise ValueError(f"prefill produced {rows} rows, expected {expected}")
    target = _score_file(out_dir, rows, vocab_size, count)
    written = 0
    for chunk in tensors:
        ids = chunk.logprob_token_ids.numpy()
        scores = chunk.logprobs.numpy()
        for start in range(0, len(ids), BLOCK_ROWS):
            block = slice(start, start + BLOCK_ROWS)
            values = _scatter_full_vocab(ids[block], scores[block], vocab_size)
            written = _write_block(target, written, values, count)
    target.flush()


def _decode_rows(entries: list, vocab_size: int) -> np.ndarray:
    """A stretch of the stashed per-step tensors as [rows, vocab_size], in token-id order."""
    token_ids = np.concatenate(
        [np.asarray(entry.logprob_token_ids, dtype=np.int32) for entry in entries]
    )
    logprobs = np.concatenate(
        [np.asarray(entry.logprobs, dtype=np.float32) for entry in entries]
    )
    return _scatter_full_vocab(token_ids, logprobs, vocab_size)


def _check_well_formed(log_probs: np.ndarray) -> None:
    """log-softmax rows in float32: finite, and logsumexp 0 within float32 noise."""
    if not np.isfinite(log_probs).all():
        raise ValueError("log_probs contain NaN or -inf")
    worst = float(np.abs(np.logaddexp.reduce(log_probs, axis=1)).max())
    if worst > 1e-3:
        raise ValueError(f"rows are not normalized log-probs: max |logsumexp| = {worst}")


def _sampling_params(body: dict, vocab_size: int) -> SamplingParams:
    """Score-path params: pre-sampling logprobs over the full vocab.

    The decode's sampling object is applied exactly as given (all four fields
    are native SamplingParams knobs): they steer what the sampler draws and
    never touch the reported logprobs, which are the raw logits' log-softmax.
    No penalties are set, and the only logits processor that can appear is
    min_tokens (EOS suppression under allow_eos=false), which changes which
    token is sampled, never the reported raw logprobs.
    """
    if body["mode"] == "prefill":
        return SamplingParams(max_tokens=1, temperature=1.0, prompt_logprobs=vocab_size)
    sampling = _resolve_sampling(body)
    max_new_tokens = int(body["max_new_tokens"])
    allow_eos = bool(body.get("allow_eos", False))
    seed = body.get("seed")
    return SamplingParams(
        max_tokens=max_new_tokens,
        min_tokens=0 if allow_eos else max_new_tokens,
        temperature=sampling["temperature"],
        top_p=sampling["top_p"],
        top_k=sampling["top_k"],
        min_p=sampling["min_p"],
        repetition_penalty=sampling["repetition_penalty"],
        presence_penalty=sampling["presence_penalty"],
        seed=int(seed) if seed is not None else None,
        logprobs=vocab_size,
    )


SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty")


def _resolve_sampling(body: dict) -> dict:
    """The request's sampling object, every field applied exactly as given.

    Prefill carries the object too and samples nothing, so only the decode
    path resolves it; a field this engine cannot apply is an error naming it,
    never a silently ignored value. Missing fields fall back to their neutral
    values, so a bare request still serves.
    """
    sampling = body.get("sampling") or {}
    unsupported = sorted(set(sampling) - set(SAMPLING_FIELDS))
    if unsupported:
        raise ValueError("unsupported sampling field(s): " + ", ".join(unsupported))
    return {
        "temperature": float(sampling.get("temperature", 1.0)),
        "top_p": float(sampling.get("top_p", 1.0)),
        "top_k": int(sampling.get("top_k", 0)),
        "min_p": float(sampling.get("min_p", 0.0)),
        "repetition_penalty": float(sampling.get("repetition_penalty", 1.0)),
        "presence_penalty": float(sampling.get("presence_penalty", 0.0)),
    }


def _line(message: dict) -> str:
    """One streamed line: JSON and a newline, nothing else on the wire."""
    return json.dumps(message) + "\n"


async def _score(engine, body: dict, vocab_size: int, count: int | None) -> dict:
    """A prefill answer: one forward pass, both files written, one JSON back."""
    if body["mode"] != "prefill":
        raise ValueError(f"unknown mode {body['mode']!r}; the contract names prefill and decode")
    input_ids = [int(token) for token in body["input_ids"]]
    if not input_ids:
        raise ValueError("empty input_ids")
    out_dir = Path(body["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    request_id = f"{SCORE_PREFIX}{uuid.uuid4().hex}"
    params = _sampling_params(body, vocab_size)
    try:
        final = None
        async for output in engine.generate(
            TokensPrompt(prompt_token_ids=input_ids), params, request_id
        ):
            final = output
        if final is None or not final.finished:
            raise RuntimeError("the engine ended the request without finishing it")
        processor = SINKS.pop(request_id, None)
    finally:
        SINKS.pop(request_id, None)
    if processor is None:
        raise RuntimeError(
            "no logprob tap for the request; the V1 LogprobsProcessor patch did not run"
        )

    # prefill samples nothing that counts; the engine generates one token
    # to close the request and that token is discarded
    _write_prompt(processor, out_dir, len(input_ids) - 1, vocab_size, count)
    np.save(
        out_dir / "input_ids.npy",
        np.ascontiguousarray(np.asarray(input_ids, dtype=np.int32)),
        allow_pickle=False,
    )
    return {
        "prompt_id": body["prompt_id"],
        "files": {"log_probs": "log_probs.npy", "input_ids": "input_ids.npy"},
        "n_positions": len(input_ids) - 1,
        "vocab_size": vocab_size,
        "output_ids": [],
    }


async def _decode_stream(engine, body: dict, vocab_size: int, count: int | None):
    """A decode answered in JSON lines: one per block of rows as it lands, the result last.

    The engine's per-step tensors are drained while the request runs,
    scattered into token-id order and written block-wise into a memmap of the
    cap shape, so memory holds one block instead of the whole unit and the
    client sees rows for as long as the generation lasts. Under allow_eos the
    sampler may stop early; the file is compacted to the rows actually
    produced before the reply names it.
    """
    input_ids = [int(token) for token in body["input_ids"]]
    if not input_ids:
        yield _line({"error": "ValueError", "detail": "empty input_ids"})
        return
    max_new_tokens = int(body["max_new_tokens"])
    allow_eos = bool(body.get("allow_eos", False))
    out_dir = Path(body["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    request_id = f"{SCORE_PREFIX}{uuid.uuid4().hex}"
    params = _sampling_params(body, vocab_size)
    log_probs = _score_file(out_dir, max_new_tokens, vocab_size, count)
    processor = None
    written = 0
    try:
        final = None
        async for output in engine.generate(
            TokensPrompt(prompt_token_ids=input_ids), params, request_id
        ):
            final = output
            processor = processor or SINKS.get(request_id)
            while (
                processor is not None
                and len(processor.serve_sample_lists) >= BLOCK_ROWS
            ):
                block = _decode_rows(processor.serve_sample_lists[:BLOCK_ROWS], vocab_size)
                del processor.serve_sample_lists[:BLOCK_ROWS]
                written = _write_block(log_probs, written, block, count)
                yield _line({"block": (written - 1) // BLOCK_ROWS, "rows": written})
        if final is None or not final.finished:
            yield _line(
                {"error": "RuntimeError",
                 "detail": "the engine ended the request without finishing it"}
            )
            return
        processor = processor or SINKS.pop(request_id, None)
        if processor is None or (not written and not processor.serve_sample_lists):
            yield _line(
                {"error": "RuntimeError",
                 "detail": "no logprob tap for the request; the V1 LogprobsProcessor patch did not run"}
            )
            return
        if processor.serve_sample_lists:
            block = _decode_rows(processor.serve_sample_lists, vocab_size)
            written = _write_block(log_probs, written, block, count)
            yield _line({"block": (written - 1) // BLOCK_ROWS, "rows": written})
        output_ids = [int(token) for token in final.outputs[0].token_ids]
        if written != len(output_ids) or (not allow_eos and written != max_new_tokens):
            yield _line(
                {"error": "ValueError",
                 "detail": f"decode produced {written} rows for {len(output_ids)} sampled "
                           f"tokens (asked {max_new_tokens}); row t must be the "
                           "distribution token t was sampled from"}
            )
            return
        # Compact to the rows actually produced (allow_eos may stop early).
        # A real copy, not a view: np.load(mmap_mode)[:n] stays memory-mapped,
        # and rewriting the file under a live mmap is a short write.
        log_probs.flush()
        del log_probs
        if written < max_new_tokens:
            mapped = np.load(out_dir / "log_probs.npy", mmap_mode="r")
            compact = np.array(mapped[:written])
            del mapped
            np.save(out_dir / "log_probs.npy", compact, allow_pickle=False)
        np.save(
            out_dir / "input_ids.npy",
            np.ascontiguousarray(np.asarray(input_ids + output_ids, dtype=np.int32)),
            allow_pickle=False,
        )
        yield _line(
            {
                "prompt_id": body["prompt_id"],
                "files": {"log_probs": "log_probs.npy", "input_ids": "input_ids.npy"},
                "n_positions": written,
                "vocab_size": vocab_size,
                "output_ids": output_ids,
            }
        )
    finally:
        SINKS.pop(request_id, None)


def _snapshot_identity(model_dir: str) -> tuple[str, str]:
    """(repo id, revision): a hub snapshot's path names both, and its directory
    is named by its commit. Both are empty for any other directory."""
    path = Path(model_dir).resolve()
    repo = path.parent.parent.name
    if path.parent.name == "snapshots" and repo.startswith("models--") and re.fullmatch(r"[0-9a-f]{40}", path.name):
        return repo.removeprefix("models--").replace("--", "/"), path.name
    return "", ""


def _resolve_identity(model_dir: str) -> tuple[str, str]:
    """(model_id, revision) as provenance, from the weights themselves.

    A hub snapshot's path names both. Any other directory does not name its
    hub id; ``_name_or_path`` in config.json usually does. SERVE_MODEL_ID /
    SERVE_MODEL_REVISION override both,
    e.g. when the client knows the ID and the directory does not.
    """
    override_id = os.environ.get("SERVE_MODEL_ID", "")
    override_revision = os.environ.get("SERVE_MODEL_REVISION", "")
    if override_id:
        return override_id, override_revision
    model_id = Path(model_dir).name
    revision = ""
    config_path = Path(model_dir) / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding=UTF8))
        name_or_path = str(config.get("_name_or_path", ""))
        if "/" in name_or_path:
            model_id = name_or_path
        revision = str(config.get("_commit_hash", "") or "")
    snapshot_id, snapshot_revision = _snapshot_identity(model_dir)
    return snapshot_id or model_id, override_revision or snapshot_revision or revision


def _openai_args(model: str, device: str, port: int, model_id: str) -> argparse.Namespace:
    """The vLLM server's own CLI namespace, pinned the way this contract needs.

    vLLM's arg parser passes ``deprecated=True`` to argparse on some lines,
    which only newer Pythons accept; the shim drops it so the parser builds
    anywhere. Argument groups share the container's add_argument, hence the
    class-level patch, undone right after the namespace is built.
    """
    container = argparse._ActionsContainer
    original_add_argument = container.add_argument

    def _shimmed_add_argument(self, *argv, **kwargs):
        kwargs.pop("deprecated", None)
        return original_add_argument(self, *argv, **kwargs)

    container.add_argument = _shimmed_add_argument
    try:
        args = make_arg_parser(argparse.ArgumentParser(prog="serve")).parse_args([])
    finally:
        container.add_argument = original_add_argument
    args.model = model
    args.device = device
    args.host = "127.0.0.1"
    args.port = port
    args.served_model_name = [model_id, model]
    args.max_logprobs = 1_000_000
    args.enable_prefix_caching = False
    # "auto" picks flashinfer's cutlass MoE on Blackwell, whose JIT needs
    # nvcc - absent on serving hosts - and dies at engine init (verified on
    # sm_120: flashinfer raises "No supported CUDA architectures" at boot).
    # The triton MoE backend runs sm_120 fine. SERVE_VLLM_MOE_BACKEND
    # overrides for hosts that do carry the toolkit.
    args.moe_backend = os.environ.get("SERVE_VLLM_MOE_BACKEND", "triton")
    # Full-vocab logprob gathering holds ~16 bytes per (row, vocab) on the GPU
    # for every scheduled token in a step; at the default 8192 that is ~22GB
    # and an over-long prompt kills the whole engine. 2048 caps the transient
    # at ~2.5GB regardless of prompt length.
    args.max_num_batched_tokens = int(os.environ.get("SERVE_VLLM_MAX_BATCHED_TOKENS", "2048"))
    if os.environ.get("SERVE_VLLM_MAX_MODEL_LEN"):
        args.max_model_len = int(os.environ["SERVE_VLLM_MAX_MODEL_LEN"])
    # And gpu_memory_utilization=0.9 hands that whole margin to the KV cache,
    # so the gather OOMs anyway. 0.35 keeps room for it even in fp32; for a
    # 0.6B model that is still ~9GB of KV cache per rank. SERVE_VLLM_GPU_MEM
    # overrides for models whose KV cache actually needs more.
    args.gpu_memory_utilization = float(os.environ.get("SERVE_VLLM_GPU_MEM", "0.35"))
    dtype_override = os.environ.get("SERVE_DTYPE") or os.environ.get("SERVE_VLLM_DTYPE")
    if dtype_override:
        args.dtype = dtype_override
    # The default is vLLM's own compilation (piecewise torch.compile with CUDA
    # graphs), which the TRITON_MAX_BLOCK fix above unblocks on Blackwell.
    # "eager" is the escape hatch if a compile ever misbehaves.
    if os.environ.get("SERVE_VLLM_COMPILATION", "").lower() == "eager":
        args.enforce_eager = True
    if device == "cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if visible and visible != "-1":
            args.tensor_parallel_size = len([item for item in visible.split(",") if item.strip()])
        else:
            args.tensor_parallel_size = max(torch.cuda.device_count(), 1)
    return args


def _register_serve_routes(app, engine, vocab_size: int, info: dict) -> None:
    @app.get(INFO)
    async def serve_info() -> JSONResponse:
        return JSONResponse(info)

    @app.post(SCORE)
    async def serve_score(request: Request):
        try:
            body = await request.json()
            count = _top_k_logprobs(body, vocab_size)
            if body.get("mode") == "decode":
                return StreamingResponse(
                    _decode_stream(engine, body, vocab_size, count),
                    media_type="application/x-ndjson",
                )
            return JSONResponse(await _score(engine, body, vocab_size, count))
        except Exception as failure:  # any failure is the deployment's answer
            return JSONResponse(
                {"error": type(failure).__name__, "detail": str(failure)},
                status_code=500,
            )

    # One deployment, one engine: served_model_name carries both the hub id
    # and the weights path, so OpenAI requests may name either (the speed
    # client may send either), and a request without a model
    # field is answered by the sole served model. vLLM builds the
    # middleware stack inside build_app, so no middleware may be added here;
    # none is needed.

    # The engine may also register POST /score. Dispatch our score handler first.
    app.router.routes.insert(0, app.router.routes.pop())


def _nvidia_driver() -> str:
    """The kernel driver's version, as the driver itself reports it; empty when unreadable."""
    try:
        first_line = Path("/proc/driver/nvidia/version").read_text(errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return ""
    match = re.search(r"\s(\d+\.\d+(?:\.\d+)?)\s", first_line)
    return match.group(1) if match else ""


def _placed_devices(device: str, parallel_config) -> str:
    """Where the weights are, ordinals included, one per engine worker:
    cuda:0, or cuda:0+cuda:1 over two cards.

    The count is the engine's own config. A torch.cuda call could initialize
    CUDA in this API-server process, and that flips vLLM's fork to spawn.
    """
    if device != "cuda":
        return device
    return "+".join(f"cuda:{rank}" for rank in range(parallel_config.world_size))


def main() -> int:
    parser = argparse.ArgumentParser(prog="serve.py", description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True, help="the weights directory, read-only")
    parser.add_argument("--device", default="cuda", help="torch device string from the platform row")
    cli = parser.parse_args()

    _install_logprobs_tap()
    model_id, model_revision = _resolve_identity(cli.model)
    args = _openai_args(cli.model, cli.device, cli.port, model_id)
    app = build_app(args, supported_tasks=SUPPORTED_TASKS)

    async def run() -> None:
        async with build_async_engine_client(args) as engine:
            model_config = engine.vllm_config.model_config
            info = {
                "contract_version": CONTRACT_VERSION,
                "compact_format": COMPACT_FORMAT,
                "model_id": model_id,
                "model_revision": model_revision,
                "tokenizer_id": model_id,
                "engine": f"vllm {vllm.__version__}",
                "dtype": str(model_config.dtype).removeprefix("torch."),
                "device": _placed_devices(cli.device, engine.vllm_config.parallel_config),
                "vocab_size": int(model_config.hf_config.vocab_size),
                "torch_version": torch.__version__,
                "plugin_version": "",
                "driver_version": _nvidia_driver(),
                "toolkit_version": torch.version.cuda or "",
                "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            # Routes go on before init_app_state, so the app starts with the
            # contract endpoints in place; the OpenAI surface never needs a
            # model-name rewrite (served_model_name answers both spellings).
            _register_serve_routes(app, engine, int(model_config.hf_config.vocab_size), info)
            await init_app_state(engine, app.state, args, supported_tasks=SUPPORTED_TASKS)
            print(f"[serve-vllm] serving on 127.0.0.1:{cli.port}: {json.dumps(info)}", flush=True)
            await serve_http(app, sock=None, host=args.host, port=args.port, log_level="warning")

    asyncio.run(run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
