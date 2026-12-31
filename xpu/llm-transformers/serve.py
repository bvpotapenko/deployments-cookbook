#!/usr/bin/env python3
"""Serve the model with Transformers."""

from __future__ import annotations

import asyncio
import argparse
import json
import os
import re
import resource
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, set_seed

HOST = "127.0.0.1"
INFO = "/info"
SCORE = "/score"
INFER = "/infer"
COMPLETIONS = "/v1/completions"
CHAT_COMPLETIONS = "/v1/chat/completions"
PREFILL = "prefill"
DECODE = "decode"
UTF8 = "utf-8"
LATIN1 = "latin-1"
CONFIG_NAME = "config.json"
HUB = "hub"
SNAPSHOTS = "snapshots"
COMMIT_HASH = re.compile(r"[0-9a-f]{40}")
DEFAULT_SEED = 42
DEFAULT_MAX_TOKENS = 16
BACKLOG = 1024
IDLE_TIMEOUT = 300
BODY_TIMEOUT = 120
REASONS = {200: "OK", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed", 500: "Internal Server Error"}

ROUTES: dict = {}


class StreamReply:
    """
    A completion answered as an SSE stream of OpenAI-shaped chunks.
    """

    def __init__(self, streamer, future, model: str, prompt_tokens: int,
                 max_tokens: int, chat: bool, include_usage: bool):
        self.streamer = streamer
        self.future = future
        self.model = model
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.chat = chat
        self.include_usage = include_usage
        self.id = f"chatcmpl-{uuid4().hex}" if chat else f"cmpl-{uuid4().hex}"
        self.created = int(datetime.now(timezone.utc).timestamp())

    def chunk(self, delta: dict, finish_reason: str | None, usage: dict | None = None) -> bytes:
        # A completion carries its text on the choice, as the non-streaming reply does.
        content = {"delta": delta} if self.chat else {"text": delta.get("text", "")}
        choice: dict = {"index": 0, **content, "finish_reason": finish_reason}
        payload = {
            "id": self.id,
            "object": "chat.completion.chunk" if self.chat else "text_completion",
            "created": self.created,
            "model": self.model,
            "choices": [choice],
        }
        if self.include_usage:
            payload["usage"] = usage
            if usage is not None:
                payload["choices"] = []
        return f"data: {json.dumps(payload)}\n\n".encode(UTF8)


def token_usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


async def write_stream(reply: StreamReply, writer) -> None:
    """Serve one StreamReply: SSE head, deltas as they land, finish, [DONE]."""
    head = (
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n"
    ).encode(LATIN1)
    writer.write(head)
    await asyncio.wait_for(writer.drain(), BODY_TIMEOUT)

    async def send(chunk: bytes) -> None:
        writer.write(chunk)
        await asyncio.wait_for(writer.drain(), BODY_TIMEOUT)

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def pump():
        try:
            for delta in reply.streamer:
                loop.call_soon_threadsafe(queue.put_nowait, delta)
        except Exception as failure:
            # Handed to the loop below: a stream cut short must not finish as a success.
            loop.call_soon_threadsafe(queue.put_nowait, failure)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=pump, daemon=True).start()
    first = {"role": "assistant", "content": ""} if reply.chat else {}
    await send(reply.chunk(first, None))
    try:
        while True:
            delta = await queue.get()
            if delta is None:
                break
            if isinstance(delta, Exception):
                raise delta
            key = "content" if reply.chat else "text"
            await send(reply.chunk({key: delta}, None))
        generated, _ = await asyncio.wrap_future(reply.future)
        finish = "length" if len(generated) >= reply.max_tokens else "stop"
        await send(reply.chunk({}, finish))
        if reply.include_usage:
            await send(reply.chunk({}, None, token_usage(reply.prompt_tokens, len(generated))))
        await send(b"data: [DONE]\n\n")
    except (ConnectionError, asyncio.TimeoutError):
        return
    except Exception as failure:
        # The 200 and the content type are already on the wire: the failure
        # travels as an event, then the connection closes.
        print(f"[llm-transformers] stream failed: {failure}", file=sys.stderr, flush=True)
        try:
            payload = {"error": type(failure).__name__, "detail": str(failure)}
            writer.write(b"event: error\n")
            writer.write(f"data: {json.dumps(payload)}\n\n".encode(UTF8))
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        except ConnectionError:
            pass


def route(path):
    def register(fn):
        ROUTES[path] = fn
        return fn

    return register


def resolve_weights(model: str) -> tuple[Path, str]:
    """The checkpoint to load: the directory itself, or the one snapshot in an HF home.

    Pass a checkpoint directory or a Hugging Face home containing one repository.
    """
    root = Path(model)
    if (root / CONFIG_NAME).is_file():
        return root, root.name
    hub = root / HUB
    if not hub.is_dir():
        fail(f"{root} holds neither config.json nor a {HUB}/ directory")
    snapshots = sorted(hub.glob(f"models--*/{SNAPSHOTS}/*/"))
    if not snapshots:
        fail(f"no {HUB}/models--*/{SNAPSHOTS}/ under {root}")
    if len(snapshots) > 1:
        named = ", ".join(str(s) for s in snapshots)
        fail(f"the cache {root} holds several models and this script was told none: {named}")
    snapshot = snapshots[0]
    name = snapshot.parts[-3].removeprefix("models--").replace("--", "/")
    return snapshot, name


def snapshot_identity(weights: Path, name: str) -> tuple[str, str]:
    """(model id, revision): a hub snapshot's path names both, and its directory
    is named by its commit. Any other directory keeps its name and no revision."""
    path = weights.resolve()
    repo = path.parent.parent.name
    if path.parent.name == SNAPSHOTS and repo.startswith("models--") and COMMIT_HASH.fullmatch(path.name):
        return repo.removeprefix("models--").replace("--", "/"), path.name
    return name, ""


def fail(message: str):
    print(f"[llm-transformers] {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def nvidia_driver() -> str:
    """The kernel driver's version, as the driver itself reports it; empty when unreadable."""
    try:
        first_line = Path("/proc/driver/nvidia/version").read_text().splitlines()[0]
    except (OSError, IndexError):
        return ""
    match = re.search(r"\s(\d+\.\d+(?:\.\d+)?)\s", first_line)
    return match.group(1) if match else ""


COMPACT_FORMAT = "compact-v3"


def score_dtype(body: dict, vocab_size: int) -> np.dtype:
    """Only explicit compact requests carry a retained token count."""
    if "compact_format" not in body and "top_k_logprobs" not in body:
        return np.dtype(np.float32)
    count = body.get("top_k_logprobs")
    if body.get("compact_format") != COMPACT_FORMAT:
        raise ValueError("unsupported compact_format")
    if type(count) is not int or not 1 <= count <= vocab_size:
        raise ValueError("top_k_logprobs must be a positive integer within the vocabulary")
    return np.dtype([
        ("ids", "<i4", count),
        ("log_probs", "<f4", count),
        ("tail", "<f4"),
        ("mean", "<f4"),
    ])


SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty")
WRITE_CHUNK = 64  # rows of log-softmax per streaming write


def resolve_sampling(sampling: dict) -> dict:
    """The request's sampling object in generate() terms, every field applied exactly as given.
    """
    unsupported = sorted(set(sampling) - set(SAMPLING_FIELDS))
    if unsupported:
        raise ValueError("unsupported sampling field(s): " + ", ".join(unsupported))
    presence = float(sampling.get("presence_penalty", 0.0))
    if presence:
        raise ValueError(
            "presence_penalty is unsupported on the transformers engine: it is "
            "an OpenAI-surface knob (vllm and sglang apply it; generate() has none)"
        )
    return {
        "temperature": float(sampling.get("temperature", 1.0)),
        "top_p": float(sampling.get("top_p", 1.0)),
        "top_k": int(sampling.get("top_k", 0)),
        "min_p": float(sampling.get("min_p", 0.0)),
        "repetition_penalty": float(sampling.get("repetition_penalty", 1.0)),
    }


def compact_rows(rows: torch.Tensor, target: np.ndarray) -> None:
    """Rank on device. Stable order gives lower IDs priority on ties."""
    indices = torch.argsort(rows, dim=1, descending=True, stable=True)[:, :target["ids"].shape[1]]
    scores = rows.gather(1, indices)
    omitted = rows.exp()
    omitted.scatter_(1, indices, 0)
    target["ids"] = indices.int().cpu().numpy()
    target["log_probs"] = scores.cpu().numpy()
    target["tail"] = omitted.sum(dim=1).cpu().numpy()
    target["mean"] = rows.mean(dim=1).cpu().numpy()


def write_log_probs(
    logits: torch.Tensor | tuple[torch.Tensor, ...],
    out_dir: Path,
    vocab_size: int,
    layout: np.dtype,
) -> int:
    """Write prefill rows or generated steps directly into the requested layout."""
    n_rows = len(logits)
    array = np.lib.format.open_memmap(
        out_dir / "log_probs.npy", mode="w+",
        dtype=layout,
        shape=(n_rows,) if layout.fields else (n_rows, vocab_size),
    )
    for start in range(0, n_rows, WRITE_CHUNK):
        stop = min(start + WRITE_CHUNK, n_rows)
        batch = logits[start:stop]
        if not isinstance(batch, torch.Tensor):
            batch = torch.cat(batch, dim=0)
        chunk = torch.log_softmax(batch[:, :vocab_size].float(), dim=-1)
        if layout.fields:
            compact_rows(chunk, array[start:stop])
        else:
            array[start:stop] = chunk.cpu().numpy()
    array.flush()
    return n_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()

    _soft_files, hard_files = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard_files, hard_files))

    keys = os.environ.get("SERVE_REPORT_ENV", "").split()
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Check the driver and torch runtime.")

    if device.startswith("npu"):
        import torch_npu

        attention = os.environ.get("SERVE_ATTN", "eager")
    else:
        attention = "sdpa" if device.startswith("cuda") else "eager"

    default_dtype: str = "bfloat16" if device.startswith(("cuda", "npu")) else "float32"
    dtype = getattr(torch, os.environ.get("SERVE_DTYPE") or default_dtype)

    spread = {"device_map": "auto"} if device.startswith("cuda") else {}

    weights, name = resolve_weights(args.model)
    model_id, model_revision = snapshot_identity(weights, name)
    candidate = Path(__file__).resolve().parent / "candidate"
    if candidate.exists() and any(candidate.iterdir()):
        from loader import load_model
        model, tokenizer = load_model(
            submission_dir=candidate,
            weights=weights,
            device=device,
            dtype=dtype,
            attention=attention
        )
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(weights)
            model = AutoModelForCausalLM.from_pretrained(
                weights,
                dtype=dtype,
                attn_implementation=attention,
                **spread,
            )
        except ValueError as error:
            if "trust_remote_code" in str(error):
                print(
                    "[llm-transformers] no native architecture for this model; "
                    "loading the model's own code",
                    flush=True,
                )
                tokenizer = AutoTokenizer.from_pretrained(weights, trust_remote_code=True)
                model = AutoModelForCausalLM.from_pretrained(
                    weights,
                    dtype=dtype,
                    trust_remote_code=True,
                    attn_implementation=attention,
                    **spread,
                )
            elif "attention implementation" in str(error):
                print(
                    "[llm-transformers] this architecture dispatches no attention "
                    "(an SSM or similar); loading eager",
                    flush=True,
                )
                tokenizer = AutoTokenizer.from_pretrained(weights)
                model = AutoModelForCausalLM.from_pretrained(
                    weights,
                    dtype=dtype,
                    attn_implementation="eager",
                    **spread,
                )
            else:
                raise
        if not spread:
            model = model.to(device)
    model = model.eval()
    placements = {str(p.device) for p in model.parameters()}
    if device.startswith("cuda"):
        placements.update(str(place) for place in getattr(model, "hf_device_map", {}).values())
        if any(not (place.isdecimal() or place.split(":")[0] == "cuda") for place in placements):
            raise RuntimeError(f"Requested {device}, automatic placement resolved to {sorted(placements)}")
    device = str(model.device)
    vocab_size = int(model.config.vocab_size)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    parameter = next(model.parameters())
    executor = ThreadPoolExecutor(max_workers=1)
    info = {
        "contract_version": 1,
        "compact_format": COMPACT_FORMAT,
        "model_id": model_id,
        "model_revision": model_revision,
        "tokenizer_id": str(tokenizer.name_or_path),
        "engine": f"transformers {metadata.version('transformers')}",
        "dtype": str(parameter.dtype).removeprefix("torch."),
        "device": "+".join(sorted({str(p.device) for p in model.parameters()})),
        "vocab_size": vocab_size,
        "torch_version": torch.__version__,
        "plugin_version": torch_npu.__version__ if device.startswith("npu") else "",
        "driver_version": nvidia_driver() if device.startswith("cuda") else "",
        "toolkit_version": (torch.version.cuda or "") if device.startswith("cuda") else "",
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if keys:
        info["runtime_env"] = {key: os.environ[key] for key in keys if key in os.environ}
    if device.startswith("npu") and "TASK_QUEUE_ENABLE" in keys:
        import ctypes
        library = ctypes.CDLL(str(Path(torch_npu.__file__).parent / "lib/libtorch_npu.so"))
        queue_mode = getattr(library, "_Z23OpApiGetTaskQueueEnablev")
        queue_mode.restype = ctypes.c_uint32
        info["task_queue_mode"] = queue_mode()
    print(f"[llm-transformers] serving on {HOST}:{args.port}: {info}", flush=True)

    def generate_ids(
        prompt_ids: list[int], max_new_tokens: int, seed: int, sampling: dict,
        min_new_tokens: int, streamer: TextIteratorStreamer | None = None,
        *, want_logits: bool = False,
    ):
        """Sample with the request's sampling knobs"""
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        set_seed(seed)
        with torch.no_grad():
            out = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=True,
                temperature=sampling["temperature"],
                top_k=sampling["top_k"],
                top_p=sampling["top_p"],
                min_p=sampling["min_p"],
                repetition_penalty=sampling["repetition_penalty"],
                min_new_tokens=min_new_tokens,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_token_id,
                use_cache=True,
                return_dict_in_generate=True,
                output_logits=want_logits,
                streamer=streamer,
            )
        generated = out.sequences[0, ids.shape[1] :].tolist()
        if want_logits:
            return generated, out.logits
        return generated, None

    def generate_stream(streamer: TextIteratorStreamer, *request):
        """A stream's job on the model thread. The failure raises into the future, for write_stream to report."""
        try:
            return generate_ids(*request, streamer)
        except Exception:
            # Not streamer.end(): it decodes the held tokens again, and the
            # decode may be what failed, which would lose the end signal.
            streamer.on_finalized_text("", stream_end=True)
            raise

    def prefill(prompt_ids: list[int], out_dir: Path, layout: np.dtype) -> int:
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0]
        return write_log_probs(logits[:-1], out_dir, vocab_size, layout)

    def decode(
        prompt_ids: list[int], max_new_tokens: int, seed: int, sampling: dict, allow_eos: bool,
    ):
        generated, logits = generate_ids(
            prompt_ids, max_new_tokens, seed, sampling, 0 if allow_eos else max_new_tokens,
            want_logits=True,
        )
        consumed = [*prompt_ids, *generated]
        text = tokenizer.decode(generated, skip_special_tokens=True)
        return logits, consumed, generated, text

    @route(SCORE)
    def score(body: dict) -> dict:
        layout = score_dtype(body, vocab_size)
        prompt_ids = [int(token) for token in body["input_ids"]]
        out_dir = Path(body["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        if body["mode"] == PREFILL:
            # sampling is carried but ignored: prefill is teacher forced
            n_rows = prefill(prompt_ids, out_dir, layout)
            consumed, output_ids, text = prompt_ids, [], None
        else:
            logits, consumed, output_ids, text = decode(
                prompt_ids,
                int(body["max_new_tokens"]),
                int(body.get("seed", DEFAULT_SEED)),
                resolve_sampling(body.get("sampling") or {}),
                bool(body.get("allow_eos", False)),
            )
            n_rows = write_log_probs(logits, out_dir, vocab_size, layout)
        np.save(out_dir / "input_ids.npy", np.asarray(consumed, dtype=np.int32), allow_pickle=False)
        if text is not None:
            (out_dir / "text.txt").write_text(text, encoding=UTF8)
        return {
            "prompt_id": body["prompt_id"],
            "files": {"log_probs": "log_probs.npy", "input_ids": "input_ids.npy"},
            "n_positions": n_rows,
            "vocab_size": vocab_size,
            "output_ids": list(output_ids),
        }

    @route(COMPLETIONS)
    def completions(body: dict) -> dict:
        prompt = body["prompt"]
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
            return completion_reply(body, [int(token) for token in prompt], chat=False)
        if isinstance(prompt, list):
            prompt = "".join(str(part) for part in prompt)
        prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        return completion_reply(body, list(prompt_ids), chat=False)

    @route(CHAT_COMPLETIONS)
    def chat_completions(body: dict) -> dict:
        ids = tokenizer.apply_chat_template(
            body["messages"], tokenize=True, add_generation_prompt=True
        )
        if hasattr(ids, "keys"):  # transformers 5: BatchEncoding is a UserDict, not a dict
            ids = ids["input_ids"]
        return completion_reply(body, [int(token) for token in ids], chat=True)

    def completion_reply(body: dict, prompt_ids: list[int], chat: bool):
        max_tokens = int(
            body.get("max_tokens") or body.get("max_completion_tokens") or DEFAULT_MAX_TOKENS
        )
        # The request supplies temperature/top_p/top_k and the seed;
        sampling_fields = {
            key: body[key]
            for key in SAMPLING_FIELDS
            if key in body and key != "presence_penalty"
        }
        if "temperature" in sampling_fields:
            sampling_fields["temperature"] = sampling_fields["temperature"] or 1.0
        sampling = resolve_sampling(sampling_fields)

        min_new_tokens = int(body.get("min_tokens") or 0)
        if body.get("stream"):
            streamer = TextIteratorStreamer(
                tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            future = executor.submit(
                generate_stream, streamer, prompt_ids, max_tokens,
                int(body.get("seed") or DEFAULT_SEED), sampling,
                min_new_tokens,
            )
            return StreamReply(
                streamer, future, model_id, len(prompt_ids), max_tokens, chat,
                include_usage=(body.get("stream_options") or {}).get("include_usage", False),
            )
        generated, _ = generate_ids(
            prompt_ids, max_tokens,
            int(body.get("seed") or DEFAULT_SEED), sampling,
            min_new_tokens,
        )
        text = tokenizer.decode(generated, skip_special_tokens=True)
        choice = {
            "index": 0,
            "finish_reason": "length" if len(generated) >= max_tokens else "stop",
        }
        if chat:
            choice["message"] = {"role": "assistant", "content": text}
        else:
            choice["text"] = text
        return {
            "id": f"chatcmpl-{uuid4().hex}" if chat else f"cmpl-{uuid4().hex}",
            "object": "chat.completion" if chat else "text_completion",
            "created": int(datetime.now(timezone.utc).timestamp()),
            "model": model_id,
            "choices": [choice],
            "usage": token_usage(len(prompt_ids), len(generated)),
        }

    @route(INFO)
    def info_reply(_body: dict) -> dict:
        return info

    async def read_headers(reader: asyncio.StreamReader) -> tuple[str, str, str, dict]:
        request_line = await asyncio.wait_for(reader.readline(), IDLE_TIMEOUT)
        method, path, version = request_line.decode(LATIN1).strip().split(" ", 2)
        headers = {}
        while True:
            line = await asyncio.wait_for(reader.readline(), IDLE_TIMEOUT)
            if line in (b"\r\n", b"\n", b""):
                break
            name, _, value = line.decode(LATIN1).partition(":")
            headers[name.strip().lower()] = value.strip()
        return method, path, version, headers

    async def read_body(reader: asyncio.StreamReader, headers: dict) -> bytes:
        if headers.get("transfer-encoding", "").lower() == "chunked":
            body = b""
            while True:
                size = int((await reader.readline()).split(b";")[0], 16)
                if size == 0:
                    while True:
                        if (await reader.readline()) in (b"\r\n", b"\n", b""):
                            break
                    return body
                body += await asyncio.wait_for(reader.readexactly(size), BODY_TIMEOUT)
                await reader.readexactly(2)
        length = int(headers.get("content-length") or 0)
        return await asyncio.wait_for(reader.readexactly(length), BODY_TIMEOUT)

    async def reply(writer: asyncio.StreamWriter, status: int, payload: dict, keep: bool):
        body = json.dumps(payload).encode(UTF8)
        reason = REASONS[status]
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: {'keep-alive' if keep else 'close'}\r\n\r\n"
        ).encode(LATIN1)
        writer.write(head + body)
        await asyncio.wait_for(writer.drain(), BODY_TIMEOUT)

    async def handle_connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        loop = asyncio.get_running_loop()
        try:
            while True:
                try:
                    method, path, version, headers = await read_headers(reader)
                    raw = await read_body(reader, headers)
                except (asyncio.TimeoutError, ConnectionError):
                    return
                except Exception:
                    return
                keep = version == "HTTP/1.1" and "close" not in headers.get("connection", "").lower()
                if method == "GET" and path == INFO:
                    await reply(writer, 200, info, keep)
                    if keep:
                        continue
                    return
                if method != "POST" or path not in ROUTES:
                    await reply(writer, 404, {"error": "not_found", "detail": path}, keep)
                    if keep:
                        continue
                    return
                try:
                    body = json.loads(raw or b"{}")
                except json.JSONDecodeError as failure:
                    await reply(writer, 400, {"error": "invalid_json", "detail": str(failure)}, keep)
                    if keep:
                        continue
                    return
                try:
                    if body.get("stream") and path in (CHAT_COMPLETIONS, COMPLETIONS):
                        # Builds the stream and submits the generation to the
                        # model thread; no model work happens here, so the
                        # event loop is never blocked.
                        payload = ROUTES[path](body)
                    else:
                        payload = await loop.run_in_executor(executor, ROUTES[path], body)
                    if isinstance(payload, StreamReply):
                        await write_stream(payload, writer)
                        # The stream head carries no Content-Length, so closing
                        # is the body's only terminator: without it every
                        # client blocks on EOF after [DONE].
                        return
                    await reply(writer, 200, payload, keep)
                except Exception as failure:
                    await reply(
                        writer,
                        500,
                        {"error": type(failure).__name__, "detail": str(failure)},
                        keep,
                    )
                if not keep:
                    return
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass

    async def serve():
        server = await asyncio.start_server(handle_connection, HOST, args.port, backlog=BACKLOG)
        async with server:
            await server.serve_forever()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
