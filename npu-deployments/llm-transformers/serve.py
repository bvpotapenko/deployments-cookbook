#!/usr/bin/env python3
"""Serve the model with Transformers."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http import HTTPStatus
from importlib import metadata
from pathlib import Path
from threading import Lock, Thread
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
CONFIG_NAME = "config.json"
HUB = "hub"
SNAPSHOTS = "snapshots"
COMMIT_HASH = re.compile(r"[0-9a-f]{40}")
DEFAULT_SEED = 42
DEFAULT_MAX_TOKENS = 16
BACKLOG = 1024

ROUTES: dict = {}


class StreamReply:
    """An OpenAI-shaped completion whose text arrives as server-sent events."""

    def __init__(self, streamer, future, model: str, prompt_tokens: int,
                 max_tokens: int, chat: bool, include_usage: bool):
        self.streamer = streamer
        self.future = future
        self.prompt_tokens = prompt_tokens
        self.model = model
        self.max_tokens = max_tokens
        self.chat = chat
        self.include_usage = include_usage
        self.id = f"chatcmpl-{uuid4().hex}" if chat else f"cmpl-{uuid4().hex}"
        self.created = int(datetime.now(timezone.utc).timestamp())

    def chunk(self, delta: dict, finish_reason: str | None, usage: dict | None = None) -> bytes:
        content = {"delta": delta} if self.chat else {"text": delta.get("text", "")}
        payload = {
            "id": self.id,
            "object": "chat.completion.chunk" if self.chat else "text_completion",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, **content, "finish_reason": finish_reason}],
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
    """Write SSE chunks while a worker runs model.generate()."""
    head = (
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n"
    ).encode(UTF8)
    writer.write(head)
    await writer.drain()

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def pump():
        try:
            for delta in reply.streamer:
                loop.call_soon_threadsafe(queue.put_nowait, delta)
        except Exception as failure:
            loop.call_soon_threadsafe(queue.put_nowait, failure)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    Thread(target=pump, daemon=True).start()

    async def send(chunk: bytes):
        writer.write(chunk)
        await writer.drain()

    try:
        await send(reply.chunk({"role": "assistant", "content": ""}, None))
        while True:
            delta = await queue.get()
            if delta is None:
                break
            if isinstance(delta, Exception):
                raise delta
            await send(reply.chunk({"content": delta}, None))
        generated, _ = await asyncio.wrap_future(reply.future)
        finish = "length" if len(generated) >= reply.max_tokens else "stop"
        await send(reply.chunk({}, finish))
        if reply.include_usage:
            await send(reply.chunk({}, None, token_usage(reply.prompt_tokens, len(generated))))
        await send(b"data: [DONE]\n\n")
    except (ConnectionError, asyncio.CancelledError):
        return
    except Exception as failure:
        print(f"[llm-transformers] stream failed: {failure}", file=sys.stderr, flush=True)
        try:
            await send(f"event: error\ndata: {json.dumps({'error': type(failure).__name__, 'detail': str(failure)})}\n\n".encode(UTF8))
            await send(b"data: [DONE]\n\n")
        except ConnectionError:
            return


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


def _compact_rows(rows, count):
    """Rank on device and transfer the retained scores and two reductions."""
    result = np.empty(len(rows), dtype=_score_dtype(count))
    ids = torch.argsort(rows, dim=1, descending=True, stable=True)[:, :count]
    scores = rows.gather(1, ids)
    omitted = rows.exp()
    omitted.scatter_(1, ids, 0)
    result["ids"] = ids.int().cpu().numpy()
    result["log_probs"] = scores.cpu().numpy()
    result["tail"] = omitted.sum(dim=1).cpu().numpy()
    result["mean"] = rows.mean(dim=1).cpu().numpy()
    return result


SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty")
WRITE_CHUNK = 64  # rows of log-softmax per streaming write


def resolve_sampling(sampling: dict) -> dict:
    """The request's sampling object in generate() terms, every field applied
    exactly as given.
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


def write_log_probs(
    logits: torch.Tensor | tuple[torch.Tensor, ...], out_dir: Path,
    vocab_size: int, count: int | None,
) -> int:
    """Write prompt rows or generated steps in bounded blocks."""
    n_rows = len(logits)
    array = np.lib.format.open_memmap(
        out_dir / "log_probs.npy", mode="w+", dtype=_score_dtype(count),
        shape=(n_rows,) if count else (n_rows, vocab_size),
    )
    for start in range(0, n_rows, WRITE_CHUNK):
        stop = min(start + WRITE_CHUNK, n_rows)
        batch = logits[start:stop]
        if not isinstance(batch, torch.Tensor):
            batch = torch.cat(batch, dim=0)
        chunk = torch.log_softmax(batch[:, :vocab_size].float(), dim=-1)
        array[start:stop] = _compact_rows(chunk, count) if count else chunk.cpu().numpy()
    array.flush()
    return n_rows


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", required=True)

    args = parser.parse_args()
    device = args.device
        
    if device.startswith("npu"):
        import torch_npu  # noqa: F401  registers the npu backend; must precede tensor creation
        dtype = torch.bfloat16
        attention = os.environ.get("SERVE_ATTN", "eager")
    else:
        dtype = torch.float32
        attention = "eager"
    dtype = getattr(torch, os.environ.get("SERVE_DTYPE", "")) if os.environ.get("SERVE_DTYPE") else dtype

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
                attention=attention,
            )
    else:
        tokenizer = AutoTokenizer.from_pretrained(weights, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            weights,
            torch_dtype=dtype,
            trust_remote_code=True,
            attn_implementation=attention,
        )
        model = model.to(device).eval()

    vocab_size = int(model.config.vocab_size)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    parameter = next(model.parameters())
    info = {
        "contract_version": 1,
        "compact_format": COMPACT_FORMAT,
        "model_id": model_id,
        "model_revision": model_revision,
        "tokenizer_id": str(tokenizer.name_or_path),
        "engine": f"transformers {metadata.version('transformers')}",
        "dtype": str(parameter.dtype).removeprefix("torch."),
        "device": str(parameter.device),
        "vocab_size": vocab_size,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    print(f"[llm-transformers] serving on {HOST}:{args.port}: {info}", flush=True)

    # The load-test client fires every query at once. HTTP answers may interleave,
    # model calls may not: one lock makes the compute path exactly as serial
    # (and as deterministic) as the score path it also serves.
    compute = Lock()
    executor = ThreadPoolExecutor(max_workers=1)

    def generate_ids(
        prompt_ids: list[int],
        max_new_tokens: int,
        seed: int,
        sampling: dict,
        min_new_tokens: int,
        want_logits: bool = True,
        streamer: TextIteratorStreamer | None = None,
    ):
        """Sample with the request's sampling knobs; the raw per-step logits
        when wanted, before any warper touched them.
        """
        with compute:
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
            if not want_logits:
                return generated, None
            return generated, out.logits

    def generate_stream(streamer: TextIteratorStreamer, *request):
        try:
            return generate_ids(*request, want_logits=False, streamer=streamer)
        except Exception:
            streamer.on_finalized_text("", stream_end=True)
            raise

    def prefill(prompt_ids: list[int], out_dir: Path, count: int | None) -> int:
        with compute:
            ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0]
            return write_log_probs(logits[:-1], out_dir, vocab_size, count)

    def decode(prompt_ids: list[int], max_new_tokens: int, seed: int, sampling: dict):
        generated, logits = generate_ids(prompt_ids, max_new_tokens, seed, sampling, min_new_tokens=max_new_tokens)
        consumed = [*prompt_ids, *generated]
        text = tokenizer.decode(generated, skip_special_tokens=True)
        return logits, consumed, generated, text

    @route(SCORE)
    def score(body: dict) -> dict:
        count = _top_k_logprobs(body, vocab_size)
        prompt_ids = [int(token) for token in body["input_ids"]]
        out_dir = Path(body["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        if body["mode"] == PREFILL:
            # sampling is carried but ignored: prefill is teacher forced
            n_rows = prefill(prompt_ids, out_dir, count)
            consumed, output_ids, text = prompt_ids, [], None
        else:
            logits, consumed, output_ids, text = decode(
                prompt_ids,
                int(body["max_new_tokens"]),
                int(body.get("seed", DEFAULT_SEED)),
                resolve_sampling(body.get("sampling") or {}),
            )
            n_rows = write_log_probs(logits, out_dir, vocab_size, count)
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
        # return_dict=True: transformers 5.x returns a mapping whose plain
        # iteration yields the key names, not the ids.
        ids = tokenizer.apply_chat_template(
            body["messages"],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )
        return completion_reply(body, [int(token) for token in ids["input_ids"]], chat=True)

    def completion_reply(body: dict, prompt_ids: list[int], chat: bool) -> dict:
        if body.get("stream") and not chat:
            raise ValueError("stream=true is not served; use a non-streaming request")
        max_tokens = int(
            body.get("max_tokens") or body.get("max_completion_tokens") or DEFAULT_MAX_TOKENS
        )
        # Chat ignores presence_penalty. The score endpoint validates it.
        sampling_fields = {
            key: body[key]
            for key in SAMPLING_FIELDS
            if key in body and key != "presence_penalty"
        }
        if "temperature" in sampling_fields:
            sampling_fields["temperature"] = sampling_fields["temperature"] or 1.0
        sampling = resolve_sampling(sampling_fields)

        min_new_tokens = int(body.get("min_tokens") or 0)
        if body.get("stream") and chat:
            streamer = TextIteratorStreamer(
                tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            future = executor.submit(
                generate_stream,
                streamer,
                prompt_ids,
                max_tokens,
                int(body.get("seed") or DEFAULT_SEED),
                sampling,
                min_new_tokens,
            )
            return StreamReply(
                streamer, future, model_id, len(prompt_ids), max_tokens, chat=True,
                include_usage=(body.get("stream_options") or {}).get("include_usage", False),
            )
        generated, _ = generate_ids(
            prompt_ids,
            max_tokens,
            int(body.get("seed") or DEFAULT_SEED),
            sampling,
            min_new_tokens,
            want_logits=False,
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

    async def handle_connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        """One keep-alive HTTP/1.1 connection, asyncio: the load-test client pools
        thousands of idle connections, which a thread-per-connection server
        cannot hold (observed: 13k threads, the accept loop starved). The event
        loop idles through them for free; a model call blocks the loop, which
        is exactly the serialization the numerics contract wants.
        """
        try:
            while True:
                request_line = await reader.readline()
                if not request_line:
                    return
                parts = request_line.decode(UTF8).strip().split(" ")
                if len(parts) != 3:
                    await _send(writer, HTTPStatus.BAD_REQUEST, {"error": "bad_request"})
                    return
                method, path = parts[0], parts[1]
                content_length = 0
                close_after = False
                while True:
                    header = await reader.readline()
                    if header in (b"\r\n", b"\n", b""):
                        break
                    name, _, value = header.decode(UTF8).partition(":")
                    if name.strip().lower() == "content-length":
                        content_length = int(value.strip())
                    if name.strip().lower() == "connection" and value.strip().lower() == "close":
                        close_after = True
                body = await reader.readexactly(content_length) if content_length else b"{}"
                if method == "GET" and path == INFO:
                    await _send(writer, HTTPStatus.OK, info)
                elif method == "POST" and path in ROUTES:
                    payload = json.loads(body or b"{}")
                    try:
                        payload = ROUTES[path](payload)
                        if isinstance(payload, StreamReply):
                            await write_stream(payload, writer)
                            return
                        await _send(writer, HTTPStatus.OK, payload)
                    except Exception as failure:
                        await _send(
                            writer,
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            {"error": type(failure).__name__, "detail": str(failure)},
                        )
                else:
                    await _send(
                        writer,
                        HTTPStatus.NOT_FOUND if path != INFO else HTTPStatus.OK,
                        {"error": "not_found", "detail": path},
                    )
                    if path != INFO:
                        return
                if close_after:
                    return
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            return
        finally:
            writer.close()

    async def _send(writer: asyncio.StreamWriter, status: HTTPStatus, payload: dict):
        body = json.dumps(payload).encode(UTF8)
        head = (
            f"HTTP/1.1 {status.value} {status.phrase}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode(UTF8)
        writer.write(head + body)
        await writer.drain()

    server = await asyncio.start_server(handle_connection, HOST, args.port, backlog=BACKLOG)
    print(f"[llm-transformers] event loop serving on {HOST}:{args.port}", flush=True)
    await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
