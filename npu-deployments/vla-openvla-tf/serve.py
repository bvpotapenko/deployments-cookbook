#!/usr/bin/env python3
"""Serve OpenVLA with Transformers on Ascend.

    serve.py --port P --model /path/to/openvla-7b --device npu"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from PIL import Image

try:
    import torch_npu
except ImportError:
    torch_npu = None

from openvla import PROMPT, Policy

HOST = "127.0.0.1"
INFO = "/info"
INFER = "/infer"
SCORE = "/score"
ACTIONS = "actions.npy"
LOG_PROBS = "log_probs.npy"
INPUT_IDS = "input_ids.npy"
# The dataset whose statistics turn the model's normalised actions into robot
# units. openvla-7b carries 25; bridge_orig (WidowX, BridgeData V2) is the one
# its model card uses. Pinned here: the contract's three flags carry no model
# setting.
UNNORM_KEY = "bridge_orig"
# Observation keys that are not cameras. OpenVLA reads the prompt and one
# camera; it takes no proprioceptive state and samples no noise.
NOT_CAMERAS = {"state", "noise", "prompt"}


def log(message: str) -> None:
    print(f"[vla-openvla-npu] {message}", flush=True)


def read_observation(path: str) -> tuple[Image.Image, str]:
    """The task and the one camera of an observation. A camera is float32
    [3, H, W], 1.0 = full scale."""
    with np.load(path, allow_pickle=False) as observation:
        cameras = [key for key in observation.files if key not in NOT_CAMERAS]
        if len(cameras) != 1:
            raise ValueError(f"OpenVLA reads one camera; {path} holds {cameras}")
        pixels = observation[cameras[0]]
        task = str(observation["prompt"])
    if pixels.ndim != 3 or pixels.shape[0] != 3:
        raise ValueError(f"camera {cameras[0]!r} must be [3, H, W], got {pixels.shape}")
    # Back to the 8-bit RGB frame the model's processor takes: round to the
    # nearest level (ties to even), then saturate. This recovers each original level for pixels stored as k / 255.
    levels = np.clip(np.rint(pixels.transpose(1, 2, 0) * 255), 0, 255).astype(np.uint8)
    return Image.fromarray(levels), task


def checkpoint(model_dir: Path) -> Path:
    """Resolve a checkpoint directory or a cache containing one snapshot."""
    if (model_dir / "config.json").is_file():
        return model_dir
    snapshots = sorted((model_dir / "snapshots").glob("*/config.json"))
    if len(snapshots) != 1:
        raise ValueError(f"expected one OpenVLA snapshot under {model_dir}, found {len(snapshots)}")
    return snapshots[0].parent


def identity(model_dir: Path) -> tuple[str, str]:
    """Model id and revision off what was loaded. A hub snapshot directory is
    named by its commit; a snapshots/ mount without the models-- level gives
    its revision the same way and no name, so the family's documented id is
    reported with it. Any other directory gives its name and no revision."""
    path = model_dir.resolve()
    repo = path.parent.parent.name
    if path.parent.name == "snapshots" and repo.startswith("models--"):
        return repo.removeprefix("models--").replace("--", "/"), path.name
    if path.parent.name == "snapshots":
        return "openvla/openvla-7b", path.name
    return path.name, ""


def ascend_driver() -> str:
    """The NPU driver's version, as the driver's own package reports it; empty
    when unreadable."""
    try:
        text = Path("/usr/local/Ascend/driver/version.info").read_text()
    except OSError:
        return ""
    match = re.search(r"^Version=(\S+)", text, re.MULTILINE)
    return match.group(1) if match else ""


def cann_toolkit() -> str:
    """CANN's version, read off the toolkit installation the environment
    points at; empty when no version is readable."""
    for name in ("ASCEND_TOOLKIT_HOME", "ASCEND_TOOLKIT_LATEST_HOME"):
        match = re.search(r"cann-([0-9][0-9A-Za-z.]*)/?$", os.environ.get(name, ""))
        if match:
            return match.group(1)
    return ""


class Handler(BaseHTTPRequestHandler):
    """Routes for one server; the policy and the info dict live on self.server."""

    def do_GET(self) -> None:
        if self.path == INFO:
            self.reply(200, self.server.info)
        else:
            self.reply(404, {"error": "not_found", "detail": self.path})

    def do_POST(self) -> None:
        route = {INFER: self.infer, SCORE: self.score}.get(self.path)
        if route is None:
            self.reply(404, {"error": "not_found", "detail": self.path})
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            # A decode answer is a JSON-lines stream; one line is a valid one.
            stream = self.path == SCORE and body.get("mode") == "decode"
            self.reply(200, route(body), "application/x-ndjson" if stream else "application/json")
        except Exception as failure:
            oom = isinstance(failure, torch.OutOfMemoryError)
            error = "out_of_memory" if oom else type(failure).__name__
            log(f"{self.path} failed: {error}: {failure}")
            self.reply(500, {"error": error, "detail": str(failure)})

    def infer(self, body: dict) -> dict:
        frame, task = read_observation(body["attachments"]["observation"])
        started = time.perf_counter()
        action, tokens = self.server.policy(frame, task)
        elapsed_ms = (time.perf_counter() - started) * 1000
        out_dir = Path(body["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / ACTIONS, action.astype(np.float32).reshape(1, 1, -1), allow_pickle=False)
        log(f"{body['prompt_id']}: {elapsed_ms:.1f} ms, tokens {tokens}, action {np.round(action, 4).tolist()}")
        return {"prompt_id": body["prompt_id"], "files": [ACTIONS]}

    def score(self, body: dict) -> dict:
        policy = self.server.policy
        frame, task = read_observation(body["attachments"]["observation"])
        started = time.perf_counter()
        if body["mode"] == "decode":
            if int(body["max_new_tokens"]) != policy.action_dim:
                raise ValueError(f"OpenVLA decodes {policy.action_dim} tokens; max_new_tokens is {body['max_new_tokens']}")
            sent = [int(token) for token in body.get("input_ids") or []]  # verbatim: no template, no BOS added
            if sent and (len(sent) < 2 or sent[0] != policy.tokenizer.bos_token_id):
                raise ValueError(f"the image goes right after <s>, so the ids must start with it and hold at least one more; got {sent[:4]}")
            prompt = sent or policy.prompt_ids(task)
            logits = policy.decode(frame, prompt)
            output_ids = logits.argmax(dim=-1).tolist()
            ids = prompt + output_ids
        elif body["mode"] == "prefill":
            ids = [int(token) for token in body["input_ids"]]  # verbatim: no template, no BOS added
            n_rows = int(body.get("n_rows") or 0)
            if n_rows and n_rows >= len(ids):
                raise ValueError(f"n_rows {n_rows} asks for more rows than {len(ids)} ids can predict")
            logits = policy.prefill(frame, ids)
            logits = logits[-n_rows:] if n_rows else logits
            output_ids = []
        else:
            raise ValueError(f"unknown mode {body['mode']!r}")
        rows = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()  # float32, full 32064 columns
        elapsed_ms = (time.perf_counter() - started) * 1000
        out_dir = Path(body["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / LOG_PROBS, rows, allow_pickle=False)
        np.save(out_dir / INPUT_IDS, np.asarray(ids, dtype=np.int32), allow_pickle=False)
        log(f"{body['prompt_id']} {body['mode']}: {elapsed_ms:.1f} ms, {len(rows)} rows, tokens {output_ids}")
        return {
            "prompt_id": body["prompt_id"],
            "files": {"log_probs": LOG_PROBS, "input_ids": INPUT_IDS},
            "n_positions": len(rows),
            "vocab_size": rows.shape[1],
            "output_ids": output_ids,
        }

    def reply(self, status: int, payload: dict, content_type: str = "application/json") -> None:
        blob = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def log_message(self, *args) -> None:
        """Silent: each route logs one line per request, failures included."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()

    if args.device.split(":")[0] == "npu" and torch_npu is None:
        raise RuntimeError("serving on Ascend requires torch_npu")
    model_dir = checkpoint(args.model)
    candidate = Path(__file__).resolve().parent / "candidate"
    policy_type = Policy
    if candidate.exists() and any(candidate.iterdir()):
        from submission import import_submission

        policy_type = import_submission(candidate).Policy
    policy = policy_type(model_dir, args.device, UNNORM_KEY)
    frame = Image.new("RGB", (224, 224))
    policy(frame, "warm up")
    task = "put the eggplant in the basket and then close the drawer all the way"
    _, tokens = policy(frame, task)
    policy.prefill(frame, policy.prompt_ids(task) + tokens)

    model_id, revision = identity(model_dir)
    info = {
        "contract_version": 1,
        "model_id": model_id,
        "model_revision": revision,
        "engine": f"transformers {metadata.version('transformers')}",
        "dtype": str(next(policy.model.parameters()).dtype).removeprefix("torch."),
        "device": str(next(policy.model.parameters()).device),
        "vocab_size": policy.model.language_model.config.vocab_size,
        "torch_version": torch.__version__,
        "plugin_version": torch_npu.__version__ if torch_npu else "",
        "driver_version": ascend_driver(),
        "toolkit_version": cann_toolkit(),
        "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "unnorm_key": UNNORM_KEY,
        "prompt": PROMPT,
    }
    server = HTTPServer((HOST, args.port), Handler)
    server.policy, server.info = policy, info
    log(f"serving on {HOST}:{args.port}: {json.dumps(info)}")
    server.serve_forever()


if __name__ == "__main__":
    main()
