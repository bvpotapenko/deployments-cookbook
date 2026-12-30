"""Expose full or compact log probabilities for SGLang scoring requests.

Imported by ``site`` in every python process this deployment starts (the
adapter and the spawned scheduler/detokenizer processes), through the
site-packages copy ``serve.sh`` installs. It imports nothing heavy at
startup; the patches are applied when SGLang's own modules finish loading.

The hooks preserve the original computation and store the requested score
rows for ``serve.py`` to collect.

* ``LogitsProcessor._get_logits`` is where the lm head turns hidden states
  into logits. In the extend-with-logprob path (a prefill scored with
  ``logprob_start_len=0``) it is called once per logprob chunk with the full
  sequence's hidden states, so each call carries ``[chunk, vocab]`` rows in
  row order. The patch stashes a float32 log-softmax of those rows: SGLang
  computes them in the weights' dtype, and a bfloat16 log-softmax reduces precision. For a prefill over n ids this produces n
  rows: rows 0..n-2 are the contract's rows (row t predicts input_ids[t+1])
  and row n-1 is the sampling row, which ``serve.py`` drops.

* ``SamplingBatchInfo._apply_pre_grammar_logits_transforms`` is the one
  trunk every sampling call routes through: the runner picks between the
  ``apply_logits_bias`` and ``apply_logits_bias_with_observer`` wrappers,
  and both call it with the model's raw next-token logits, before the
  overlap scheduler's accumulated penalties are added and before the
  non-overlap orchestrator applies them in place. The patch stashes those
  logits there, gated on penalties being active (only the score path's
  decodes set min_new_tokens > 0, so ordinary inference traffic writes nothing),
  and ``_stash`` turns them into the float32 log-softmax the contract
  wants: the model's own distribution, not the banned one the samples come
  from. One stashed row per penalized sampling call; for a decode of g
  tokens that is g rows (row 0 comes from the extend forward, which samples
  the first token). The stash must NOT live on the penalizer itself: in
  this build the scheduler's overlap prep calls the penalizer on a fresh
  zeros accumulator, and the non-overlap branch inside this very function
  calls it on logits that accumulator was already added to -- never on the
  raw logits. Proven the hard way: a decode probe stashed uniform rows
  (log(1/vocab) everywhere; shape, logsumexp and byte-identity checks all
  pass on those), and mixed requests need separate output directories. Hooking one public wrapper is not
  enough either: the runner's observer path calls the other one, and the
  capture fails loudly with no decode rows.

* ``SamplingBatchInfo.from_schedule_batch`` carries each request's
  ``sampling_seed`` into the batch the sampler reads. Upstream builds that
  tensor only under ``enable_deterministic_inference``, a CUDA-gated switch
  that also changes forward semantics, so on this backend it stays off and
  every decode rolls an unseeded ``torch.multinomial``: two identical seeded
  score decodes could fork at a near-tie and never reproduce byte-identically.
  The patch rebuilds exactly the tensor upstream's deterministic mode would
  (the request's seed, else 42) and touches nothing else: the forward path,
  already bit-identical across runs, is unchanged -- only the token choice
  becomes a pure function of the seed and the distribution.

Files are named ``<kind>_<counter>.npz`` by a per-process counter, so write
order is the row order. A ``.done.json`` beside each archive marks it
complete, because ``np.savez`` to a final name is not atomic. One score
request is in flight at a time (the adapter serialises /score), so
"every archive newer than the ones seen when the request started" belongs to
that request -- no rid needs to travel into the scheduler.

The adapter writes the score request width under its lock. The scheduler
reduces compact rows before it writes any stash archive.
"""

import importlib.abc
import importlib.util
import json
import os
import sys

# The scheduler subprocesses get a curated environment from sglang (no
# PYTHONPATH, no custom vars), so the stash directory cannot be passed by env
# alone. The deterministic default matches serve.sh's own choice, and
# this file is installed into site-packages, where site.py finds it in every
# spawned process, whatever the environment says.
STASH_DIR = (
    os.environ.get("SERVE_SGLANG_STASH_DIR")
    or ("/scratch/serve-sglang-stash" if os.path.isdir("/scratch") else "/tmp/serve-sglang-stash")
)
# Only an explicitly set environment means capture mode: a stray import of
# this file (pip runs python with the deployment dir on sys.path) must never
# install patches into a process that is not the engine.
CAPTURE_MODE = bool(os.environ.get("SERVE_SGLANG_STASH_DIR"))
SUB_BLOCK_ROWS = 64


def _stub_sgl_kernel_finder() -> None:
    """Serve stand-ins for the CUDA sgl_kernel and the NPU sgl_kernel_npu
    when the real ones cannot load.

    sgl_kernel (CUDA) is imported unconditionally and even read for constants
    at import time. sgl_kernel_npu 2026.9.0.post1 is built against a newer
    CANN than this image (9.1.0-beta.1) and its .so fails to load
    (undefined symbol rtFunctionGetMetaInfoSize); the package provides
    optional KV-cache transfer and host-pool fast paths, while the ascend
    attention backend runs torch_npu's own fused attention. Both are
    imported unconditionally by the scheduler, so a fully permissive stand-in
    satisfies the imports: every attribute is another permissive stub, every
    call returns one -- a missed real kernel call fails loudly at its call
    site. The finders are appended last, so where a real package loads it
    wins and the stub never fires.
    """
    import importlib.util
    from importlib.abc import Loader, MetaPathFinder

    class _PermissiveStub:
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return _PermissiveStub()

        def __call__(self, *args, **kwargs):
            return _PermissiveStub()

        def __iter__(self):
            return iter(())

        def __bool__(self):
            return False

    class _KernelStubLoader(Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            def kernel_or_absent(name):
                if name.startswith("__"):
                    raise AttributeError(name)
                return _PermissiveStub()

            module.__file__ = os.devnull
            module.__path__ = []
            module.__getattr__ = kernel_or_absent

    class _LastResortFinder(MetaPathFinder):
        PREFIXES = ("sgl_kernel", "sgl_kernel_npu")

        def find_spec(self, fullname, path=None, target=None):
            if not any(
                fullname == p or fullname.startswith(p + ".") for p in self.PREFIXES
            ):
                return None
            return importlib.util.spec_from_loader(fullname, _KernelStubLoader())

    sys.meta_path.append(_LastResortFinder())


class _PatchOnLoadFinder:
    """Patch a module the moment its real loader finishes executing it."""

    TARGETS = {
        "sglang.srt.layers.logits_processor",
        "sglang.srt.sampling.sampling_batch_info",
    }

    def find_spec(self, fullname, path=None, target=None):
        from importlib.machinery import PathFinder

        if fullname not in self.TARGETS:
            return None
        spec = PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        inner = spec.loader

        class _WrappingLoader(importlib.abc.Loader):
            def create_module(self, inner_spec):
                return inner.create_module(inner_spec)

            def exec_module(self, module):
                inner.exec_module(module)
                _apply_patch(fullname)

        spec.loader = _WrappingLoader()
        return spec


def _patch_log(message: str) -> None:
    """One line per patch event into the stash dir and onto stderr: the
    scheduler's env is curated, and its stderr reaches the server log, so a
    run shows patch events even without the stash dir being mounted."""
    try:
        with open(os.path.join(STASH_DIR, "patched.log"), "a", encoding="utf-8") as log:
            log.write(message + "\n")
    except Exception:
        pass
    print(f"[serve-patch] {message}", file=sys.stderr, flush=True)


def _score_dtype(count: int | None):
    import numpy as np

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
    import numpy as np
    import torch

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


def _stash(kind: str, rows, counter: list) -> None:
    """Use the layout selected for the in-flight score request."""
    import numpy as np
    import torch

    try:
        with open(os.path.join(STASH_DIR, "layout.json"), encoding="utf-8") as layout:
            vocab_size, count = json.load(layout)
    except FileNotFoundError:
        return
    if rows.shape[1] < vocab_size:
        raise ValueError("logits narrower than the configured vocabulary")
    total = rows.shape[0]
    for start in range(0, total, SUB_BLOCK_ROWS):
        logits = rows[start:start + SUB_BLOCK_ROWS, :vocab_size].detach()
        block = torch.log_softmax(logits.float(), dim=-1)
        counter[0] += 1
        path = os.path.join(STASH_DIR, f"{kind}_{counter[0]:08d}.npz")
        try:
            np.savez(path, rows=_compact_rows(block, count) if count else block.cpu().numpy())
            with open(path + ".done.json", "w", encoding="utf-8") as done:
                json.dump({"kind": kind}, done)
        except Exception as failure:
            _patch_log(f"stash FAILED: {kind}: {type(failure).__name__}: {failure}")


def _apply_patch(fullname: str) -> None:
    if not CAPTURE_MODE:
        return
    try:
        import torch

        # sys.modules, not an import: the parent package's attribute for this
        # submodule is only set after exec_module returns.
        module = sys.modules[fullname]
        if fullname == "sglang.srt.layers.logits_processor":
            _patch_logits_processor(torch, module)
        elif fullname == "sglang.srt.sampling.sampling_batch_info":
            _patch_sampling_batch_info(torch, module)
        _patch_log(f"applied: {fullname}")
    except Exception as failure:
        _patch_log(f"FAILED: {fullname}: {type(failure).__name__}: {failure}")


def _patch_logits_processor(torch, module) -> None:
    processor = module.LogitsProcessor
    if getattr(processor._get_logits, "_serve_patched", False):
        return
    counter = [0]
    original = processor._get_logits

    def get_logits_with_stash(self, hidden_states, lm_head, logits_metadata,
                              embedding_bias=None, use_logits_buffer=True):
        out = original(self, hidden_states, lm_head, logits_metadata,
                       embedding_bias=embedding_bias, use_logits_buffer=use_logits_buffer)
        try:
            if (
                getattr(logits_metadata, "extend_return_logprob", False)
                and out is not None
                and out.dim() == 2
                and out.shape[0] > 0
            ):
                _stash("prefill", out, counter)
        except Exception as failure:
            _patch_log(f"prefill stash error: {type(failure).__name__}: {failure}")
        return out

    get_logits_with_stash._serve_patched = True
    processor._get_logits = get_logits_with_stash


def _patch_sampling_batch_info(torch, module) -> None:
    """The decode stash and the sampling seed, both on the sampler's batch info.

    The stash reads the logits at ``_apply_pre_grammar_logits_transforms``
    entry: the one trunk both public wrappers (``apply_logits_bias`` and
    ``apply_logits_bias_with_observer``) route through, called once per
    sampling call with the model's raw logits, before the accumulated
    penalties are added and before the orchestrator applies them in place.
    In this build the penalizer is called on either the accumulator (a
    fresh zeros tensor, in the scheduler's overlap prep) or on logits that
    accumulator was already added to -- never on the raw logits -- so the
    stash must not live there: a decode probe stashed uniform rows
    (log(1/vocab) everywhere). A batch with penalties
    active is a scored decode -- only the score path sets min_new_tokens --
    so ordinary inference traffic writes nothing.
    """
    info = module.SamplingBatchInfo
    if getattr(info._apply_pre_grammar_logits_transforms, "_serve_patched", False):
        return
    stash_counter = [0]
    transforms_original = info._apply_pre_grammar_logits_transforms

    def transforms_with_stash(self, logits):
        try:
            if logits is not None and logits.shape[0] > 0:
                orchestrator = getattr(self, "penalizer_orchestrator", None)
                penalized = (
                    getattr(self, "acc_additive_penalties", None) is not None
                    or (orchestrator is not None and orchestrator.is_required)
                )
                if penalized:
                    _stash("decode", logits, stash_counter)
        except Exception as failure:
            _patch_log(f"decode stash error: {type(failure).__name__}: {failure}")
        return transforms_original(self, logits)

    transforms_with_stash._serve_patched = True
    info._apply_pre_grammar_logits_transforms = transforms_with_stash

    if getattr(info.from_schedule_batch, "_serve_patched", False):
        return
    original = info.from_schedule_batch.__func__

    def from_schedule_batch_with_seed(cls, batch, vocab_size):
        batch_info = original(cls, batch, vocab_size)
        if getattr(batch_info, "sampling_seed", None) is None and batch.reqs:
            batch_info.sampling_seed = torch.tensor(
                [
                    request.sampling_params.sampling_seed
                    if request.sampling_params.sampling_seed is not None
                    else 42
                    for request in batch.reqs
                ],
                dtype=torch.int64,
            ).to(batch.device)
        return batch_info

    from_schedule_batch_with_seed._serve_patched = True
    info.from_schedule_batch = classmethod(from_schedule_batch_with_seed)


_stub_sgl_kernel_finder()
if CAPTURE_MODE:
    # On demand: kill -USR1 <pid> dumps every thread's stack to stderr --
    # the hang diagnosis path where ptrace is unavailable.
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, all_threads=True)
    # Ahead of PathFinder: appended finders never run, because PathFinder
    # answers first. This finder only claims its two targets and asks
    # PathFinder for their real specs, so being first is safe.
    sys.meta_path.insert(0, _PatchOnLoadFinder())
