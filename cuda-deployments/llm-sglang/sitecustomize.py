"""Expose full or compact log probabilities for SGLang scoring requests.

Imported by ``site`` in every python process this deployment starts (the
adapter and the spawned scheduler/detokenizer processes), through the
PYTHONPATH entry ``serve.sh`` sets. It imports nothing heavy at startup;
the patches are applied when SGLang's own modules finish loading.

Two monkeypatches plus one launch shim, all additive: the original
computation still runs and feeds SGLang's own logprob plumbing; the patch
writes the requested score representation of the scored positions where
``serve.py`` collects it.

* ``InputLogprobProcessor.forward`` computes the input rows through an
  injected ``get_logits_fn`` callable (the 0.5.21+ entry point; the
  0.5.5-era ``compute_temp_top_p_normalized_logprobs`` is gone from the
  line the run book pins). The patch wraps that callable and stashes a
  float32 log-softmax of the logits it returns -- computed before the
  original's own reductions touch them, because SGLang runs its path in the
  weights' dtype and a bfloat16 log-softmax reduces precision. The line chunks the input computation, so one prefill
  stashes one archive per chunk, in order. For a prefill over n ids the
  concatenated matrix has n rows: rows 0..n-2 are the contract's rows
  (row t predicts input_ids[t+1]) and row n-1 is the sampling row, which
  ``serve.py`` drops.

* ``ModelRunner.sample`` is where every sampled token comes from, extend and
  decode steps alike. The patch stashes a float32 log-softmax of
  ``logits_output.next_token_logits`` at the call's entry, gated on
  ``forward_batch.return_logprob``, which only the score path's requests set,
  so ordinary inference traffic writes nothing. The entry comes before everything
  that touches the logits, because the contract wants the model's own
  distribution, not the one the samples come from: ``_preprocess_logits``,
  whose penalizers write in place in the iteration order of a set of classes,
  which can differ per process (so no tap inside one of them is clean), and
  the sampler's own pipeline (temperature, top-k, top-p). The row is written
  before the call goes on, so nothing is cloned. One stashed row per sampling
  call; for a decode of g tokens that is g rows (the first comes from the
  extend forward, which emits the first generated token). A prefill-only batch
  never reaches ``sample``, so a prefill writes no decode row.

Files are named ``<kind>_<pid>_<counter>.npz`` -- under tensor parallelism
every rank runs the patched code with identical post-all-gather logits, so
exactly one rank stashes (rank 0, resolved through torch.distributed's rank
under single-node TP with sglang's own helpers as fallback; a process that
cannot resolve a rank is a TP=1 process and stashes),
the pid makes cross-process collisions impossible, and the per-process
counter preserves write order. A ``.done.json`` beside each archive marks it
complete, because ``np.savez`` to a final name is not atomic. One score
request is in flight at a time (the adapter's HTTP server is single-threaded),
so "every archive newer than the ones seen when the request started" belongs
to that request, or to a chat request in its batch: the archives carry no rid,
so ``serve.py`` fails a score whose row count is off.
"""

import json
import os
import sys

# The scheduler subprocesses get a curated environment from sglang (no
# PYTHONPATH, no custom vars), so the stash directory cannot be passed by env
# alone. The deterministic default matches serve.sh's own choice, and this
# file is also installed into the engine venv's site-packages, where site.py
# finds it without any PYTHONPATH.
STASH_DIR = (
    os.environ.get("SERVE_SGLANG_STASH_DIR")
    or ("/scratch/serve-sglang-stash" if os.path.isdir("/scratch") else "/tmp/serve-sglang-stash")
)
CAPTURE_MODE = bool(STASH_DIR)

# The rank that stashes under tensor parallelism; resolved lazily because the
# distributed state does not exist while modules are still loading.
_STASH_RANK: list[int | None] = [None]


def _is_stash_rank() -> bool:
    """True on exactly one tensor-parallel rank: rank 0.

    Every rank computes identical logits after the all-gather, so one rank's
    matrix is the contract's. A failure to resolve the rank errs on the side
    of stashing (a TP=1 process has no rank to ask for).
    """
    if _STASH_RANK[0] is None:
        rank = 0
        try:
            # Single-node TP: the scheduler's distributed world IS the TP
            # group, so torch's own rank is the TP rank.
            import torch.distributed as dist

            if dist.is_initialized():
                rank = dist.get_rank()
        except Exception:
            rank = 0
        if rank == 0:
            try:
                from sglang.srt.distributed import get_tensor_model_parallel_rank

                rank = get_tensor_model_parallel_rank()
            except Exception:
                try:
                    import sglang.srt.utils.patch_torch as patch_torch

                    registered = getattr(patch_torch, "SGLANG_TP_RANK", None)
                    if registered is not None:
                        rank = int(registered)
                except Exception:
                    rank = 0
        _STASH_RANK[0] = rank
        _patch_log(f"stash rank resolved: {rank}")
    return _STASH_RANK[0] == 0


def _stub_sgl_kernel_finder() -> None:
    """Serve a stand-in sgl_kernel when the real one cannot load.

    sgl_kernel is imported unconditionally by sglang's MoE runner, but its
    extension module links against torch's CUDA libraries and cannot load on a
    box without them. Every kernel it exports belongs to CUDA code paths a CPU
    engine never runs, so a permissive stand-in satisfies the imports. The
    finder is appended last, so on a CUDA host the real sgl_kernel wins and
    this never fires.
    """
    import importlib.util
    from importlib.abc import Loader, MetaPathFinder

    class _KernelStubLoader(Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            class _KernelStub:
                def __init__(self, *args, **kwargs):
                    pass

            def kernel_or_absent(name):
                if name.startswith("__"):
                    raise AttributeError(name)
                return _KernelStub

            module.__file__ = os.devnull
            module.__path__ = []
            module.__getattr__ = kernel_or_absent

    class _LastResortFinder(MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != "sgl_kernel" and not fullname.startswith("sgl_kernel."):
                return None
            return importlib.util.spec_from_loader(fullname, _KernelStubLoader())

    sys.meta_path.append(_LastResortFinder())


class _PatchOnLoadFinder:
    """Patch a module the moment its real loader finishes executing it."""

    TARGETS = {
        "sglang.srt.layers.logprob_processor",
        "sglang.srt.model_executor.model_runner",
        "sglang.srt.batch_invariant_ops.batch_invariant_ops",
    }

    def __init__(self) -> None:
        from importlib.machinery import PathFinder

        self._path_finder = PathFinder

    def find_spec(self, fullname, path=None, target=None):
        from importlib.abc import Loader

        if os.environ.get("SERVE_SGLANG_DEBUG") and fullname in self.TARGETS:
            print(f"[sitecustomize] target find_spec: {fullname} path={path}", flush=True)
        if fullname not in self.TARGETS:
            return None
        spec = self._path_finder.find_spec(fullname, path)
        if os.environ.get("SERVE_SGLANG_DEBUG") and fullname in self.TARGETS:
            print(f"[sitecustomize] target spec: {spec is not None}", flush=True)
        spec = self._path_finder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        inner = spec.loader

        class _WrappingLoader(Loader):
            def create_module(self, inner_spec):
                return inner.create_module(inner_spec)

            def exec_module(self, module):
                inner.exec_module(module)
                if os.environ.get("SERVE_SGLANG_DEBUG"):
                    print(f"[sitecustomize] exec done: {fullname}", flush=True)
                _apply_patch(fullname)

        spec.loader = _WrappingLoader()
        return spec


def _patch_log(message: str) -> None:
    """One line per patch event into the stash dir: the scheduler's env is
    curated, so nothing else reaches serve.py from here. A second copy
    goes to /tmp, which the adapter's stash cleaning never touches."""
    try:
        with open(os.path.join(STASH_DIR, "patched.log"), "a", encoding="utf-8") as log:
            log.write(message + "\n")
    except Exception:
        pass
    try:
        with open("/tmp/serve_patch_trace.log", "a", encoding="utf-8") as log:
            log.write(f"{os.getpid()} {message}\n")
    except Exception:
        pass


def _apply_patch(fullname: str) -> None:
    global torch  # _stash reads it; `import torch` in here binds only locally
    if not CAPTURE_MODE:
        return
    try:
        import torch

        # sys.modules, not an import: the parent package's attribute for this
        # submodule is only set after exec_module returns, so importing the
        # name here would fail mid-load.
        module = sys.modules[fullname]
        if fullname == "sglang.srt.layers.logprob_processor":
            _patch_input_logprob(torch, module)
        elif fullname == "sglang.srt.model_executor.model_runner":
            _patch_model_runner(torch, module)
        elif fullname == "sglang.srt.batch_invariant_ops.batch_invariant_ops":
            _patch_batch_invariant_matmul(torch, module)
        _patch_log(f"applied: {fullname}")
    except Exception as failure:
        _patch_log(f"FAILED: {fullname}: {type(failure).__name__}: {failure}")


def _score_rows(rows):
    """Reduce on the device before transferring rows to the worker stash."""
    import numpy as np

    with open(os.path.join(STASH_DIR, "layout.json"), encoding="utf-8") as layout:
        vocab, count = json.load(layout)
    if rows.ndim != 2 or rows.shape[1] != vocab:
        raise ValueError(f"unexpected score shape {rows.shape} for vocabulary {vocab}")
    if count is None:
        return rows.cpu().numpy()
    dtype = np.dtype([
        ("ids", "<i4", count),
        ("log_probs", "<f4", count),
        ("tail", "<f4"),
        ("mean", "<f4"),
    ])
    result = np.empty(len(rows), dtype=dtype)
    for start in range(0, len(rows), 64):
        values = rows[start:start + 64]
        target = result[start:start + 64]
        ids = torch.argsort(values, dim=1, descending=True, stable=True)[:, :count]
        omitted = values.exp()
        omitted.scatter_(1, ids, 0)
        target["ids"] = ids.int().cpu().numpy()
        target["log_probs"] = values.gather(1, ids).cpu().numpy()
        target["tail"] = omitted.sum(dim=1).cpu().numpy()
        target["mean"] = values.mean(dim=1).cpu().numpy()
    return result


def _stash(kind: str, rows, counter: list) -> None:
    import numpy as np

    if not _is_stash_rank():
        return
    counter[0] += 1
    path = os.path.join(STASH_DIR, f"{kind}_{os.getpid()}_{counter[0]:08d}.npz")
    try:
        np.savez(path, rows=_score_rows(rows.detach()))
        with open(path + ".done.json", "w", encoding="utf-8") as done:
            json.dump({"kind": kind}, done)
    except Exception as failure:
        _patch_log(f"stash FAILED: {kind}: {type(failure).__name__}: {failure}")


def _patch_input_logprob(torch, module) -> None:
    """The prefill tap on the 0.5.21+ lines: InputLogprobProcessor.forward
    computes the full-vocabulary log-softmax of the input positions through
    an injected ``get_logits_fn``. The wrapper wraps that callable, computes
    the fp32 log-softmax of the logits it returns (before the original's
    own reductions touch them) and stashes it, one archive per call: the
    rows are the prefill's, in input order, whatever chunking the original
    applies downstream. The processor only runs for extends that request
    input logprobs, which is exactly the score path's prefill-only requests.
    """
    if getattr(module.InputLogprobProcessor.forward, "_serve_patched", False):
        return
    counter = [0]
    original = module.InputLogprobProcessor.forward

    def forward_with_stash(self, pruned_states=None, sample_indices=None,
                           input_logprob_indices=None, token_to_seq_idx=None,
                           lm_head=None, get_logits_fn=None,
                           logits_metadata=None, **kwargs):
        def capturing_get_logits(hidden_states, lm_head_arg, metadata,
                                 *args, **kwargs_inner):
            logits = get_logits_fn(hidden_states, lm_head_arg, metadata,
                                   *args, **kwargs_inner)
            try:
                probs = torch.log_softmax(logits.detach().to(torch.float32), dim=-1)
                _stash("prefill", probs, counter)
            except Exception:
                pass
            return logits

        return original(self, pruned_states=pruned_states,
                         sample_indices=sample_indices,
                         input_logprob_indices=input_logprob_indices,
                         token_to_seq_idx=token_to_seq_idx, lm_head=lm_head,
                         get_logits_fn=capturing_get_logits,
                         logits_metadata=logits_metadata, **kwargs)

    forward_with_stash._serve_patched = True
    module.InputLogprobProcessor.forward = forward_with_stash


def _patch_batch_invariant_matmul(torch, module) -> None:
    """Cap the batch-invariant persistent matmul's pipeline depth on sm_120.

    The 5090 has 99 KB of shared memory per block, not Hopper's 227 KB. The
    persistent triton matmul ships with num_stages=3, whose fp32 and bf16
    tile configs both need 106,496 bytes and die with OutOfResources at
    kernel launch (verified on mamba-2.8b-hf: the SSM's matmuls hit it
    during CUDA-graph capture; sm_90-class cards never see it). Two
    pipeline stages fit; the stage count is a scheduling knob and changes
    no arithmetic.
    """
    if getattr(module.matmul_kernel_persistent, "_serve_stage_capped", False):
        return
    original_kernel = module.matmul_kernel_persistent

    class _StageCappedKernel:
        def __getitem__(self, grid):
            inner = original_kernel[grid]

            def launch(*args, **kwargs):
                try:
                    capability = torch.cuda.get_device_capability()
                except Exception:
                    capability = None
                if capability is not None and capability[0] == 12:
                    stages = int(kwargs.get("num_stages") or 0)
                    if stages > 2:
                        kwargs = {**kwargs, "num_stages": 2}
                return inner(*args, **kwargs)

            return launch

    _StageCappedKernel._serve_stage_capped = True
    module.matmul_kernel_persistent = _StageCappedKernel()


def _patch_model_runner(torch, module) -> None:
    if getattr(module.ModelRunner.sample, "_serve_patched", False):
        return
    counter = [0]
    original = module.ModelRunner.sample

    def sample_with_stash(self, logits_output, forward_batch, *args, **kwargs):
        try:
            if forward_batch.return_logprob:
                probs = torch.log_softmax(
                    logits_output.next_token_logits.to(torch.float32), dim=-1
                )
                _stash("decode", probs, counter)
        except Exception:
            pass
        return original(self, logits_output, forward_batch, *args, **kwargs)

    sample_with_stash._serve_patched = True
    module.ModelRunner.sample = sample_with_stash


_stub_sgl_kernel_finder()
if CAPTURE_MODE:
    _patch_log(f"patch module loaded: stash={STASH_DIR}")
    # On demand: kill -USR1 <pid> dumps every thread's stack to stderr —
    # the hang diagnosis path where ptrace is unavailable.
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, all_threads=True)
    # Ahead of PathFinder: appended finders never run, because PathFinder
    # answers first. This finder only claims its targets and asks
    # PathFinder for their real specs, so being first is safe.
    sys.meta_path.insert(0, _PatchOnLoadFinder())
