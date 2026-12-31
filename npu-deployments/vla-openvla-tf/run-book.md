# OpenVLA Transformers candidate on Ascend 910B

This deployment runs the A100 Transformers implementation of `openvla/openvla-7b` on one NPU. Its `openvla.py` comes from `cuda-deployments/vla-openvla-tf` in this repository, with SHA-256 `0d20d844cda441bd79de763342475e64281012e92c18de19fd625d241092e1c1`. The HTTP score handler, camera preprocessing, prompt, action bins, and `bridge_orig` unnormalization follow the CUDA reference.

For correctness runs, set `SERVE_DTYPE=float32` before starting the server. Mount the checkpoint directory or the cache containing `snapshots/47a0ec7fc4ec123775a391911046cf33cf9ed83f`. The server reads the revision from the loaded snapshot and the dtype and device from a model parameter.

Inside the Ascend VLA image, with the NPU and driver mounted, run the contract check from the deployment directory.

```bash
SERVE_DTYPE=float32 /usr/local/python3.12.16/bin/python3.12 self_check.py \
  --deployment . --model /model --device npu
```

To serve directly in that image, run `SERVE_DTYPE=float32 ./serve.sh --port 8090 --model /model --device npu`. The launcher initializes CANN before importing Torch. The server exposes `GET /info`, `POST /infer`, and `POST /score`. Decode generates seven greedy actions using a KV cache. Prefill scores the image, prompt and supplied actions together with `use_cache=False`. Requesting seven rows returns the seven distributions that predict those action IDs, including the first action predicted by the last prompt position.

## Loading an implementation package

Place `adapters/submission.py` beside `serve.py` and put the package in
`candidate/` beside them. An absent or empty directory starts the stock
implementation. A nonempty directory must contain `run_inference.py`.

Implement `Policy(model_dir, device, unnorm_key)` with the same interface as
`openvla.Policy`. The server uses this instance for warmup, actions and
token scores. Its model and tokenizer also supply the server metadata.
