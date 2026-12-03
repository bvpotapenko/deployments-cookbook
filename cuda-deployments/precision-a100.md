# OCR and Qwen precision on A100

Use Transformers as the FP32 reference for DeepSeek-OCR-2 and Qwen3.8-27B. Freeze its generated continuations once. Score each secondary engine on those same IDs. Benchmark speed separately using the ordinary BF16 serving configuration and the original media set.

## Qwen3.8-27B

The A100-PCIE cards in this run have 40 GiB each. Two cards hold the BF16 model and served real videos with tensor parallelism 2. The checkpoint contains roughly 52 GiB of BF16 weights. Loading those tensors in FP32 requires roughly 104 GiB before activations, state or KV cache. Give the full-FP32 Transformers reference a larger GPU allocation. The pinned revision is `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.

### Transformers reference

Use Transformers 5.22.1, working TorchCodec and FFmpeg 6 libraries, and the native PyTorch GatedDeltaNet implementation for FP32. Set `SERVE_DTYPE=float32`, `NVIDIA_TF32_OVERRIDE=0`, and `TRITON_F32_DEFAULT=ieee` for the KOT deployment. Inspect the model dtype from the running server. The A100 capture scored 20 videos and replayed all 11,559 generated tokens through full prefill.

For a live check, launch the KOT Transformers adapter in its reference environment. Set `DEPLOYMENTS` to the checkout and `MODEL` to the pinned snapshot. Check the returned revision, dtype, and devices before a full capture.

```bash
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 SERVE_DTYPE=float32 \
NVIDIA_TF32_OVERRIDE=0 TRITON_F32_DEFAULT=ieee \
SERVE_MLLM_PYTHON="$HOME/kotvenv-tf-5.22.1-cu130/bin/python" \
  "$DEPLOYMENTS/cuda-deployments/mllm-transformers/serve.sh" \
    --port 18080 --model "$MODEL" --device cuda
```

From another terminal run `curl -fsS http://127.0.0.1:18080/info`. End this test process before starting the collector, which launches its own deployment. This allocation made six cards visible to Accelerate. The recorded reference placed model parameters on five.

### vLLM 0.33.0

A full model launch with `--dtype float32` failed during engine initialization in `ChunkGatedDeltaRuleFunction` on SM80. The mixed profile below served both the regular and designated long video. Set `MODEL` to the local checkpoint directory and use two available A100s.

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve "$MODEL" \
  --tensor-parallel-size 2 --dtype bfloat16 \
  --mamba-cache-dtype float32 --mamba-ssm-cache-dtype float32 \
  --hf-overrides '{"head_dtype":"float32"}'
```

KOT's serving adapter initializes the engine through its Python API. Pass these equivalent settings in the environment of the capture.

```bash
export SERVE_VLLM_DTYPE=bfloat16
export SERVE_VLLM_MAMBA_CACHE_DTYPE=float32
export SERVE_VLLM_MAMBA_SSM_CACHE_DTYPE=float32
export SERVE_VLLM_HEAD_DTYPE=float32
```

Check the deployment log for `model=torch.bfloat16 head=torch.float32 mamba_cache=float32 mamba_ssm_cache=float32 kv_cache=auto`. In this release, `head_dtype` goes through the Hugging Face configuration override. The generative head uses BF16 operands with FP32 accumulation and output on CUDA. Qwen already requests FP32 SSM state in its checkpoint. The explicit convolution-cache and head settings distinguish this profile from the default. The attention KV cache follows the model dtype. vLLM's KV and vision-attention dtype options do not offer FP32 for this BF16 configuration. [vLLM engine arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/) · [generation head implementation](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/layers/logits_processor.py)

### SGLang 0.5.23

The full `dtype=float32` engine launch on A100 stopped in `gemma_rmsnorm` with `failed to dispatch data type Float`. Test BF16 weights with FP32 SSM state, LM-head output, and intermediate reductions in Triton attention. The original-logprob switch requests scores before sampling transformations. KOT separately captures a full-vocabulary FP32 log-softmax from logits on its scoring path.

```bash
CUDA_VISIBLE_DEVICES=0,1 SGLANG_RETURN_ORIGINAL_LOGPROB=1 \
  python -m sglang.launch_server --model-path "$MODEL" --tp-size 2 \
  --dtype bfloat16 --mamba-ssm-dtype float32 --enable-fp32-lm-head \
  --attention-backend triton --triton-attention-reduce-in-fp32
```

For the KOT deployment use the same profile for the two-token smoke test and the full correctness capture.

```bash
export SERVE_DTYPE=bfloat16 SERVE_SGLANG_MAMBA_SSM_DTYPE=float32
export SERVE_SGLANG_FP32_LM_HEAD=1 SERVE_SGLANG_TRITON_ATTN_REDUCE_FP32=1
export SGLANG_RETURN_ORIGINAL_LOGPROB=1 SERVE_SGLANG_MEM_FRACTION=0.78
```

On 2 × 40 GiB A100, a 0.89 static cache fraction left 1.03 GiB free when a video request needed a further 1.19 GiB. Reduce the static allocation before removing a precision setting. The server logged FP32 head and Triton reduction enabled, TF32 matmul disabled and TP=2. The SSM option selects the recurrence state dtype. The attention option requests FP32 reductions from the Triton backend. Each remaining linear layer and the gated-delta input still use the model dtype. Record the engine args from the boot log, vocabulary width, live model dtype and the outcome of a real video decode and replay. [SGLang execution options](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/arg_groups/fields/exec_.py)

## DeepSeek-OCR-2

Use the pinned checkpoint `aaa02f3811945a91062062994c5c4a3f4c0af2b0` with its KOT-compatible Transformers loader. The A100 ran Transformers 5.22.1 and vLLM 0.33.0 with FP32 model weights on one card. Set `SERVE_DTYPE=float32` for Transformers or `SERVE_VLLM_DTYPE=float32` for vLLM. Test a regular image and the tiled `crypto_paper` image before collecting the whole set. Both engines passed that test. On 14,302 identical historical token positions these engines had 72 flips in BF16 and zero in FP32 on A100.

SGLang 0.5.23 on the same A100 failed during a strict FP32 launch. Its deterministic Triton prefill requested 196,608 bytes of shared memory, above the SM80 limit of 166,912. Disabling deterministic inference changed the first failure to the RMSNorm dispatch for Float. The BF16 profile below served both images and replayed all 14,302 historical rows. Omit the Qwen-specific SSM option for OCR.

```bash
export SERVE_DTYPE=bfloat16 SERVE_SGLANG_FP32_LM_HEAD=1
export SERVE_SGLANG_TRITON_ATTN_REDUCE_FP32=1 SGLANG_RETURN_ORIGINAL_LOGPROB=1
```

The mixed OCR profile had 43 top-token flips against FP32 Transformers on those 14,302 rows. The pure-FP32 Transformers vs vLLM pair had a worst per-row log-probability difference of 1.11115 at generated row 5,485 of `crypto_paper.cont`. The difference was on vocabulary ID 7163. Both engines selected ID 11.

## Comparing the captures

Keep the same model revision, input IDs, media preprocessing, sampling settings and row count within each comparison. Give a mixed golden a name that states `bf16` and its FP32 overrides. Speed uses a fresh process with the ordinary serving settings. Report its dtype separately.

Set precision when launching the deployment. For Qwen, the recipes above report `full-fp32` for Transformers correctness, `mixed-bf16` for vLLM and SGLang correctness, and `bfloat16` for ordinary speed runs. KOT records the profile from each serving process automatically.

For Qwen on vLLM 0.33.0 and SGLang 0.5.23, `components.lm_head` reports the projection output dtype. In the mixed configuration both CUDA engines multiply BF16 hidden states by BF16 head weights and request FP32 output. `components.log_probs` records the dtype of the scores returned to KOT.

For Transformers, inspect `controls.torch_cuda_matmul_allow_tf32`, `controls.torch_cudnn_allow_tf32` and any `NVIDIA_TF32_OVERRIDE` alongside the parameter dtypes. These settings describe which operations may use TF32 on the GPU.

To inspect a new golden, run this on the collection host with `GOLDEN` set to its directory name. Each row identifies the record, model dtype, component dtypes and controls.

```bash
cd "${KOT_STORE:-$HOME/kot_store}/goldens/$GOLDEN"
jq '{record: input_filename, model: .provenance.model_dtype,
     precision: .provenance.server.precision}' capture_0/capture.json speed_*/capture.json
```

1. Verify the reference's `capture_0/capture.json`, manifest checksums, finite rows and live model dtype. Freeze its continuations with `kot.gather freeze continuation --all`.
2. Score the secondary on the resulting frozen input version with `prefill,decode`. Compare reference and secondary continuation **prefills**. The secondary's designated long decode also supplies its own decode/prefill comparison.
3. For a precision experiment, also replay the archived BF16 frozen IDs with `prefill` on each A100 profile. Compare each profile against the same A100 FP32 Transformers replay. Run plain BF16 on the same cards to distinguish hardware and dtype effects.
4. If an engine rejects a setting, retain its args and first underlying error. Change one setting, replay the same small media case, and record the result before a full capture. A missing compiler, missing shared library or exhausted memory is a setup failure. A capture supports a precision claim only after the real score path returns finite rows of the expected width.

## Precision of the archived Qwen A100 goldens

The three directories below predate structured precision reporting. These settings come from each record's original `capture.json` and its SHA-256-verified `runner.log`. Each correctness record received FP32 log-probability rows.

| Golden under `$KOT_STORE/goldens/` | Correctness (`capture_0`) | Speed (`speed_0`) |
|---|---|---|
| `qwen3.8-27b-a100-transformers-fp32-ref-20261130` | All floating parameters FP32 | All floating parameters BF16 |
| `qwen3.8-27b-a100-vllm-bf16-conv-ssm-head-secondary-20261130` | BF16 model. FP32 head output, Mamba convolution cache and SSM cache. Attention KV cache set to `auto`. | BF16 model and head. Convolution cache and KV cache set to `auto`. The default SSM cache was FP32. |
| `qwen3.8-27b-a100-sglang-bf16-ssm-head-attn-secondary-20261130` | BF16 model and allocated KV cache. FP32 SSM state requested. FP32 LM head and Triton attention reduction enabled. | BF16 model and allocated KV cache. The SSM dtype used the engine default. FP32 head and Triton reduction overrides were off. |

In the Transformers records, `provenance.server.floating_parameter_dtypes` gives the observed parameter types. In vLLM, the `[precision]` line records the model, head and three cache settings. In SGLang, the server arguments record the precision switches and the `KV Cache is allocated` line gives the allocated dtype. These records establish the configuration. A switch alone does not measure the arithmetic inside every kernel.
