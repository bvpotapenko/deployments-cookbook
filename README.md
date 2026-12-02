Each deployment serves a model behind two interfaces: one returns
pre-sampling full-vocabulary log-probabilities per position, the other is
OpenAI-compatible (normal inference, speed tests).

For DeepSeek-OCR-2 and Qwen3.8-27B on A100, see the [CUDA precision runbook](cuda-deployments/precision-a100.md).
