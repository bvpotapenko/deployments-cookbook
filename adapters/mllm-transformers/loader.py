"""
Load a transformer model for the serving deployment
"""
from __future__ import annotations
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	import torch


def load_model(
	*, 
	submission_dir: Path | None = None,
	weights: Path,
	device: str,
	dtype: torch.dtype,
	attention: str	
):

	if submission_dir:
		from submission import import_submission
		entry = import_submission(submission_dir)
		if not hasattr(entry, "WEIGHTS_DIR"):
			raise ValueError(f"{entry.__file__} doesn not define WEIGHS_DIR")
		entry.WEIGHTS_DIR = str(weights)
		print(f"Loading submitted model from {entry.__file__}", flush=True)
		return entry.load_model(device=device, dtype=dtype)

	print(f"Loading original checkpoint from {weights}", flush=True)
	from transformers import AutoModelForCausalLM, AutoTokenizer
	tokenizer = AutoTokenizer.from_pretrained(
		weights,
		trust_remote_code=True
	)
	model = AutoModelForCausalLM.from_pretrained(
		weights,
		torch_dtype=dtype,
		trust_remote_code=True,
		attn_implementation=attention
	)
	model = model.to(device).eval()
	
	return model, tokenizer

# entry is the imported run_inference.py
def load_with_postload_optimizations(entry, optimization, *, weights, device, dtype):
	entry.WEIGHTS_DIR = str(weights)
	model, tokenizer = entry.load_model(device=device, dtype=dtype)
	optimization.apply_all_optimizations(model)
	return model, tokenizer