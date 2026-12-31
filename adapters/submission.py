
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

# for mistral import_submission(directory, "scripts/optimizations.py")
# for deepseek import_submission(directory)
def import_submission(submission_dir: Path, filename: str = "run_inference.py"):
    root = submission_dir.resolve()
    entry = root / filename
    if not entry.is_file():
        raise FileNotFoundError(entry)

    sys.path.insert(0, str(root))
    spec = spec_from_file_location("submitted_inference", entry)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {entry}")

    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure_vllm(submission_dir: Path, args) -> None:
    """Apply an implementation package to the same engine that handles both routes."""
    entry = import_submission(submission_dir)
    fixed = {
        name: getattr(args, name, None)
        for name in ("model", "tokenizer", "device", "dtype", "host", "port")
    }
    if entry.configure(args) is not None:
        raise TypeError("configure(args) must edit the supplied namespace in place")
    for name, value in fixed.items():
        if getattr(args, name, None) != value:
            raise ValueError(f"configure(args) changed the fixed {name} setting")
