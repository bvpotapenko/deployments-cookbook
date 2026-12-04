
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