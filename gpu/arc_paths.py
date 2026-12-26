"""Locate mounted inputs.

Kept in its own module with no heavy imports: the launcher needs the data path
before any worker exists, and importing the solver in the parent process would
pull in unsloth, which patches the interpreter and must only happen inside a
worker.
"""
import glob
import os


ROOTS = [r for r in (os.getenv("ARCB_INPUT_ROOT"), "/kaggle/input", "/content") if r]


def find_data():
    """The competition data directory, whichever layout Kaggle mounted."""
    env = os.getenv("ARCB_DATA")
    if env and os.path.isdir(env):
        return env
    for d in ("/kaggle/input/competitions/arc-prize-2026-arc-agi-2",
              "/kaggle/input/arc-prize-2026-arc-agi-2"):
        if os.path.isdir(d):
            return d
    for root in ROOTS:
        if not os.path.isdir(root):
            continue
        hits = glob.glob(os.path.join(root, "**", "arc-agi_training_challenges.json"),
                         recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    raise RuntimeError(f"competition data not found under {ROOTS}")


def find_model(hint=None):
    """The mounted model directory.

    Kaggle's mount path for an attached model depends on slug casing and
    version, and getting it wrong wastes a whole run before the first task.
    Search for a config.json with weights beside it rather than hard-coding.
    """
    hint = hint or os.getenv("ARCB_MODEL")
    if hint and os.path.exists(os.path.join(hint, "config.json")):
        return hint
    roots = list(ROOTS)
    if hint:
        roots.insert(0, hint)            # kagglehub may nest below the hint
    for root in roots:
        if not os.path.isdir(root):
            continue
        for suffix in ("**/qwen3_4b_grids*/**/config.json",
                       "**/qwen3_*/**/config.json",
                       "**/config.json"):
            for p in sorted(glob.glob(os.path.join(root, suffix), recursive=True)):
                d = os.path.dirname(p)
                if any(glob.glob(os.path.join(d, ext)) for ext in ("*.safetensors", "*.bin")):
                    return d
    raise RuntimeError(f"no model directory with a config.json found under {roots}")


def describe_inputs(max_entries=200):
    """A compact listing of what actually got mounted, for run logs."""
    out = []
    root0 = next((r for r in ROOTS if os.path.isdir(r)), "/kaggle/input")
    for root, dirs, files in os.walk(root0):
        depth = root.count(os.sep) - 2
        if depth > 4:
            dirs[:] = []
            continue
        interesting = [f for f in files
                       if f.endswith((".json", ".safetensors", ".bin", ".model"))]
        if interesting:
            out.append(f"{root}  ({len(files)} files) -> {interesting[:4]}")
        if len(out) >= max_entries:
            break
    return "\n".join(out)
