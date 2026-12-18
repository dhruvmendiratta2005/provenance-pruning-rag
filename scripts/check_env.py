"""Check that the environment is set up correctly.

Run from the project folder:   uv run python -m scripts.check_env
Add --llm to also test the LLM connection configured in .env.
"""
import importlib
import sys

OK, BAD = "[ OK ]", "[FAIL]"
failures = 0


def check(label, fn):
    global failures
    try:
        detail = fn()
        print(f"{OK} {label}" + (f": {detail}" if detail else ""))
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"{BAD} {label}: {e}")


check("Python 3.11", lambda: (sys.version.split()[0]
      if sys.version_info[:2] == (3, 11) else (_ for _ in ()).throw(RuntimeError(sys.version))))

for mod in ["mcp", "openai", "datasets", "transformers", "sentence_transformers",
            "faiss", "yaml", "pandas", "codecarbon", "tiktoken", "dotenv"]:
    check(f"import {mod}", lambda m=mod: getattr(importlib.import_module(m), "__version__", ""))


def gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"torch {torch.__version__} installed, but CUDA GPU not available (CPU only)")
    name = torch.cuda.get_device_name(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return f"torch {torch.__version__}, {name}, {mem:.1f} GB"


check("PyTorch + CUDA GPU", gpu)

if "--llm" in sys.argv:
    def llm():
        from agent.llm import LLMClient
        c = LLMClient()
        r = c.complete("Reply with exactly one word: ready")
        return f"{c.model} replied '{r.text.strip()}' in {r.latency_s:.1f}s"
    check("LLM connection (.env)", llm)

print()
print("All checks passed." if failures == 0 else f"{failures} check(s) failed - see above.")
sys.exit(1 if failures else 0)
