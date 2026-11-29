"""Quick verification test for all 3 models in the pool on GPU."""
import os
import sys
import torch

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.default_config import HeteroDesignerConfig
from agents.llm_pool import LLMPool

def main():
    print("=" * 60)
    print("  Testing Hetero-Designer LLM Pool on GPU")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available:  {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU device:      {torch.cuda.get_device_name(0)}")
        print(f"bfloat16 support:{torch.cuda.is_bf16_supported()}")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"

    pool = LLMPool.from_config(cfg, use_mock=False)
    print(f"\nPool initialized with {pool.size()} models: {pool.get_names()}\n")

    results = {}
    for i in range(pool.size()):
        llm = pool.get_llm(i)
        name = llm.get_name()
        print(f"--- [Testing {i+1}/{pool.size()}] {name} ---")
        try:
            out = llm.generate("Say hi in one sentence.", max_tokens=30)
            print(f"  [SUCCESS] {name} response:\n    {out}\n")
            results[name] = True
        except Exception as e:
            print(f"  [FAILED] {name} error:\n    {e}\n")
            results[name] = False

    print("=" * 60)
    print("Summary:")
    for name, success in results.items():
        status = "PASSED" if success else "FAILED"
        print(f"  {name}: {status}")
    print("=" * 60)

    all_passed = all(results.values())
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())
