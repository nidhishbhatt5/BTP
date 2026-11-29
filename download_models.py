"""Pre-download all HuggingFace models and datasets for offline HPC use.

Run this ONCE on a node with internet access (or on the login node if it
has internet):

    python download_models.py

This caches:
    1. The three LLM agent models (Qwen, Llama, Gemma)
    2. The sentence-transformer backbone (all-MiniLM-L6-v2)
    3. The GSM8K dataset

After this, all SLURM jobs can run with HF_HUB_OFFLINE=1.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def download_llm_models():
    """Download the three LLM models used by the heterogeneous pool."""
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    model_ids = [
        "Qwen/Qwen2.5-3B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct",
        "google/gemma-3-4b-it",
    ]

    for model_id in model_ids:
        print(f"\n{'='*60}")
        print(f"  Downloading: {model_id}")
        print(f"{'='*60}")
        try:
            AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            print(f"  Tokenizer OK: {model_id}")

            if model_id == "google/gemma-3-4b-it":
                processor = AutoProcessor.from_pretrained(
                    model_id, trust_remote_code=True
                )
                print(f"  Processor OK: {model_id}")
                del processor

            # Download weights only (don't load into GPU memory)
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                torch_dtype="auto",
                device_map="cpu",
                low_cpu_mem_usage=True,
            )
            del model  # free memory
            print(f"  Model OK: {model_id}")
        except Exception as e:
            print(f"  WARNING: Could not download {model_id}: {e}")
            print(f"  (This model may require gated access or HF login)")


def download_sentence_transformer():
    """Download the sentence-transformer used by the SemanticEncoder."""
    print(f"\n{'='*60}")
    print(f"  Downloading: all-MiniLM-L6-v2 (sentence-transformer)")
    print(f"{'='*60}")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        # Quick test
        emb = model.encode(["test"])
        print(f"  Sentence-transformer OK (dim={emb.shape[-1]})")
        del model
    except Exception as e:
        print(f"  WARNING: Could not download sentence-transformer: {e}")


def download_gsm8k():
    """Download the GSM8K dataset."""
    print(f"\n{'='*60}")
    print(f"  Downloading: GSM8K dataset")
    print(f"{'='*60}")
    try:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main")
        print(f"  GSM8K OK: {len(ds['train'])} train, {len(ds['test'])} test")
    except Exception as e:
        print(f"  WARNING: Could not download GSM8K: {e}")


if __name__ == "__main__":
    hf_home = os.environ.get("HF_HOME", "")
    st_home = os.environ.get("SENTENCE_TRANSFORMERS_HOME", "")
    print(f"HF_HOME = {hf_home or '(default ~/.cache/huggingface)'}")
    print(f"SENTENCE_TRANSFORMERS_HOME = {st_home or '(default)'}")

    download_sentence_transformer()
    download_gsm8k()
    download_llm_models()

    print(f"\n{'='*60}")
    print(f"  All downloads complete!")
    print(f"  You can now run jobs with HF_HUB_OFFLINE=1")
    print(f"{'='*60}")
