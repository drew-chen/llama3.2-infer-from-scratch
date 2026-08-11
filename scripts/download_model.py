"""Download a supported gated Llama 3.2 checkpoint from Hugging Face."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError

MODEL_IDS = {
    "1B": "meta-llama/Llama-3.2-1B-Instruct",
    "3B": "meta-llama/Llama-3.2-3B-Instruct",
}
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-size",
        choices=MODEL_IDS,
        default="1B",
        help="Llama 3.2 Instruct checkpoint size (default: %(default)s)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_id = MODEL_IDS[args.model_size]
    model_dir = MODELS_DIR / model_id.rsplit("/", 1)[-1]
    try:
        path = snapshot_download(
            repo_id=model_id,
            local_dir=model_dir,
            allow_patterns=[
                "*.json",
                "*.model",
                "*.safetensors",
                "LICENSE*",
                "README.md",
                "USE_POLICY.md",
            ],
        )
    except GatedRepoError as error:
        raise SystemExit(
            "Llama 3.2 is gated. Accept its license at "
            f"https://huggingface.co/{model_id}, "
            "then run `uv run hf auth login` and retry."
        ) from error
    print(f"Downloaded {model_id} to {path}")


if __name__ == "__main__":
    main()
