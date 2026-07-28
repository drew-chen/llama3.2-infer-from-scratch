"""Download the project's default gated checkpoint from Hugging Face."""

from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "Llama-3.2-1B-Instruct"


def main() -> None:
    try:
        path = snapshot_download(
            repo_id=MODEL_ID,
            local_dir=MODEL_DIR,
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
            "https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct, "
            "then run `uv run hf auth login` and retry."
        ) from error
    print(f"Downloaded {MODEL_ID} to {path}")


if __name__ == "__main__":
    main()
