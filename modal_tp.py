"""Run tensor-parallel tests and benchmarks on two Modal L4 GPUs.

``correctness`` builds the project image and runs either the two-GPU executor
test or the full test suite. It does not download model weights.

``model`` first downloads the requested Hugging Face checkpoint from a CPU-only
Modal function into the persistent ``distributed-paged-inference-models``
Volume. Later runs reuse those weights. A two-GPU function then benchmarks TP=1
and TP=2 in balanced AB/BA order, checks that their greedy outputs match, and
prints latency and throughput speedups. Set ``HF_TOKEN`` locally for this mode.

Run from the repository root with one of:

    modal run modal_tp.py --mode correctness
    modal run modal_tp.py --mode model
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

from benchmarks.tensor_parallel_comparison import compare_tensor_parallel

DEFAULT_MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
MODEL_MOUNT_PATH = Path("/models")
REPOSITORY_PATH = Path("/repo")

app = modal.App("distributed-paged-inference-tp")
model_volume = modal.Volume.from_name(
    "distributed-paged-inference-models",
    create_if_missing=True,
)
local_hugging_face_token = os.environ.get("HF_TOKEN", "")
hugging_face_secret = modal.Secret.from_dict({"HF_TOKEN": local_hugging_face_token})

image = (
    modal.Image.debian_slim(python_version="3.14")
    .uv_sync(".", groups=["dev"])
    .env({"PYTHONPATH": "/repo:/repo/src", "NCCL_DEBUG": "INFO"})
    .add_local_dir(
        Path(__file__).parent,
        remote_path=str(REPOSITORY_PATH),
        ignore=[
            ".git/**",
            ".venv/**",
            "models/**",
            "**/__pycache__/**",
            ".pytest_cache/**",
        ],
    )
)


@app.function(
    image=image,
    gpu="L4:2",
    cpu=2,
    memory=8192,
    timeout=20 * 60,
)
def run_correctness_tests(full_suite: bool = False) -> None:
    """Run the exact dense-versus-TP test, or the complete test suite."""

    test_targets = ["tests"] if full_suite else ["tests/test_executor.py"]
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *test_targets, "-rs"],
        cwd=REPOSITORY_PATH,
        check=True,
    )


@app.function(
    image=image,
    volumes={MODEL_MOUNT_PATH: model_volume},
    secrets=[hugging_face_secret],
    cpu=4,
    memory=8192,
    timeout=60 * 60,
)
def download_model(model_id: str) -> str:
    """Download a gated Hugging Face checkpoint once into a Modal Volume."""

    from huggingface_hub import snapshot_download

    model_path = MODEL_MOUNT_PATH / model_id.rsplit("/", maxsplit=1)[-1]
    if not (model_path / "config.json").exists():
        snapshot_download(repo_id=model_id, local_dir=model_path)
        model_volume.commit()
    else:
        print(f"Reusing checkpoint at {model_path}")
    return str(model_path)


@app.function(
    image=image,
    gpu="L4:2",
    volumes={MODEL_MOUNT_PATH: model_volume},
    cpu=4,
    memory=16384,
    timeout=60 * 60,
)
def run_model_comparison(
    model_path: str,
    warmups: int = 1,
    runs_per_pass: int = 3,
) -> dict[str, object]:
    """Benchmark TP=1 and TP=2 in balanced order and compare greedy output."""

    comparison = compare_tensor_parallel(model_path, warmups, runs_per_pass)
    print(json.dumps(comparison, indent=2))
    return comparison


@app.local_entrypoint()
def main(
    mode: str = "correctness",
    full_suite: bool = False,
    model_id: str = DEFAULT_MODEL_ID,
    warmups: int = 1,
    runs_per_pass: int = 3,
) -> None:
    """Select the cheap test path or the persisted real-model comparison."""

    if mode == "correctness":
        run_correctness_tests.remote(full_suite)
        return
    if mode == "model":
        if not local_hugging_face_token:
            raise ValueError("mode 'model' requires HF_TOKEN in the local environment")
        model_path = download_model.remote(model_id)
        run_model_comparison.remote(model_path, warmups, runs_per_pass)
        return
    raise ValueError("mode must be 'correctness' or 'model'")
