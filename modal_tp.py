"""Run tensor-parallel correctness and model benchmarks on Modal.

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

from benchmarks.benchmark_results import (
    aggregate_passes,
    concise_result,
    outputs_by_scenario,
    speedups,
)

APP_NAME = "distributed-paged-inference-tp"
DEFAULT_MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
MODEL_MOUNT_PATH = Path("/models")
REPOSITORY_PATH = Path("/repo")

app = modal.App(APP_NAME)
model_volume = modal.Volume.from_name(
    "distributed-paged-inference-models",
    create_if_missing=True,
)
local_hugging_face_token = os.environ.get("HF_TOKEN", "")
hugging_face_secret = modal.Secret.from_dict({"HF_TOKEN": local_hugging_face_token})

image = (
    modal.Image.debian_slim(python_version="3.14")
    .uv_sync(".", groups=["dev"])
    .env({"PYTHONPATH": "/repo:/repo/src"})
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


def _subprocess_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(REPOSITORY_PATH / "src")
    environment["NCCL_DEBUG"] = "INFO"
    return environment


@app.function(
    image=image,
    gpu="L4:2",
    cpu=2,
    memory=8192,
    timeout=20 * 60,
)
def run_correctness_tests(full_suite: bool = False) -> None:
    """Run the exact dense-versus-TP test, or the complete test suite."""

    import torch

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")
    print(f"NCCL available: {torch.distributed.is_nccl_available()}")
    print(f"Visible GPUs: {torch.cuda.device_count()}")
    for index in range(torch.cuda.device_count()):
        print(f"GPU {index}: {torch.cuda.get_device_name(index)}")

    test_targets = ["tests"] if full_suite else ["tests/test_executor.py"]
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *test_targets, "-rs"],
        cwd=REPOSITORY_PATH,
        env=_subprocess_environment(),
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

    orders = ((1, 2), (2, 1))
    pass_results: dict[int, list[dict[str, object]]] = {1: [], 2: []}
    for pass_index, tensor_parallel_order in enumerate(orders):
        for order_index, tensor_parallel_size in enumerate(tensor_parallel_order):
            output_path = Path(
                f"/tmp/pass-{pass_index}-order-{order_index}-tp-"
                f"{tensor_parallel_size}.json"
            )
            subprocess.run(
                [
                    sys.executable,
                    "benchmarks/benchmark_tensor_parallel.py",
                    "--model-path",
                    model_path,
                    "--tensor-parallel-size",
                    str(tensor_parallel_size),
                    "--warmups",
                    str(warmups),
                    "--runs",
                    str(runs_per_pass),
                    "--output",
                    str(output_path),
                ],
                cwd=REPOSITORY_PATH,
                env=_subprocess_environment(),
                check=True,
                stdout=subprocess.DEVNULL,
            )
            pass_results[tensor_parallel_size].append(
                json.loads(output_path.read_text(encoding="utf-8"))
            )

    dense_result = aggregate_passes(pass_results[1])
    parallel_result = aggregate_passes(pass_results[2])
    if outputs_by_scenario(dense_result) != outputs_by_scenario(parallel_result):
        raise RuntimeError("TP=1 and TP=2 produced different greedy token IDs")

    comparison = {
        "model_path": model_path,
        "outputs_match": True,
        "execution_order": [list(order) for order in orders],
        "tp1": concise_result(dense_result),
        "tp2": concise_result(parallel_result),
        "speedups": speedups(dense_result, parallel_result),
    }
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
        run_model_comparison.remote(
            model_path,
            warmups,
            runs_per_pass,
        )
        return
    raise ValueError("mode must be 'correctness' or 'model'")
