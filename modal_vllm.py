"""Run two-GPU correctness tests or compare this engine with vLLM on Modal."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import modal

from benchmarks.benchmark_reporting import (
    BenchmarkEngine,
    BenchmarkResult,
    TensorParallelSize,
    aggregate_passes,
    concise_result,
    outputs_by_scenario,
    speedups,
)

type BenchmarkConfiguration = tuple[TensorParallelSize, BenchmarkEngine]
type BenchmarkOrder = tuple[BenchmarkConfiguration, ...]
type PassResults = dict[
    TensorParallelSize,
    dict[BenchmarkEngine, list[BenchmarkResult]],
]

APP_NAME = "distributed-paged-inference-vllm"
DEFAULT_MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
MODEL_MOUNT_PATH = Path("/models")
REPOSITORY_PATH = Path("/repo")
VLLM_VENV = "/opt/vllm-venv"
VLLM_PYTHON = f"{VLLM_VENV}/bin/python"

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
    .run_commands(
        f"/.uv/uv venv --python /usr/local/bin/python3 {VLLM_VENV}",
        f"/.uv/uv pip install --python {VLLM_PYTHON} vllm==0.27.1",
    )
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


def _environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(REPOSITORY_PATH / "src")
    # The slim runtime has no nvcc for FlashInfer's optional sampler JIT.
    environment["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    return environment


@app.function(
    image=image,
    gpu="L4:2",
    cpu=2,
    memory=8192,
    timeout=20 * 60,
)
def run_correctness_tests(full_suite: bool = False) -> None:
    """Run the two-GPU executor integration test or the complete test suite."""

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
    """Download the shared checkpoint once into the existing model Volume."""

    from huggingface_hub import snapshot_download

    model_path = MODEL_MOUNT_PATH / model_id.rsplit("/", maxsplit=1)[-1]
    if not (model_path / "config.json").exists():
        snapshot_download(repo_id=model_id, local_dir=model_path)
        model_volume.commit()
    else:
        print(f"Reusing checkpoint at {model_path}")
    return str(model_path)


def _benchmark_command(
    engine: BenchmarkEngine,
    model_path: str,
    tensor_parallel_size: TensorParallelSize,
    warmups: int,
    runs: int,
    output_path: Path,
) -> list[str]:
    if engine == "paged_inference":
        return [
            sys.executable,
            "benchmarks/benchmark_tensor_parallel.py",
            "--model-path",
            model_path,
            "--tensor-parallel-size",
            str(tensor_parallel_size),
            "--warmups",
            str(warmups),
            "--runs",
            str(runs),
            "--output",
            str(output_path),
        ]
    if engine == "vllm":
        return [
            VLLM_PYTHON,
            "benchmarks/benchmark_vllm.py",
            "--model-path",
            model_path,
            "--tensor-parallel-size",
            str(tensor_parallel_size),
            "--warmups",
            str(warmups),
            "--runs",
            str(runs),
            "--output",
            str(output_path),
        ]
    raise ValueError(f"unknown engine: {engine}")


@app.function(
    image=image,
    gpu="L4:2",
    volumes={MODEL_MOUNT_PATH: model_volume},
    cpu=4,
    memory=16384,
    timeout=2 * 60 * 60,
)
def run_comparison(
    model_path: str,
    warmups: int = 1,
    runs_per_pass: int = 3,
) -> dict[str, object]:
    """Compare both engines and TP sizes in balanced order."""

    orders: tuple[BenchmarkOrder, ...] = (
        ((1, "paged_inference"), (1, "vllm"), (2, "paged_inference"), (2, "vllm")),
        ((2, "vllm"), (2, "paged_inference"), (1, "vllm"), (1, "paged_inference")),
    )
    pass_results: PassResults = {
        tensor_parallel_size: {"paged_inference": [], "vllm": []}
        for tensor_parallel_size in (1, 2)
    }
    for pass_index, order in enumerate(orders):
        for order_index, (tensor_parallel_size, engine) in enumerate(order):
            output_path = Path(
                f"/tmp/tp-{tensor_parallel_size}-pass-{pass_index}-"
                f"order-{order_index}-{engine}.json"
            )
            subprocess.run(
                _benchmark_command(
                    engine,
                    model_path,
                    tensor_parallel_size,
                    warmups,
                    runs_per_pass,
                    output_path,
                ),
                cwd=REPOSITORY_PATH,
                env=_environment(),
                check=True,
                stdout=subprocess.DEVNULL,
            )
            pass_results[tensor_parallel_size][engine].append(
                cast(
                    BenchmarkResult,
                    json.loads(output_path.read_text(encoding="utf-8")),
                )
            )

    comparisons = {}
    for tensor_parallel_size in (1, 2):
        paged_inference = aggregate_passes(
            pass_results[tensor_parallel_size]["paged_inference"]
        )
        vllm = aggregate_passes(pass_results[tensor_parallel_size]["vllm"])
        comparisons[f"tp{tensor_parallel_size}"] = {
            "paged_inference": concise_result(paged_inference),
            "vllm": concise_result(vllm),
            "vllm_speedups": speedups(paged_inference, vllm),
        }

    tp1 = aggregate_passes(pass_results[1]["paged_inference"])
    tp2 = aggregate_passes(pass_results[2]["paged_inference"])
    if outputs_by_scenario(tp1) != outputs_by_scenario(tp2):
        raise RuntimeError("TP=1 and TP=2 produced different greedy token IDs")

    result = {
        "model_path": model_path,
        "runs_per_pass": runs_per_pass,
        "execution_order": [
            [list(configuration) for configuration in order] for order in orders
        ],
        "tp_outputs_match": True,
        "paged_inference_tp2_speedups": speedups(tp1, tp2),
        "comparisons": comparisons,
    }
    print(json.dumps(result, indent=2))
    return result


@app.local_entrypoint()
def main(
    mode: str = "benchmark",
    full_suite: bool = False,
    model_id: str = DEFAULT_MODEL_ID,
    warmups: int = 1,
    runs_per_pass: int = 3,
) -> None:
    if mode == "correctness":
        run_correctness_tests.remote(full_suite)
        return
    if mode != "benchmark":
        raise ValueError("mode must be 'correctness' or 'benchmark'")
    if not local_hugging_face_token:
        raise ValueError("HF_TOKEN is required in the local environment")
    model_path = download_model.remote(model_id)
    run_comparison.remote(model_path, warmups, runs_per_pass)
