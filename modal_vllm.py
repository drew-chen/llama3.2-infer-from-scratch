"""Run two-GPU correctness tests or compare this engine with vLLM on Modal.

This file is both a local CLI and a description of the remote infrastructure:

1. ``modal run modal_vllm.py`` executes ``main`` on the local machine.
2. Calls ending in ``.remote(...)`` run the decorated function in its own Modal
   container, using the image and resources declared on that function.
3. The model checkpoint moves between those containers through a persistent
   Modal Volume; the returned ``/models/...`` path names the shared mount.

The benchmark deliberately keeps one remote GPU container alive while it runs
all engine/TP combinations. This gives every measurement the same hardware and
reduces machine-to-machine noise.
"""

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
type AggregatedResults = dict[
    TensorParallelSize,
    dict[BenchmarkEngine, BenchmarkResult],
]

APP_NAME = "tensor-parallel-llm-inference-vllm"
DEFAULT_MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
TWO_L4_GPUS = "L4:2"
MIB_PER_GIB = 1024
SECONDS_PER_MINUTE = 60

# Reverse the order for the second pass to reduce warm-cache and clock bias.
FORWARD_BENCHMARK_ORDER: BenchmarkOrder = (
    (1, "llm_inference"),
    (1, "vllm"),
    (2, "llm_inference"),
    (2, "vllm"),
)
BALANCED_BENCHMARK_ORDERS = (
    FORWARD_BENCHMARK_ORDER,
    tuple(reversed(FORWARD_BENCHMARK_ORDER)),
)

# These are paths *inside* Modal containers, not paths on the local machine.
MODEL_MOUNT_PATH = Path("/models")
REPOSITORY_PATH = Path("/repo")
VLLM_VENV = "/opt/vllm-venv"
VLLM_PYTHON = f"{VLLM_VENV}/bin/python"

# An App groups the independently configured remote functions below.
app = modal.App(APP_NAME)
# A named Volume persists after a container exits and can be mounted by multiple
# functions. Keep its legacy name so existing downloaded checkpoints remain
# available after the repository rename.
model_volume = modal.Volume.from_name(
    "distributed-paged-inference-models",
    create_if_missing=True,
)
# Read the token only in the local CLI process, then inject it only into the
# download container. The GPU benchmark container never receives this secret.
local_hugging_face_token = os.environ.get("HF_TOKEN", "")
hugging_face_secret = modal.Secret.from_dict({"HF_TOKEN": local_hugging_face_token})

# Modal builds and caches this image; all three remote functions reuse it.
image = (
    modal.Image.debian_slim(python_version="3.12")
    # Install this project's locked runtime and dev dependencies. uv_sync does
    # not install the local project itself, so its source is added below.
    .uv_sync(".", groups=["dev"])
    # Keep vLLM in a separate virtualenv so its dependency versions cannot
    # replace the educational engine's pinned Torch/Triton stack.
    .run_commands(
        f"/.uv/uv venv --python /usr/local/bin/python3 {VLLM_VENV}",
        f"/.uv/uv pip install --python {VLLM_PYTHON} vllm==0.27.1",
    )
    .env({"PYTHONPATH": "/repo:/repo/src"})
    # Make the working tree available at /repo when a container starts. With
    # the default copy=False, code changes do not rebuild dependency layers.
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
    # Two L4s in one container on one host, exposed as cuda:0 and cuda:1.
    gpu=TWO_L4_GPUS,
    cpu=2,
    memory=8 * MIB_PER_GIB,
    timeout=20 * SECONDS_PER_MINUTE,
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
    # Mount the persistent Volume at /models in this otherwise ephemeral
    # container and expose HF_TOKEN as an environment variable.
    volumes={MODEL_MOUNT_PATH: model_volume},
    secrets=[hugging_face_secret],
    # Downloading is network/disk work, so this function intentionally requests
    # no GPU. It scales and is billed independently of run_comparison.
    cpu=4,
    memory=8 * MIB_PER_GIB,
    timeout=60 * SECONDS_PER_MINUTE,
)
def download_model(model_id: str) -> str:
    """Download the shared checkpoint once into the existing model Volume."""

    from huggingface_hub import snapshot_download

    model_path = MODEL_MOUNT_PATH / model_id.rsplit("/", maxsplit=1)[-1]
    if not (model_path / "config.json").exists():
        snapshot_download(repo_id=model_id, local_dir=model_path)
        # Publish the completed download so a subsequently started benchmark
        # container sees it immediately rather than waiting for auto-commit.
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
    if engine == "llm_inference":
        python, script = sys.executable, "benchmarks/benchmark_tensor_parallel.py"
    elif engine == "vllm":
        python, script = VLLM_PYTHON, "benchmarks/benchmark_vllm.py"
    else:
        raise ValueError(f"unknown engine: {engine}")

    return [
        python,
        script,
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


def _run_benchmark(
    configuration: BenchmarkConfiguration,
    *,
    model_path: str,
    warmups: int,
    runs: int,
    pass_index: int,
    order_index: int,
) -> BenchmarkResult:
    """Run one engine/TP configuration and read its JSON result."""

    tensor_parallel_size, engine = configuration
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
            runs,
            output_path,
        ),
        cwd=REPOSITORY_PATH,
        env=_environment(),
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return cast(
        BenchmarkResult,
        json.loads(output_path.read_text(encoding="utf-8")),
    )


def _aggregate_results(pass_results: PassResults) -> AggregatedResults:
    """Combine both balanced passes for each TP size and engine."""

    return {
        tensor_parallel_size: {
            engine: aggregate_passes(pass_results[tensor_parallel_size][engine])
            for engine in ("llm_inference", "vllm")
        }
        for tensor_parallel_size in (1, 2)
    }


@app.function(
    image=image,
    # Reserve both same-host L4s even for the TP=1 cases so TP=1 and TP=2 are
    # measured in the same container. Each benchmark chooses how many to use.
    gpu=TWO_L4_GPUS,
    # The same named Volume is mounted at the same path returned by
    # download_model, making model_path meaningful in this new container.
    volumes={MODEL_MOUNT_PATH: model_volume},
    cpu=4,
    memory=16 * MIB_PER_GIB,
    timeout=120 * SECONDS_PER_MINUTE,
)
def run_comparison(
    model_path: str,
    warmups: int = 1,
    runs_per_pass: int = 3,
) -> dict[str, object]:
    """Compare both engines and TP sizes in balanced order."""

    pass_results: PassResults = {
        tensor_parallel_size: {"llm_inference": [], "vllm": []}
        for tensor_parallel_size in (1, 2)
    }
    for pass_index, order in enumerate(BALANCED_BENCHMARK_ORDERS):
        for order_index, configuration in enumerate(order):
            tensor_parallel_size, engine = configuration
            pass_results[tensor_parallel_size][engine].append(
                _run_benchmark(
                    configuration,
                    model_path=model_path,
                    warmups=warmups,
                    runs=runs_per_pass,
                    pass_index=pass_index,
                    order_index=order_index,
                )
            )

    aggregated = _aggregate_results(pass_results)
    comparisons: dict[str, object] = {}
    for tensor_parallel_size in (1, 2):
        llm_inference = aggregated[tensor_parallel_size]["llm_inference"]
        vllm = aggregated[tensor_parallel_size]["vllm"]
        comparisons[f"tp{tensor_parallel_size}"] = {
            "llm_inference": concise_result(llm_inference),
            "vllm": concise_result(vllm),
            "vllm_speedups": speedups(llm_inference, vllm),
        }

    tp1 = aggregated[1]["llm_inference"]
    tp2 = aggregated[2]["llm_inference"]
    if outputs_by_scenario(tp1) != outputs_by_scenario(tp2):
        raise RuntimeError("TP=1 and TP=2 produced different greedy token IDs")

    result = {
        "model_path": model_path,
        "runs_per_pass": runs_per_pass,
        "execution_order": [
            [list(configuration) for configuration in order]
            for order in BALANCED_BENCHMARK_ORDERS
        ],
        "tp_outputs_match": True,
        "llm_inference_tp2_speedups": speedups(tp1, tp2),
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
    """Parse ``modal run`` arguments locally and orchestrate remote calls."""

    if mode == "correctness":
        # .remote blocks until the remote container finishes and forwards logs.
        run_correctness_tests.remote(full_suite)
        return
    if mode != "benchmark":
        raise ValueError("mode must be 'correctness' or 'benchmark'")
    if not local_hugging_face_token:
        raise ValueError("HF_TOKEN is required in the local environment")
    # These are two sequential remote calls in differently configured
    # containers. The committed Volume is the handoff between them.
    model_path = download_model.remote(model_id)
    run_comparison.remote(model_path, warmups, runs_per_pass)
