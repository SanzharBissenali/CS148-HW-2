from __future__ import annotations

import argparse
import csv
import statistics
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from timeit import default_timer
from typing import Literal

import torch


@dataclass(frozen=True)
class ModelSpec:
    d_model: int
    d_ff: int
    num_layers: int
    num_heads: int


MODEL_SPECS: dict[str, ModelSpec] = {
    "small": ModelSpec(d_model=512, d_ff=2048, num_layers=8, num_heads=8),
    "medium": ModelSpec(d_model=768, d_ff=3072, num_layers=12, num_heads=12),
    "large": ModelSpec(d_model=1024, d_ff=4096, num_layers=24, num_heads=16),
}


@dataclass(frozen=True)
class BenchmarkConfig:
    model_size: str
    context_length: int = 128
    batch_size: int = 4
    vocab_size: int = 10_000
    warmup_steps: int = 5
    measure_steps: int = 10
    mode: Literal["forward", "forward-backward", "train-step"] = "forward"
    use_bf16: bool = False
    use_fp16: bool = False
    use_memory_profiler: bool = False
    compile_model: bool = False
    annotate_attention: bool = False
    rope_theta: float = 10000.0
    output_dir: Path = Path("artifacts")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark and profile the Basics transformer.")
    parser.add_argument("--model-size", choices=sorted(MODEL_SPECS), required=True)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measure-steps", type=int, default=10)
    parser.add_argument(
        "--mode",
        choices=["forward", "forward-backward", "train-step"],
        default="forward",
        help="forward: fwd only. forward-backward: fwd + loss.backward(). train-step: fwd + bwd + optimizer.step().",
    )
    parser.add_argument("--use-bf16", action="store_true", help="autocast to bfloat16.")
    parser.add_argument("--use-fp16", action="store_true", help="autocast to float16.")
    parser.add_argument("--use-memory-profiler", action="store_true")
    parser.add_argument("--compile-model", action="store_true", help="torch.compile the model.")
    parser.add_argument(
        "--annotate-attention",
        action="store_true",
        help="Swap basics.scaled_dot_product_attention with the NVTX-annotated version.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    return parser


def build_model(config: BenchmarkConfig) -> torch.nn.Module:
    """Instantiate the staff Basics transformer for the requested model size."""
    from basics.model import BasicsTransformerLM

    spec = MODEL_SPECS[config.model_size]
    return BasicsTransformerLM(
        vocab_size=config.vocab_size,
        context_length=config.context_length,
        d_model=spec.d_model,
        num_layers=spec.num_layers,
        num_heads=spec.num_heads,
        d_ff=spec.d_ff,
        rope_theta=config.rope_theta,
    )


def make_random_batch(config: BenchmarkConfig, device: torch.device) -> torch.Tensor:
    """Construct a random token batch for benchmarking and profiling."""
    return torch.randint(
        low=0,
        high=config.vocab_size,
        size=(config.batch_size, config.context_length),
        dtype=torch.long,
        device=device,
    )


def annotated_scaled_dot_product_attention(Q, K, V, mask=None):
    """NVTX-annotated drop-in replacement for basics.scaled_dot_product_attention.

    Reports time spent in (1) Q*K^T scores, (2) softmax, (3) final attn @ V.
    Used for the nsys_profile Problem in Section 2.4.
    """
    import math

    import torch.cuda.nvtx as nvtx
    from einops import einsum
    from basics.nn_utils import softmax

    with nvtx.range("scaled dot product attention"):
        d_k = K.shape[-1]
        with nvtx.range("computing attention scores"):
            scores = einsum(Q, K, "... q d, ... k d -> ... q k") / math.sqrt(d_k)
            if mask is not None:
                scores = torch.where(mask, scores, float("-inf"))
        with nvtx.range("computing softmax"):
            attn = softmax(scores, dim=-1)
        with nvtx.range("final matmul"):
            out = einsum(attn, V, "... q k, ... k d -> ... q d")
    return out


def _install_annotated_attention() -> None:
    """Hot-swap the SDPA in the basics package and inside every TransformerBlock."""
    import basics.model as bm

    bm.scaled_dot_product_attention = annotated_scaled_dot_product_attention
    # CausalMultiHeadSelfAttention.forward closes over the function via module-level
    # reference, so patching the attribute is enough for new calls.


def make_autocast_context(use_bf16: bool, use_fp16: bool = False):
    if use_bf16:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if use_fp16:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def maybe_start_memory_history(enabled: bool) -> None:
    if enabled:
        torch.cuda.memory._record_memory_history(max_entries=1_000_000)


def maybe_dump_memory_snapshot(enabled: bool, output_path: Path) -> None:
    if enabled:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.cuda.memory._dump_snapshot(str(output_path))
        torch.cuda.memory._record_memory_history(enabled=None)


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_single_step(
    model: torch.nn.Module,
    batch: torch.Tensor,
    mode: Literal["forward", "forward-backward", "train-step"],
    autocast_context,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Execute one benchmark step and synchronize CUDA before returning."""
    if mode == "forward":
        with autocast_context, torch.no_grad():
            _ = model(batch)
        _cuda_sync()
        return

    # Forward + (optional optimizer step).
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    with autocast_context:
        logits = model(batch)
        # Standard LM cross-entropy loss with a random target — we just care about timing.
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            batch.reshape(-1),
        )
    loss.backward()
    if mode == "train-step" and optimizer is not None:
        optimizer.step()
    _cuda_sync()


def benchmark_model(config: BenchmarkConfig) -> dict[str, float]:
    """Run warmup steps followed by timed measurement steps."""
    if config.annotate_attention:
        _install_annotated_attention()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    if config.compile_model:
        model = torch.compile(model)

    optimizer: torch.optim.Optimizer | None = None
    if config.mode == "train-step":
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    batch = make_random_batch(config, device)
    autocast_ctx = make_autocast_context(config.use_bf16, config.use_fp16)

    # Warm-up.
    import torch.cuda.nvtx as nvtx
    nvtx_available = torch.cuda.is_available()
    for _ in range(config.warmup_steps):
        with nvtx.range("warmup") if nvtx_available else nullcontext():
            run_single_step(model, batch, config.mode, autocast_ctx, optimizer)

    # Memory profiler.
    if config.use_memory_profiler:
        maybe_start_memory_history(True)

    # Timed steps.
    timings: list[float] = []
    for step in range(config.measure_steps):
        with nvtx.range(f"measure_step_{step}") if nvtx_available else nullcontext():
            start = default_timer()
            run_single_step(model, batch, config.mode, autocast_ctx, optimizer)
            timings.append(default_timer() - start)

    if config.use_memory_profiler:
        snapshot_path = config.output_dir / f"memory_{config.model_size}_{config.mode}.pickle"
        maybe_dump_memory_snapshot(True, snapshot_path)

    avg = statistics.mean(timings)
    std = statistics.stdev(timings) if len(timings) > 1 else 0.0
    peak_mem_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else float("nan")
    )

    report = {
        "model_size": config.model_size,
        "mode": config.mode,
        "context_length": config.context_length,
        "batch_size": config.batch_size,
        "warmup": config.warmup_steps,
        "steps": config.measure_steps,
        "use_bf16": config.use_bf16,
        "use_fp16": config.use_fp16,
        "compile": config.compile_model,
        "avg_seconds": avg,
        "std_seconds": std,
        "peak_memory_mb": peak_mem_mb,
    }
    print(report)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = config.output_dir / "benchmark.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(report)
    return report


def main() -> None:
    args = build_argparser().parse_args()
    config = BenchmarkConfig(
        model_size=args.model_size,
        context_length=args.context_length,
        batch_size=args.batch_size,
        vocab_size=args.vocab_size,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        mode=args.mode,
        use_bf16=args.use_bf16,
        use_fp16=args.use_fp16,
        use_memory_profiler=args.use_memory_profiler,
        compile_model=args.compile_model,
        annotate_attention=args.annotate_attention,
        output_dir=args.output_dir,
    )
    benchmark_model(config)


if __name__ == "__main__":
    main()
