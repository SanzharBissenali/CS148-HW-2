from __future__ import annotations

import argparse
import csv
import math
import statistics
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from timeit import default_timer
from typing import Callable, Iterable

import torch


@dataclass(frozen=True)
class AttentionBenchmarkConfig:
    head_dims: tuple[int, ...] = (16, 32, 64, 128)
    sequence_lengths: tuple[int, ...] = (64, 128, 256, 512, 1024)
    batch_size: int = 8
    forward_passes: int = 100
    backward_passes: int = 100
    compile_attention: bool = False
    output_dir: Path = Path("artifacts")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark attention implementations.")
    parser.add_argument("--compile-attention", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--forward-passes", type=int, default=100)
    parser.add_argument("--backward-passes", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    return parser


def iter_benchmark_shapes(config: AttentionBenchmarkConfig) -> Iterable[tuple[int, int]]:
    for head_dim in config.head_dims:
        for sequence_length in config.sequence_lengths:
            yield head_dim, sequence_length


def make_qkv(
    batch_size: int,
    sequence_length: int,
    head_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create random Q, K, and V tensors with grads enabled."""
    q = torch.randn(batch_size, sequence_length, head_dim, device=device, requires_grad=True)
    k = torch.randn(batch_size, sequence_length, head_dim, device=device, requires_grad=True)
    v = torch.randn(batch_size, sequence_length, head_dim, device=device, requires_grad=True)
    return q, k, v


def _basics_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Plain (unfused) attention matching basics.scaled_dot_product_attention semantics."""
    d_k = k.shape[-1]
    # No mask here: matches the §2.7 spec ("don't use multihead", random Q/K/V).
    scores = torch.einsum("...qd,...kd->...qk", q, k) / math.sqrt(d_k)
    attn = torch.softmax(scores, dim=-1)
    return torch.einsum("...qk,...kd->...qd", attn, v)


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_attention_once(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    forward_passes: int,
    backward_passes: int,
    warmup: int = 5,
) -> dict[str, float]:
    """Time forward + backward for one attention configuration.

    Returns timings in seconds (per call) plus pre-backward memory.
    """
    # Warmup.
    for _ in range(warmup):
        out = attn_fn(q, k, v)
        out.sum().backward()
        q.grad = k.grad = v.grad = None
    _cuda_sync()

    # Forward-only timing.
    fwd_times: list[float] = []
    with torch.no_grad():
        for _ in range(forward_passes):
            start = default_timer()
            _ = attn_fn(q, k, v)
            _cuda_sync()
            fwd_times.append(default_timer() - start)

    # Forward (with grads) — measure memory before backward.
    out = attn_fn(q, k, v)
    _cuda_sync()
    mem_before_bwd = (
        torch.cuda.memory_allocated() / (1024**2) if torch.cuda.is_available() else float("nan")
    )

    # Backward-only timing (recompute forward inside loop so the graph is fresh each call).
    bwd_times: list[float] = []
    for _ in range(backward_passes):
        out = attn_fn(q, k, v)
        _cuda_sync()
        start = default_timer()
        out.sum().backward()
        _cuda_sync()
        bwd_times.append(default_timer() - start)
        q.grad = k.grad = v.grad = None

    return {
        "fwd_avg_s": statistics.mean(fwd_times),
        "fwd_std_s": statistics.stdev(fwd_times) if len(fwd_times) > 1 else 0.0,
        "bwd_avg_s": statistics.mean(bwd_times),
        "bwd_std_s": statistics.stdev(bwd_times) if len(bwd_times) > 1 else 0.0,
        "mem_before_bwd_mb": mem_before_bwd,
    }


def benchmark_attention_grid(config: AttentionBenchmarkConfig) -> list[dict[str, float | int | str]]:
    """Run the attention benchmark over the Section 2.7 Cartesian product of scales.

    OOMs are caught and logged with `oom=True`.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    attn_fn: Callable = _basics_attention
    if config.compile_attention:
        attn_fn = torch.compile(_basics_attention)

    rows: list[dict[str, float | int | str]] = []
    for head_dim, sequence_length in iter_benchmark_shapes(config):
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.empty_cache()
            q, k, v = make_qkv(config.batch_size, sequence_length, head_dim, device)
            timings = benchmark_attention_once(
                q, k, v, attn_fn,
                forward_passes=config.forward_passes,
                backward_passes=config.backward_passes,
            )
            row = {
                "head_dim": head_dim,
                "sequence_length": sequence_length,
                "batch_size": config.batch_size,
                "compiled": config.compile_attention,
                "oom": False,
                **timings,
            }
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            row = {
                "head_dim": head_dim,
                "sequence_length": sequence_length,
                "batch_size": config.batch_size,
                "compiled": config.compile_attention,
                "oom": True,
            }
        print(row)
        rows.append(row)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = config.output_dir / (
        "attention_benchmark_compiled.csv" if config.compile_attention else "attention_benchmark.csv"
    )
    if rows:
        # Use the union of keys so OOM rows (which have fewer keys) still serialize.
        all_keys: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r:
                if k not in seen:
                    seen.add(k)
                    all_keys.append(k)
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys)
            writer.writeheader()
            writer.writerows(rows)
    return rows


def main() -> None:
    args = build_argparser().parse_args()
    config = AttentionBenchmarkConfig(
        compile_attention=args.compile_attention,
        batch_size=args.batch_size,
        forward_passes=args.forward_passes,
        backward_passes=args.backward_passes,
        output_dir=args.output_dir,
    )
    benchmark_attention_grid(config)


if __name__ == "__main__":
    main()
