from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Callable, Iterable

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class AttentionBenchmarkConfig:
    head_dims: tuple[int, ...] = (16, 32, 64, 128)
    sequence_lengths: tuple[int, ...] = (64, 128, 256, 512, 1024)
    batch_size: int = 8
    forward_passes: int = 100
    backward_passes: int = 100
    compile_attention: bool = False


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark attention implementations.")
    parser.add_argument("--compile-attention", action="store_true")
    return parser


def iter_benchmark_shapes(config: AttentionBenchmarkConfig) -> Iterable[tuple[int, int]]:
    for head_dim in config.head_dims:
        for sequence_length in config.sequence_lengths:
            yield head_dim, sequence_length


def make_qkv(batch_size: int, sequence_length: int, head_dim: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Create random Q, K, and V tensors for the attention benchmark."""
    shape = (batch_size, sequence_length, head_dim)
    return tuple(torch.randn(shape, device=device, requires_grad=True) for _ in range(3))


def benchmark_attention_once(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    forward_passes: int = 100,
    backward_passes: int = 100,
    attention_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, float]:
    """Time the forward and backward pass for a single attention configuration."""
    if attention_fn is None:
        attention_fn = F.scaled_dot_product_attention

    if q.device.type == "cuda":
        torch.cuda.synchronize(q.device)
    with torch.no_grad():
        start = time.perf_counter()
        for _ in range(forward_passes):
            attention_fn(q, k, v)
        if q.device.type == "cuda":
            torch.cuda.synchronize(q.device)
        forward_seconds = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(backward_passes):
        for tensor in (q, k, v):
            tensor.grad = None
        attention_fn(q, k, v).sum().backward()
    if q.device.type == "cuda":
        torch.cuda.synchronize(q.device)
    backward_seconds = time.perf_counter() - start

    return {
        "forward_ms": forward_seconds * 1000.0 / max(forward_passes, 1),
        "backward_ms": backward_seconds * 1000.0 / max(backward_passes, 1),
    }


def benchmark_attention_grid(config: AttentionBenchmarkConfig) -> list[dict[str, float | int | str]]:
    """Run the attention benchmark over the Section 2.7 Cartesian product of scales."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    attention_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = F.scaled_dot_product_attention
    implementation = "torch_sdp"
    if config.compile_attention:
        attention_fn = torch.compile(attention_fn)
        implementation = "torch_compile_sdp"

    results: list[dict[str, float | int | str]] = []
    for head_dim, sequence_length in iter_benchmark_shapes(config):
        q, k, v = make_qkv(config.batch_size, sequence_length, head_dim, device)
        metrics = benchmark_attention_once(
            q,
            k,
            v,
            forward_passes=config.forward_passes,
            backward_passes=config.backward_passes,
            attention_fn=attention_fn,
        )
        row: dict[str, float | int | str] = {
            "implementation": implementation,
            "device": device.type,
            "batch_size": config.batch_size,
            "sequence_length": sequence_length,
            "head_dim": head_dim,
            **metrics,
        }
        results.append(row)
        print(row)
    return results


def main() -> None:
    args = build_argparser().parse_args()
    config = AttentionBenchmarkConfig(compile_attention=args.compile_attention)
    benchmark_attention_grid(config)


if __name__ == "__main__":
    main()
