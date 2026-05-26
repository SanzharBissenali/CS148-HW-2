"""Section 2.5 - mixed_precision_accumulation problem.

Runs the four accumulator snippets from the PDF and prints the results, so we
can compare how FP32 vs FP16 storage and accumulation affect a long running sum.
The takeaway is that the dtype of the *accumulator* matters far more than the
dtype of the addends: FP16 storage of the running sum saturates near ~0.01 *
(2^-10) granularity once the magnitude grows.
"""

from __future__ import annotations

import torch


def fp32_accumulator_fp32_addend() -> torch.Tensor:
    s = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        s += torch.tensor(0.01, dtype=torch.float32)
    return s


def fp16_accumulator_fp16_addend() -> torch.Tensor:
    s = torch.tensor(0, dtype=torch.float16)
    for _ in range(1000):
        s += torch.tensor(0.01, dtype=torch.float16)
    return s


def fp32_accumulator_fp16_addend() -> torch.Tensor:
    s = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        s += torch.tensor(0.01, dtype=torch.float16)
    return s


def fp32_accumulator_fp16_addend_upcast() -> torch.Tensor:
    s = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        x = torch.tensor(0.01, dtype=torch.float16)
        s += x.type(torch.float32)
    return s


def main() -> None:
    print("fp32 += fp32 :", fp32_accumulator_fp32_addend().item())
    print("fp16 += fp16 :", fp16_accumulator_fp16_addend().item())
    print("fp32 += fp16 :", fp32_accumulator_fp16_addend().item())
    print("fp32 += fp16->fp32 :", fp32_accumulator_fp16_addend_upcast().item())


if __name__ == "__main__":
    main()
