# EE/CS 148B HW 2 — Profiling and Reasoning Writeup

## §2 Profiling and Benchmarking

### 2.3 `benchmarking_script`

**(2) Timing forward and backward passes for small/medium/large, 5 warmup + 10 measurement steps.**

| Model size | Forward (mean ± std) | Backward (mean ± std) |
|---|---|---|
| small  | TODO ± TODO ms | TODO ± TODO ms |
| medium | TODO ± TODO ms | TODO ± TODO ms |
| large  | TODO ± TODO ms | TODO ± TODO ms |

Backward should take roughly 2× the forward pass because it computes both
input-grads and parameter-grads through every layer, while the forward only
runs each matmul once. Variability across runs should be small (sub-millisecond
relative to multi-millisecond steps) once warm-up has primed cuBLAS heuristics,
allocator pools, and any JIT'd kernels.

TODO: fill in the actual numbers after running

```sh
for size in small medium large; do
  uv run python -m systems.benchmark --model-size $size --mode forward --warmup-steps 5 --measure-steps 10
  uv run python -m systems.benchmark --model-size $size --mode forward-backward --warmup-steps 5 --measure-steps 10
done
```

**(3) Effect of warm-up.**

Without warm-up steps the first call(s) absorb one-time costs that don't reflect
steady-state runtime: cuBLAS/cuDNN kernel selection (autotuning), CUDA context
init, CUDA caching-allocator pool growth, and lazy module init (RoPE caches,
etc.). These show up as a large positive outlier in step 0 and inflate both the
mean and the standard deviation. With 1–2 warm-up steps a single autotuning
event can still leak into a measured step (e.g. a different shape selected on
backward); 5–10 warm-up steps comfortably amortize all of it.

TODO: fill in concrete observed mean/std with 0, 1, 2, 10 warm-up steps.

### 2.4 `nsys_profile`

Run on Colab with:

```sh
uv run nsys profile -o result --pytorch=autograd-nvtx python -m systems.benchmark \
  --model-size small --mode forward-backward --annotate-attention --warmup-steps 5 --measure-steps 10
```

1. **Forward total time vs Python clock.** TODO. Nsight should show a forward
   total within ~10% of the `timeit`-based measurement; any large gap is host
   overhead the GPU clock doesn't see.
2. **Top kernel during forward.** Expected: a cuBLAS GEMM (`ampere_*gemm`)
   driving the four linear layers per block (Q/K/V/O + the SwiGLU's three
   matmuls). The dominant kernel for the full fwd+bwd is typically also a GEMM
   but a different shape, since the backward of a linear layer fires *two*
   GEMMs per forward GEMM. TODO: cumulative time, call count.
3. **Non-matmul costs in the forward.** Softmax in attention, RMSNorm,
   pointwise SwiGLU activations, embedding lookup, and the masking + log-sum-exp
   inside attention scores. These are memory-bandwidth bound and won't show up
   in FLOP counts. TODO.
4. **Full training step vs forward-only.** Backward + AdamW push the matmul
   share *down* in fraction (because pointwise optimizer kernels are added),
   even though matmuls grow ~3× in absolute time. AdamW's `_foreach_addcmul_`
   should appear with nontrivial time. TODO.
5. **Softmax vs matmul inside attention.** Softmax is O(B·H·N²) reads/writes
   for an O(B·H·N²·d) matmul of FLOPs — so the softmax is far fewer FLOPs but
   memory-bound, and its runtime is closer to the matmul than the FLOP ratio
   would suggest. TODO: concrete µs comparison.

### 2.5 Mixed precision

**`mixed_precision_accumulation`.** Observed when running
`uv run python -m systems.mixed_precision_accumulation`:

```
fp32 += fp32        : 10.000133514404297
fp16 += fp16        : 9.953125
fp32 += fp16        : 10.00213623046875
fp32 += fp16->fp32  : 10.00213623046875
```

Interpretation: the accumulator dtype dominates. With an FP16 accumulator the
running sum saturates roughly at the FP16 ULP near 10, losing ~5% of the total.
Cast-on-write into an FP32 accumulator recovers virtually all of the precision.
This is *why* `torch.autocast` keeps reductions/accumulations in FP32 even when
matmul inputs are downcasted.

**`mixed_precision_benchmarking` — ToyModel dtype trace under autocast(fp16).**

| Component | Dtype inside autocast(fp16) |
|---|---|
| Stored params (`fc1.weight`, …) | `float32` (params are not changed) |
| `fc1(x)` output | `float16` (matmul autocasts) |
| `ln(x)` output | `float32` (LayerNorm stays in fp32) |
| Predicted logits (`fc2`) | `float16` |
| Loss | `float32` (cross-entropy reduces in fp32) |
| Gradients (after backward) | `float32` (match stored param dtype) |

**(2) LayerNorm under FP16 vs BF16.** Inside LayerNorm we compute the mean of
`x`, the variance `E[x²] - E[x]²`, and a reciprocal `1/sqrt(var+eps)`. FP16 has
~3 decimal digits and a small dynamic range, so `x²` overflows easily and the
variance estimate is noisy. Autocast therefore keeps LayerNorm in FP32 under
FP16 to avoid NaN/overflow. With **BF16** the mantissa is similarly narrow
(7 bits) but the *exponent range* matches FP32, so `x²` does not overflow and
the rest of the reduction is acceptable — common practice is therefore to let
LayerNorm run in BF16, which is what `torch.autocast(bfloat16)` does.

**(3) Benchmarking BF16 vs FP32.**

| Model | FP32 fwd | BF16 fwd | FP32 fwd+bwd | BF16 fwd+bwd |
|---|---|---|---|---|
| small  | TODO | TODO | TODO | TODO |
| medium | TODO | TODO | TODO | TODO |
| large  | TODO | TODO | TODO | TODO |

Expected: BF16 speedup grows with model size (more compute is matmul, more of
which Tensor Cores can accelerate). On smaller models the GEMMs are too thin
to amortize per-kernel launch overhead, and BF16 can even tie or lose FP32.

Run:
```sh
for size in small medium large; do
  uv run python -m systems.benchmark --model-size $size --mode forward
  uv run python -m systems.benchmark --model-size $size --mode forward --use-bf16
  uv run python -m systems.benchmark --model-size $size --mode forward-backward
  uv run python -m systems.benchmark --model-size $size --mode forward-backward --use-bf16
done
```

### 2.6 Memory profiling (`memory_profiling`)

(1) Run:
```sh
uv run python -m systems.benchmark --model-size large --mode forward --use-memory-profiler
uv run python -m systems.benchmark --model-size large --mode train-step --use-memory-profiler
```

Drop the resulting `memory_*.pickle` into <https://pytorch.org/memory_viz>.
Forward-only profile is a low plateau (parameters + a single set of activations);
the training-step profile climbs through backward (activations + gradients
co-resident) and shows a final spike when AdamW state is loaded. TODO: include
both timeline screenshots.

(2) Peak memory across context lengths (large model):

| Context length | Forward peak (MB) | Training-step peak (MB) |
|---|---|---|
| 128 | TODO | TODO |
| 256 | TODO | TODO |
| 512 | TODO | TODO |

(3) Mixed precision (BF16) on `large`: TODO MB fwd / TODO MB full step.
BF16 halves the size of activation tensors but **parameters and optimizer state
remain FP32**, so peak savings come mainly from the activation tower
(dominant in long-context cases). At ctx=128 the savings can be modest.

(4) **Residual stream activation size.** For the large model at the reference
hyperparameters (batch=4, ctx=128, d_model=1024) one residual tensor has shape
`(4, 128, 1024)` ⇒ `524{,}288` floats. In FP32 that's `524288 * 4` bytes =
`2{,}097{,}152` bytes = **2.0 MB**. Multiplied across the 24 layers + 2
sublayer residuals + the gradients held during backward, the residual stream is
a substantial but not catastrophic chunk of the activation budget.

### 2.7 `attention_profiling`

Run:
```sh
uv run python -m systems.attention_benchmark
```

| d_model | seq=64 | seq=128 | seq=256 | seq=512 | seq=1024 |
|---|---|---|---|---|---|
| 16  | TODO | TODO | TODO | TODO | TODO |
| 32  | TODO | TODO | TODO | TODO | TODO |
| 64  | TODO | TODO | TODO | TODO | TODO |
| 128 | TODO | TODO | TODO | TODO | TODO |

**Memory accounting for the smallest OOM case.** The naive attention saves the
scores matrix and the softmaxed weights for the backward, both of shape
`(B, N, N)`. At `B=8, N=1024, fp32`: each matrix is `8 * 1024 * 1024 * 4 B = 32
MiB`. With two such matrices and Q/K/V/output buffers (each `8 * 1024 * d`),
the per-call activation working set grows quadratically in `N`. Backward memory
therefore grows as `O(B * N²)`. **To eliminate it** you'd switch to a
recomputed / fused attention like FlashAttention (no `N×N` materialization),
which is what §2.8 hints at.

### 2.8 `torch_compile`

(1) Compiled attention vs uncompiled (same grid as §2.7):

| d_model | seq | uncompiled fwd | compiled fwd | uncompiled bwd | compiled bwd |
|---|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO | TODO |

(2) Compiled end-to-end model vs vanilla (mode = forward-backward):

| Model | Vanilla | `torch.compile` |
|---|---|---|
| small  | TODO | TODO |
| medium | TODO | TODO |
| large  | TODO | TODO |

`torch.compile` fuses pointwise ops (RMSNorm, SwiGLU, residual adds) into
Triton kernels and is particularly impactful at smaller model sizes where the
per-op launch overhead dominates. At larger sizes most time is already in
cuBLAS GEMMs that the compiler cannot improve.

---

## §3 Reasoning and RL

### 3.1.2 `gsm_baseline` — direct prompting

```sh
uv run python -m alignment.eval --mode direct --output artifacts/eval/direct.jsonl
```

**(2) Breakdown of generations.**

- Format=1, answer=1: TODO examples (e.g. correct numeric answers in
  `<answer>...</answer>`).
- Format=1, answer=0: TODO examples (well-formed tags, wrong number — e.g.
  arithmetic error or off-by-one).
- Format=0, answer=0: TODO examples (no `</think> <answer>` boundary —
  the base model wasn't trained to use these tags).

**Format=0 — model or parser?** The Qwen 2.5 Math base model wasn't tuned on
this R1-style tag schema, so it tends to emit prose or just a number. The
parser is also strict: it requires the literal `</think> <answer>` substring,
so even nearly-correct outputs miss the reward. So the issue is mostly the
**model** in this prompt-only setting, but the parser's strictness amplifies it.

**Format=1, answer=0.** These are typically arithmetic slips (the model
formatted correctly but produced a wrong final number), or formatting that
captured an intermediate quantity rather than the final answer. TODO: paste 10
real examples.

**(3) Overall direct accuracy.** TODO — fill in once the GSM8K test set
(`1.32K examples`) finishes.

### 3.2 `prompting_baselines` — CoT and Self-Consistency

```sh
uv run python -m alignment.eval --mode cot --output artifacts/eval/cot.jsonl
uv run python -m alignment.eval --mode self-consistency --k 5 --output artifacts/eval/sc.jsonl
```

- CoT vs direct: TODO. Expected CoT > direct on GSM8K (Wei et al. 2022).
  Reasoning traces are often *not* faithful in the strict mechanistic sense —
  the final number can be right even when intermediate steps contain errors
  that cancel, and vice versa.
- Self-consistency (K=5): TODO accuracy, TODO tie rate. The predictive
  distribution should be uni-modal on easy problems and multimodal on hard ones
  where the model is genuinely uncertain.

### 3.3 Post-training utilities

All five helpers are implemented in [`alignment/grpo.py`](alignment/grpo.py):
`tokenize_prompt_and_output`, `compute_entropy`, `get_response_log_probs`,
`masked_normalize`, `log_generations`. Verified by `uv run pytest -q` (13/13
passing in this repo).

### 3.5 GRPO

Implemented in [`alignment/grpo.py`](alignment/grpo.py):
`compute_group_normalized_rewards`, `compute_grpo_clip_loss`,
`grpo_microbatch_train_step`, `train_grpo`.

**`grpo_train_loop`.** 50 GRPO iterations with the suggested hyperparameters
(lr=1e-5, rollout_batch=32, group_size=8, grad-accum=16, on-policy single-epoch
updates, cliprange=1.0). Run with:

```sh
uv run python -m alignment.grpo --n-grpo-steps 50 --output-dir artifacts/grpo_std
```

Expected validation reward ≈ 0.68 after 50 iterations (per PDF). TODO: include
reward curve, TODO: paste 3 representative rollouts (early, mid, late training).

**`grpo_group_standard_deviation`.** Run the same loop with `--no-std-normalize`
and compare:

```sh
uv run python -m alignment.grpo --n-grpo-steps 50 --no-std-normalize --output-dir artifacts/grpo_no_std
```

Liu et al. argue that dividing by per-group std up-weights easy or impossible
prompts (low variance ⇒ small denominator ⇒ large advantages), which biases
training. TODO: side-by-side reward curves and gradient-norm curves. Compare
which run is more stable.
