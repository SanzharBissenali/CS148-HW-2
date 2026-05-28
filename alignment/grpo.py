from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# Section 3.3 - Tokenization, entropy, log-probs, masked normalize, logging
# ---------------------------------------------------------------------------


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer,
) -> dict[str, Tensor]:
    """Tokenize prompt/output pairs and build a response mask over the labels.

    Returns input_ids and labels of shape (batch, max_seq_len - 1) where
    max_seq_len is the longest concat(prompt, output) length. The response mask
    is aligned with the labels: True at positions where the label is a response
    token, False at prompt or padding positions.
    """
    prompt_ids = [tokenizer.encode(p, add_special_tokens=False) for p in prompt_strs]
    output_ids = [tokenizer.encode(o, add_special_tokens=False) for o in output_strs]
    full_sequences = [p + o for p, o in zip(prompt_ids, output_ids, strict=True)]
    max_len = max(len(seq) - 1 for seq in full_sequences)

    pad_token_id = tokenizer.pad_token_id

    input_ids: list[list[int]] = []
    labels: list[list[int]] = []
    response_mask: list[list[bool]] = []
    for p, o, full in zip(prompt_ids, output_ids, full_sequences, strict=True):
        seq_len = len(full) - 1
        pad_len = max_len - seq_len
        pad = [pad_token_id] * pad_len
        input_ids.append(full[:-1] + pad)
        labels.append(full[1:] + pad)
        mask = [False] * (len(p) - 1) + [True] * len(o) + [False] * pad_len
        response_mask.append(mask)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "response_mask": torch.tensor(response_mask, dtype=torch.bool),
    }


def compute_entropy(logits: Tensor) -> Tensor:
    """Numerically stable per-token categorical entropy over the last dim.

    H(p) = -sum_v p_v log p_v = log Z - sum_v p_v * logits_v
    where p = softmax(logits) and log Z = logsumexp(logits).
    Implementing the formula via log_softmax keeps gradients well-behaved.
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    return -(probs * log_probs).sum(dim=-1)


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: Tensor,
    labels: Tensor,
    return_token_entropy: bool = False,
) -> dict[str, Tensor]:
    """Score per-token conditional log-probabilities log p(label_t | input_<=t)."""
    logits = model(input_ids).logits
    log_softmax = torch.log_softmax(logits, dim=-1)
    log_probs = log_softmax.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    result: dict[str, Tensor] = {"log_probs": log_probs}
    if return_token_entropy:
        result["token_entropy"] = compute_entropy(logits)
    return result


def masked_normalize(
    tensor: Tensor,
    mask: Tensor,
    normalize_constant: float,
    dim: int | None = None,
) -> Tensor:
    """Sum tensor elements where mask is truthy, then divide by normalize_constant."""
    masked = tensor * mask.to(tensor.dtype)
    if dim is None:
        return masked.sum() / normalize_constant
    return masked.sum(dim=dim) / normalize_constant


def log_generations(
    prompts: Sequence[str],
    responses: Sequence[str],
    ground_truths: Sequence[str],
    reward_infos: Sequence[dict[str, float]],
    token_entropies: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Build a serializable log of generations with summary statistics.

    Returns a dict with two keys:
        "records": per-example entries (prompt, response, gt, rewards, entropy).
        "summary": aggregates (avg lengths, avg lengths by correctness, avg entropy).
    """
    records: list[dict[str, Any]] = []
    correct_lens: list[int] = []
    incorrect_lens: list[int] = []
    all_lens: list[int] = []
    all_entropies: list[float] = []

    for idx, (prompt, response, gt, info) in enumerate(
        zip(prompts, responses, ground_truths, reward_infos, strict=True)
    ):
        resp_len = len(response)
        all_lens.append(resp_len)
        is_correct = bool(info.get("reward", 0.0) > 0)
        (correct_lens if is_correct else incorrect_lens).append(resp_len)

        record: dict[str, Any] = {
            "prompt": prompt,
            "response": response,
            "ground_truth": gt,
            "reward_info": dict(info),
            "response_len": resp_len,
        }
        if token_entropies is not None:
            ent = float(token_entropies[idx])
            record["avg_token_entropy"] = ent
            all_entropies.append(ent)
        records.append(record)

    def _avg(xs: list[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    summary: dict[str, float] = {
        "num_examples": len(records),
        "avg_response_len": _avg(all_lens),
        "avg_response_len_correct": _avg(correct_lens),
        "avg_response_len_incorrect": _avg(incorrect_lens),
    }
    if all_entropies:
        summary["avg_token_entropy"] = _avg(all_entropies)

    return {"records": records, "summary": summary}


# ---------------------------------------------------------------------------
# Section 3.5 - GRPO primitives
# ---------------------------------------------------------------------------


def compute_group_normalized_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """Score every rollout, then compute group-normalized advantages.

    rollout_responses and repeated_ground_truths are both length
    rollout_batch_size = n_prompts_per_rollout_batch * group_size, where the
    ground truths are repeated `group_size` times consecutively. Advantages are
    computed per-group of size `group_size`.
    """
    raw_reward_list: list[float] = []
    format_rewards: list[float] = []
    answer_rewards: list[float] = []
    for response, gt in zip(rollout_responses, repeated_ground_truths, strict=True):
        info = reward_fn(response, gt)
        raw_reward_list.append(float(info["reward"]))
        format_rewards.append(float(info.get("format_reward", 0.0)))
        answer_rewards.append(float(info.get("answer_reward", 0.0)))

    raw_rewards = torch.tensor(raw_reward_list, dtype=torch.float32)
    grouped = raw_rewards.view(-1, group_size)
    centered = grouped - grouped.mean(dim=1, keepdim=True)
    if normalize_by_std:
        group_std = grouped.std(dim=1, keepdim=True, unbiased=False)
        advantages = centered / (group_std + advantage_eps)
    else:
        advantages = centered
    advantages = advantages.reshape(-1)

    metadata: dict[str, float] = {
        "reward_mean": float(raw_rewards.mean()),
        "reward_std": float(raw_rewards.std(unbiased=False)),
        "reward_max": float(raw_rewards.max()),
        "reward_min": float(raw_rewards.min()),
        "format_reward_mean": float(sum(format_rewards) / len(format_rewards)),
        "answer_reward_mean": float(sum(answer_rewards) / len(answer_rewards)),
    }
    return advantages, raw_rewards, metadata


def compute_grpo_clip_loss(
    advantages: Tensor,
    policy_log_probs: Tensor,
    old_log_probs: Tensor,
    cliprange: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Per-token GRPO-Clip loss.

    advantages has shape (batch, 1); policy and old log-probs have shape
    (batch, sequence_length). The advantage is broadcast over sequence length.
    The returned loss is the negative of the surrogate (so minimizing it
    maximizes the GRPO objective).
    """
    broadcast_advantages = advantages.expand_as(policy_log_probs)
    ratios = torch.exp(policy_log_probs - old_log_probs)
    clipped_ratios = torch.clamp(ratios, 1.0 - cliprange, 1.0 + cliprange)
    unclipped_term = ratios * broadcast_advantages
    clipped_term = clipped_ratios * broadcast_advantages
    loss = -torch.minimum(unclipped_term, clipped_term)
    is_clipped = clipped_term < unclipped_term
    metadata: dict[str, Tensor] = {
        "is_clipped": is_clipped,
        "clip_fraction": is_clipped.float().mean().detach(),
        "ratio_mean": ratios.mean().detach(),
    }
    return loss, metadata


def grpo_microbatch_train_step(
    policy_log_probs: Tensor,
    response_mask: Tensor,
    gradient_accumulation_steps: int,
    advantages: Tensor,
    old_log_probs: Tensor,
    cliprange: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Per-microbatch GRPO update.

    Computes the per-token GRPO-Clip loss, averages over response tokens within
    each example, averages over examples, divides by `gradient_accumulation_steps`,
    and calls `.backward()` so the caller can accumulate gradients across
    microbatches before invoking the optimizer.
    """
    per_token_loss, metadata = compute_grpo_clip_loss(
        advantages=advantages,
        policy_log_probs=policy_log_probs,
        old_log_probs=old_log_probs,
        cliprange=cliprange,
    )
    mask = response_mask.to(per_token_loss.dtype)
    response_token_counts = mask.sum(dim=1).clamp_min(1.0)
    per_example_loss = (per_token_loss * mask).sum(dim=1) / response_token_counts
    loss = per_example_loss.mean() / gradient_accumulation_steps
    loss.backward()
    return loss.detach(), metadata


# ---------------------------------------------------------------------------
# Section 3.5 - GRPO training loop
# ---------------------------------------------------------------------------


@dataclass
class GRPOConfig:
    # Model / data
    model_name_or_path: str = "Qwen/Qwen2.5-Math-1.5B"
    train_dataset: str = "openai/gsm8k"
    train_split: str = "train"
    val_split: str = "test"
    val_size: int = 256
    output_dir: Path = Path("artifacts/grpo")
    # GRPO outer loop
    n_grpo_steps: int = 8
    learning_rate: float = 1e-5
    advantage_eps: float = 1e-6
    normalize_by_std: bool = True
    rollout_batch_size: int = 32
    group_size: int = 8
    sampling_temperature: float = 1.0
    sampling_min_tokens: int = 4
    sampling_max_tokens: int = 256
    epochs_per_rollout_batch: int = 1
    train_batch_size: int = 32
    gradient_accumulation_steps: int = 16
    cliprange: float = 1.0
    grad_clip: float = 1.0
    # Misc
    seed: int = 0
    log_every: int = 1
    eval_every: int = 5
    save_every: int = 25
    use_cot: bool = True
    device: str = "cuda"
    # vLLM tuning - leave room for the training policy + AdamW state on the same GPU.
    gpu_memory_utilization: float = 0.45
    vllm_max_model_len: int | None = 1024
    vllm_enforce_eager: bool = True
    metrics: list[dict[str, Any]] = field(default_factory=list)


def _validate_grpo_config(cfg: GRPOConfig) -> tuple[int, int, int]:
    assert cfg.train_batch_size % cfg.gradient_accumulation_steps == 0, (
        "train_batch_size must be divisible by gradient_accumulation_steps"
    )
    micro_train_batch_size = cfg.train_batch_size // cfg.gradient_accumulation_steps
    assert cfg.rollout_batch_size % cfg.group_size == 0, (
        "rollout_batch_size must be divisible by group_size"
    )
    n_prompts_per_rollout_batch = cfg.rollout_batch_size // cfg.group_size
    assert cfg.train_batch_size >= cfg.group_size, (
        "train_batch_size must be greater than or equal to group_size"
    )
    n_microbatches_per_rollout_batch = cfg.rollout_batch_size // micro_train_batch_size
    return micro_train_batch_size, n_prompts_per_rollout_batch, n_microbatches_per_rollout_batch


def _format_prompt(question: str, use_cot: bool) -> str:
    """Format a GSM8K question using either the CoT or direct prompt."""
    from .prompts import COT_PROMPT_TEMPLATE, DIRECT_PROMPT_TEMPLATE

    template = COT_PROMPT_TEMPLATE if use_cot else DIRECT_PROMPT_TEMPLATE
    return template.format(question=question)


def _extract_gsm8k_answer(answer_field: str) -> str:
    """GSM8K answers end with '#### NUMBER'. Extract NUMBER."""
    return answer_field.split("####")[-1].strip().replace(",", "")


def _load_gsm8k(split: str) -> list[dict[str, str]]:
    from datasets import load_dataset  # local import to avoid heavy import at module load

    ds = load_dataset("openai/gsm8k", "main", split=split)
    return [
        {"question": ex["question"], "answer": _extract_gsm8k_answer(ex["answer"])}
        for ex in ds
    ]


def train_grpo(config: GRPOConfig | None = None, **overrides) -> dict[str, Any]:
    """Run the full GRPO training loop from Section 3.5.

    This is a reference loop. It expects:
      * vLLM available for fast on-policy rollouts.
      * transformers AutoModelForCausalLM for the policy being trained.
      * A reward function (defaults to r1_zero_reward_fn).

    Returns a dict of accumulated metrics; also writes
    `metrics.jsonl`, `rollouts.jsonl`, and checkpoints under output_dir.
    """
    # Heavy deps are imported lazily so the module import stays light.
    import math
    import random

    import numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    from .drgrpo_grader import r1_zero_reward_fn

    cfg = config or GRPOConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)

    micro_bsz, n_prompts_per_rb, n_microbatches_per_rb = _validate_grpo_config(cfg)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = cfg.output_dir / "metrics.jsonl"
    rollouts_path = cfg.output_dir / "rollouts.jsonl"

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    # ----- Load policy + tokenizer -----
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    policy = AutoModelForCausalLM.from_pretrained(
        cfg.model_name_or_path,
        torch_dtype=torch.bfloat16,
    ).to(device)
    policy.train()

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=cfg.learning_rate,
        weight_decay=0.0,
        betas=(0.9, 0.95),
    )

    # ----- Load data -----
    train_data = _load_gsm8k(cfg.train_split)
    val_data = _load_gsm8k(cfg.val_split)[: cfg.val_size]

    # ----- vLLM inference engine for rollouts -----
    llm_kwargs: dict[str, Any] = {
        "model": cfg.model_name_or_path,
        "dtype": "bfloat16",
        "gpu_memory_utilization": cfg.gpu_memory_utilization,
        "enforce_eager": cfg.vllm_enforce_eager,
    }
    if cfg.vllm_max_model_len is not None:
        llm_kwargs["max_model_len"] = cfg.vllm_max_model_len
    llm = LLM(**llm_kwargs)
    sampling_params = SamplingParams(
        n=1,
        temperature=cfg.sampling_temperature,
        top_p=1.0,
        max_tokens=cfg.sampling_max_tokens,
        min_tokens=cfg.sampling_min_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )
    val_sampling_params = SamplingParams(
        n=1,
        temperature=0.0,
        top_p=1.0,
        max_tokens=cfg.sampling_max_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )

    def _sync_policy_into_vllm() -> None:
        """Push current policy weights into the running vLLM engine."""
        state = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
        llm_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
        llm_model.load_weights(state.items())

    all_metrics: list[dict[str, Any]] = []
    step = 0
    for grpo_step in range(cfg.n_grpo_steps):
        # ---- Sample a batch of prompts and roll out the policy ----
        batch_examples = random.sample(train_data, n_prompts_per_rb)
        prompts = [_format_prompt(ex["question"], cfg.use_cot) for ex in batch_examples]
        ground_truths = [ex["answer"] for ex in batch_examples]

        # Repeat each prompt group_size times for grouped rollouts.
        expanded_prompts = [p for p in prompts for _ in range(cfg.group_size)]
        expanded_gts = [gt for gt in ground_truths for _ in range(cfg.group_size)]

        _sync_policy_into_vllm()
        outputs = llm.generate(expanded_prompts, sampling_params)
        rollout_responses = [out.outputs[0].text for out in outputs]

        # ---- Compute advantages ----
        advantages_vec, raw_rewards, reward_meta = compute_group_normalized_rewards(
            reward_fn=r1_zero_reward_fn,
            rollout_responses=rollout_responses,
            repeated_ground_truths=expanded_gts,
            group_size=cfg.group_size,
            advantage_eps=cfg.advantage_eps,
            normalize_by_std=cfg.normalize_by_std,
        )

        # ---- Tokenize and pre-compute old log-probs once per rollout batch ----
        tokenized = tokenize_prompt_and_output(expanded_prompts, rollout_responses, tokenizer)
        input_ids = tokenized["input_ids"].to(device)
        labels = tokenized["labels"].to(device)
        response_mask = tokenized["response_mask"].to(device)

        with torch.no_grad():
            old = get_response_log_probs(policy, input_ids, labels, return_token_entropy=False)
            old_log_probs = old["log_probs"].detach()

        # ---- Optimize for epochs_per_rollout_batch epochs ----
        for _epoch in range(cfg.epochs_per_rollout_batch):
            # Shuffle within rollout batch.
            order = torch.randperm(cfg.rollout_batch_size)
            optimizer.zero_grad()
            for micro_idx in range(n_microbatches_per_rb):
                start = micro_idx * micro_bsz
                end = start + micro_bsz
                idx = order[start:end]
                mb_input = input_ids[idx]
                mb_labels = labels[idx]
                mb_mask = response_mask[idx]
                mb_adv = advantages_vec[idx].to(device).unsqueeze(-1)
                mb_old = old_log_probs[idx]

                policy_out = get_response_log_probs(
                    policy, mb_input, mb_labels, return_token_entropy=False
                )
                loss, meta = grpo_microbatch_train_step(
                    policy_log_probs=policy_out["log_probs"],
                    response_mask=mb_mask,
                    gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                    advantages=mb_adv,
                    old_log_probs=mb_old,
                    cliprange=cfg.cliprange,
                )

                if (micro_idx + 1) % cfg.gradient_accumulation_steps == 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        policy.parameters(), cfg.grad_clip
                    )
                    optimizer.step()
                    optimizer.zero_grad()
                    step += 1
                    all_metrics.append({
                        "step": step,
                        "grpo_step": grpo_step,
                        "loss": float(loss),
                        "grad_norm": float(grad_norm),
                        "clip_fraction": float(meta["clip_fraction"]),
                        **{f"reward_{k}": v for k, v in reward_meta.items()},
                    })
                    with metrics_path.open("a") as f:
                        f.write(json.dumps(all_metrics[-1]) + "\n")

        # ---- Periodic rollout dump ----
        with rollouts_path.open("a") as f:
            for prompt, resp, gt, r in zip(
                expanded_prompts, rollout_responses, expanded_gts, raw_rewards.tolist(),
            ):
                f.write(json.dumps({
                    "grpo_step": grpo_step,
                    "prompt": prompt,
                    "response": resp,
                    "ground_truth": gt,
                    "reward": r,
                }) + "\n")

        # ---- Validation ----
        if (grpo_step + 1) % cfg.eval_every == 0 or grpo_step == cfg.n_grpo_steps - 1:
            val_prompts = [_format_prompt(ex["question"], cfg.use_cot) for ex in val_data]
            val_gts = [ex["answer"] for ex in val_data]
            _sync_policy_into_vllm()
            val_outputs = llm.generate(val_prompts, val_sampling_params)
            val_responses = [o.outputs[0].text for o in val_outputs]
            val_rewards = [
                r1_zero_reward_fn(r, gt)["reward"] for r, gt in zip(val_responses, val_gts)
            ]
            val_acc = float(sum(val_rewards) / len(val_rewards))
            entry = {"step": step, "grpo_step": grpo_step, "val_reward": val_acc}
            all_metrics.append(entry)
            with metrics_path.open("a") as f:
                f.write(json.dumps(entry) + "\n")

        # ---- Save checkpoint ----
        if (grpo_step + 1) % cfg.save_every == 0:
            ckpt_dir = cfg.output_dir / f"ckpt_step_{grpo_step + 1}"
            policy.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)

    # Final save.
    policy.save_pretrained(cfg.output_dir / "final")
    tokenizer.save_pretrained(cfg.output_dir / "final")

    return {"metrics": all_metrics}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run GRPO training on GSM8K.")
    parser.add_argument("--model", default=GRPOConfig.model_name_or_path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/grpo"))
    parser.add_argument("--n-grpo-steps", type=int, default=50)
    parser.add_argument("--no-std-normalize", action="store_true")
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument(
        "--gpu-mem-util",
        type=float,
        default=GRPOConfig.gpu_memory_utilization,
        help="Fraction of GPU memory vLLM may use (default 0.45 leaves room for training).",
    )
    parser.add_argument(
        "--vllm-max-model-len",
        type=int,
        default=GRPOConfig.vllm_max_model_len,
    )
    parser.add_argument("--train-batch-size", type=int, default=GRPOConfig.train_batch_size)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=GRPOConfig.gradient_accumulation_steps,
    )
    parser.add_argument("--rollout-batch-size", type=int, default=GRPOConfig.rollout_batch_size)
    parser.add_argument("--group-size", type=int, default=GRPOConfig.group_size)
    args = parser.parse_args()

    cfg = GRPOConfig(
        model_name_or_path=args.model,
        output_dir=args.output_dir,
        n_grpo_steps=args.n_grpo_steps,
        normalize_by_std=not args.no_std_normalize,
        eval_every=args.eval_every,
        gpu_memory_utilization=args.gpu_mem_util,
        vllm_max_model_len=args.vllm_max_model_len,
        train_batch_size=args.train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        rollout_batch_size=args.rollout_batch_size,
        group_size=args.group_size,
    )
    train_grpo(cfg)


if __name__ == "__main__":
    main()
