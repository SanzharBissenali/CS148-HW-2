from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .prompts import COT_PROMPT_TEMPLATE, DIRECT_PROMPT_TEMPLATE
from .rewards import extract_answer_from_tags


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-Math-1.5B"
DEFAULT_VALIDATION_SIZE = 256
DEFAULT_MAX_TOKENS = 1024
DEFAULT_STOP = ["</answer>"]


def load_gsm8k_examples(split: str = "test") -> list[dict[str, Any]]:
    """Load GSM8K examples from HuggingFace datasets and normalize answers.

    Each example is {"question": str, "answer": str} where the answer is the
    bare numeric ground truth (the chain-of-thought rationale is stripped).
    """
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    examples: list[dict[str, Any]] = []
    for ex in ds:
        gt = ex["answer"].split("####")[-1].strip().replace(",", "")
        examples.append({"question": ex["question"], "answer": gt})
    return examples


def build_prompts(examples: Sequence[dict[str, Any]], prompt_template) -> list[str]:
    """Format raw GSM8K examples into prompt strings using the supplied template."""
    return [prompt_template.format(question=ex["question"]) for ex in examples]


def get_prompt_template(use_cot: bool):
    return COT_PROMPT_TEMPLATE if use_cot else DIRECT_PROMPT_TEMPLATE


def _make_sampling_params(
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    stop: list[str],
    n: int = 1,
):
    from vllm import SamplingParams

    return SamplingParams(
        n=n,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stop=stop,
        include_stop_str_in_output=True,
    )


def evaluate_vllm(
    vllm_model,
    reward_fn: Callable[[str, str], dict[str, float]],
    prompts: Sequence[str],
    ground_truths: Sequence[str],
    eval_sampling_params,
) -> dict[str, Any]:
    """Generate model outputs for `prompts`, score them, and return artifacts.

    Returns a dict with keys:
      "records": list of per-example dicts (prompt, response, ground_truth,
                 reward_info).
      "summary": aggregate accuracy / format / answer metrics.
    """
    outputs = vllm_model.generate(list(prompts), eval_sampling_params)
    records: list[dict[str, Any]] = []
    n_correct = 0
    n_format_only = 0
    n_neither = 0
    for prompt, output, gt in zip(prompts, outputs, ground_truths, strict=True):
        # Take the first sample. Self-consistency below uses N samples per prompt.
        completions = [o.text for o in output.outputs]
        response = completions[0]
        reward_info = reward_fn(response, gt)
        records.append({
            "prompt": prompt,
            "response": response,
            "ground_truth": gt,
            "reward_info": reward_info,
            "all_completions": completions if len(completions) > 1 else None,
        })
        if reward_info["reward"] >= 1.0:
            n_correct += 1
        elif reward_info.get("format_reward", 0.0) >= 1.0:
            n_format_only += 1
        else:
            n_neither += 1
    total = len(records)
    summary = {
        "n": total,
        "accuracy": n_correct / total if total else 0.0,
        "format_correct_answer_correct": n_correct,
        "format_correct_answer_wrong": n_format_only,
        "format_wrong": n_neither,
    }
    return {"records": records, "summary": summary}


def write_evaluation_results(results: dict[str, Any], output_path: Path) -> None:
    """Serialize generations and scores as a JSONL of records + a summary file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for record in results["records"]:
            f.write(json.dumps(record) + "\n")
    summary_path = output_path.with_suffix(".summary.json")
    with summary_path.open("w") as f:
        json.dump(results["summary"], f, indent=2)


def run_direct_baseline(
    output_path: Path,
    model_name: str = DEFAULT_MODEL_NAME,
) -> dict[str, Any]:
    """Section 3.1.2: direct-prediction GSM8K baseline."""
    from vllm import LLM

    from .drgrpo_grader import r1_zero_reward_fn

    examples = load_gsm8k_examples("test")
    prompts = build_prompts(examples, DIRECT_PROMPT_TEMPLATE)
    ground_truths = [ex["answer"] for ex in examples]
    llm = LLM(model=model_name, dtype="bfloat16")
    sampling_params = _make_sampling_params(
        temperature=1.0, top_p=1.0, max_tokens=DEFAULT_MAX_TOKENS, stop=DEFAULT_STOP,
    )
    results = evaluate_vllm(llm, r1_zero_reward_fn, prompts, ground_truths, sampling_params)
    write_evaluation_results(results, Path(output_path))
    return results


def run_cot_baseline(
    output_path: Path,
    model_name: str = DEFAULT_MODEL_NAME,
) -> dict[str, Any]:
    """Section 3.2: chain-of-thought baseline."""
    from vllm import LLM

    from .drgrpo_grader import r1_zero_reward_fn

    examples = load_gsm8k_examples("test")
    prompts = build_prompts(examples, COT_PROMPT_TEMPLATE)
    ground_truths = [ex["answer"] for ex in examples]
    llm = LLM(model=model_name, dtype="bfloat16")
    sampling_params = _make_sampling_params(
        temperature=1.0, top_p=1.0, max_tokens=DEFAULT_MAX_TOKENS, stop=DEFAULT_STOP,
    )
    results = evaluate_vllm(llm, r1_zero_reward_fn, prompts, ground_truths, sampling_params)
    write_evaluation_results(results, Path(output_path))
    return results


def _majority_vote_answer(completions: Sequence[str]) -> str | None:
    """Self-consistency aggregation: majority vote over <answer>...</answer>."""
    answers = [a for a in (extract_answer_from_tags(c) for c in completions) if a is not None]
    if not answers:
        return None
    return Counter(answers).most_common(1)[0][0]


def run_self_consistency_baseline(
    output_path: Path,
    k: int = 5,
    model_name: str = DEFAULT_MODEL_NAME,
) -> dict[str, Any]:
    """Section 3.2: self-consistency with K samples and majority vote."""
    from vllm import LLM

    from .drgrpo_grader import grade, r1_zero_reward_fn

    examples = load_gsm8k_examples("test")
    prompts = build_prompts(examples, COT_PROMPT_TEMPLATE)
    ground_truths = [ex["answer"] for ex in examples]
    llm = LLM(model=model_name, dtype="bfloat16")
    sampling_params = _make_sampling_params(
        temperature=1.0, top_p=1.0, max_tokens=DEFAULT_MAX_TOKENS, stop=DEFAULT_STOP, n=k,
    )
    outputs = llm.generate(prompts, sampling_params)

    records: list[dict[str, Any]] = []
    n_correct = 0
    n_tied = 0
    for prompt, output, gt in zip(prompts, outputs, ground_truths, strict=True):
        completions = [o.text for o in output.outputs]
        per_sample_rewards = [r1_zero_reward_fn(c, gt) for c in completions]
        voted = _majority_vote_answer(completions)
        if voted is not None:
            is_correct = bool(grade(voted, gt))
        else:
            is_correct = False
        if is_correct:
            n_correct += 1
        # Tie detection: top-2 counts equal.
        parsed = [a for a in (extract_answer_from_tags(c) for c in completions) if a is not None]
        counts = Counter(parsed)
        if len(counts) >= 2:
            top2 = counts.most_common(2)
            if top2[0][1] == top2[1][1]:
                n_tied += 1
        records.append({
            "prompt": prompt,
            "completions": completions,
            "ground_truth": gt,
            "voted_answer": voted,
            "majority_correct": is_correct,
            "per_sample_rewards": per_sample_rewards,
        })

    total = len(records)
    summary = {
        "n": total,
        "k": k,
        "majority_vote_accuracy": n_correct / total if total else 0.0,
        "ties": n_tied,
    }
    results = {"records": records, "summary": summary}
    write_evaluation_results(results, Path(output_path))
    return results


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Qwen 2.5 Math 1.5B on GSM8K.")
    parser.add_argument(
        "--mode",
        choices=["direct", "cot", "self-consistency"],
        default="direct",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/eval/results.jsonl"),
    )
    parser.add_argument("--k", type=int, default=5, help="K for self-consistency.")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    if args.mode == "direct":
        run_direct_baseline(args.output, model_name=args.model)
    elif args.mode == "cot":
        run_cot_baseline(args.output, model_name=args.model)
    else:
        run_self_consistency_baseline(args.output, k=args.k, model_name=args.model)


if __name__ == "__main__":
    main()
