from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from pathlib import Path
from typing import Any

from .prompts import COT_PROMPT_TEMPLATE, DIRECT_PROMPT_TEMPLATE
from .rewards import answer_tag_reward_fn, majority_vote_tagged_answers


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-Math-1.5B"
DEFAULT_VALIDATION_SIZE = 256


def load_gsm8k_examples(split: str) -> list[dict[str, Any]]:
    """Load GSM8K examples from HuggingFace datasets."""
    from datasets import load_dataset

    dataset_split = split
    if split == "validation":
        dataset_split = f"test[:{DEFAULT_VALIDATION_SIZE}]"
    dataset = load_dataset("openai/gsm8k", "main", split=dataset_split)
    examples = list(dataset)
    for example in examples:
        answer = str(example["answer"])
        example["ground_truth"] = answer.rsplit("####", maxsplit=1)[-1].strip()
    return examples


def build_prompts(examples: Sequence[dict[str, Any]], prompt_template: str) -> list[str]:
    """Format raw GSM8K examples into prompt strings."""
    return [prompt_template.format(question=example["question"]) for example in examples]


def evaluate_vllm(
    vllm_model,
    reward_fn: Callable[[str, str], dict[str, float]],
    prompts: Sequence[str],
    eval_sampling_params,
) -> dict[str, Any]:
    """Generate model outputs, score them, and return serializable evaluation artifacts."""
    outputs = vllm_model.generate(list(prompts), eval_sampling_params)
    ground_truths = getattr(reward_fn, "ground_truths", None)
    if ground_truths is None:
        ground_truths = getattr(eval_sampling_params, "ground_truths", None)

    generations: list[dict[str, Any]] = []
    reward_totals: dict[str, float] = {}
    num_scores = 0
    for idx, output in enumerate(outputs):
        prompt = getattr(output, "prompt", prompts[idx])
        completions = [completion.text for completion in output.outputs]
        ground_truth = ground_truths[idx] if ground_truths is not None else prompt
        completion_records = []
        for completion in completions:
            reward_info = reward_fn(completion, ground_truth)
            completion_records.append({"text": completion, "reward_info": reward_info})
            for key, value in reward_info.items():
                reward_totals[key] = reward_totals.get(key, 0.0) + float(value)
            num_scores += 1
        generations.append(
            {
                "prompt": prompt,
                "ground_truth": ground_truth,
                "completions": completion_records,
            }
        )

    metrics = {
        f"{key}_mean": total / num_scores
        for key, total in sorted(reward_totals.items())
        if num_scores > 0
    }
    metrics["num_prompts"] = len(prompts)
    metrics["num_completions"] = num_scores
    return {"metrics": metrics, "generations": generations}


def write_evaluation_results(results: dict[str, Any], output_path: Path) -> None:
    """Serialize generations and scores for later analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_direct_baseline(output_path: Path) -> None:
    """Evaluate the direct-prediction GSM8K baseline from Section 3.1."""
    _run_baseline(output_path=output_path, prompt_template=DIRECT_PROMPT_TEMPLATE, n=1, temperature=0.0)


def run_cot_baseline(output_path: Path) -> None:
    """Evaluate the chain-of-thought baseline from Section 3.2."""
    _run_baseline(output_path=output_path, prompt_template=str(COT_PROMPT_TEMPLATE), n=1, temperature=0.0)


def run_self_consistency_baseline(output_path: Path, k: int = 5) -> None:
    """Evaluate the self-consistency baseline from Section 3.2."""
    examples = load_gsm8k_examples("validation")
    prompts = build_prompts(examples, str(COT_PROMPT_TEMPLATE))
    ground_truths = [example["ground_truth"] for example in examples]
    llm, sampling_params_cls = _load_vllm()
    sampling_params = sampling_params_cls(temperature=0.7, top_p=0.95, max_tokens=1024, n=k)
    outputs = llm.generate(prompts, sampling_params)

    generations: list[dict[str, Any]] = []
    rewards: list[float] = []
    for prompt, ground_truth, output in zip(prompts, ground_truths, outputs, strict=True):
        responses = [completion.text for completion in output.outputs]
        voted_answer = majority_vote_tagged_answers(responses)
        voted_response = "" if voted_answer is None else f"<answer>{voted_answer}</answer>"
        reward_info = answer_tag_reward_fn(voted_response, ground_truth)
        rewards.append(float(reward_info["reward"]))
        generations.append(
            {
                "prompt": prompt,
                "ground_truth": ground_truth,
                "responses": responses,
                "majority_answer": voted_answer,
                "reward_info": reward_info,
            }
        )

    results = {
        "metrics": {
            "reward_mean": sum(rewards) / len(rewards) if rewards else 0.0,
            "num_prompts": len(prompts),
            "num_completions": len(prompts) * k,
            "self_consistency_k": k,
        },
        "generations": generations,
    }
    write_evaluation_results(results, output_path)


def get_prompt_template(use_cot: bool) -> str:
    return COT_PROMPT_TEMPLATE if use_cot else DIRECT_PROMPT_TEMPLATE


def _load_vllm():
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise ImportError("vLLM is required for the baseline runners; install it in the GPU environment first") from exc
    return LLM(model=DEFAULT_MODEL_NAME), SamplingParams


def _run_baseline(output_path: Path, prompt_template: str, n: int, temperature: float) -> None:
    examples = load_gsm8k_examples("validation")
    prompts = build_prompts(examples, prompt_template)
    ground_truths = [example["ground_truth"] for example in examples]
    llm, sampling_params_cls = _load_vllm()
    sampling_params = sampling_params_cls(temperature=temperature, max_tokens=1024, n=n)

    def reward_with_ground_truth(response: str, ground_truth: str) -> dict[str, float]:
        return answer_tag_reward_fn(response, ground_truth)

    reward_with_ground_truth.ground_truths = ground_truths  # type: ignore[attr-defined]
    results = evaluate_vllm(
        vllm_model=llm,
        reward_fn=reward_with_ground_truth,
        prompts=prompts,
        eval_sampling_params=sampling_params,
    )
    write_evaluation_results(results, output_path)
