from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer,
) -> dict[str, Tensor]:
    """Tokenize prompt/output pairs and build a response mask over the labels."""
    if len(prompt_strs) != len(output_strs):
        raise ValueError("prompt_strs and output_strs must have the same length")
    if not prompt_strs:
        raise ValueError("at least one prompt/output pair is required")

    prompt_token_ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompt_strs]
    output_token_ids = [tokenizer.encode(output, add_special_tokens=False) for output in output_strs]
    full_sequences = [prompt + output for prompt, output in zip(prompt_token_ids, output_token_ids, strict=True)]
    sequence_lengths = [len(sequence) - 1 for sequence in full_sequences]
    if any(length <= 0 for length in sequence_lengths):
        raise ValueError("each prompt/output pair must contain at least two tokens total")

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", 0)
    max_len = max(sequence_lengths)

    input_ids: list[list[int]] = []
    labels: list[list[int]] = []
    response_masks: list[list[bool]] = []
    for prompt_ids, output_ids, full_sequence, sequence_len in zip(
        prompt_token_ids,
        output_token_ids,
        full_sequences,
        sequence_lengths,
        strict=True,
    ):
        pad_len = max_len - sequence_len
        input_ids.append(full_sequence[:-1] + [pad_token_id] * pad_len)
        labels.append(full_sequence[1:] + [pad_token_id] * pad_len)
        response_mask = [False] * max(len(prompt_ids) - 1, 0) + [True] * len(output_ids)
        response_masks.append(response_mask[:sequence_len] + [False] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "response_mask": torch.tensor(response_masks, dtype=torch.bool),
    }


def compute_entropy(logits: Tensor) -> Tensor:
    """Compute per-token entropies over the vocabulary dimension."""
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=-1)


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: Tensor,
    labels: Tensor,
    return_token_entropy: bool = False,
) -> dict[str, Tensor]:
    """Score conditional log-probabilities for a batch of prompt/response examples."""
    outputs = model(input_ids)
    if hasattr(outputs, "logits"):
        logits = outputs.logits
    elif isinstance(outputs, tuple):
        logits = outputs[0]
    else:
        logits = outputs

    gathered_labels = labels.clamp_min(0)
    log_probs = F.log_softmax(logits, dim=-1).gather(-1, gathered_labels.unsqueeze(-1)).squeeze(-1)
    result = {"log_probs": log_probs}
    if return_token_entropy:
        result["token_entropy"] = compute_entropy(logits)
    return result


def masked_normalize(
    tensor: Tensor,
    mask: Tensor,
    normalize_constant: float,
    dim: int | None = None,
) -> Tensor:
    """Sum over masked elements and normalize by the provided constant."""
    return (tensor * mask.to(dtype=tensor.dtype, device=tensor.device)).sum(dim=dim) / normalize_constant


def compute_group_normalized_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """Compute raw rewards and per-group normalized advantages for GRPO."""
    if len(rollout_responses) != len(repeated_ground_truths):
        raise ValueError("rollout_responses and repeated_ground_truths must have the same length")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if len(rollout_responses) % group_size != 0:
        raise ValueError("number of rollout responses must be divisible by group_size")

    reward_infos = [
        reward_fn(response, ground_truth)
        for response, ground_truth in zip(rollout_responses, repeated_ground_truths, strict=True)
    ]
    raw_rewards = torch.tensor([info["reward"] for info in reward_infos], dtype=torch.float32)

    grouped_rewards = raw_rewards.view(-1, group_size)
    grouped_advantages = grouped_rewards - grouped_rewards.mean(dim=1, keepdim=True)
    if normalize_by_std:
        grouped_advantages = grouped_advantages / (
            grouped_rewards.std(dim=1, keepdim=True, unbiased=False) + advantage_eps
        )

    metadata: dict[str, float] = {}
    if reward_infos:
        numeric_keys = {
            key
            for info in reward_infos
            for key, value in info.items()
            if isinstance(value, int | float)
        }
        for key in sorted(numeric_keys):
            values = [float(info[key]) for info in reward_infos if key in info]
            metadata[f"{key}_mean"] = sum(values) / len(values)
    metadata["num_examples"] = float(len(rollout_responses))
    metadata["group_size"] = float(group_size)

    return grouped_advantages.reshape(-1), raw_rewards, metadata


def compute_grpo_clip_loss(
    advantages: Tensor,
    policy_log_probs: Tensor,
    old_log_probs: Tensor,
    cliprange: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute the per-token GRPO-Clip loss."""
    broadcast_advantages = advantages.to(dtype=policy_log_probs.dtype, device=policy_log_probs.device)
    while broadcast_advantages.dim() < policy_log_probs.dim():
        broadcast_advantages = broadcast_advantages.unsqueeze(-1)
    broadcast_advantages = broadcast_advantages.expand_as(policy_log_probs)

    ratios = torch.exp(policy_log_probs - old_log_probs)
    clipped_ratios = torch.clamp(ratios, 1.0 - cliprange, 1.0 + cliprange)
    loss = -torch.minimum(ratios * broadcast_advantages, clipped_ratios * broadcast_advantages)
    metadata = {
        "mean_ratio": ratios.detach().mean(),
        "clip_fraction": ((ratios < 1.0 - cliprange) | (ratios > 1.0 + cliprange)).to(torch.float32).mean(),
        "mean_loss": loss.detach().mean(),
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
    """Backpropagate a single GRPO microbatch loss."""
    per_token_loss, metadata = compute_grpo_clip_loss(
        advantages=advantages,
        policy_log_probs=policy_log_probs,
        old_log_probs=old_log_probs,
        cliprange=cliprange,
    )
    mask = response_mask.to(dtype=per_token_loss.dtype, device=per_token_loss.device)
    per_example_loss = (per_token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    loss = per_example_loss.mean() / gradient_accumulation_steps
    loss.backward()

    metadata = {
        **metadata,
        "loss": loss.detach(),
        "mean_response_length": mask.sum(dim=1).detach().mean(),
    }
    return loss.detach(), metadata


def log_generations(
    prompts: Sequence[str],
    responses: Sequence[str],
    ground_truths: Sequence[str],
    reward_infos: Sequence[dict[str, float]],
    token_entropies: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Create serializable generation logs for debugging training runs."""
    if not (len(prompts) == len(responses) == len(ground_truths) == len(reward_infos)):
        raise ValueError("prompts, responses, ground_truths, and reward_infos must have the same length")
    if token_entropies is not None and len(token_entropies) != len(prompts):
        raise ValueError("token_entropies must have the same length as prompts when provided")

    logs: list[dict[str, Any]] = []
    for idx, (prompt, response, ground_truth, reward_info) in enumerate(
        zip(prompts, responses, ground_truths, reward_infos, strict=True)
    ):
        row: dict[str, Any] = {
            "prompt": prompt,
            "response": response,
            "ground_truth": ground_truth,
            "reward_info": {key: float(value) for key, value in reward_info.items()},
        }
        if token_entropies is not None:
            entropy = token_entropies[idx]
            row["token_entropy"] = float(entropy.item() if isinstance(entropy, Tensor) else entropy)
        logs.append(row)
    return logs


def train_grpo(*args, **kwargs) -> dict[str, Any]:
    """Run the full GRPO training loop from Section 3.5."""
    if args:
        raise TypeError("train_grpo expects keyword arguments so the training configuration is explicit")

    required = {
        "model",
        "optimizer",
        "tokenizer",
        "prompts",
        "ground_truths",
        "reward_fn",
        "generate_fn",
    }
    missing = sorted(required - kwargs.keys())
    if missing:
        raise ValueError(f"missing required train_grpo keyword arguments: {', '.join(missing)}")

    model: torch.nn.Module = kwargs["model"]
    optimizer: torch.optim.Optimizer = kwargs["optimizer"]
    tokenizer = kwargs["tokenizer"]
    prompts: Sequence[str] = kwargs["prompts"]
    ground_truths: Sequence[str] = kwargs["ground_truths"]
    reward_fn: Callable[[str, str], dict[str, float]] = kwargs["reward_fn"]
    generate_fn: Callable[..., Sequence[str]] = kwargs["generate_fn"]

    num_steps = int(kwargs.get("num_steps", 1))
    group_size = int(kwargs.get("group_size", 4))
    cliprange = float(kwargs.get("cliprange", 0.2))
    advantage_eps = float(kwargs.get("advantage_eps", 1e-6))
    normalize_by_std = bool(kwargs.get("normalize_by_std", True))
    gradient_accumulation_steps = int(kwargs.get("gradient_accumulation_steps", 1))
    max_prompt_batch_size = int(kwargs.get("max_prompt_batch_size", len(prompts)))

    if len(prompts) != len(ground_truths):
        raise ValueError("prompts and ground_truths must have the same length")
    if not prompts:
        raise ValueError("at least one prompt is required")

    history: list[dict[str, Any]] = []
    device = next(model.parameters()).device
    for step in range(num_steps):
        start = (step * max_prompt_batch_size) % len(prompts)
        end = min(start + max_prompt_batch_size, len(prompts))
        prompt_batch = list(prompts[start:end])
        truth_batch = list(ground_truths[start:end])

        repeated_prompts = [prompt for prompt in prompt_batch for _ in range(group_size)]
        repeated_truths = [truth for truth in truth_batch for _ in range(group_size)]
        rollout_responses = list(generate_fn(model=model, tokenizer=tokenizer, prompts=repeated_prompts))
        if len(rollout_responses) != len(repeated_prompts):
            raise ValueError("generate_fn must return one response per repeated prompt")

        advantages, raw_rewards, reward_metadata = compute_group_normalized_rewards(
            reward_fn=reward_fn,
            rollout_responses=rollout_responses,
            repeated_ground_truths=repeated_truths,
            group_size=group_size,
            advantage_eps=advantage_eps,
            normalize_by_std=normalize_by_std,
        )
        tokenized = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
        input_ids = tokenized["input_ids"].to(device)
        labels = tokenized["labels"].to(device)
        response_mask = tokenized["response_mask"].to(device)

        with torch.no_grad():
            old_log_probs = get_response_log_probs(model, input_ids, labels)["log_probs"].detach()

        optimizer.zero_grad(set_to_none=True)
        policy_log_probs = get_response_log_probs(model, input_ids, labels)["log_probs"]
        loss, loss_metadata = grpo_microbatch_train_step(
            policy_log_probs=policy_log_probs,
            response_mask=response_mask,
            gradient_accumulation_steps=gradient_accumulation_steps,
            advantages=advantages.to(device).view(-1, 1),
            old_log_probs=old_log_probs,
            cliprange=cliprange,
        )
        optimizer.step()

        history.append(
            {
                "step": step,
                "loss": float(loss.item()),
                "mean_reward": float(raw_rewards.mean().item()),
                **reward_metadata,
                **{key: float(value.item()) for key, value in loss_metadata.items()},
            }
        )

    return {"history": history}
