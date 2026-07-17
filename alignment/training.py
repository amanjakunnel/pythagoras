"""
Core training utilities for SFT and GRPO.
"""
from __future__ import annotations

from typing import Callable, Literal

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    """Tokenize prompt and output strings, concatenate, and build a response mask.

    Returns a dict with:
        input_ids   – (batch, max_len-1)  all tokens except the last
        labels      – (batch, max_len-1)  shifted input_ids (tokens 1…end)
        response_mask – (batch, max_len-1) 1 for response tokens in labels
    """
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    all_ids: list[list[int]] = []
    prompt_lens: list[int] = []

    for prompt, output in zip(prompt_strs, output_strs):
        p_ids = tokenizer.encode(prompt, add_special_tokens=True)
        o_ids = tokenizer.encode(output, add_special_tokens=False)
        all_ids.append(p_ids + o_ids)
        prompt_lens.append(len(p_ids))

    max_len = max(len(ids) for ids in all_ids)

    input_ids_list: list[list[int]] = []
    labels_list: list[list[int]] = []
    mask_list: list[list[int]] = []

    for ids, p_len in zip(all_ids, prompt_lens):
        t_len = len(ids)
        # Right-pad to max_len
        padded = ids + [pad_id] * (max_len - t_len)
        inp = padded[:-1]   # all except last
        lbl = padded[1:]    # all except first

        # Response tokens in labels sit at positions [p_len-1, …, t_len-2]
        mask = [0] * (max_len - 1)
        for j in range(p_len - 1, t_len - 1):
            mask[j] = 1

        input_ids_list.append(inp)
        labels_list.append(lbl)
        mask_list.append(mask)

    return {
        "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
        "labels": torch.tensor(labels_list, dtype=torch.long),
        "response_mask": torch.tensor(mask_list, dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# Entropy and log-probs
# ---------------------------------------------------------------------------

def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Per-token entropy of next-token predictions.

    Args:
        logits: (batch, seq_len, vocab_size)

    Returns:
        (batch, seq_len)
    """
    log_probs = F.log_softmax(logits, dim=-1)          # numerically stable
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=-1)


def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    """Per-token conditional log-probs from a causal LM.

    Args:
        model: causal LM
        input_ids: (batch, seq_len)
        labels:    (batch, seq_len) – shifted input_ids
        return_token_entropy: whether to also return per-token entropy

    Returns:
        dict with "log_probs" (batch, seq_len) and optionally "token_entropy"
    """
    logits = model(input_ids).logits  # (batch, seq_len, vocab)
    log_probs_all = F.log_softmax(logits, dim=-1)
    token_log_probs = torch.gather(
        log_probs_all, dim=-1, index=labels.unsqueeze(-1)
    ).squeeze(-1)

    result: dict[str, torch.Tensor] = {"log_probs": token_log_probs}
    if return_token_entropy:
        # Use already-computed log_probs_all with no_grad to avoid an extra
        # F.log_softmax call (saves ~1.2 GB peak on A4500).
        with torch.no_grad():
            lp = log_probs_all.detach()
            result["token_entropy"] = -(lp.exp() * lp).sum(dim=-1)
    return result


# ---------------------------------------------------------------------------
# Masking utilities
# ---------------------------------------------------------------------------

def masked_normalize(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    normalize_constant: float,
    dim: int | None = None,
) -> torch.Tensor:
    """Sum masked elements along `dim`, then divide by `normalize_constant`."""
    masked = tensor * mask
    if dim is None:
        return masked.sum() / normalize_constant
    return masked.sum(dim=dim) / normalize_constant


def masked_mean(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None,
) -> torch.Tensor:
    """Mean of masked elements along `dim` (or globally if dim is None)."""
    masked = tensor * mask
    if dim is None:
        total = mask.sum()
        return masked.sum() / total
    return masked.sum(dim=dim) / mask.sum(dim=dim)


# ---------------------------------------------------------------------------
# SFT train step
# ---------------------------------------------------------------------------

def sft_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    normalize_constant: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Forward+backward for one SFT microbatch.

    Per-example loss = -sum_seq(log_probs * mask) / normalize_constant.
    Final loss = mean over batch, then scaled by 1/gradient_accumulation_steps.
    """
    # Sum over sequence dim, divide by normalize_constant → (batch,)
    per_example = masked_normalize(
        -policy_log_probs, response_mask, normalize_constant=normalize_constant, dim=1
    )
    # Average over batch, scale for gradient accumulation
    scaled = per_example.mean() / gradient_accumulation_steps
    scaled.backward()
    return scaled.detach(), {"loss": scaled.detach()}


# ---------------------------------------------------------------------------
# Group-normalised rewards
# ---------------------------------------------------------------------------

def compute_group_normalized_rewards(
    reward_fn: Callable,
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute raw and group-normalised rewards.

    Returns (advantages, raw_rewards, metadata).
    """
    raw: list[float] = []
    for resp, gt in zip(rollout_responses, repeated_ground_truths):
        raw.append(reward_fn(resp, gt)["reward"])

    raw_rewards = torch.tensor(raw, dtype=torch.float32)
    n_groups = len(raw_rewards) // group_size

    grouped = raw_rewards.view(n_groups, group_size)
    means = grouped.mean(dim=1, keepdim=True)

    if normalize_by_std:
        stds = grouped.std(dim=1, keepdim=True)
        normalized = (grouped - means) / (stds + advantage_eps)
    else:
        normalized = grouped - means

    advantages = normalized.view(-1)

    metadata = {
        "mean_reward": raw_rewards.mean().item(),
        "std_reward": raw_rewards.std().item(),
        "max_reward": raw_rewards.max().item(),
        "min_reward": raw_rewards.min().item(),
    }
    return advantages, raw_rewards, metadata


# ---------------------------------------------------------------------------
# Policy gradient losses
# ---------------------------------------------------------------------------

def compute_naive_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Per-token naive PG loss: -A * log_prob.

    Args:
        raw_rewards_or_advantages: (batch, 1)
        policy_log_probs:          (batch, seq_len)

    Returns:
        (batch, seq_len)
    """
    return -raw_rewards_or_advantages * policy_log_probs


def compute_grpo_clip_loss(
    advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-token GRPO-Clip loss.

    Args:
        advantages:       (batch, 1)
        policy_log_probs: (batch, seq_len)
        old_log_probs:    (batch, seq_len)
        cliprange:        ε

    Returns:
        (loss tensor of shape (batch, seq_len), metadata dict)
    """
    ratio = torch.exp(policy_log_probs - old_log_probs)  # (batch, seq_len)
    unclipped = ratio * advantages                         # broadcast
    clipped = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange) * advantages
    per_token_loss = -torch.min(unclipped, clipped)
    is_clipped = (clipped < unclipped).float()
    return per_token_loss, {"is_clipped": is_clipped}


def compute_policy_gradient_loss(
    policy_log_probs: torch.Tensor,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Dispatch to the appropriate PG loss routine.

    Returns (per_token_loss of shape (batch, seq_len), metadata dict).
    """
    if loss_type == "no_baseline":
        assert raw_rewards is not None, "raw_rewards required for no_baseline"
        loss = compute_naive_policy_gradient_loss(raw_rewards, policy_log_probs)
        return loss, {}

    elif loss_type == "reinforce_with_baseline":
        assert advantages is not None, "advantages required for reinforce_with_baseline"
        loss = compute_naive_policy_gradient_loss(advantages, policy_log_probs)
        return loss, {}

    elif loss_type == "grpo_clip":
        assert advantages is not None, "advantages required for grpo_clip"
        assert old_log_probs is not None, "old_log_probs required for grpo_clip"
        assert cliprange is not None, "cliprange required for grpo_clip"
        loss, meta = compute_grpo_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange)
        return loss, meta

    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")


# ---------------------------------------------------------------------------
# GRPO train step
# ---------------------------------------------------------------------------

def grpo_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Forward+backward for one GRPO microbatch.

    Aggregates per-token loss with masked_mean over the sequence dim,
    then averages over the batch, scales by 1/gradient_accumulation_steps,
    and calls .backward().
    """
    per_token_loss, metadata = compute_policy_gradient_loss(
        policy_log_probs=policy_log_probs,
        loss_type=loss_type,
        raw_rewards=raw_rewards,
        advantages=advantages,
        old_log_probs=old_log_probs,
        cliprange=cliprange,
    )
    # Mean over sequence (response tokens only), then mean over batch
    per_example = masked_mean(per_token_loss, response_mask, dim=1)  # (batch,)
    loss = per_example.mean()
    scaled = loss / gradient_accumulation_steps
    scaled.backward()
    return scaled.detach(), metadata
