"""
GRPO training script for Qwen2.5-Math-1.5B on MATH.

Usage:
    python -m alignment.train_grpo \
        --model-path /path/to/Qwen2.5-Math-1.5B \
        --train-data-path data/MATH/train.jsonl \
        --val-data-path data/MATH/validation.jsonl \
        --output-dir outputs/grpo_model
"""
from __future__ import annotations

import json
import pathlib
import random
from typing import Literal

import torch
import typer
import wandb
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.optimization import Adafactor
from unittest.mock import patch

from vllm import LLM, SamplingParams
from vllm.model_executor import set_random_seed as vllm_set_random_seed

from alignment.drgrpo_grader import r1_zero_reward_fn
from alignment.evaluate_baseline import evaluate_vllm, format_r1_zero_prompt
from alignment.training import (
    compute_group_normalized_rewards,
    get_response_log_probs,
    grpo_microbatch_train_step,
    masked_mean,
    tokenize_prompt_and_output,
)

app = typer.Typer()


def init_vllm(model_id: str, device: str, seed: int, gpu_memory_utilization: float = 0.85) -> LLM:
    vllm_set_random_seed(seed)
    world_size_patch = patch("torch.distributed.get_world_size", return_value=1)
    profiling_patch = patch(
        "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling",
        return_value=None,
    )
    with world_size_patch, profiling_patch:
        return LLM(
            model=model_id,
            device=device,
            dtype=torch.bfloat16,
            enable_prefix_caching=True,
            gpu_memory_utilization=gpu_memory_utilization,
        )


def load_policy_into_vllm_instance(policy: torch.nn.Module, llm: LLM):
    import gc
    state_dict = policy.state_dict()
    llm_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    llm_model.load_weights(state_dict.items())
    del state_dict
    gc.collect()
    torch.cuda.empty_cache()


@app.command()
def main(
    model_path: str = typer.Option("Qwen/Qwen2.5-Math-1.5B"),
    train_data_path: str = typer.Option("data/MATH/train.jsonl"),
    val_data_path: str = typer.Option("data/MATH/validation.jsonl"),
    output_dir: str = typer.Option("outputs/grpo_model"),
    n_grpo_steps: int = typer.Option(200),
    learning_rate: float = typer.Option(1e-5),
    advantage_eps: float = typer.Option(1e-6),
    rollout_batch_size: int = typer.Option(256),
    group_size: int = typer.Option(8),
    sampling_temperature: float = typer.Option(1.0),
    sampling_min_tokens: int = typer.Option(4),
    sampling_max_tokens: int = typer.Option(1024),
    epochs_per_rollout_batch: int = typer.Option(1),
    train_batch_size: int = typer.Option(256),
    gradient_accumulation_steps: int = typer.Option(128),
    gpu_memory_utilization: float = typer.Option(0.85),
    loss_type: str = typer.Option("reinforce_with_baseline"),
    use_std_normalization: bool = typer.Option(True),
    cliprange: float = typer.Option(0.2),
    eval_every: int = typer.Option(10),
    n_val_examples: int = typer.Option(1024),
    seed: int = typer.Option(42),
    wandb_project: str = typer.Option("alignment-grpo"),
    device: str = typer.Option("cuda"),
    max_seq_length: int = typer.Option(2048),
):
    random.seed(seed)
    torch.manual_seed(seed)
    output_path = pathlib.Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Sanity checks
    assert train_batch_size % gradient_accumulation_steps == 0
    micro_train_batch_size = train_batch_size // gradient_accumulation_steps
    assert rollout_batch_size % group_size == 0
    n_prompts_per_rollout_batch = rollout_batch_size // group_size
    assert train_batch_size >= group_size

    # Load data
    train_data = []
    with open(train_data_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                train_data.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    val_examples = []
    with open(val_data_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                val_examples.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if n_val_examples > 0:
        val_examples = val_examples[:n_val_examples]

    print(f"Train: {len(train_data)}, Val: {len(val_examples)}")

    # Load model
    policy = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(device)
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    optimizer = Adafactor(
        policy.parameters(),
        lr=learning_rate,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )

    # vLLM
    vllm_model = init_vllm(model_path, device, seed, gpu_memory_utilization)

    eval_sampling_params = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        max_tokens=1024,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )

    wandb.init(project=wandb_project, config={
        "model_path": model_path,
        "n_grpo_steps": n_grpo_steps,
        "learning_rate": learning_rate,
        "rollout_batch_size": rollout_batch_size,
        "group_size": group_size,
        "loss_type": loss_type,
        "use_std_normalization": use_std_normalization,
        "epochs_per_rollout_batch": epochs_per_rollout_batch,
    })
    wandb.define_metric("train_step")
    wandb.define_metric("eval_step")
    wandb.define_metric("train/*", step_metric="train_step")
    wandb.define_metric("eval/*", step_metric="eval_step")

    eval_step = 0

    for grpo_step in range(n_grpo_steps):
        # ---- Rollout phase ----
        policy.eval()
        load_policy_into_vllm_instance(policy, vllm_model)

        questions = random.sample(train_data, n_prompts_per_rollout_batch)
        prompts = [format_r1_zero_prompt(q["problem"]) for q in questions]
        ground_truths = [q.get("answer", q.get("solution", "")) for q in questions]

        # Repeat G times
        prompts_repeated = [p for p in prompts for _ in range(group_size)]
        gts_repeated = [gt for gt in ground_truths for _ in range(group_size)]

        rollout_params = SamplingParams(
            temperature=sampling_temperature,
            top_p=1.0,
            max_tokens=sampling_max_tokens,
            min_tokens=sampling_min_tokens,
            n=1,
            seed=seed + grpo_step,
            stop=["</answer>"],
            include_stop_str_in_output=True,
        )
        rollout_outputs = vllm_model.generate(prompts_repeated, rollout_params)
        rollout_responses = [out.outputs[0].text for out in rollout_outputs]

        # Compute advantages
        advantages, raw_rewards, reward_meta = compute_group_normalized_rewards(
            reward_fn=r1_zero_reward_fn,
            rollout_responses=rollout_responses,
            repeated_ground_truths=gts_repeated,
            group_size=group_size,
            advantage_eps=advantage_eps,
            normalize_by_std=use_std_normalization,
        )

        # Pre-tokenize all rollout examples
        enc = tokenize_prompt_and_output(prompts_repeated, rollout_responses, tokenizer)
        all_input_ids = enc["input_ids"]
        all_labels = enc["labels"]
        all_response_masks = enc["response_mask"]

        # Truncate
        if all_input_ids.shape[1] > max_seq_length:
            all_input_ids = all_input_ids[:, :max_seq_length]
            all_labels = all_labels[:, :max_seq_length]
            all_response_masks = all_response_masks[:, :max_seq_length]

        # Compute old log-probs once (for GRPO-clip off-policy use, and to store)
        old_log_probs_all = None
        if loss_type == "grpo_clip" or epochs_per_rollout_batch > 1:
            policy.eval()
            with torch.no_grad():
                old_lp_chunks = []
                chunk_size = micro_train_batch_size
                for ci in range(0, rollout_batch_size, chunk_size):
                    inp_c = all_input_ids[ci:ci+chunk_size].to(device)
                    lbl_c = all_labels[ci:ci+chunk_size].to(device)
                    out_c = get_response_log_probs(policy, inp_c, lbl_c)
                    old_lp_chunks.append(out_c["log_probs"].cpu())
            old_log_probs_all = torch.cat(old_lp_chunks, dim=0)

        # ---- Training phase ----
        advantages = advantages.to(device)
        raw_rewards = raw_rewards.to(device)

        train_log = {
            "train/mean_reward": reward_meta["mean_reward"],
            "train/std_reward": reward_meta["std_reward"],
            "train/max_reward": reward_meta["max_reward"],
        }

        policy.train()
        for epoch in range(epochs_per_rollout_batch):
            # Shuffle within the rollout batch for each epoch
            perm = torch.randperm(rollout_batch_size)

            optimizer.zero_grad()
            step_loss = 0.0
            clip_fracs = []
            entropies = []

            n_microbatches = rollout_batch_size // micro_train_batch_size
            for mb_i in range(n_microbatches):
                mb_idx = perm[mb_i * micro_train_batch_size : (mb_i + 1) * micro_train_batch_size]
                inp = all_input_ids[mb_idx].to(device)
                lbl = all_labels[mb_idx].to(device)
                msk = all_response_masks[mb_idx].to(device)
                adv = advantages[mb_idx].unsqueeze(1)
                rr = raw_rewards[mb_idx].unsqueeze(1)

                out = get_response_log_probs(policy, inp, lbl, return_token_entropy=True)
                plp = out["log_probs"]
                tok_ent = out["token_entropy"]

                # Entropy over response tokens
                resp_ent = masked_mean(tok_ent, msk.float())
                entropies.append(resp_ent.item())

                old_lp = None
                if old_log_probs_all is not None:
                    old_lp = old_log_probs_all[mb_idx].to(device)

                loss, meta = grpo_microbatch_train_step(
                    policy_log_probs=plp,
                    response_mask=msk.float(),
                    gradient_accumulation_steps=n_microbatches,
                    loss_type=loss_type,
                    raw_rewards=rr if loss_type == "no_baseline" else None,
                    advantages=adv if loss_type != "no_baseline" else None,
                    old_log_probs=old_lp,
                    cliprange=cliprange if loss_type == "grpo_clip" else None,
                )
                step_loss += loss.item()
                if "is_clipped" in meta:
                    cf = masked_mean(meta["is_clipped"], msk.float()).item()
                    clip_fracs.append(cf)

            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            avg_ent = sum(entropies) / len(entropies) if entropies else 0.0
            avg_clip = sum(clip_fracs) / len(clip_fracs) if clip_fracs else 0.0

            train_log.update({
                "train/loss": step_loss,
                "train/grad_norm": grad_norm.item(),
                "train/token_entropy": avg_ent,
                "train/clip_fraction": avg_clip,
                "train_step": grpo_step * epochs_per_rollout_batch + epoch,
            })

        if (grpo_step + 1) % 5 == 0:
            print(f"Step {grpo_step+1}/{n_grpo_steps}, reward={reward_meta['mean_reward']:.3f}, loss={step_loss:.4f}")

        wandb.log(train_log)

        # Evaluation
        if (grpo_step + 1) % eval_every == 0 or grpo_step == 0:
            policy.eval()
            load_policy_into_vllm_instance(policy, vllm_model)
            val_prompts = [format_r1_zero_prompt(ex["problem"]) for ex in val_examples]
            val_gts = [ex.get("answer", ex.get("solution", "")) for ex in val_examples]
            metrics = evaluate_vllm(
                vllm_model=vllm_model,
                reward_fn=r1_zero_reward_fn,
                prompts=val_prompts,
                ground_truths=val_gts,
                eval_sampling_params=eval_sampling_params,
            )
            print(f"  Val accuracy: {metrics['accuracy']:.4f}")
            wandb.log({
                "eval/accuracy": metrics["accuracy"],
                "eval/format_accuracy": metrics["format_accuracy"],
                "eval_step": eval_step,
            })
            eval_step += 1

    # Save
    policy.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")
    wandb.finish()


if __name__ == "__main__":
    app()
