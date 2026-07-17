"""
Supervised Fine-Tuning (SFT) script for Qwen2.5-Math-1.5B on MATH.

Usage:
    python -m alignment.train_sft \
        --model-path /path/to/Qwen2.5-Math-1.5B \
        --sft-data-path data/sft.jsonl \
        --val-data-path data/MATH/validation.jsonl \
        --output-dir outputs/sft_model
"""
from __future__ import annotations

import json
import math
import pathlib
import random
from typing import Optional

import torch
import torch.nn.functional as F
import typer
import wandb
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.optimization import Adafactor
from unittest.mock import patch

from vllm import LLM, SamplingParams
from vllm.model_executor import set_random_seed as vllm_set_random_seed

from alignment.drgrpo_grader import r1_zero_reward_fn
from alignment.evaluate_baseline import evaluate_vllm, format_r1_zero_prompt
from alignment.training import (
    get_response_log_probs,
    sft_microbatch_train_step,
    tokenize_prompt_and_output,
)

app = typer.Typer()

PROMPTS_DIR = pathlib.Path(__file__).parent / "prompts"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SFTDataset(Dataset):
    def __init__(self, data: list[dict]):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# ---------------------------------------------------------------------------
# vLLM helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def log_generations(
    vllm_model: LLM,
    val_examples: list[dict],
    policy: torch.nn.Module,
    tokenizer,
    device: str,
    step: int,
    n_log: int = 8,
    max_tokens: int = 1024,
):
    """Generate and log a small sample from the validation set."""
    sample = random.sample(val_examples, min(n_log, len(val_examples)))
    prompts = [format_r1_zero_prompt(ex["problem"]) for ex in sample]
    ground_truths = [ex.get("answer", ex.get("solution", "")) for ex in sample]

    sampling_params = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        max_tokens=max_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )
    outputs = vllm_model.generate(prompts, sampling_params)

    rows = []
    entropies = []
    lengths = []
    correct_lengths = []
    wrong_lengths = []

    for i, output in enumerate(outputs):
        gen = output.outputs[0].text
        gt = ground_truths[i]
        reward_info = r1_zero_reward_fn(gen, gt)

        # Compute entropy on the generated response
        enc = tokenize_prompt_and_output([prompts[i]], [gen], tokenizer)
        input_ids = enc["input_ids"].to(device)
        labels = enc["labels"].to(device)
        mask = enc["response_mask"].to(device)
        with torch.no_grad():
            out = get_response_log_probs(policy, input_ids, labels, return_token_entropy=True)
        tok_ent = out["token_entropy"]
        resp_ent = (tok_ent * mask).sum() / mask.sum().clamp(min=1)
        entropies.append(resp_ent.item())

        resp_len = mask.sum().item()
        lengths.append(resp_len)
        if reward_info["reward"] == 1.0:
            correct_lengths.append(resp_len)
        else:
            wrong_lengths.append(resp_len)

        rows.append({
            "prompt": prompts[i],
            "response": gen,
            "ground_truth": gt,
            "format_reward": reward_info["format_reward"],
            "answer_reward": reward_info["answer_reward"],
            "reward": reward_info["reward"],
            "entropy": resp_ent.item(),
        })

    avg_ent = sum(entropies) / len(entropies) if entropies else 0.0
    avg_len = sum(lengths) / len(lengths) if lengths else 0.0
    avg_correct_len = sum(correct_lengths) / len(correct_lengths) if correct_lengths else 0.0
    avg_wrong_len = sum(wrong_lengths) / len(wrong_lengths) if wrong_lengths else 0.0

    print(f"\n[Step {step}] Sample generations:")
    for r in rows[:3]:
        print(f"  GT: {r['ground_truth']}")
        print(f"  Reward: {r['reward']:.2f}")
        print(f"  Response (truncated): {r['response'][:200]}")
        print()

    return {
        "avg_entropy": avg_ent,
        "avg_response_length": avg_len,
        "avg_correct_response_length": avg_correct_len,
        "avg_wrong_response_length": avg_wrong_len,
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

@app.command()
def main(
    model_path: str = typer.Option("Qwen/Qwen2.5-Math-1.5B"),
    sft_data_path: str = typer.Option("data/sft.jsonl"),
    val_data_path: str = typer.Option("data/MATH/validation.jsonl"),
    output_dir: str = typer.Option("outputs/sft_model"),
    n_sft_steps: int = typer.Option(200),
    learning_rate: float = typer.Option(1e-5),
    train_batch_size: int = typer.Option(8),
    gradient_accumulation_steps: int = typer.Option(4),
    max_seq_length: int = typer.Option(2048),
    eval_every: int = typer.Option(20),
    n_val_examples: int = typer.Option(256),
    max_sft_examples: int = typer.Option(-1, help="Limit training examples (-1 = all)"),
    filter_correct: bool = typer.Option(False, help="Only train on examples with correct answers"),
    seed: int = typer.Option(42),
    wandb_project: str = typer.Option("alignment-sft"),
    device: str = typer.Option("cuda"),
    gpu_memory_utilization: float = typer.Option(0.4),
    log_generations_every: int = typer.Option(50),
):
    random.seed(seed)
    torch.manual_seed(seed)

    output_path = pathlib.Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # --------------- Load data ---------------
    sft_data = []
    with open(sft_data_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                sft_data.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    if filter_correct:
        # Keep only examples with correct answers per the reward function
        filtered = []
        for ex in sft_data:
            reward_info = r1_zero_reward_fn(ex["response"], ex.get("answer", ex.get("solution", "")))
            if reward_info["reward"] == 1.0:
                filtered.append(ex)
        print(f"Filtered SFT dataset: {len(filtered)} / {len(sft_data)} examples")
        sft_data = filtered

    if max_sft_examples > 0:
        sft_data = sft_data[:max_sft_examples]

    print(f"SFT dataset size: {len(sft_data)}")

    val_examples = []
    with open(val_data_path) as f:
        for line in f:
            val_examples.append(json.loads(line))
    if n_val_examples > 0:
        val_examples = val_examples[:n_val_examples]

    # --------------- Model ---------------
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    optimizer = Adafactor(
        model.parameters(),
        lr=learning_rate,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )

    # --------------- vLLM for evaluation ---------------
    vllm_model = init_vllm(model_path, device, seed, gpu_memory_utilization)

    eval_sampling_params = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        max_tokens=1024,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )

    # --------------- W&B ---------------
    wandb.init(project=wandb_project, config={
        "model_path": model_path,
        "n_sft_steps": n_sft_steps,
        "learning_rate": learning_rate,
        "train_batch_size": train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "max_sft_examples": max_sft_examples,
        "filter_correct": filter_correct,
    })
    wandb.define_metric("train_step")
    wandb.define_metric("eval_step")
    wandb.define_metric("train/*", step_metric="train_step")
    wandb.define_metric("eval/*", step_metric="eval_step")

    # --------------- Training ---------------
    dataset = SFTDataset(sft_data)
    micro_batch_size = train_batch_size // gradient_accumulation_steps
    eval_step = 0

    model.train()
    data_idx = 0
    data_list = list(range(len(dataset)))
    random.shuffle(data_list)

    for step in range(n_sft_steps):
        optimizer.zero_grad()
        step_loss = 0.0

        # Collect micro-batches
        for micro in range(gradient_accumulation_steps):
            # Get micro-batch indices (cycle through data)
            batch_indices = []
            for _ in range(micro_batch_size):
                if data_idx >= len(data_list):
                    data_idx = 0
                    random.shuffle(data_list)
                batch_indices.append(data_list[data_idx])
                data_idx += 1

            batch = [dataset[i] for i in batch_indices]
            prompt_strs = [ex["prompt"] for ex in batch]
            response_strs = [ex["response"] for ex in batch]

            enc = tokenize_prompt_and_output(prompt_strs, response_strs, tokenizer)
            input_ids = enc["input_ids"].to(device)
            labels = enc["labels"].to(device)
            response_mask = enc["response_mask"].to(device)

            # Truncate to max_seq_length
            if input_ids.shape[1] > max_seq_length:
                input_ids = input_ids[:, :max_seq_length]
                labels = labels[:, :max_seq_length]
                response_mask = response_mask[:, :max_seq_length]

            log_probs_out = get_response_log_probs(model, input_ids, labels)
            policy_log_probs = log_probs_out["log_probs"]

            loss, _ = sft_microbatch_train_step(
                policy_log_probs=policy_log_probs,
                response_mask=response_mask,
                gradient_accumulation_steps=gradient_accumulation_steps,
                normalize_constant=response_mask.sum().item(),
            )
            step_loss += loss.item()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % 5 == 0:
            print(f"Step {step+1}/{n_sft_steps}, loss={step_loss:.4f}")
        wandb.log({"train/loss": step_loss, "train_step": step})

        # Evaluation
        if (step + 1) % eval_every == 0 or step == 0:
            model.eval()
            load_policy_into_vllm_instance(model, vllm_model)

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
            model.train()

        # Log sample generations
        if (step + 1) % log_generations_every == 0:
            model.eval()
            load_policy_into_vllm_instance(model, vllm_model)
            gen_stats = log_generations(vllm_model, val_examples, model, tokenizer, device, step + 1)
            wandb.log({f"eval/{k}": v for k, v in gen_stats.items()} | {"eval_step": eval_step})
            model.train()

    # Save
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")
    wandb.finish()


if __name__ == "__main__":
    app()
