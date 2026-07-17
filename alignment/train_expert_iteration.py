"""
Expert Iteration (EI) training script.

Usage:
    python -m alignment.train_expert_iteration \
        --model-path /path/to/Qwen2.5-Math-1.5B \
        --train-data-path data/MATH/train.jsonl \
        --val-data-path data/MATH/validation.jsonl \
        --output-dir outputs/ei_model
"""
from __future__ import annotations

import json
import pathlib
import random
from typing import Optional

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
    get_response_log_probs,
    sft_microbatch_train_step,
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


def run_sft_on_batch(
    model: torch.nn.Module,
    tokenizer,
    optimizer: torch.optim.Optimizer,
    correct_examples: list[dict],
    train_batch_size: int,
    gradient_accumulation_steps: int,
    n_epochs: int,
    max_seq_length: int,
    device: str,
) -> list[float]:
    """Run n_epochs of SFT on the given correct examples. Returns list of losses."""
    if not correct_examples:
        return []

    micro_batch_size = train_batch_size // gradient_accumulation_steps
    losses = []

    model.train()
    for epoch in range(n_epochs):
        data = list(correct_examples)
        random.shuffle(data)
        data_idx = 0

        while data_idx < len(data):
            optimizer.zero_grad()
            step_loss = 0.0

            for micro in range(gradient_accumulation_steps):
                if data_idx >= len(data):
                    break
                batch = data[data_idx : data_idx + micro_batch_size]
                data_idx += micro_batch_size

                prompt_strs = [ex["prompt"] for ex in batch]
                response_strs = [ex["response"] for ex in batch]

                enc = tokenize_prompt_and_output(prompt_strs, response_strs, tokenizer)
                input_ids = enc["input_ids"].to(device)
                labels = enc["labels"].to(device)
                response_mask = enc["response_mask"].to(device)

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

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(step_loss)

    return losses


@app.command()
def main(
    model_path: str = typer.Option("Qwen/Qwen2.5-Math-1.5B"),
    train_data_path: str = typer.Option("data/MATH/train.jsonl"),
    val_data_path: str = typer.Option("data/MATH/validation.jsonl"),
    output_dir: str = typer.Option("outputs/ei_model"),
    n_ei_steps: int = typer.Option(5),
    rollout_batch_size: int = typer.Option(512),
    group_size: int = typer.Option(4),
    n_sft_epochs: int = typer.Option(1),
    train_batch_size: int = typer.Option(32),
    gradient_accumulation_steps: int = typer.Option(8),
    max_seq_length: int = typer.Option(2048),
    learning_rate: float = typer.Option(1e-5),
    sampling_temperature: float = typer.Option(1.0),
    sampling_max_tokens: int = typer.Option(1024),
    eval_every: int = typer.Option(1),
    n_val_examples: int = typer.Option(512),
    seed: int = typer.Option(42),
    wandb_project: str = typer.Option("alignment-expert-iteration"),
    device: str = typer.Option("cuda"),
    gpu_memory_utilization: float = typer.Option(0.5),
):
    random.seed(seed)
    torch.manual_seed(seed)
    output_path = pathlib.Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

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

    # vLLM for rollouts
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
        "n_ei_steps": n_ei_steps,
        "rollout_batch_size": rollout_batch_size,
        "group_size": group_size,
        "n_sft_epochs": n_sft_epochs,
        "learning_rate": learning_rate,
    })
    wandb.define_metric("ei_step")
    wandb.define_metric("eval_step")
    wandb.define_metric("ei/*", step_metric="ei_step")
    wandb.define_metric("eval/*", step_metric="eval_step")

    eval_step = 0
    n_questions = rollout_batch_size // group_size

    for ei_step in range(n_ei_steps):
        print(f"\n=== EI Step {ei_step+1}/{n_ei_steps} ===")

        # Load current policy into vLLM
        load_policy_into_vllm_instance(model, vllm_model)

        # Sample batch of questions
        batch_questions = random.sample(train_data, n_questions)

        # Generate G rollouts per question
        prompts_repeated = [format_r1_zero_prompt(ex["problem"]) for ex in batch_questions for _ in range(group_size)]
        gts_repeated = [ex.get("answer", ex.get("solution", "")) for ex in batch_questions for _ in range(group_size)]

        rollout_params = SamplingParams(
            temperature=sampling_temperature,
            top_p=1.0,
            max_tokens=sampling_max_tokens,
            min_tokens=4,
            n=1,
            seed=seed + ei_step,
            stop=["</answer>"],
            include_stop_str_in_output=True,
        )

        outputs = vllm_model.generate(prompts_repeated, rollout_params)
        rollout_responses = [out.outputs[0].text for out in outputs]

        # Score responses and filter to correct ones
        correct_examples = []
        n_correct = 0
        entropies = []

        for i, (prompt, response, gt) in enumerate(zip(prompts_repeated, rollout_responses, gts_repeated)):
            reward_info = r1_zero_reward_fn(response, gt)
            if reward_info["reward"] == 1.0:
                n_correct += 1
                correct_examples.append({"prompt": prompt, "response": response})

        frac_correct = n_correct / len(rollout_responses)
        print(f"  Rollouts: {len(rollout_responses)}, Correct: {n_correct} ({frac_correct:.2%})")

        wandb.log({
            "ei/n_rollouts": len(rollout_responses),
            "ei/n_correct": n_correct,
            "ei/frac_correct": frac_correct,
            "ei/n_sft_examples": len(correct_examples),
            "ei_step": ei_step,
        })

        # SFT on correct examples
        if correct_examples:
            losses = run_sft_on_batch(
                model=model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                correct_examples=correct_examples,
                train_batch_size=train_batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                n_epochs=n_sft_epochs,
                max_seq_length=max_seq_length,
                device=device,
            )
            if losses:
                avg_loss = sum(losses) / len(losses)
                print(f"  SFT loss: {avg_loss:.4f}")
                wandb.log({"ei/sft_loss": avg_loss, "ei_step": ei_step})

        # Compute entropy on a small sample
        if correct_examples:
            model.eval()
            sample_size = min(8, len(correct_examples))
            sample = random.sample(correct_examples, sample_size)
            ent_vals = []
            for ex in sample:
                enc = tokenize_prompt_and_output([ex["prompt"]], [ex["response"]], tokenizer)
                inp = enc["input_ids"].to(device)
                lbl = enc["labels"].to(device)
                msk = enc["response_mask"].to(device)
                with torch.no_grad():
                    out = get_response_log_probs(model, inp, lbl, return_token_entropy=True)
                ent = (out["token_entropy"] * msk).sum() / msk.sum().clamp(min=1)
                ent_vals.append(ent.item())
            avg_ent = sum(ent_vals) / len(ent_vals)
            wandb.log({"ei/response_entropy": avg_ent, "ei_step": ei_step})
            model.train()

        # Evaluation
        if (ei_step + 1) % eval_every == 0 or ei_step == 0:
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

    # Save final model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")
    wandb.finish()


if __name__ == "__main__":
    app()
