"""
Zero-shot MATH baseline evaluation script.

Usage:
    python -m alignment.evaluate_baseline \
        --model-path /path/to/Qwen2.5-Math-1.5B \
        --data-path data/MATH/validation.jsonl \
        --output-path outputs/baseline_results.jsonl
"""
from __future__ import annotations

import json
import pathlib
from typing import Callable

import typer
from vllm import LLM, SamplingParams

from alignment.drgrpo_grader import r1_zero_reward_fn

app = typer.Typer()

PROMPTS_DIR = pathlib.Path(__file__).parent / "prompts"


def load_prompt_template(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.prompt").read_text()


def format_r1_zero_prompt(question: str) -> str:
    template = load_prompt_template("r1_zero")
    return template.format(question=question)


def evaluate_vllm(
    vllm_model: LLM,
    reward_fn: Callable[[str, str], dict[str, float]],
    prompts: list[str],
    ground_truths: list[str],
    eval_sampling_params: SamplingParams,
    output_path: str | None = None,
    examples: list[dict] | None = None,
) -> dict:
    """
    Evaluate a vLLM model on a list of prompts, compute metrics, optionally serialize.

    Returns dict with aggregate metrics.
    """
    outputs = vllm_model.generate(prompts, eval_sampling_params)

    results = []
    n_correct = 0
    n_format_correct = 0
    n_format_and_answer_wrong = 0

    for i, output in enumerate(outputs):
        generated = output.outputs[0].text
        gt = ground_truths[i]
        reward_info = reward_fn(generated, gt)

        record = {
            "prompt": prompts[i],
            "generated": generated,
            "ground_truth": gt,
            "format_reward": reward_info["format_reward"],
            "answer_reward": reward_info["answer_reward"],
            "reward": reward_info["reward"],
        }
        if examples is not None:
            record["example"] = examples[i]

        results.append(record)

        if reward_info["reward"] == 1.0:
            n_correct += 1
        if reward_info["format_reward"] == 1.0:
            n_format_correct += 1
        if reward_info["format_reward"] == 0.0:
            n_format_and_answer_wrong += 1

    n = len(results)
    metrics = {
        "n_total": n,
        "n_correct": n_correct,
        "accuracy": n_correct / n if n > 0 else 0.0,
        "n_format_correct": n_format_correct,
        "format_accuracy": n_format_correct / n if n > 0 else 0.0,
        "n_format_and_answer_wrong": n_format_and_answer_wrong,
    }

    if output_path is not None:
        pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump({"metrics": metrics, "results": results}, f, indent=2)
        print(f"Results saved to {output_path}")

    return metrics


@app.command()
def main(
    model_path: str = typer.Option("Qwen/Qwen2.5-Math-1.5B", help="Path or HuggingFace ID for the model"),
    data_path: str = typer.Option("data/MATH/validation.jsonl", help="Path to validation JSONL"),
    output_path: str = typer.Option("outputs/baseline_results.jsonl", help="Where to save results"),
    max_examples: int = typer.Option(-1, help="Limit examples (-1 = all)"),
    temperature: float = typer.Option(1.0),
    top_p: float = typer.Option(1.0),
    max_tokens: int = typer.Option(1024),
    gpu_memory_utilization: float = typer.Option(0.85),
):
    # Load data
    examples = []
    with open(data_path) as f:
        for line in f:
            examples.append(json.loads(line))
    if max_examples > 0:
        examples = examples[:max_examples]

    prompts = [format_r1_zero_prompt(ex["problem"]) for ex in examples]
    ground_truths = [ex.get("answer", ex.get("solution", "")) for ex in examples]

    print(f"Loaded {len(examples)} examples from {data_path}")

    # Build vLLM model
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
    )

    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )

    metrics = evaluate_vllm(
        vllm_model=llm,
        reward_fn=r1_zero_reward_fn,
        prompts=prompts,
        ground_truths=ground_truths,
        eval_sampling_params=sampling_params,
        output_path=output_path,
        examples=examples,
    )

    print("\n=== Zero-shot MATH Baseline Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    app()
