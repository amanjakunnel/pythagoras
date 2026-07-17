# Pythagoras

A sophisticated training system for teaching language models to solve mathematical problems. Using advanced optimization techniques (SFT, GRPO) with automatic mathematical verification, Pythagoras trains models like Qwen2.5-Math to solve complex math problems with high accuracy.

## Overview

Pythagoras implements state-of-the-art training techniques to improve mathematical reasoning in language models. It includes:

- **SFT (Supervised Fine-Tuning)**: Initial training on expert math solutions from MATH and GSM8K datasets
- **GRPO (Group Relative Policy Optimization)**: Advanced reward-based optimization using correct/incorrect verification
- **Automatic Math Grading**: Symbolic verification using sympy and latex2sympy for precise answer checking
- **Evaluation Framework**: Comprehensive metrics for mathematical correctness
- **Training Infrastructure**: Full training pipelines with logging, checkpointing, and Weights & Biases integration

## Project Structure

```
├── alignment/                  # Main package
│   ├── train_sft.py           # SFT training script
│   ├── train_dpo.py           # DPO training script
│   ├── train_grpo.py          # GRPO training script
│   ├── training.py            # Base training utilities
│   ├── evaluate_baseline.py   # Baseline evaluation
│   ├── drgrpo_grader.py       # GRPO grading system
│   └── prompts/               # Prompt templates
├── tests/                      # Test suite
│   ├── test_sft.py
│   ├── test_dpo.py
│   ├── test_grpo.py
│   ├── test_data.py
│   ├── test_metrics.py
│   ├── conftest.py
│   └── fixtures/              # Test fixtures
├── data/                       # Datasets
│   ├── MATH/                  # Math problem solving
│   ├── gsm8k/                 # Grade school math
│   ├── alpaca_eval/           # Alpaca evaluation set
│   └── mmlu/                  # Multiple choice QA
├── scripts/                    # Utility scripts
├── pyproject.toml             # Project configuration
└── uv.lock                    # Dependency lock file
```

## Requirements

- Python 3.11+
- PyTorch with CUDA support (recommended)
- See `pyproject.toml` for complete dependencies

## Installation

### Using uv (Recommended)

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync
```

### Using pip

```bash
pip install -e .
```

## Quick Start

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_sft.py

# Run with verbose output
pytest -v
```

### SFT Training

Train on MATH dataset (grade school to graduate-level math problems):

```bash
python alignment/train_sft.py \
    --model-path /path/to/Qwen2.5-Math-1.5B \
    --sft-data-path data/MATH/train.jsonl \
    --val-data-path data/MATH/validation.jsonl \
    --output-dir outputs/sft_model
```

### GRPO Training

Optimize with automatic math grading and verification:

```bash
python alignment/train_grpo.py \
    --model-path /path/to/Qwen2.5-Math-1.5B \
    --train-data-path data/MATH/train.jsonl \
    --val-data-path data/MATH/validation.jsonl \
    --output-dir outputs/grpo_model
```

## Key Features

### Training Techniques

1. **SFT**: Standard supervised fine-tuning on expert demonstrations
2. **DPO**: Learning from preference pairs without separate reward model training
3. **GRPO**: Advanced optimization using group-relative comparisons

### Datasets

- **MATH**: Mathematical problem solving
- **GSM8K**: Grade school math word problems
- **Alpaca**: General instruction following
- **MMLU**: Multiple choice questions across diverse domains

### Evaluation Metrics

- Accuracy-based metrics for closed-form problems
- Token-level and sequence-level evaluation
- Preference-based comparison metrics
- Comprehensive logging and reporting

## Dataset Information

The project includes multiple evaluation and training datasets:

- `data/MATH/`: Training and validation data for math problems
- `data/gsm8k/`: Grade school math problems
- `data/alpaca_eval/`: Evaluation dataset from Alpaca
- `data/mmlu/`: Multiple choice questions

## Dependencies Highlights

- **transformers**: Hugging Face model implementations
- **torch**: Deep learning framework
- **vllm**: Fast language model inference
- **accelerate**: Distributed training utilities
- **wandb**: Experiment tracking
- **pytest**: Testing framework
- **flash-attn**: Efficient attention implementation

## Testing

The project includes comprehensive tests covering:

- Data loading and processing
- SFT model training
- DPO preference learning
- GRPO group optimization
- Evaluation metrics

Run tests with:

```bash
pytest -v
pytest --tb=short  # Shorter traceback format
```

## Configuration

### Project Settings (pyproject.toml)

```toml
[project]
name = "alignment"
version = "1.0.0"
requires-python = ">=3.11,<3.13"
```

### Testing Configuration

- Uses pytest with CLI logging enabled
- Snapshots stored in `tests/_snapshots/`
- Fixtures available in `tests/fixtures/`

## Contributing

When contributing to this project:

1. Ensure all tests pass: `pytest`
2. Follow PEP 8 style guidelines
3. Add tests for new functionality
4. Update documentation as needed

## References

This implementation is based on papers on:

- Supervised Fine-Tuning (SFT)
- Direct Preference Optimization (DPO)
- Group Relative Policy Optimization (GRPO)
- Reinforcement Learning from Human Feedback (RLHF)

## License

This project is an educational assignment from Penn State's CSE 587: Natural Language Processing course.

## Notes

- Large language models require substantial GPU memory
- Some dependencies (flash-attn) require CUDA-capable hardware
- Full training on large datasets may take hours to days
- Use `wandb` for experiment tracking and comparison

---

**Course**: CSE 587 - Natural Language Processing  
**Institution**: Penn State University  
**Semester**: Spring 2025
