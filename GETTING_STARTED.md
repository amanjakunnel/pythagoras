# Getting Started with NLP Alignment

This guide will help you get up and running with the NLP Alignment project.

## Prerequisites

- **Python**: 3.11 or higher
- **GPU** (recommended): NVIDIA GPU with CUDA support for training
- **Git**: For cloning the repository

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/amanjakunnel/nlp-alignment-assignment.git
cd nlp-alignment-assignment
```

### Step 2: Set Up Python Environment

#### Option A: Using uv (Recommended - Fastest)

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install project dependencies
uv sync

# Activate the environment
source .venv/bin/activate
```

#### Option B: Using venv and pip

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install the project in development mode
pip install -e .
```

## Quick Test

Verify everything is installed correctly:

```bash
# Run the test suite
pytest -v

# You should see tests passing for:
# - test_sft.py
# - test_dpo.py
# - test_grpo.py
# - test_data.py
# - test_metrics.py
```

## Project Overview

### Key Components

1. **SFT (Supervised Fine-Tuning)** - `alignment/train_sft.py`
   - Learn from expert demonstrations
   - Language modeling objective
   - Baseline for other methods

2. **DPO (Direct Preference Optimization)** - `alignment/train_dpo.py`
   - Learn from preference pairs
   - No separate reward model needed
   - Efficient alternative to RLHF

3. **GRPO (Group Relative Policy Optimization)** - `alignment/train_grpo.py`
   - Advanced group-based policy optimization
   - Handles multiple responses per prompt
   - State-of-the-art performance

### Datasets Available

- **MATH**: Mathematical problem solving
- **GSM8K**: Grade school math
- **Alpaca**: General instruction following
- **MMLU**: Multiple choice questions

## Training a Model

### Basic SFT Training

```bash
python alignment/train_sft.py \
    --model_name_or_path meta-llama/Llama-2-7b \
    --dataset_name math \
    --learning_rate 2e-5 \
    --num_epochs 3 \
    --per_device_train_batch_size 4
```

### DPO Training

```bash
python alignment/train_dpo.py \
    --model_name_or_path meta-llama/Llama-2-7b \
    --dataset_name alpaca \
    --learning_rate 5e-7 \
    --per_device_train_batch_size 4
```

### GRPO Training

```bash
python alignment/train_grpo.py \
    --model_name_or_path meta-llama/Llama-2-7b \
    --dataset_name math \
    --learning_rate 1e-6 \
    --num_train_epochs 3
```

Run with `--help` to see all available options:

```bash
python alignment/train_sft.py --help
python alignment/train_dpo.py --help
python alignment/train_grpo.py --help
```

## Evaluation

### Baseline Evaluation

```bash
python alignment/evaluate_baseline.py \
    --model_name_or_path meta-llama/Llama-2-7b \
    --dataset_name math
```

### GRPO Grading

```bash
python alignment/drgrpo_grader.py \
    --model_name_or_path meta-llama/Llama-2-7b
```

## Common Issues

### Issue: Out of Memory (OOM)

**Solution**: Reduce batch size
```bash
python alignment/train_sft.py ... --per_device_train_batch_size 2
```

### Issue: Import errors

**Solution**: Ensure virtual environment is activated
```bash
source venv/bin/activate  # or .venv/bin/activate
```

### Issue: CUDA not found

**Solution**: Install PyTorch with CUDA support
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Monitoring Training

The project integrates with Weights & Biases for experiment tracking:

```bash
# Log in to W&B
wandb login

# Training will automatically log metrics
python alignment/train_sft.py ... --report_to wandb
```

View your experiments at https://wandb.ai/

## Next Steps

1. **Run tests**: `pytest -v`
2. **Explore the code**: Check out `alignment/training.py` for the core training logic
3. **Try different datasets**: Modify dataset parameters
4. **Experiment with hyperparameters**: Adjust learning rates, batch sizes, etc.
5. **Read the assignment PDF**: `assignment2-alignment.pdf` for detailed requirements

## Documentation

- **README.md**: Project overview and structure
- **CONTRIBUTING.md**: Guidelines for contributing
- **assignment2-alignment.pdf**: Original assignment details
- **writeup.pdf**: Detailed writeup of implementations

## Getting Help

- Check the test files for usage examples
- Look at `alignment/training.py` for implementation details
- Run scripts with `--help` flag
- Check Hugging Face documentation for model details

## Further Reading

Key papers and concepts:

- **SFT**: Supervised Fine-Tuning for instruction following
- **DPO**: Direct Preference Optimization from Rafailov et al.
- **GRPO**: Group Relative Policy Optimization
- **RLHF**: Reinforcement Learning from Human Feedback

---

Happy training! 🚀
