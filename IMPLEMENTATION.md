# Implementation Guide

## Architecture Overview

This project implements three complementary alignment techniques for language models:

### 1. SFT (Supervised Fine-Tuning)

**Location**: `alignment/train_sft.py`

SFT is the foundation of modern LLM training. It directly optimizes the language model to predict the next token given expert demonstrations.

**Key Components**:
- Data loading from JSONL format
- Tokenization and padding
- Causal language modeling loss
- Gradient accumulation and mixed precision

**Training Loop**:
```python
# Pseudo-code
for batch in dataloader:
    input_ids, attention_mask = tokenize(batch)
    logits = model(input_ids, attention_mask)
    loss = compute_causal_lm_loss(logits, input_ids)
    loss.backward()
```

### 2. DPO (Direct Preference Optimization)

**Location**: `alignment/train_dpo.py`

DPO learns from preference pairs without training a separate reward model. It directly optimizes the language model to prefer chosen responses over rejected ones.

**Key Concept**:
DPO bypasses the explicit reward modeling step by directly optimizing the likelihood ratio between preferred and non-preferred responses.

**Formula**:
```
L_DPO = -log σ(β * log(π_θ(y_w|x) / π_ref(y_w|x)) - β * log(π_θ(y_l|x) / π_ref(y_l|x)))
```

Where:
- `y_w`: preferred (winning) response
- `y_l`: non-preferred (losing) response
- `β`: temperature parameter
- `π_θ`: trained model, `π_ref`: reference model

### 3. GRPO (Group Relative Policy Optimization)

**Location**: `alignment/train_grpo.py`

GRPO extends policy optimization by considering groups of responses. It normalizes rewards relative to the group, providing better gradient signals.

**Key Innovations**:
- Group-relative reward normalization
- Clipping for stability
- Support for multiple responses per prompt
- Entropy regularization

**Core Components**:
- `compute_group_normalized_rewards`: Normalize rewards within groups
- `compute_policy_gradient_loss`: Compute GRPO loss
- Support for baseline subtraction
- Optional entropy bonus

### Training Utilities

**Location**: `alignment/training.py`

Shared utilities across all training methods:

- **Data Loading**: JSONL format support, dynamic batching
- **Tokenization**: Prompt+response concatenation with special tokens
- **Mixed Precision**: Automatic mixed precision (AMP)
- **Gradient Accumulation**: Effective larger batch sizes
- **Checkpointing**: Save/restore training state
- **Logging**: Integration with wandb

### Evaluation

**Location**: `alignment/evaluate_baseline.py`

Evaluation framework supporting multiple metrics:

- **Exact Match**: For closed-form problems
- **Token F1**: Token-level comparison
- **BLEU**: Sequence-level similarity
- **Custom Metrics**: Domain-specific evaluation

## Data Format

### Training Data Format (JSONL)

```json
{"prompt": "What is 2+2?", "response": "4", "chosen": "4", "rejected": "5"}
```

### Fields:
- `prompt`: Input question or instruction
- `response`: Gold/expert response (SFT)
- `chosen`: Preferred response (DPO/GRPO)
- `rejected`: Non-preferred response (DPO/GRPO)

## Key Hyperparameters

### SFT
- `learning_rate`: 2e-5 (typical)
- `batch_size`: 4-16 per GPU
- `num_epochs`: 3-5
- `warmup_ratio`: 0.1

### DPO
- `learning_rate`: 5e-7 (much lower than SFT!)
- `beta`: 0.5 (preference strength)
- `batch_size`: 4-8 per GPU
- `num_epochs`: 2-3

### GRPO
- `learning_rate`: 1e-6
- `beta`: 0.05-0.1 (clip range)
- `gamma`: 0.99 (entropy coefficient)
- `group_size`: 4 (responses per prompt)

## Performance Tips

### Memory Optimization
1. **Reduce batch size** if OOM errors occur
2. **Enable gradient checkpointing** to save activation memory
3. **Use flash attention** for faster attention computation
4. **Enable 8-bit optimization** to reduce model size

### Training Speed
1. **Enable mixed precision** (AMP) - already done in scripts
2. **Use gradient accumulation** for larger effective batches
3. **Distribute across multiple GPUs** with DDP
4. **Profile bottlenecks** with PyTorch profiler

### Better Results
1. **Warm up learning rate** to avoid early divergence
2. **Use learning rate scheduling** (cosine annealing recommended)
3. **Validate frequently** to catch overfitting early
4. **Track metrics with wandb** for experiment comparison

## Testing Framework

**Location**: `tests/`

The project includes comprehensive tests:

- **test_sft.py**: SFT training logic validation
- **test_dpo.py**: DPO loss computation
- **test_grpo.py**: GRPO loss and reward computation
- **test_data.py**: Data loading and tokenization
- **test_metrics.py**: Evaluation metrics

### Running Tests
```bash
# All tests
pytest

# Specific test
pytest tests/test_sft.py -v

# With output
pytest -s tests/test_grpo.py

# Coverage
pytest --cov=alignment
```

## Debugging

### Enable Logging
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Inspect Tokenization
```bash
python -c "
from alignment.training import tokenize_prompt_and_output
text = tokenize_prompt_and_output('Hello', 'World')
print(text)
"
```

### Check Model Forward Pass
```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("gpt2")
output = model(input_ids=[[1, 2, 3]])
print(output.logits.shape)
```

## Citation

If you use this implementation in research, please cite:

```bibtex
@assignment{alignment2025,
  author = {Jakunnel, Aman},
  title = {NLP Alignment: SFT, DPO, and GRPO Implementations},
  institution = {Penn State University},
  year = {2025},
  note = {CSE 587 - Natural Language Processing}
}
```

## References

Key papers:

- **Supervised Fine-Tuning**: Brown et al., "Language Models are Few-Shot Learners" (2020)
- **DPO**: Rafailov et al., "Direct Preference Optimization" (2023)
- **GRPO**: [Insert GRPO paper reference]
- **RLHF**: Christiano et al., "Deep Reinforcement Learning from Human Preferences" (2017)

---

For more details, see the source code and docstrings!
