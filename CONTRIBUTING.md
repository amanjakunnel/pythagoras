# Contributing Guidelines

## Development Setup

### Using uv (Recommended)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

### Using pip

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -e ".[dev]"
```

## Code Style

- Follow PEP 8 conventions
- Use descriptive variable and function names
- Add docstrings to functions and classes
- Comment complex logic

## Testing

Before submitting changes:

```bash
# Run all tests
pytest -v

# Run specific test file
pytest tests/test_sft.py -v

# Run with coverage
pytest --cov=alignment
```

## Making Changes

1. **Create a feature branch**: `git checkout -b feature/your-feature`
2. **Make your changes** with clear commit messages
3. **Test locally**: `pytest -v`
4. **Push to your branch**: `git push origin feature/your-feature`
5. **Submit a pull request** with a clear description

## Commit Messages

Use clear, descriptive commit messages:

```
feat: add new training optimizer
fix: correct metric calculation in DPO
docs: update README with installation steps
test: add tests for GRPO training
refactor: simplify data loading logic
```

## Pull Request Process

1. Ensure all tests pass locally
2. Update documentation if needed
3. Include a clear description of changes
4. Reference any related issues
5. Be open to feedback and iterate

## Reporting Issues

When reporting bugs:

1. Describe what you expected to happen
2. Describe what actually happened
3. Include steps to reproduce
4. Include relevant logs or error messages
5. Mention your environment (OS, Python version, GPU info if relevant)

## Questions or Suggestions?

Feel free to open an issue for questions or feature suggestions!
