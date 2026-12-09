
# Lab 08 — ShopLearn

Reinforcement Learning laboratory project for Narxoz University.

Author: Mariza Akmurzina

## Overview

ShopLearn is a command-line Python application that trains an
inventory management policy using Q-learning.

The application supports saving checkpoints, resuming training,
evaluating trained policies and comparing three learning routes.

Training can be interrupted and resumed without replaying previous
days. Resumed training produces the same Q-table as uninterrupted
training with identical settings.

## Requirements

- Python 3.12
- Git
- NumPy
- pytest

## Installation

Clone the repository:

```bash
git clone https://github.com/marizaakmurzina-code/lab-8.git
cd lab-8
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

### Train a policy

```bash
python -m shoplearn train --fee 200 --days 1000 --seed 42 --out checkpoint.json
```

### Resume training

```bash
python -m shoplearn train --fee 200 --days 500 --seed 42 --resume checkpoint.json --out checkpoint.json
```

The checkpoint now contains 1500 training days.

### Evaluate a policy

```bash
python -m shoplearn evaluate checkpoint.json
```

The command returns a JSON object containing the number of
training days, score, optimum, regret, policy and Q-table hash.

### Compare strategies

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

The three strategies are:

- Order-up-to sweep
- Value iteration
- Q-learning

## Training parameters

| Parameter | Description | Default |
|---|---|---|
| --fee | Non-negative delivery fee | Required |
| --days | Positive number of training days | Required |
| --seed | Non-negative random seed | Required |
| --out | Output checkpoint path | Required |
| --resume | Existing checkpoint path | Optional |
| --alpha | Initial learning rate in (0, 1] | 0.5 |
| --half-life | Positive learning rate half-life | 50 |
| --epsilon | Exploration probability in [0, 1] | 0.2 |

The discount factor is 0.95.

## Project structure

- shoplearn/learners.py — reinforcement learning functions
- shoplearn/training.py — deterministic training loop
- shoplearn/checkpoint.py — checkpoint storage and restoration
- shoplearn/__main__.py — command-line interface
- lab08_core.py — supplied inventory environment
- tests/ — automated regression tests
- .github/workflows/ci.yml — continuous integration
- requirements.txt — pinned dependencies
- DESIGN.md — implementation decisions

## Testing

Run all automated tests:

```bash
python -m pytest -v
```

Local test result: 16 passed.

The tests cover learner functions, reference training,
deterministic checkpoint restoration, invalid arguments,
damaged checkpoints and CLI commands.

## Continuous integration

GitHub Actions runs the test suite on every push and pull
request using Python 3.12.

## Error handling

Invalid arguments, missing or damaged checkpoints and
incompatible resume settings produce short error messages
and non-zero exit codes.
