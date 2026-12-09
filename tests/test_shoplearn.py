import json
import subprocess
import sys

import numpy as np
import pytest

from lab08_core import (
    check_bellman_backup,
    check_q_learning,
    run_q_learning,
)

from shoplearn.learners import (
    bellman_backup,
    epsilon_greedy,
    q_update,
)

from shoplearn.training import Trainer
from shoplearn.checkpoint import (
    save_checkpoint,
    load_checkpoint,
)


def test_bellman_backup():
    check_bellman_backup(bellman_backup)


def test_q_learning():
    check_q_learning(epsilon_greedy, q_update)


def test_deterministic_training():
    first = Trainer(200, 42)
    second = Trainer(200, 42)

    first.train(500)
    second.train(500)

    assert first.q.tobytes() == second.q.tobytes()


def test_reference_training():
    trainer = Trainer(200, 42)
    trainer.train(437)

    captured = {}

    def update(q, *args):
        q_update(q, *args)
        captured["q"] = q.copy()

    run_q_learning(
        trainer.params,
        0.95,
        437,
        42,
        epsilon_greedy,
        update,
    )

    assert trainer.q.tobytes() == captured["q"].tobytes()


@pytest.mark.parametrize("split", [1, 99, 100, 101, 437])
def test_checkpoint_resume(tmp_path, split):
    path = tmp_path / "checkpoint.json"

    full = Trainer(200, 42)
    full.train(1000)

    partial = Trainer(200, 42)
    partial.train(split)

    save_checkpoint(partial, path)

    restored = load_checkpoint(path)
    restored.train(1000 - split)

    assert restored.days_trained == 1000
    assert full.q.tobytes() == restored.q.tobytes()
    assert np.array_equal(full.visits, restored.visits)


def test_missing_checkpoint(tmp_path):
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / "missing.json")


def test_damaged_checkpoint(tmp_path):
    path = tmp_path / "damaged.json"
    path.write_text("{broken", encoding="utf-8")

    with pytest.raises(ValueError):
        load_checkpoint(path)


def test_invalid_version(tmp_path):
    path = tmp_path / "checkpoint.json"

    trainer = Trainer(200, 42)
    trainer.train(10)
    save_checkpoint(trainer, path)

    document = json.loads(path.read_text())
    document["data"]["version"] = 999

    path.write_text(json.dumps(document))

    with pytest.raises(ValueError):
        load_checkpoint(path)


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *args],
        capture_output=True,
        text=True,
    )


def test_cli_train_evaluate(tmp_path):
    path = str(tmp_path / "checkpoint.json")

    result = cli(
        "train", "--fee", "200",
        "--days", "100", "--seed", "42",
        "--out", path,
    )

    assert result.returncode == 0, result.stderr

    result = cli("evaluate", path)

    assert result.returncode == 0, result.stderr

    data = json.loads(result.stdout)

    assert data["days_trained"] == 100
    assert data["fee"] == 200
    assert data["seed"] == 42
    assert len(data["policy"]) == 11
    assert len(data["q_sha256"]) == 64


def test_cli_invalid_arguments(tmp_path):
    path = tmp_path / "checkpoint.json"

    result = cli(
        "train", "--fee", "200",
        "--days", "-1", "--seed", "42",
        "--out", str(path),
    )

    assert result.returncode != 0
    assert result.stderr
    assert "Traceback" not in result.stderr
    assert not path.exists()


def test_cli_resume_mismatch(tmp_path):
    source = tmp_path / "source.json"
    output = tmp_path / "output.json"

    trainer = Trainer(200, 42)
    trainer.train(100)
    save_checkpoint(trainer, source)

    result = cli(
        "train", "--fee", "300",
        "--days", "100", "--seed", "42",
        "--resume", str(source),
        "--out", str(output),
    )

    assert result.returncode != 0
    assert "mismatch" in result.stderr.lower()
    assert "Traceback" not in result.stderr
    assert not output.exists()


def test_cli_compare():
    result = cli(
        "compare", "--fee", "200",
        "--days", "100", "--n-seeds", "2",
    )

    assert result.returncode == 0, result.stderr

    data = json.loads(result.stdout)

    assert len(data["routes"]) == 3

    assert {r["route"] for r in data["routes"]} == {
        "order-up-to sweep",
        "value iteration",
        "Q-learning",
    }