import json
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np

from shoplearn.training import Trainer


VERSION = 1


def save_checkpoint(trainer, filename):
    data = {
        "version": VERSION,
        "fee": trainer.fee,
        "seed": trainer.seed,
        "alpha": trainer.alpha,
        "half_life": (
            "inf" if np.isinf(trainer.half_life)
            else trainer.half_life
        ),
        "epsilon": trainer.epsilon,
        "days_trained": trainer.days_trained,
        "q": np.where(
            trainer.mask, trainer.q, 0.0
        ).tolist(),
        "visits": trainer.visits.tolist(),
        "agent_rng": trainer.rng.bit_generator.state,
        "environment": trainer.env.get_state()
    }

    payload = json.dumps(
        data, sort_keys=True, allow_nan=False
    )

    document = {
        "data": data,
        "checksum": hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()
    }

    path = Path(filename)
    temporary = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False
        ) as file:
            temporary = file.name
            json.dump(document, file, allow_nan=False)

        os.replace(temporary, path)

    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(filename):
    try:
        with open(filename, encoding="utf-8") as file:
            document = json.load(file)

        data = document["data"]

        if data["version"] != VERSION:
            raise ValueError("Unsupported checkpoint version")

        payload = json.dumps(
            data, sort_keys=True, allow_nan=False
        )

        checksum = hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()

        if checksum != document["checksum"]:
            raise ValueError("Checkpoint checksum mismatch")

        fee = data["fee"]
        seed = data["seed"]
        alpha = float(data["alpha"])
        half_life = float(data["half_life"])
        epsilon = float(data["epsilon"])
        days = data["days_trained"]

        if type(fee) is not int or fee < 0:
            raise ValueError("Invalid fee")

        if type(seed) is not int or seed < 0:
            raise ValueError("Invalid seed")

        if not 0 < alpha <= 1:
            raise ValueError("Invalid alpha")

        if not half_life > 0:
            raise ValueError("Invalid half-life")

        if not 0 <= epsilon <= 1:
            raise ValueError("Invalid epsilon")

        if type(days) is not int or days < 0:
            raise ValueError("Invalid days")

        trainer = Trainer(
            fee, seed, alpha, half_life, epsilon
        )

        q = np.asarray(data["q"], dtype=float)
        visits = np.asarray(data["visits"], dtype=float)

        if q.shape != trainer.mask.shape:
            raise ValueError("Invalid Q-table shape")

        if visits.shape != trainer.mask.shape:
            raise ValueError("Invalid visits shape")

        if not np.isfinite(q).all():
            raise ValueError("Invalid Q-table values")

        if (
            not np.isfinite(visits).all()
            or (visits < 0).any()
            or (visits != np.floor(visits)).any()
            or visits[~trainer.mask].any()
            or visits.sum() != days
        ):
            raise ValueError("Invalid visit counts")

        environment = data["environment"]

        if (
            environment["stock"] is None
            or environment["rng"] is None
            or environment["day"] != days % 100
        ):
            raise ValueError("Invalid environment state")

        trainer.q = q
        trainer.q[~trainer.mask] = -np.inf
        trainer.visits = visits
        trainer.days_trained = days

        trainer.rng.bit_generator.state = data["agent_rng"]
        trainer.env.set_state(environment)
        trainer.state = environment["stock"]

        return trainer

    except FileNotFoundError:
        raise ValueError("Checkpoint file not found") from None

    except (OSError, ValueError, KeyError, TypeError,
            OverflowError, IndexError, AttributeError) as error:
        raise ValueError(
            f"Invalid checkpoint: {error}"
        ) from None