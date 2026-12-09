import argparse
import hashlib
import json
import sys

import numpy as np

from lab08_core import (
    ShopParams,
    greedy_policy,
    score_policy,
    run_value_iteration,
    compare_strategies,
)

from shoplearn.learners import (
    bellman_backup,
    epsilon_greedy,
    q_update,
)

from shoplearn.training import Trainer, GAMMA
from shoplearn.checkpoint import (
    save_checkpoint,
    load_checkpoint,
)


def integer_at_least(minimum):
    def validate(value):
        number = int(value)

        if number < minimum:
            raise argparse.ArgumentTypeError(
                f"Must be at least {minimum}"
            )

        return number

    return validate


def alpha_type(value):
    number = float(value)

    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError(
            "Alpha must be in (0, 1]"
        )

    return number


def epsilon_type(value):
    number = float(value)

    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError(
            "Epsilon must be in [0, 1]"
        )

    return number


def half_life_type(value):
    number = float(value)

    if not number > 0:
        raise argparse.ArgumentTypeError(
            "Half-life must be positive"
        )

    return number


def train(args):
    if args.resume:
        trainer = load_checkpoint(args.resume)

        for name in (
            "fee", "seed", "alpha",
            "half_life", "epsilon"
        ):
            given = getattr(args, name)
            saved = getattr(trainer, name)

            if given is not None and given != saved:
                raise ValueError(
                    f"Resume mismatch: {name}"
                )

    else:
        trainer = Trainer(
            fee=args.fee,
            seed=args.seed,
            alpha=(
                0.5 if args.alpha is None
                else args.alpha
            ),
            half_life=(
                50.0 if args.half_life is None
                else args.half_life
            ),
            epsilon=(
                0.2 if args.epsilon is None
                else args.epsilon
            ),
        )

    trainer.train(args.days)
    save_checkpoint(trainer, args.out)


def evaluate(args):
    trainer = load_checkpoint(args.file)

    policy = greedy_policy(
        trainer.q, trainer.mask
    )

    score = score_policy(
        trainer.params, policy, GAMMA
    )

    optimum = run_value_iteration(
        trainer.params,
        GAMMA,
        bellman_backup
    ).score

    q_bytes = np.ascontiguousarray(
        trainer.q, dtype="<f8"
    ).tobytes()

    result = {
        "days_trained": trainer.days_trained,
        "fee": trainer.fee,
        "seed": trainer.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": policy.probs.argmax(
            axis=1
        ).tolist(),
        "q_sha256": hashlib.sha256(
            q_bytes
        ).hexdigest(),
    }

    print(json.dumps(result, allow_nan=False))


def compare(args):
    params = ShopParams(
        order_fixed_cost=args.fee
    )

    comparison = compare_strategies(
        params,
        GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=args.days,
        seeds=tuple(range(args.n_seeds)),
    )

    routes = comparison.rows()

    for route in routes:
        route.pop("seconds_per_run", None)

    result = {
        "fee": args.fee,
        "days": args.days,
        "n_seeds": args.n_seeds,
        "optimum": comparison.optimum,
        "routes": routes,
    }

    print(json.dumps(result, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(
        prog="shoplearn"
    )

    commands = parser.add_subparsers(
        dest="command", required=True
    )

    train_parser = commands.add_parser("train")

    train_parser.add_argument(
        "--fee", type=integer_at_least(0),
        required=True
    )

    train_parser.add_argument(
        "--days", type=integer_at_least(1),
        required=True
    )

    train_parser.add_argument(
        "--seed", type=integer_at_least(0),
        required=True
    )

    train_parser.add_argument("--out", required=True)
    train_parser.add_argument("--resume")

    train_parser.add_argument(
        "--alpha", type=alpha_type
    )

    train_parser.add_argument(
        "--half-life", type=half_life_type
    )

    train_parser.add_argument(
        "--epsilon", type=epsilon_type
    )

    train_parser.set_defaults(handler=train)

    evaluate_parser = commands.add_parser(
        "evaluate"
    )

    evaluate_parser.add_argument("file")
    evaluate_parser.set_defaults(handler=evaluate)

    compare_parser = commands.add_parser("compare")

    compare_parser.add_argument(
        "--fee", type=integer_at_least(0),
        required=True
    )

    compare_parser.add_argument(
        "--days", type=integer_at_least(1),
        required=True
    )

    compare_parser.add_argument(
        "--n-seeds", type=integer_at_least(2),
        required=True
    )

    compare_parser.set_defaults(handler=compare)

    args = parser.parse_args()

    try:
        args.handler(args)

    except (ValueError, OSError, RuntimeError,
            OverflowError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())