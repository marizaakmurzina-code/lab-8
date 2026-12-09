import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95


class Trainer:
    def __init__(self, fee, seed, alpha=0.5,
                 half_life=50.0, epsilon=0.2):

        self.fee = fee
        self.seed = seed
        self.alpha = alpha
        self.half_life = half_life
        self.epsilon = epsilon
        self.days_trained = 0

        self.params = ShopParams(order_fixed_cost=fee)
        self.env = InventoryEnv(self.params)
        self.mask = legal_mask(self.params)

        env_seed, agent_seed = np.random.SeedSequence(
            seed
        ).spawn(2)

        self.rng = np.random.default_rng(agent_seed)

        self.q = np.zeros(self.mask.shape)
        self.q[~self.mask] = -np.inf

        self.visits = np.zeros(self.mask.shape)
        self.state, _ = self.env.reset(seed=env_seed)

    def train(self, days):
        for _ in range(days):
            action = epsilon_greedy(
                self.q,
                self.state,
                self.epsilon,
                self.mask,
                self.rng
            )

            next_state, reward, terminated, truncated, _ = (
                self.env.step(action)
            )

            step = self.alpha / (
                1.0 + self.visits[self.state, action]
                / self.half_life
            )

            self.visits[self.state, action] += 1

            q_update(
                self.q,
                self.state,
                action,
                reward,
                next_state,
                step,
                GAMMA,
                self.mask
            )

            self.state = next_state

            if terminated or truncated:
                self.state, _ = self.env.reset()

            self.days_trained += 1

        return self.q