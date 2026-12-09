import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    q = np.full(reward.shape, -np.inf)

    for s in range(len(v)):
        for a in range(reward.shape[1]):
            if mask[s, a]:
                future_value = np.dot(p_next[a, s], v)
                q[s, a] = reward[s, a] + gamma * future_value

    return q


def epsilon_greedy(q, state, epsilon, mask, rng):
    valid_actions = np.flatnonzero(mask[state])

    if rng.random() < epsilon:
        return int(rng.choice(valid_actions))

    best_action = valid_actions[np.argmax(q[state, valid_actions])]
    return int(best_action)


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    valid_actions = np.flatnonzero(mask[next_state])
    best_next_q = np.max(q[next_state, valid_actions])

    q[state, action] += alpha * (
        reward + gamma * best_next_q - q[state, action]
    )