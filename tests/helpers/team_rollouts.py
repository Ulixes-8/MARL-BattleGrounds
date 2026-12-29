"""Play one whole team for a few ticks and keep its actions.

Tests of whole-team model files use this to compare a saved file with the System
it came from: the same resets, opponents and keys, so equal methods act equally.
played_actions returns one row per tick and action head, against tdm-alpha.
"""

from __future__ import annotations

import jax
import numpy as np

import marl_battlegrounds as marl_bgs
from marl_battlegrounds import Environment, System


def played_actions(env: Environment, system: System, steps: int = 5) -> np.ndarray:
    alpha = marl_bgs.shared_policy(marl_bgs.policy("tdm-alpha"))
    observations, state = env.reset(jax.random.key(1))
    memory = marl_bgs.init_systems(
        system, alpha, observations, state, jax.random.key(2)
    )
    key = jax.random.key(3)
    played: list[np.ndarray] = []
    for _ in range(steps):
        key, act, step = jax.random.split(key, 3)
        actions, memory, _ = marl_bgs.apply_systems(
            system, alpha, memory, observations, state, act
        )
        played.append(np.stack([np.asarray(head) for head in actions]))
        observations, state, _, _, _ = env.step(step, state, actions)
    return np.stack(played)
