"""Train an entry with a training loop of your own: a complete one to copy.

Copy this file to the top of your entry's folder and name it in entry.yaml::

    train: uv run python entry_loop.py

``entry check`` and ``entry train`` set the two variables that it reads:
ENTRY_SEED, the seed, and ENTRY_OUTPUT, the folder for its models. To try it
for a million game steps::

    ENTRY_SEED=0 ENTRY_OUTPUT=runs/try uv run python entry_loop.py 1000000

Replace the network, the loss and the opponent with your method. Keep the three
calls of entry.save_model, which give your models the right names in the right
folder, and compiler_options=NO_EARLY_LAUNCH where you compile. The method here is
a plain policy gradient against two scripted teams. It shows the wiring and is no
strong baseline.
"""

from __future__ import annotations

import os
import sys
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as jnp
import optax  # pyright: ignore[reportMissingTypeStubs]
from jax import Array

import marl_battlegrounds as marl_bgs
from marl_battlegrounds import entry
from marl_battlegrounds.baselines.inputs import ACTOR_FEATURE_SIZE, encode_actor_inputs
from marl_battlegrounds.policies.input import ActorInput, build_team_actor_input
from marl_battlegrounds.types import ActionMask, ActorAction

# An open XLA bug can change the results of compiled loops on RTX 50 cards. These
# compiler options turn its cause off (see "Your Own Compiled Loop" in Your Method).
NO_EARLY_LAUNCH = {"xla_gpu_enable_pdl": False, "xla_gpu_enable_pdl_launch": False}

type Weights = dict[str, Array]
type Tree = Any


def log_probabilities(
    weights: Weights, actor: ActorInput, mask: ActionMask
) -> tuple[Array, Array]:
    """Return one agent's log-probabilities of its 9 moves and 22 combat choices."""
    x = jnp.tanh(encode_actor_inputs(actor) * 0.01 @ weights["in"])
    scores = x @ weights["out"]
    combat = mask.select_target_use_ultimate_joint_mask.reshape(22)
    return (
        jax.nn.log_softmax(jnp.where(mask.move_mask, scores[:9], -1e9)),
        jax.nn.log_softmax(jnp.where(combat, scores[9:], -1e9)),
    )


def act(
    weights: Weights, memory: Tree, actor: ActorInput, mask: ActionMask, key: Array
) -> tuple[ActorAction, Tree]:
    """Choose one agent's action from what this agent may see."""
    moves, combats = log_probabilities(weights, actor, mask)
    move_key, combat_key = jax.random.split(key)
    move = jax.random.categorical(move_key, moves).astype(jnp.int32)
    combat = jax.random.categorical(combat_key, combats).astype(jnp.int32)
    return ActorAction(move, combat // 2, combat % 2), memory


def policy(weights: Weights) -> marl_bgs.Policy:
    """Wrap the current weights as the model that plays."""
    return marl_bgs.Policy("My Loop", act, variables=weights)


def train(
    seed: int, *, total_steps: int, num_envs: int = 512, length: int = 32
) -> None:
    """Train one run and save the models that an entry sends.

    total_steps counts the game steps of all parallel games, and the run never goes
    over it. One update plays length steps in each of num_envs games.
    """
    env = marl_bgs.make("tdm", map_id=0, num_envs=num_envs, metrics="none")
    key, in_key, out_key, reset_key, memory_key = jax.random.split(
        jax.random.key(seed), 5
    )
    weights = {
        "in": jax.random.normal(in_key, (ACTOR_FEATURE_SIZE, 64)) / 64,
        "out": jax.random.normal(out_key, (64, 31)) * 0.01,
    }
    optimizer = optax.adam(3e-4)
    learning = optimizer.init(weights)
    team = marl_bgs.shared_policy(policy(weights))
    bots = marl_bgs.pool({"random": 0.5, "tdm-alpha-v2": 0.5})
    observations, state = env.reset(reset_key)
    memory = marl_bgs.init_systems(team, bots, observations, state, memory_key)

    team_view = partial(build_team_actor_input, team=0)

    def first_five(leaf: Array) -> Array:
        """Keep the rows of Team A's five agents."""
        return leaf[:, :5]

    def step(carry: Tree, key: Array) -> tuple[Tree, Tree]:
        """Play one step in every game, then restart the finished games."""
        weights, observations, state, memory = carry
        # What the five learning agents, Team A, may see and do.
        actors = jax.vmap(team_view)(observations)
        masks = jax.tree.map(first_five, state.action_mask)
        act_key, step_key, reset_key = jax.random.split(key, 3)
        actions, memory, _ = marl_bgs.apply_systems(
            team, bots, memory, observations, state, act_key, variables_a=weights
        )
        result = env.step(step_key, state, actions)
        data = marl_bgs.system_step_data(state, actions, result)
        row = (actors, masks, data.actions, data.rewards)
        observations, state = env.reset_done(reset_key, result[1])
        return (weights, observations, state, memory), (
            (*row, data.active_mask),
            result[3].done,
        )

    def loss(weights: Weights, rows: Tree, returns: Array) -> Array:
        """Raise the probability of actions that better returns followed."""
        actors, masks, actions, _, active = rows
        each = jax.vmap(
            jax.vmap(jax.vmap(log_probabilities, (None, 0, 0)), (None, 0, 0)),
            (None, 0, 0),
        )
        moves, combats = each(weights, actors, masks)
        combat = actions.select_target * 2 + actions.use_ultimate
        taken = (
            jnp.take_along_axis(moves, actions.move[..., None], -1)[..., 0]
            + jnp.take_along_axis(combats, combat[..., None], -1)[..., 0]
        )
        better = (returns - returns.mean()) / (returns.std() + 1e-8)
        return -jnp.sum(taken * better * active) / jnp.maximum(active.sum(), 1)

    @partial(jax.jit, compiler_options=NO_EARLY_LAUNCH)
    def update(
        weights: Weights, learning: Tree, game: Tree, key: Array
    ) -> tuple[Tree, Tree, Tree, Array]:
        """Play one rollout and take one Adam step."""
        game, (rows, done) = jax.lax.scan(
            step, (weights, *game), jax.random.split(key, length)
        )

        def discount(later: Array, now: tuple[Array, Array]) -> tuple[Array, Array]:
            """Add a step's reward to the discounted later ones of its game."""
            total = now[0] + 0.99 * later * ~now[1][:, None]
            return total, total

        _, returns = jax.lax.scan(
            discount, jnp.zeros((num_envs, 5)), (rows[3], done), reverse=True
        )
        _, gradient = jax.value_and_grad(loss)(weights, rows, returns)
        change, learning = optimizer.update(gradient, learning)
        updated: Tree = optax.apply_updates(weights, change)
        return updated, learning, game[1:], rows[3].mean()

    steps = 0
    entry.save_model(policy(weights), steps)
    game = (observations, state, memory)
    while steps + num_envs * length <= total_steps:
        key, update_key = jax.random.split(key)
        weights, learning, game, reward = cast(
            "tuple[Weights, Tree, Tree, Array]",
            update(weights, learning, game, update_key),
        )
        steps += num_envs * length
        entry.save_model(policy(weights), steps)
        if steps % (100 * num_envs * length) == 0:
            print(f"{steps:,} game steps, mean reward {float(reward):.4f}", flush=True)
    entry.save_model(policy(weights), steps, chosen=True)


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 250_000_000
    train(int(os.environ["ENTRY_SEED"]), total_steps=steps)
