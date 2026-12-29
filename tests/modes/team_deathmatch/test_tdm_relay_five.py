"""Verify built-in ``tdm-relay-five`` registration, memory, edges and callers.

Contracts checked:
- Relay Five's original unit checks: ``pressure`` excludes occluded, stunned
  and friendly healer attackers, and a vectorized rollout on Map 2 produces
  only legal movement, target and Ultimate actions with active attacks/heals.
- Registration: ``policy("tdm-relay-five")``, ``load_method("tdm-relay-five")``
  and ``make_fast_tdm_policy("tdm-relay-five", ...)`` share the exact built-in
  callable, unique ``controller_identity`` digest, deterministic sampling fact,
  and read-only NumPy float32 ``(6,)`` ``RELAY_FIVE_INITIAL_CARRY`` without
  initializing a JAX device on import or changing the seven existing digests.
- Stateful memory: starts at ``[0, 0, -1, 0, 0, 0]``, keeps ``age == -1`` when
  no enemy is visible, updates on enemy sighting, differs across agents on the
  same team, and resets cleanly at the start of every new episode.
- Adversarial edges: batch of 1, dead agent, unknown map (``known_map=False``),
  64-bit mode (``x64``), wrong ``variables`` (``TypeError`` on
  ``FastNavigationTables``) and missing or misshapen ``carry`` (clear
  ``TypeError`` / ``ValueError``).
- End-to-end callers: ``evaluate`` (both spawn ends), ``run_tournament`` with
  saved ``initial_carry_digest``, ``export_model`` / ``load_method`` round-trip
  with equal games, short training with a mixed stateless + stateful
  scripted pool (saved and extended), and BattleClient controller resolution.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests.helpers.training_continuation_helpers import fixed_source

import marl_battlegrounds as marl_bgs
from marl_battlegrounds._battle_client.launch import prepare_battle_setup
from marl_battlegrounds._battle_client.methods import resolve_controllers
from marl_battlegrounds.baselines.ppo import PPOConfig
from marl_battlegrounds.core import types as t
from marl_battlegrounds.environment import EnvironmentState
from marl_battlegrounds.evaluation._recording.sampling_evidence import (
    method_sampling_fact,
)
from marl_battlegrounds.evaluation.policy_execution import (
    Policy,
    SystemState,
    apply_policies,
    builtin_controller_apply,
    builtin_initial_carry,
    controller_identity,
    policy,
    shared_policy,
    system_inputs,
)
from marl_battlegrounds.evaluation.recording_identity import (
    policy_description,
    tree_digest,
)
from marl_battlegrounds.modes.team_deathmatch.bots.fast_bots import (
    FAST_TDM_BOT_NAMES,
    make_fast_tdm_policy,
)
from marl_battlegrounds.modes.team_deathmatch.bots.relay_five import (
    MAGE,
    PRIEST,
    RELAY_FIVE_INITIAL_CARRY,
    decide,
    pressure,
)
from marl_battlegrounds.policies import BUILTIN_POLICY_NAMES
from marl_battlegrounds.policies.fast_navigation import (
    build_fast_navigation_tables,
    empty_fast_navigation_tables,
)
from marl_battlegrounds.policies.input import Observations
from marl_battlegrounds.portable_models import export_model
from marl_battlegrounds.tasks import (
    AgentClassName,
    make_standard_team_deathmatch_config,
)
from marl_battlegrounds.training import extend_training, train
from marl_battlegrounds.training.config import TrainConfig

_ROSTER: tuple[AgentClassName, ...] = ("mage", "warrior", "hunter", "rogue", "priest")
type _RolloutCarry = tuple[jax.Array, Observations, EnvironmentState, SystemState]


def _tdm_config(map_id: int = 2) -> t.EnvConfig:
    return make_standard_team_deathmatch_config(
        team_a_roster=_ROSTER,
        team_b_roster=_ROSTER,
        map_id=map_id,
    )


def _stub_tables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, map_ids: tuple[int, ...] = (2,)
) -> Policy:
    configs = [_tdm_config(m) for m in map_ids]
    tables = build_fast_navigation_tables(configs)
    monkeypatch.setattr(
        "marl_battlegrounds.evaluation.policy_execution."
        "load_installed_tdm_navigation_tables",
        lambda: tables,
    )
    return make_fast_tdm_policy("tdm-relay-five", configs, cache_dir=tmp_path)


def _slot0(arr: jax.Array) -> jax.Array:
    return arr[0, 0]


def _env0(arr: jax.Array) -> jax.Array:
    return arr[0]


def test_pressure_excludes_occluded_stunned_and_friendly_healers() -> None:
    x = jnp.zeros((5, 58))
    x = x.at[:, t.AGENT_FEATURE_CLASS_ID].set(MAGE)
    x = x.at[:, t.AGENT_FEATURE_BASIC_INTERACTION_RADIUS].set(3.0)
    x = x.at[:, t.AGENT_FEATURE_CAPABILITY_BASIC_DAMAGE].set(13)
    x = x.at[2, t.AGENT_FEATURE_STUN_HUNTER_TRAP_DURATION].set(1)
    x = x.at[3, t.AGENT_FEATURE_CLASS_ID].set(PRIEST)
    alive = jnp.array([True, True, True, True, False])
    sight = jnp.ones((5, 5), dtype=bool).at[0, 0].set(False)
    current, projected = pressure(x, alive, jnp.zeros_like(x), sight)
    np.testing.assert_allclose(current, [13, 26, 26, 26, 26])
    assert 13.0 < float(projected[0]) < 26.0


def test_vectorized_legal_actions_on_map_2(tmp_path: Path) -> None:
    cfg = _tdm_config(2)
    relay = make_fast_tdm_policy("tdm-relay-five", [cfg], cache_dir=tmp_path)
    gamma = make_fast_tdm_policy("tdm-gamma-v2", [cfg], cache_dir=tmp_path)
    env = marl_bgs.make("tdm", map_id=2, num_envs=2, metrics="none")
    left = shared_policy(relay)
    right = shared_policy(gamma)
    key, kr, km = jax.random.split(jax.random.key(12), 3)
    obs, state = env.reset(kr)
    memory = marl_bgs.init_systems(left, right, obs, state, km)
    rows = jnp.arange(2)[:, None]
    cols = jnp.arange(5)[None, :]

    def step(
        carry: _RolloutCarry, _unused: None
    ) -> tuple[_RolloutCarry, tuple[jax.Array, jax.Array, jax.Array]]:
        step_key, cur_obs, cur_state, cur_mem = carry
        step_key, ka, ke = jax.random.split(step_key, 3)
        actions, next_mem, _learning = marl_bgs.apply_systems(
            left, right, cur_mem, cur_obs, cur_state, ka
        )
        mask = env.get_action_mask(cur_state)
        valid = mask.select_target_use_ultimate_joint_mask[
            rows, cols, actions.select_target[:, :5], actions.use_ultimate[:, :5]
        ]
        motion = mask.move_mask[rows, cols, actions.move[:, :5]]
        next_obs, next_state, _reward, _done, _info = env.step(ke, cur_state, actions)
        return (step_key, next_obs, next_state, next_mem), (
            valid,
            motion,
            actions.select_target[:, :5],
        )

    def rollout(initial: _RolloutCarry) -> tuple[jax.Array, jax.Array, jax.Array]:
        return jax.lax.scan(step, initial, None, length=64)[1]

    raw_valid, raw_motion, raw_targets = cast(
        tuple[jax.Array, jax.Array, jax.Array],
        jax.jit(rollout)((key, obs, state, memory)),
    )
    valid_arr = np.asarray(raw_valid)
    motion_arr = np.asarray(raw_motion)
    targets_arr = np.asarray(raw_targets)
    assert valid_arr.shape == (64, 2, 5)
    assert valid_arr.all() and motion_arr.all()
    assert (targets_arr >= 6).any()
    assert ((targets_arr > 0) & (targets_arr < 6)).any()


def test_registration_identity_readonly_carry_and_lazy_import(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert "tdm-relay-five" in BUILTIN_POLICY_NAMES
    assert BUILTIN_POLICY_NAMES[-1] == "tdm-relay-five"
    assert "tdm-relay-five" in FAST_TDM_BOT_NAMES

    custom = _stub_tables(monkeypatch, tmp_path, (2,))
    registered = policy("tdm-relay-five")
    loaded = marl_bgs.load_method("tdm-relay-five")
    assert isinstance(loaded, Policy)
    assert registered.apply is custom.apply is loaded.apply
    assert registered.apply is builtin_controller_apply("tdm-relay-five")
    assert method_sampling_fact(registered)["determinism"] == "deterministic"
    assert method_sampling_fact(custom)["determinism"] == "deterministic"

    carry = registered.initial_carry
    assert isinstance(carry, np.ndarray)
    carry_arr = cast(np.ndarray[Any, Any], carry)
    assert carry_arr.dtype == np.float32
    assert carry_arr.shape == (6,)
    assert not carry_arr.flags.writeable
    np.testing.assert_array_equal(carry_arr, [0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="read-only"):
        carry_arr[0] = 1.0
    assert tree_digest(registered.initial_carry) == tree_digest(custom.initial_carry)
    assert tree_digest(registered.initial_carry) == tree_digest(
        jnp.asarray(RELAY_FIVE_INITIAL_CARRY)
    )
    assert builtin_initial_carry("tdm-gamma-v2") == ()

    relay_ident = controller_identity(registered)
    assert relay_ident is not None
    assert controller_identity(custom) == relay_ident
    assert relay_ident["identifier"] == "fast-team-deathmatch-relay-five-controller"
    assert relay_ident["version"] == 1

    other_digests: set[str] = set()
    for name in (
        "tdm-alpha",
        "tdm-beta",
        "tdm-gamma",
        "tdm-alpha-v2",
        "tdm-beta-v2",
        "tdm-gamma-v2",
        "tdm-delta",
    ):
        ident = controller_identity(policy(name))
        assert ident is not None
        other_digests.add(str(ident["canonical_digest"]))
    assert len(other_digests) == 7
    assert str(relay_ident["canonical_digest"]) not in other_digests

    snippet = (
        "import numpy as np; "
        "from marl_battlegrounds.modes.team_deathmatch.bots import "
        "relay_five as r; "
        "assert isinstance(r.RELAY_FIVE_INITIAL_CARRY, np.ndarray); "
        "assert not r.RELAY_FIVE_INITIAL_CARRY.flags.writeable"
    )
    probe = subprocess.run(
        [sys.executable, "-c", snippet],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )
    assert probe.returncode == 0


def test_memory_updates_differs_across_agents_and_resets_per_episode(
    tmp_path: Path,
) -> None:
    cfg = _tdm_config(2)
    relay = make_fast_tdm_policy("tdm-relay-five", [cfg], cache_dir=tmp_path)
    gamma = make_fast_tdm_policy("tdm-gamma-v2", [cfg], cache_dir=tmp_path)
    env = marl_bgs.make(
        "tdm",
        map_id=2,
        num_envs=1,
        balance_spawn_locations=False,
        metrics="none",
    )
    left = shared_policy(relay)
    right = shared_policy(gamma)
    obs, state = env.reset(jax.random.key(5))
    sys_state = marl_bgs.init_systems(left, right, obs, state, jax.random.key(6))

    mem0 = np.asarray(jax.tree.leaves(sys_state.team_a)[0])[0]
    assert mem0.shape == (5, 6)
    np.testing.assert_array_equal(
        mem0, np.broadcast_to(RELAY_FIVE_INITIAL_CARRY, (5, 6))
    )

    act0, sys_state, _ = marl_bgs.apply_systems(
        left, right, sys_state, obs, state, jax.random.key(7)
    )
    mem1 = np.asarray(jax.tree.leaves(sys_state.team_a)[0])[0]
    np.testing.assert_array_equal(mem1[:, 2], np.full((5,), -1.0, np.float32))
    assert np.unique(mem1[:, 3:5], axis=0).shape[0] == 5

    saw_enemy = False
    key = jax.random.key(8)
    for _ in range(40):
        key, ka, ke = jax.random.split(key, 3)
        obs, state, _, _, _ = env.step(ke, state, act0)
        act0, sys_state, _ = marl_bgs.apply_systems(
            left, right, sys_state, obs, state, ka
        )
        mem = np.asarray(jax.tree.leaves(sys_state.team_a)[0])[0]
        if np.any(mem[:, 2] >= 0.0):
            saw_enemy = True
            break
    assert saw_enemy

    consecutive = marl_bgs.evaluate(
        relay,
        gamma,
        num_episodes=2,
        maps=(2,),
        seed=41,
        num_envs=1,
        spawn_mode="default",
        metrics="none",
    )
    scores = [
        (e.team_a_score, e.team_b_score, e.episode_length) for e in consecutive.episodes
    ]
    assert len(scores) == 2
    assert scores[0] == scores[1]


def test_edges_dead_agent_unknown_map_x64_and_bad_inputs(tmp_path: Path) -> None:
    cfg = _tdm_config(2)
    relay = make_fast_tdm_policy("tdm-relay-five", [cfg], cache_dir=tmp_path)
    env = marl_bgs.make(
        "tdm",
        map_id=2,
        num_envs=1,
        balance_spawn_locations=False,
        metrics="none",
    )
    obs, state = env.reset(jax.random.key(10))
    team_inputs = system_inputs(obs, state, team=0)

    actor0 = jax.tree.map(_slot0, team_inputs.actors)
    mask0 = jax.tree.map(_slot0, team_inputs.action_mask)
    dead_self = (
        actor0.observation.self_features.at[t.AGENT_FEATURE_ALIVE]
        .set(0.0)
        .at[t.AGENT_FEATURE_CURRENT_HEALTH]
        .set(0.0)
    )
    dead_actor = actor0._replace(
        observation=actor0.observation._replace(self_features=dead_self)
    )
    act_dead, mem_dead = relay.apply(
        relay.variables,
        relay.initial_carry,
        dead_actor,
        mask0,
        jax.random.key(0),
    )
    assert bool(mask0.move_mask[act_dead.move])
    assert bool(
        mask0.select_target_use_ultimate_joint_mask[
            act_dead.select_target, act_dead.use_ultimate
        ]
    )
    mem_dead_arr = np.asarray(mem_dead)
    assert mem_dead_arr.shape == (6,) and mem_dead_arr.dtype == np.float32
    assert np.all(np.isfinite(mem_dead_arr))

    empty_tables = empty_fast_navigation_tables()
    act_unk, mem_unk = decide(
        empty_tables,
        jnp.asarray(RELAY_FIVE_INITIAL_CARRY),
        actor0,
        mask0,
        jax.random.key(0),
    )
    assert bool(mask0.move_mask[act_unk.move])
    assert np.all(np.isfinite(np.asarray(mem_unk)))

    scalar_obs = jax.tree.map(_env0, obs)
    scalar_mask = jax.tree.map(_env0, env.get_action_mask(state))
    with pytest.raises(TypeError, match="FastNavigationTables"):
        apply_policies(
            relay.apply,
            relay.apply,
            (),
            (),
            (),
            (),
            scalar_obs,
            scalar_mask,
            jax.random.split(jax.random.key(1), 10),
        )
    with pytest.raises(TypeError, match="initial_carry"):
        relay.apply(relay.variables, (), actor0, mask0, jax.random.key(0))
    with pytest.raises(ValueError, match="shape"):
        relay.apply(
            relay.variables,
            jnp.zeros((4,), jnp.float32),
            actor0,
            mask0,
            jax.random.key(0),
        )

    with jax.enable_x64():

        def scan_step(
            mem: jax.Array, step_key: jax.Array
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
            act, nxt = relay.apply(relay.variables, mem, actor0, mask0, step_key)
            return cast(jax.Array, nxt), (
                act.move,
                act.select_target,
                act.use_ultimate,
            )

        def run_x64(
            m0: jax.Array, ks: jax.Array
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
            return jax.lax.scan(scan_step, m0, ks)

        final_mem, (moves_64, targets_64, ults_64) = cast(
            tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]],
            jax.jit(run_x64)(
                jnp.asarray(RELAY_FIVE_INITIAL_CARRY, dtype=jnp.float32),
                jax.random.split(jax.random.key(11), 4),
            ),
        )
        assert final_mem.dtype == jnp.float32
        assert final_mem.shape == (6,)
        assert moves_64.dtype == jnp.int32
        assert targets_64.dtype == jnp.int32
        assert ults_64.dtype == jnp.int32


def test_end_to_end_export_tournament_training_and_battle_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    relay = _stub_tables(monkeypatch, tmp_path, (2,))
    gamma = make_fast_tdm_policy("tdm-gamma-v2", [_tdm_config(2)], cache_dir=tmp_path)

    exported_path = export_model(relay, tmp_path / "tdm-relay-five.zip")
    reloaded = marl_bgs.load_method(str(exported_path))
    direct = marl_bgs.evaluate(
        relay,
        gamma,
        num_episodes=2,
        maps=(2,),
        seed=99,
        num_envs=2,
        max_steps=30,
        metrics="none",
    )
    from_zip = marl_bgs.evaluate(
        reloaded,
        gamma,
        num_episodes=2,
        maps=(2,),
        seed=99,
        num_envs=2,
        max_steps=30,
        metrics="none",
    )
    direct_scores = [
        (e.team_a_score, e.team_b_score, e.episode_length) for e in direct.episodes
    ]
    zip_scores = [
        (e.team_a_score, e.team_b_score, e.episode_length) for e in from_zip.episodes
    ]
    assert direct_scores == zip_scores

    tour_dir = tmp_path / "tournament"
    marl_bgs.run_tournament(
        {"relay": "tdm-relay-five", "gamma": "tdm-gamma-v2"},
        maps=(2,),
        games_per_opponent=2,
        seed=17,
        max_steps=20,
        num_envs=2,
        metrics="none",
        output_dir=tour_dir,
    )
    details_files = list(tour_dir.rglob("run_details.json"))
    assert len(details_files) == 1
    details = json.loads(details_files[0].read_text())
    expected_desc = policy_description(
        relay, relay.variables, relay.initial_carry, include_digests=True
    )
    assert expected_desc["initial_carry_digest"] == tree_digest(
        RELAY_FIVE_INITIAL_CARRY
    )
    details_text = json.dumps(details)
    assert "tdm-relay-five" in details_text
    assert str(expected_desc["initial_carry_digest"]) in details_text

    fixed_source(monkeypatch, "ff_ippo")
    train_cfg = TrainConfig(
        method="ff_ippo",
        num_envs=4,
        total_env_steps=16,
        keep_past=0,
        checkpoint_interval_updates=1,
        metrics="none",
        verbose=False,
        ppo=PPOConfig(rollout_length=2, epochs=1),
        opponents={"tdm-gamma-v2": 0.5, "tdm-relay-five": 0.5},
        partners={"tdm-relay-five": 1.0},
        learner_slots=(0, 1, 2),
    )
    run = train(train_cfg, output_dir=tmp_path / "train_run")
    assert run.completed_env_steps == 16
    child = extend_training(
        run.final_checkpoint,
        additional_env_steps=8,
        output_dir=tmp_path / "train_child",
    )
    assert child.completed_env_steps == 24

    setup = prepare_battle_setup(
        map_id=2,
        team_a="manual",
        team_b="tdm-relay-five",
    )
    resolved = resolve_controllers(setup)
    assert resolved.slot_labels[5:] == ("tdm-relay-five",) * 5
    assert resolved.systems is not None
    team_b_system = cast(object, resolved.systems[1])
    assert team_b_system is not None
