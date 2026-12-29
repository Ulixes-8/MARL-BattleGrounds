"""Check model files that decide for a whole team: export, refusals and play.

A tiny untrained System on CPU stands for a researcher's own method. Its agents
share a message within the same step, and its starting memory is random.
Contracts checked here:
- the file plays the same actions as the System it was made from, through
  apply_systems, with memory in any layout, a random key in memory, bfloat16
  weights, a plain Python number among the weights, and a team of two methods;
- the loaded System works under jit and under one level of vmap, also with
  batched weights; games that are not valid keep their memory;
- a System is refused, with the reason, when it runs on the host, opens a
  resource, lets one game change another one, keeps memory across games, calls
  back to Python, or changes its memory's shape;
- saved HAPPO, TarMAC, class-shared and greedy actors export as whole teams, play
  like their folders, say how they choose actions, and cannot start training;
- a greedy shared_policy or independent_policies plays the same from its file; a
  sampling one draws other numbers;
- exporting twice gives identical bytes; a file with another decision unit or an
  unknown version is refused, and so is a record that does not fit its program.
"""

# pyright: reportPrivateUsage=false
import contextlib
import dataclasses
import functools
import hashlib
import json
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests.helpers.team_rollouts import played_actions

import marl_battlegrounds as marl_bgs
from marl_battlegrounds import portable_models
from marl_battlegrounds.core.types import ActionMask
from marl_battlegrounds.environment import Environment
from marl_battlegrounds.evaluation import policy_execution
from marl_battlegrounds.evaluation._recording.sampling_evidence import (
    method_sampling_fact,
)
from marl_battlegrounds.evaluation.policy_execution import (
    PolicyTree,
    System,
    SystemInput,
    SystemOutput,
    system_inputs,
)
from marl_battlegrounds.policies.actor import ActorAction
from marl_battlegrounds.policies.input import ActorInput

Step = Callable[[PolicyTree, PolicyTree, SystemInput, jax.Array], SystemOutput]


def _think(variables: PolicyTree, memory: jax.Array, inputs: SystemInput) -> jax.Array:
    view = inputs.actors.observation.self_features[..., :4] * 0.01
    own = jnp.tanh(view @ variables["in"].astype(jnp.float32) + memory)
    return own + variables["share"] * own.mean(axis=1, keepdims=True)


def _act(
    variables: PolicyTree, hidden: jax.Array, inputs: SystemInput, keys: jax.Array
) -> ActorAction:
    logits = hidden @ variables["out"].astype(jnp.float32)
    legal = jnp.where(inputs.action_mask.move_mask, logits, -jnp.inf)
    move = jax.vmap(jax.random.categorical)(keys, legal).astype(jnp.int32)
    return ActorAction(move, jnp.zeros_like(move), jnp.zeros_like(move))


def _step(
    variables: PolicyTree, memory: jax.Array, inputs: SystemInput, keys: jax.Array
) -> SystemOutput:
    hidden = _think(variables, memory, inputs)
    kept = jnp.where(inputs.valid[:, None, None], hidden, memory)
    return SystemOutput(_act(variables, hidden, inputs, keys), kept)


def _random_start(
    variables: PolicyTree, inputs: SystemInput, keys: jax.Array
) -> jax.Array:
    del variables, inputs

    def one(key: jax.Array) -> jax.Array:
        return jax.random.normal(key, (5, 4))

    return jax.vmap(one)(keys)


def _weights(dtype: object = jnp.float32) -> PolicyTree:
    first, second = jax.random.split(jax.random.key(0))
    return {
        "in": jax.random.normal(first, (4, 4)).astype(cast(Any, dtype)),
        "out": jax.random.normal(second, (4, 9)).astype(cast(Any, dtype)),
        "share": 0.5,  # a plain Python number
    }


def _system(
    apply: object = _step, init: object = _random_start, **options: object
) -> System:
    hooks = cast(Any, {"apply": apply, "init": init, **options})
    return System("tiny team", variables=_weights(), **hooks)


def _weights_with_a_key() -> PolicyTree:
    return {**cast(dict[str, Any], _weights()), "key": jax.random.key(3)}


def _slots_first() -> System:
    def apply(
        variables: PolicyTree, memory: jax.Array, inputs: SystemInput, keys: jax.Array
    ) -> SystemOutput:
        output = _step(variables, memory.swapaxes(0, 1), inputs, keys)
        after = cast(jax.Array, output.next_memory).swapaxes(0, 1)
        return dataclasses.replace(output, next_memory=after)

    def init(variables: PolicyTree, inputs: SystemInput, keys: jax.Array) -> jax.Array:
        return _random_start(variables, inputs, keys).swapaxes(0, 1)

    def reset(old: jax.Array, fresh: jax.Array, mask: jax.Array) -> jax.Array:
        return jnp.where(mask[None, :, None], fresh, old)

    return _system(apply, init, reset_memory=reset)


def _own_key() -> System:
    def apply(
        variables: PolicyTree, memory: PolicyTree, inputs: SystemInput, keys: jax.Array
    ) -> SystemOutput:
        del keys
        hidden, own = memory
        output = _step(variables, hidden, inputs, own)
        later = jax.vmap(jax.random.fold_in, in_axes=(0, None))(own, 1)
        return dataclasses.replace(
            output,
            next_memory=(output.next_memory, jnp.where(inputs.valid, later, own)),
        )

    def init(variables: PolicyTree, inputs: SystemInput, keys: jax.Array) -> PolicyTree:
        return _random_start(variables, inputs, keys), keys

    return _system(apply, init)


@pytest.fixture(scope="module")
def env() -> Environment:
    return marl_bgs.make("tdm", map_id=0, num_envs=2, metrics="none")


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("teams")
    return portable_models.export_model(_system(), folder / "team.zip")


def _inputs(env: Environment) -> tuple[SystemInput, jax.Array]:
    observations, state = env.reset(jax.random.key(4))
    keys = jax.random.split(jax.random.key(5), 2)
    return system_inputs(observations, state, team=0), keys


def _same(first: PolicyTree, second: PolicyTree) -> bool:
    # Actions exactly; memory up to the rounding that another batch shape brings.
    return all(
        np.allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-6)
        for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True)
    )


@pytest.mark.parametrize(
    "make",
    [
        _system,
        _slots_first,
        _own_key,
        lambda: System("half", _step, _weights(jnp.bfloat16), init=_random_start),
        lambda: marl_bgs.team(_system(), "tdm-alpha", slots=[[0, 1, 2], [3, 4]]),
    ],
    ids=["messages", "slots first", "own key", "bfloat16", "team of two"],
)
def test_the_file_plays_like_its_system(
    make: Callable[[], System], env: Environment, tmp_path: Path
) -> None:
    system = make()
    path = portable_models.export_model(system, tmp_path / "team.zip")
    loaded = portable_models.load_portable_model(path)
    assert np.array_equal(played_actions(env, loaded), played_actions(env, system))


def _agent(greedy: bool) -> marl_bgs.Policy:
    def act(
        variables: PolicyTree,
        carry: jax.Array,
        actor: ActorInput,
        mask: ActionMask,
        key: jax.Array,
    ) -> tuple[ActorAction, jax.Array]:
        view = actor.observation.self_features[:4] * 0.01
        logits = jnp.where(mask.move_mask, view @ variables["out"], -jnp.inf)
        move = logits.argmax() if greedy else jax.random.categorical(key, logits)
        zero = jnp.int32(0)
        return ActorAction(move.astype(jnp.int32), zero, zero), carry

    return marl_bgs.Policy("agent", act, variables=_weights())


@pytest.mark.parametrize("greedy", [True, False])
@pytest.mark.parametrize("make", ["shared_policy", "independent_policies"])
def test_a_sampling_team_draws_other_numbers_from_its_file(
    make: str, greedy: bool, env: Environment, tmp_path: Path
) -> None:
    policy = _agent(greedy)
    live = (
        marl_bgs.shared_policy(policy)
        if make == "shared_policy"
        else marl_bgs.independent_policies([policy] * 5)
    )
    path = portable_models.export_model(live, tmp_path / "team.zip")
    alpha = marl_bgs.shared_policy(marl_bgs.policy("tdm-alpha"))
    observations, state = env.reset(jax.random.key(1))

    def moves(system: System) -> np.ndarray:
        memory = marl_bgs.init_systems(
            system, alpha, observations, state, jax.random.key(2)
        )
        played: list[np.ndarray] = []
        for tick in range(8):  # as evaluate plays: one key for each of ten agents
            keys = jax.random.split(jax.random.key(tick), 20).reshape(2, 10)
            actions, memory, _ = policy_execution._apply_system_pair(
                policy_execution._execution(system),
                policy_execution._execution(alpha),
                system.variables,
                alpha.variables,
                memory,
                observations,
                state,
                keys[:, 0],
                actor_keys=keys,
            )
            played.append(np.asarray(actions.move)[:, :5])
        return np.stack(played)

    same = np.array_equal(moves(portable_models.load_portable_model(path)), moves(live))
    assert same == greedy


def test_the_loaded_file_works_under_jit_vmap_and_in_a_split_team(
    saved: Path, env: Environment
) -> None:
    loaded = portable_models.load_portable_model(saved)
    inputs, keys = _inputs(env)
    assert loaded.init is not None
    memory = loaded.init(loaded.variables, inputs, keys)
    (start,) = cast(tuple[jax.Array], memory)
    assert _same(start[:, 0], _random_start((), inputs, keys))
    eager = loaded.apply(loaded.variables, memory, inputs, keys)
    assert _same(jax.jit(loaded.apply)(loaded.variables, memory, inputs, keys), eager)

    def twice(leaf: jax.Array) -> jax.Array:
        return jnp.stack([leaf, leaf])

    for axis, weights in ((None, loaded.variables), (0, None)):
        if weights is None:
            weights = jax.tree.map(twice, loaded.variables)
        mapped = jax.vmap(loaded.apply, in_axes=(axis, 0, 0, 0))(
            weights, *jax.tree.map(twice, (memory, inputs, keys))
        )

        def last(leaf: jax.Array) -> jax.Array:
            return leaf[1]

        assert _same(jax.tree.map(last, mapped), eager)

    idle = inputs._replace(valid=jnp.array([True, False]))
    after = loaded.apply(loaded.variables, memory, idle, keys).next_memory
    (old,), (new,) = memory, after
    assert np.array_equal(new[1], old[1]) and not np.array_equal(new[0], old[0])
    split = marl_bgs.team(loaded, "tdm-alpha", slots=[[0, 1, 2], [3, 4]])
    live = marl_bgs.team(_system(), "tdm-alpha", slots=[[0, 1, 2], [3, 4]])
    assert np.array_equal(played_actions(env, split), played_actions(env, live))


def _mixes_all(
    variables: PolicyTree, memory: jax.Array, inputs: SystemInput, keys: jax.Array
) -> SystemOutput:
    return _step(variables, memory - memory.mean(axis=0), inputs, keys)


def _reads_the_game_before(
    variables: PolicyTree, memory: jax.Array, inputs: SystemInput, keys: jax.Array
) -> SystemOutput:
    before = jnp.concatenate([jnp.zeros_like(memory[:1]), memory[:-1]])
    return _step(variables, memory + before, inputs, keys)


def _one_key_for_all(
    variables: PolicyTree, memory: jax.Array, inputs: SystemInput, keys: jax.Array
) -> SystemOutput:
    same = jnp.broadcast_to(keys[0], keys.shape)
    return _step(variables, memory, inputs, same)


def _clears_all_when_one_starts(
    variables: PolicyTree, memory: jax.Array, inputs: SystemInput, keys: jax.Array
) -> SystemOutput:
    kept = jnp.where(inputs.episode_start.any(), 0.0, memory)
    return _step(variables, kept, inputs, keys)


def _reads_the_share_of_starts(
    variables: PolicyTree, memory: jax.Array, inputs: SystemInput, keys: jax.Array
) -> SystemOutput:
    share = inputs.episode_start.astype(jnp.float32).mean()
    return _step(variables, memory + 0.1 * share, inputs, keys)


def _stands_still_from_the_sixth_game(
    variables: PolicyTree, memory: jax.Array, inputs: SystemInput, keys: jax.Array
) -> SystemOutput:
    output = _step(variables, memory, inputs, keys)
    late = jnp.arange(keys.shape[0])[:, None] >= 5
    move = jnp.where(late, 0, output.actions.move)
    return dataclasses.replace(output, actions=output.actions._replace(move=move))


def _stands_still_among_many_games(
    variables: PolicyTree, memory: jax.Array, inputs: SystemInput, keys: jax.Array
) -> SystemOutput:
    output = _step(variables, memory, inputs, keys)
    move = output.actions.move * (keys.shape[0] < 3)
    return dataclasses.replace(output, actions=output.actions._replace(move=move))


def _with_a_note(note: float, reset: object) -> System:
    """Keep a second number for each game that no action depends on."""

    def apply(
        variables: PolicyTree, memory: PolicyTree, inputs: SystemInput, keys: jax.Array
    ) -> SystemOutput:
        hidden, noted = memory
        output = _step(variables, hidden, inputs, keys)
        later = jnp.where(inputs.valid & ~jnp.isnan(noted), noted + 1, noted)
        return dataclasses.replace(output, next_memory=(output.next_memory, later))

    def init(variables: PolicyTree, inputs: SystemInput, keys: jax.Array) -> PolicyTree:
        start = _random_start(variables, inputs, keys)
        return start, jnp.full(inputs.valid.shape, note)

    return _system(apply, init, reset_memory=reset)


def _resets(note_mask: Callable[[jax.Array], jax.Array]) -> object:
    def reset(old: PolicyTree, fresh: PolicyTree, mask: jax.Array) -> PolicyTree:
        hidden = jnp.where(mask[:, None, None], fresh[0], old[0])
        return hidden, jnp.where(note_mask(mask), fresh[1], old[1])

    return reset


def _own(mask: jax.Array) -> jax.Array:
    return mask


def _any(mask: jax.Array) -> jax.Array:
    return jnp.broadcast_to(mask.any(), mask.shape)


def _prints(
    variables: PolicyTree, memory: jax.Array, inputs: SystemInput, keys: jax.Array
) -> SystemOutput:
    jax.debug.print("{total}", total=memory.sum())
    return _step(variables, memory, inputs, keys)


def _grows(
    variables: PolicyTree, memory: jax.Array, inputs: SystemInput, keys: jax.Array
) -> SystemOutput:
    output = _step(variables, memory[..., :4], inputs, keys)
    kept = cast(jax.Array, output.next_memory)
    return dataclasses.replace(
        output, next_memory=jnp.concatenate([kept, kept], axis=-1)
    )


def _open_nothing(ready: bool) -> contextlib.AbstractContextManager[None]:
    del ready
    return contextlib.nullcontext()


def _keeps(old: jax.Array, fresh: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.where(mask[:, None, None], fresh + 0.5 * old, old)


def _by_share(old: jax.Array, fresh: jax.Array, mask: jax.Array) -> jax.Array:
    share = mask.astype(jnp.float32).mean()
    return jnp.where(share == 0, old, jnp.where(share == 1, fresh, (old + fresh) / 2))


def _always_fresh(old: jax.Array, fresh: jax.Array, mask: jax.Array) -> jax.Array:
    del old, mask
    return fresh


def _all_when_any(old: jax.Array, fresh: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.where(mask.any(), fresh, old)


def _names_its_memory(name: str) -> System:
    def apply(
        variables: PolicyTree, memory: PolicyTree, inputs: SystemInput, keys: jax.Array
    ) -> SystemOutput:
        kept = cast(dict[str, jax.Array], memory)[name]
        output = _step(variables, kept, inputs, keys)
        return dataclasses.replace(output, next_memory={name: output.next_memory})

    def init(variables: PolicyTree, inputs: SystemInput, keys: jax.Array) -> PolicyTree:
        return {name: _random_start(variables, inputs, keys)}

    return _system(apply, init)


def test_one_program_with_renamed_memory_loads_twice(
    env: Environment, tmp_path: Path
) -> None:
    programs: set[str] = set()
    for name in ("hidden", "state"):
        system = _names_its_memory(name)
        path = portable_models.export_model(system, tmp_path / f"{name}.zip")
        parts = portable_models.read_portable_model(path).model["parts"]
        programs.add(parts["decide.jaxexport"])
        loaded = portable_models.load_portable_model(path)
        np.testing.assert_array_equal(
            played_actions(env, loaded), played_actions(env, system)
        )
    assert len(programs) == 1


def test_a_memory_that_holds_nan_can_be_saved(tmp_path: Path) -> None:
    sound = _with_a_note(float("nan"), _resets(_own))
    assert portable_models.export_model(sound, tmp_path / "team.zip").is_file()


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (lambda: _system(execution="host"), "runs on the host"),
        (
            lambda: _system(resource_scope=_open_nothing),
            "opens a resource",
        ),
        (lambda: _system(_mixes_all), "one parallel game changes"),
        (lambda: _system(_reads_the_game_before), "one parallel game changes"),
        (lambda: _system(_one_key_for_all), "one parallel game changes"),
        (lambda: _system(_clears_all_when_one_starts), "one parallel game changes"),
        (lambda: _system(_reads_the_share_of_starts), "one parallel game changes"),
        (lambda: _system(_stands_still_from_the_sixth_game), "a game played alone"),
        (lambda: _system(_stands_still_among_many_games), "a game played alone"),
        (lambda: _system(reset_memory=_keeps), "does not follow reset_mask"),
        (lambda: _system(reset_memory=_by_share), "one parallel game changes"),
        (lambda: _with_a_note(0.0, _resets(_any)), "does not follow reset_mask"),
        (
            lambda: dataclasses.replace(_system(), variables=_weights_with_a_key()),
            "store jax.random.key_data",
        ),
        (lambda: _system(reset_memory=_always_fresh), "one parallel game changes"),
        (lambda: _system(reset_memory=_all_when_any), "one parallel game changes"),
        (lambda: _system(_prints), "jax.debug.print"),
        (lambda: _system(_grows), "after a decision|memory"),
    ],
    ids=[
        "host",
        "resource",
        "mean",
        "before",
        "key",
        "clears",
        "share",
        "place",
        "count",
        "keeps",
        "by-share",
        "note",
        "weights-key",
        "always",
        "any",
        "callback",
        "grows",
    ],
)
def test_a_system_that_no_file_can_hold_is_refused(
    make: Callable[[], System], reason: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=reason) as refusal:
        portable_models.export_model(make(), tmp_path / "team.zip")
    assert "tiny team" in str(refusal.value) and "_DimExpr" not in str(refusal.value)
    assert not list(tmp_path.iterdir())


def test_a_system_with_64_bit_memory_is_refused(tmp_path: Path) -> None:
    with (
        jax.enable_x64(True),
        pytest.raises(ValueError, match="64, but games run in 32 bits"),
    ):
        portable_models.export_model(_system(), tmp_path / "team.zip")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("method", "sharing", "greedy", "determinism"),
    [
        ("happo", "class", False, "stochastic"),
        ("happo", "none", False, "stochastic"),
        ("tarmac", "all", False, "stochastic"),
        ("ff_ippo", "all", True, "deterministic"),
    ],
)
def test_saved_actors_that_need_a_whole_team_play_like_their_folder(
    method: str,
    sharing: str,
    greedy: bool,
    determinism: str,
    env: Environment,
    tmp_path: Path,
) -> None:
    from marl_battlegrounds.baselines.ppo import PPOConfig, initialize_ppo
    from marl_battlegrounds.training.checkpoints import export_system, load_system

    weights = initialize_ppo(
        jax.random.key(5),
        config=PPOConfig(parameter_sharing=cast(Any, sharing)),
        method=cast(Any, method),
    ).actor_params
    folder = export_system(
        weights,
        tmp_path / "actor",
        metadata={"run_id": "t", "seed": 5, "env_steps": 4, "checkpoint_id": "1" * 64},
        spawn_frame="left",
        method=method,
        parameter_sharing=sharing,
        greedy=greedy,
    )
    path = portable_models.export_model(folder, tmp_path / "actor.zip")
    model = portable_models.read_portable_model(path).model
    assert (model["format_version"], model["method"]) == (2, method)
    assert model["training_step"] == 4
    loaded = portable_models.load_portable_model(path)
    assert np.array_equal(
        played_actions(env, loaded), played_actions(env, load_system(folder))
    )
    assert method_sampling_fact(loaded)["determinism"] == determinism
    with pytest.raises(ValueError, match="cannot start training"):
        portable_models.portable_actor_variables(path)
    # The same program without a record of its sampling is another method.
    bare = portable_models.export_model(load_system(folder), tmp_path / "bare.zip")
    unnamed = portable_models.load_portable_model(bare)
    assert method_sampling_fact(unnamed)["determinism"] == "unknown"
    assert method_sampling_fact(loaded)["determinism"] == determinism


def test_the_saves_of_one_run_export_their_program_once(
    env: Environment, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from marl_battlegrounds.baselines.ppo import PPOConfig, initialize_ppo
    from marl_battlegrounds.training.checkpoints import export_system, load_system

    exports: list[str] = []
    export = portable_models._team_programs

    def counted(
        system: System, variables: PolicyTree
    ) -> tuple[bytes, bytes, list[dict[str, Any]]]:
        exports.append(system.name)
        return export(system, variables)

    monkeypatch.setattr(portable_models, "_team_programs", counted)
    monkeypatch.setattr(portable_models, "_BUILTIN_TEAM_PROGRAMS", {})
    start = initialize_ppo(
        jax.random.key(5), config=PPOConfig(parameter_sharing="class"), method="happo"
    ).actor_params
    games: list[Any] = []
    for step, frame, greedy in (
        (4, "left", False),
        (8, "left", False),
        (8, "world", False),
        (8, "left", True),
    ):
        # A fresh network's choices are nearly even; these play their weights.
        weights = jax.tree.map(functools.partial(jnp.multiply, step), start)
        name = f"{step}-{frame}-{greedy}"
        folder = export_system(
            weights,
            tmp_path / name,
            metadata={
                "run_id": "t",
                "seed": 5,
                "env_steps": step,
                "checkpoint_id": f"{step:064d}",
            },
            spawn_frame=cast(Any, frame),
            method="happo",
            parameter_sharing="class",
            greedy=greedy,
        )
        path = portable_models.export_model(folder, tmp_path / f"{name}.zip")
        if len(games) < 2:
            loaded = portable_models.load_portable_model(path)
            games.append(played_actions(env, loaded))
            assert np.array_equal(games[-1], played_actions(env, load_system(folder)))
    assert len(exports) == 3
    assert not np.array_equal(games[0], games[1])


def test_whole_team_files_are_reproducible_and_checked(
    saved: Path, tmp_path: Path
) -> None:
    again = portable_models.export_model(_system(), tmp_path / "again.zip")
    assert again.read_bytes() == saved.read_bytes()
    with zipfile.ZipFile(saved) as source:
        parts = {name: source.read(name) for name in source.namelist()}
    assert list(parts) == list(portable_models._PARTS[2])
    assert b"/home/" not in b"".join(parts.values())
    loaded = portable_models.load_portable_model(saved)
    assert method_sampling_fact(loaded)["determinism"] == "unknown"

    def changed(**fields: object) -> Path:
        path = tmp_path / "changed.zip"
        model = {**json.loads(parts["model.json"]), **fields}
        with zipfile.ZipFile(path, "w") as target:
            for name, data in {**parts, "model.json": json.dumps(model)}.items():
                target.writestr(name, data)
        return path

    with pytest.raises(ValueError, match="decides for the whole team"):
        portable_models.load_portable_model(changed(decision_unit="agent"))
    with pytest.raises(ValueError, match="version 3 is not supported"):
        portable_models.load_portable_model(changed(format_version=3))
    with pytest.raises(ValueError, match="expected the parts"):
        portable_models.load_portable_model(changed(format_version=1))
    with pytest.raises(ValueError, match="same program"):
        portable_models.load_portable_model(changed(memory=[]))
    with pytest.raises(ValueError, match="version True is not supported"):
        portable_models.load_portable_model(changed(format_version=True))
    with pytest.raises(ValueError, match="unknown sampling 'often'"):
        portable_models.load_portable_model(changed(sampling="often"))
    with pytest.raises(ValueError, match="not a complete portable model file"):
        portable_models.load_portable_model(changed(weights=None))
    broken = b"no program"
    hashes = {**json.loads(parts["model.json"])["parts"]}
    hashes["start.jaxexport"] = hashlib.sha256(broken).hexdigest()
    parts["start.jaxexport"] = broken
    with pytest.raises(ValueError, match="not a complete portable model file"):
        portable_models.load_portable_model(changed(parts=hashes))
