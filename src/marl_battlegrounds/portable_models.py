"""Save and load portable model files: a trained method in one JAX file.

A portable model file holds everything needed to play one trained method
without its training code: its decision program (exported with
``jax.export``), its weights, its starting memory and a description.
``load_portable_model`` turns a file into an ordinary JAX ``System``, so it
works everywhere a System works: ``evaluate``, ``pool``, ``team``,
tournaments, training opponents and the BattleClient. It runs under ``jit``
and under your own ``jax.vmap``. ``export_model`` writes a file from a saved
built-in actor folder, from a per-agent JAX ``Policy`` or from a JAX
``System``.

There are two format versions. In version 1 the program decides for one agent
and runs once per agent. In version 2 it decides for a whole team at once, so
teammates may share messages or one central program. ``export_model`` writes
version 1 for a Policy and for a built-in actor whose agents share one set of
weights, and version 2 for everything else.

Who owns what. This module owns the file format (``marl-bgs-portable-model``)
and the loader System. ``released_models`` owns released names and downloads.
The per-agent decision functions for the built-in families (recurrent and
feedforward PPO, QMIX, PQN-VDN) repeat the per-agent part of the frozen team
hooks in ``baselines``. That repetition is deliberate: the team hooks are
frozen, and the per-call tests compare both on the same inputs. A version 2
file holds the actor's own team hook instead. This module also says which
files sample (``_portable_sampling``), so tournaments know how a loaded file
chooses actions.

File layout: an uncompressed ZIP with exactly five parts.

==========================  ===================================================
Part                        Holds
==========================  ===================================================
``model.json``              Format, method, step, identities, every array's
                            path, shape and dtype, and each other part's SHA-256
``decide.jaxexport``        The decision program, for cpu, cuda, rocm and tpu,
                            with an open number of rows
``weights.npz``             The weights, keyed by their path
``initial_memory.npz``      Version 1: one agent's starting memory, keyed by its
                            path
``start.jaxexport``         Version 2: the program that makes a game's starting
                            memory
``actor_details.json``      The original actor description, byte for byte
                            when it names no folder on the exporting
                            computer (see export_model)
==========================  ===================================================

Version 1's decision program takes ``(weights, memory, actor_input,
action_mask, key_data)`` for R independent agent rows and returns the chosen
action (three int32 heads), the next memory and the teacher outputs: the 198
joint-action log-probabilities (PPO) or action values (QMIX, PQN-VDN) in the
world frame, with illegal actions at negative infinity.

Version 2's programs take B independent games of five agents each.
``start(weights, inputs, key_data)`` returns the memory, and ``decide(weights,
memory, inputs, key_data)`` returns the action heads (B,5), the next memory
and an empty (B,5,0) array where version 1 has its teacher outputs. ``inputs``
is ``(actor_input, action_mask, active_mask, controlled_mask,
episode_start)``. Both are written for one game and mapped over B.

In programs written by ``export_model``, rows never see each other, so an
agent's (version 1) or a team's (version 2) information limits hold by
construction. The loader cannot prove this for a program made some other way:
such a program gets all rows in one call.

Loading needs only JAX, NumPy and the ``flatbuffers`` package; exporting a
built-in actor folder also needs the training extra.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import json
import zipfile
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from marl_battlegrounds._compiler_options import outer_jit_compiler_options
from marl_battlegrounds.core.types import ActionMask
from marl_battlegrounds.evaluation.policy_execution import (
    Policy,
    PolicyTree,
    System,
    SystemInput,
    SystemOutput,
    _adapter_template,  # pyright: ignore[reportPrivateUsage]
    _controlled,  # pyright: ignore[reportPrivateUsage]
    _declare_lane_independent,  # pyright: ignore[reportPrivateUsage]
    _execution,  # pyright: ignore[reportPrivateUsage]
    _initial_memory,  # pyright: ignore[reportPrivateUsage]
    _jax_apply,  # pyright: ignore[reportPrivateUsage]
    select_policy_carry,
    system_inputs,
)
from marl_battlegrounds.evaluation.recording_identity import tree_digest
from marl_battlegrounds.policies.actor import ActorAction
from marl_battlegrounds.policies.input import ActorInput

if TYPE_CHECKING:
    from jax import export as jax_export

PORTABLE_MODEL_FORMAT = "marl-bgs-portable-model"
PORTABLE_MODEL_FORMAT_VERSION = 1
TEAM_MODEL_FORMAT_VERSION = 2
PLATFORMS = ("cpu", "cuda", "rocm", "tpu")
# Each format version's parts, in file order. Version 1 decides for one agent and
# version 2 for the whole team.
_PARTS = {
    1: (
        "model.json",
        "decide.jaxexport",
        "weights.npz",
        "initial_memory.npz",
        "actor_details.json",
    ),
    2: (
        "model.json",
        "start.jaxexport",
        "decide.jaxexport",
        "weights.npz",
        "actor_details.json",
    ),
}
_NUM_ACTIONS = 198
_TEAM_SLOTS = 5
# Fixed ZIP timestamps make a file's bytes depend only on its content.
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
_TEACHER_KINDS = {
    "mappo": "log_probabilities",
    "ippo": "log_probabilities",
    "ff_mappo": "log_probabilities",
    "ff_ippo": "log_probabilities",
    "qmix": "action_values",
    "pqn_vdn": "action_values",
    "pqn_iql": "action_values",
}


@dataclass(frozen=True)
class PortableModel:
    """The checked contents of one portable model file, without its program.

    Attributes
    ----------
    path : Path
        The file that was read, as given by the caller (not resolved).
    sha256 : str
        Lowercase hex SHA-256 of the whole file.
    model : dict[str, Any]
        Parsed ``model.json``. Keys include ``format``, ``format_version``,
        ``game_mode`` (the mode the model was trained in, ``"tdm"`` or
        ``"ctf"``; always ``"tdm"`` for a file made from a Policy or a
        System), ``method``, ``display_name``, ``training_step`` (int, or None for
        a file made from a Policy or a System), ``checkpoint_id``,
        ``inference_digest``, ``actor_digest``, ``inputs``, ``memory``,
        ``weights``, ``outputs``, ``platforms`` and ``parts`` (part name to
        SHA-256).
    actor_details : dict[str, Any]
        Parsed ``actor_details.json``: the original actor description for a
        built-in actor, or a short description for a file made from a Policy or a
        System.

    Notes
    -----
    A plain record. Building it does not load the program or the weights.
    """

    path: Path
    sha256: str
    model: dict[str, Any]
    actor_details: dict[str, Any]


class PortableVariables(NamedTuple):
    """Numerical inputs of a loaded portable System, kept dynamic under jit.

    Attributes
    ----------
    weights : tuple[Array, ...]
        The weights in ``model.json`` order, unbatched.
    initial_memory : tuple[Array, ...]
        One agent's starting memory leaves in ``model.json`` order, unbatched.
        Empty for a model without memory.

    Notes
    -----
    Replacing these with same-shaped arrays (for example another save of the
    same model) reuses the compiled program.
    """

    weights: tuple[Array, ...]
    initial_memory: tuple[Array, ...]


# ---------------------------------------------------------------------------
# Reading files
# ---------------------------------------------------------------------------


def _read_parts(path: Path) -> tuple[str, dict[str, bytes]]:
    """Read every part of a portable model ZIP after checking its member list.

    Returns the whole file's SHA-256 and the part bytes by name. Raises
    ValueError when the file is not a ZIP, when its members are not exactly the
    parts of its format version, or when a member is compressed or nested. Reads
    only the listed members; no path inside the ZIP is ever used as a file name.
    """
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if any(info.compress_type != zipfile.ZIP_STORED for info in infos):
                raise ValueError(f"{path} has compressed parts; model files store them")
            wanted = _PARTS[1]
            if "model.json" in names:
                wanted = _PARTS[_format_version(path, archive.read("model.json"))]
            if sorted(names) != sorted(wanted):
                raise ValueError(
                    f"{path} is not a portable model file: expected the parts "
                    f"{', '.join(wanted)}, found {', '.join(names) or 'nothing'}"
                )
            return digest, {name: archive.read(name) for name in wanted}
    except (zipfile.BadZipFile, RuntimeError) as error:
        raise ValueError(
            f"{path} is not a portable model file, or it is damaged ({error}); "
            "copy or download it again"
        ) from error


def _format_version(path: Path, text: bytes) -> int:
    """Return the format version that model.json names, or refuse the file."""
    model = cast(object, json.loads(text))
    if not isinstance(model, dict):
        raise ValueError(f"{path}: model.json is not a JSON object")
    record = cast(dict[str, Any], model)
    if record.get("format") != PORTABLE_MODEL_FORMAT:
        raise ValueError(f"{path}: model.json does not name {PORTABLE_MODEL_FORMAT}")
    version = record.get("format_version")
    if type(version) is not int or version not in _PARTS:
        raise ValueError(
            f"{path}: format version {version!r} is not supported; this MARL-BGs "
            f"reads versions {' and '.join(str(known) for known in _PARTS)}"
        )
    if version == TEAM_MODEL_FORMAT_VERSION and record.get("decision_unit") != "team":
        raise ValueError(
            f"{path}: a version 2 file decides for the whole team, not for "
            f"{record.get('decision_unit')!r}"
        )
    if record.get("sampling") not in (None, "deterministic", "stochastic"):
        raise ValueError(f"{path}: unknown sampling {record['sampling']!r}")
    return version


def _check_model(path: Path, model: dict[str, Any], parts: Mapping[str, bytes]) -> None:
    """Check every other part's SHA-256 against model.json."""
    others = set(parts) - {"model.json"}
    hashes = cast(object, model.get("parts"))
    if not isinstance(hashes, dict) or set(cast(dict[str, str], hashes)) != others:
        raise ValueError(f"{path}: model.json must list the SHA-256 of every part")
    for name in sorted(others):
        if (
            hashlib.sha256(parts[name]).hexdigest()
            != cast(dict[str, str], hashes)[name]
        ):
            raise ValueError(f"{path}: part {name} does not match its SHA-256")


def is_portable_model_file(path: str | Path) -> bool:
    """Say whether a path is a portable model file, without checking its parts.

    Parameters
    ----------
    path : str or Path
        Any path. Folders, missing paths and other files return False.

    Returns
    -------
    bool
        True when the path is a ZIP file whose ``model.json`` names the
        ``marl-bgs-portable-model`` format. Part hashes are not checked here;
        ``read_portable_model`` and ``load_portable_model`` check them.

    Notes
    -----
    Host-only and cheap: reads the ZIP directory and one small member. A
    compressed ``model.json`` or one larger than 1 MiB returns False without
    being read, so a small crafted file cannot use up memory here.
    """
    candidate = Path(path)
    if not candidate.is_file() or not zipfile.is_zipfile(candidate):
        return False
    try:
        with zipfile.ZipFile(candidate) as archive:
            if "model.json" not in archive.namelist():
                return False
            info = archive.getinfo("model.json")
            if info.compress_type != zipfile.ZIP_STORED or info.file_size > 1 << 20:
                return False
            model = cast(object, json.loads(archive.read("model.json")))
    except (OSError, ValueError, zipfile.BadZipFile):
        return False
    return (
        isinstance(model, dict)
        and cast(dict[str, object], model).get("format") == PORTABLE_MODEL_FORMAT
    )


def read_portable_model(path: str | Path) -> PortableModel:
    """Read and check a portable model file's description and identities.

    Parameters
    ----------
    path : str or Path
        A portable model file (``.zip``).

    Returns
    -------
    PortableModel
        The file's SHA-256, its parsed ``model.json`` and its parsed
        ``actor_details.json``. The program and weights are checked but not
        loaded.

    Raises
    ------
    ValueError
        The file is not a portable model file of a known version, a part is
        missing, extra or compressed, or a part does not match its SHA-256.
    OSError
        The file cannot be read.

    Notes
    -----
    Host-only. Reads the whole file once; writes nothing.
    """
    source = Path(path)
    digest, parts = _read_parts(source)
    model = json.loads(parts["model.json"])
    _check_model(source, model, parts)
    details = json.loads(parts["actor_details.json"])
    if not isinstance(details, dict):
        raise ValueError(f"{source}: actor_details.json is not a JSON object")
    return PortableModel(
        source, digest, cast(dict[str, Any], model), cast(dict[str, Any], details)
    )


def _arrays(
    blob: bytes, rows: Sequence[Mapping[str, Any]], what: str
) -> tuple[Array, ...]:
    """Read named NumPy arrays in model.json order and check shape and dtype.

    blob is an uncompressed ``.npz`` part. A compressed member is refused
    before any array is read (ValueError), so reading never needs more memory
    than the part itself.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            stored = all(
                info.compress_type == zipfile.ZIP_STORED for info in archive.infolist()
            )
    except zipfile.BadZipFile as error:
        raise ValueError(f"{what} are not an .npz file") from error
    if not stored:
        raise ValueError(f"{what} have compressed arrays; model files store them")
    with np.load(io.BytesIO(blob), allow_pickle=False) as saved:
        if sorted(saved.files) != sorted(str(row["path"]) for row in rows):
            raise ValueError(f"{what} do not match the arrays model.json lists")
        if len(set(saved.files)) != len(saved.files):
            raise ValueError(f"{what} have more than one array with one name")
        values: list[Array] = []
        for row in rows:
            value = saved[str(row["path"])]
            if value.dtype.kind == "V":  # NumPy keeps only the size of a bfloat16
                dtype = jnp.dtype(str(row["dtype"]))
                if dtype.itemsize == value.dtype.itemsize:
                    value = value.view(dtype)
            if (
                list(value.shape) != list(row["shape"])
                or str(value.dtype) != row["dtype"]
            ):
                raise ValueError(f"{what}: {row['path']} has the wrong shape or dtype")
            values.append(jnp.asarray(value))
    return tuple(values)


def _nested(paths: Sequence[str], leaves: Sequence[Array]) -> dict[str, Any]:
    """Build a nested dictionary from slash-separated key paths and leaves."""
    tree: dict[str, Any] = {}
    for text, leaf in zip(paths, leaves, strict=True):
        node = tree
        *parents, last = text.split("/")
        for key in parents:
            node = node.setdefault(key, {})
        node[last] = leaf
    return tree


def portable_actor_variables(path: str | Path) -> tuple[Any, dict[str, Any]]:
    """Rebuild a built-in actor's weights from a portable file, to train from them.

    Parameters
    ----------
    path : str or Path
        A portable model file made from a saved built-in actor.

    Returns
    -------
    tuple[Any, dict[str, Any]]
        The actor's Flax variable tree, exactly as the actor folder stores it
        (nested dictionaries, for example ``{"params": {...}}``; PQN-VDN adds
        ``"batch_stats"``), and the original ``actor_details`` description.
        ``training.load_initial_actor`` uses both to start a new run.

    Raises
    ------
    ValueError
        The file fails ``read_portable_model``'s checks, was made from a
        Policy rather than a built-in actor, or the rebuilt weights do not
        match the original ``actor_digest``.

    Notes
    -----
    Host-only; places the arrays on JAX's default device. No program is
    loaded or run.
    """
    source = Path(path)
    portable = read_portable_model(source)
    layout = portable.actor_details.get("actor_layout")
    if portable.model["format_version"] == TEAM_MODEL_FORMAT_VERSION and layout:
        raise ValueError(
            f"{source} holds a whole-team program, so it cannot start training; "
            "use the saved actor folder"
        )
    if portable.model.get("method") not in _TEACHER_KINDS or not isinstance(
        layout, list
    ):
        raise ValueError(
            f"{source} was not made from a built-in actor, so it cannot start training"
        )
    _, parts = _read_parts(source)
    rows = cast(list[dict[str, Any]], portable.model["weights"])
    leaves = _arrays(parts["weights.npz"], rows, f"{source}: weights.npz")
    tree = _nested([str(row["path"]) for row in rows], leaves)
    if tree_digest(tree) != portable.actor_details.get("actor_digest"):
        raise ValueError(f"{source}: rebuilt weights do not match the actor digest")
    return tree, portable.actor_details


# ---------------------------------------------------------------------------
# The loader System
# ---------------------------------------------------------------------------


def _key_data(keys: Array) -> Array:
    """Return raw Threefry key data, refusing other random-key implementations."""
    if jax.dtypes.issubdtype(  # pyright: ignore[reportPrivateImportUsage]
        keys.dtype, jax.dtypes.prng_key
    ):
        if str(jax.random.key_impl(keys)) != "threefry2x32":
            raise ValueError("Portable models require Threefry random keys.")
        return jax.random.key_data(keys)
    if keys.dtype != jnp.uint32 or keys.shape[-1:] != (2,):
        raise TypeError("Keys must be typed Threefry keys or uint32 (..., 2) key data.")
    return keys


def _named_leaves(tree: PolicyTree) -> list[tuple[str, PolicyTree]]:
    """Return (slash-joined path, leaf) pairs in JAX's flatten order."""
    flat = cast(
        list[tuple[tuple[Any, ...], PolicyTree]],
        jax.tree_util.tree_flatten_with_path(tree)[0],
    )
    return [
        (jax.tree_util.keystr(key, simple=True, separator="/"), leaf)
        for key, leaf in flat
    ]


def _all_batched(tree: PolicyTree) -> PolicyTree:
    """Mark every output leaf of a vmap rule as batched."""

    def batched(leaf: Array) -> bool:
        """Say that this output leaf has the vmapped axis."""
        del leaf
        return True

    return jax.tree.map(batched, tree)


def _as_array(leaf: Array) -> Array:
    """Make a JAX array from a leaf, which may be a plain Python number."""
    return jnp.asarray(leaf)


def _leading_one(leaf: Array) -> Array:
    """Add a leading axis of one to an array."""
    return leaf[None]


def _checked_leaves(
    tree: PolicyTree, rows: Sequence[Mapping[str, Any]], what: str, axes: int
) -> list[Array]:
    """Return an input tree's leaves after checking them against the file's record.

    axes counts the leading axes the record leaves out: 2 (games and slots)
    for one agent's inputs, 1 (games) for a team's. Another path, shape or
    dtype means that the input layout changed since the file was made, and the
    call is refused with ValueError (at trace time; no device work is wasted).
    """
    found = _named_leaves(tree)
    expected = [
        (str(row["path"]), tuple(row["shape"]), str(row["dtype"])) for row in rows
    ]
    actual = [(name, tuple(leaf.shape[axes:]), str(leaf.dtype)) for name, leaf in found]
    if actual != expected:
        raise ValueError(
            f"This portable model expects a different {what} layout than this "
            "MARL-BGs provides; load it with the MARL-BGs version that made it."
        )
    return [cast(Array, leaf) for _, leaf in found]


def _flat_rows(
    tree: PolicyTree, rows: Sequence[Mapping[str, Any]], what: str
) -> list[Array]:
    """Flatten one team's (B,5,...) input tree to (B*5,...) leaves in file order."""
    return [
        leaf.reshape((leaf.shape[0] * leaf.shape[1], *leaf.shape[2:]))
        for leaf in _checked_leaves(tree, rows, what, 2)
    ]


def _vmappable(call: Callable[..., Any]) -> Callable[..., Any]:
    """Make a deserialized program usable under jax.vmap.

    A deserialized exported call has no batching rule of its own. Its rows
    are independent, so a vmapped axis is folded into the row axis and the
    program runs once. When the weights themselves arrive batched (for
    example vmap over a population, or lax.cond inside vmap), the rule loops
    over the batch with lax.map instead: correct, slower, never an error.
    Nested vmap works because the rule calls the wrapped function again.
    """

    @jax.custom_batching.custom_vmap
    def wrapped(weights: PolicyTree, *rows: PolicyTree) -> PolicyTree:
        """Run the program once on unbatched weights and R agent rows."""
        return call(weights, *rows)

    @wrapped.def_vmap
    def rule(  # pyright: ignore[reportUnusedFunction]
        axis_size: int, in_batched: PolicyTree, weights: PolicyTree, *rows: PolicyTree
    ) -> PolicyTree:
        """Fold the vmapped axis into the rows, or loop when weights are batched."""

        def full(value: Array, batched: bool) -> Array:
            """Give an unbatched leaf the vmapped axis."""
            return (
                value if batched else jnp.broadcast_to(value, (axis_size, *value.shape))
            )

        if any(jax.tree.leaves(in_batched[0])):
            args = jax.tree.map(full, (weights, *rows), tuple(in_batched))

            def each(one: tuple[PolicyTree, ...]) -> PolicyTree:
                """Run the program for one element of the batch."""
                return wrapped(*one)

            out = cast(PolicyTree, jax.lax.map(each, args))
            return out, _all_batched(out)

        def fold(value: Array, batched: bool) -> Array:
            """Merge the vmapped axis into the row axis."""
            whole = full(value, batched)
            return whole.reshape((whole.shape[0] * whole.shape[1], *whole.shape[2:]))

        def unfold(value: Array) -> Array:
            """Split the row axis back into the vmapped axis and the rows."""
            return value.reshape(
                (axis_size, value.shape[0] // axis_size, *value.shape[1:])
            )

        out = jax.tree.map(
            unfold, wrapped(weights, *jax.tree.map(fold, rows, tuple(in_batched[1:])))
        )
        return out, _all_batched(out)

    return wrapped


@dataclass(frozen=True)
class _Program:
    """One deserialized decision program and the layout it was exported with."""

    call: Callable[..., Any]
    actor_rows: tuple[dict[str, Any], ...]
    mask_rows: tuple[dict[str, Any], ...]
    memory_rows: tuple[dict[str, Any], ...]


def _portable_apply(
    program: _Program,
    variables: PortableVariables,
    memory: PolicyTree,
    inputs: SystemInput,
    keys: Array,
) -> SystemOutput:
    """Run one portable decision for every slot of every game, as the original did.

    Agent i of game b gets the key ``split(keys[b], 5)[i]``, the built-in
    learners' rule. Memory resets to the starting memory on a valid episode
    start, invalid lanes keep their memory unchanged, and every slot is
    computed whether or not this System controls it. Actions are int32
    (B,5); learning outputs are the teacher outputs, shaped (B,5,K).
    """
    games = inputs.valid.shape[0]
    agent_keys = jax.vmap(functools.partial(jax.random.split, num=_TEAM_SLOTS))(keys)
    key_data = _key_data(agent_keys).reshape(games * _TEAM_SLOTS, 2)
    actors = _flat_rows(inputs.actors, program.actor_rows, "actor input")
    masks = _flat_rows(inputs.action_mask, program.mask_rows, "action mask")
    old = tuple(jax.tree.leaves(memory))
    start = (inputs.episode_start & inputs.valid)[:, None]
    begin = tuple(
        jnp.where(
            start.reshape(start.shape + (1,) * (leaf.ndim - 2)),
            jnp.broadcast_to(first, leaf.shape),
            leaf,
        ).reshape((leaf.shape[0] * leaf.shape[1], *leaf.shape[2:]))
        for leaf, first in zip(old, variables.initial_memory, strict=True)
    )
    move, target, ultimate, after, teacher = program.call(
        tuple(variables.weights), begin, tuple(actors), tuple(masks), key_data
    )
    valid = inputs.valid[:, None]
    kept = tuple(
        jnp.where(
            valid.reshape(valid.shape + (1,) * (leaf.ndim - 2)),
            new.reshape(leaf.shape),
            leaf,
        )
        for leaf, new in zip(old, after, strict=True)
    )
    shape = (games, _TEAM_SLOTS)
    return SystemOutput(
        ActorAction(
            move.reshape(shape), target.reshape(shape), ultimate.reshape(shape)
        ),
        jax.tree.unflatten(cast(Any, jax.tree.structure(memory)), kept),
        learning_outputs=teacher.reshape((*shape, teacher.shape[-1])),
    )


def _portable_init(variables: PortableVariables, inputs: SystemInput) -> PolicyTree:
    """Return fresh (B,5,...) memory: each agent's starting memory, per slot."""
    leaves = tuple(
        jnp.broadcast_to(first, (*inputs.active_mask.shape, *first.shape))
        for first in variables.initial_memory
    )
    if not leaves:
        return ()
    return leaves[0] if len(leaves) == 1 else leaves


def _team_rows(
    program: _Program, inputs: SystemInput
) -> tuple[tuple[Array, ...], tuple[Array, ...], Array, Array, Array]:
    """Return a team program's inputs in the format's frozen order, without the key.

    The order is actor input, action mask, active mask, controlled mask and
    episode start. ``valid`` stays out of the program: the loader itself keeps
    the memory of invalid games.
    """
    return (
        tuple(_checked_leaves(inputs.actors, program.actor_rows, "actor input", 1)),
        tuple(_checked_leaves(inputs.action_mask, program.mask_rows, "action mask", 1)),
        inputs.active_mask,
        _controlled(inputs),
        inputs.episode_start,
    )


def _team_apply(
    program: _Program,
    variables: PortableVariables,
    memory: PolicyTree,
    inputs: SystemInput,
    keys: Array,
) -> SystemOutput:
    """Run one whole-team decision per game; invalid games keep their memory."""
    old = tuple(jax.tree.leaves(memory))
    move, target, ultimate, after, teacher = program.call(
        tuple(variables.weights), old, _team_rows(program, inputs), _key_data(keys)
    )
    return SystemOutput(
        ActorAction(move, target, ultimate),
        select_policy_carry(inputs.valid, tuple(after), old),
        learning_outputs=teacher,
    )


_Sampling = Literal["deterministic", "stochastic"] | None


class _Loaded(NamedTuple):
    """One loaded program: its two System hooks and the layout its file recorded."""

    apply: Callable[..., Any]
    init: Callable[..., Any]
    layout: dict[str, Any]


# Keyed by the program's digest, components[0]["code_digest"] of a loaded System,
# and by how the file says it samples: a trained actor's own file says so, and a
# file made from its loaded System holds the same program without that record.
_PROGRAMS: dict[tuple[str, _Sampling], _Loaded] = {}


def _exported_call(blob: bytes) -> Callable[..., Any]:
    """Deserialize one exported program as a function that jax.vmap can map."""
    from jax import export

    exported = export.deserialize(bytearray(blob))
    if exported.disabled_safety_checks:
        raise ValueError(
            "A portable model program must not turn off JAX's safety checks"
        )
    return _vmappable(cast(Callable[..., PolicyTree], exported.call))


def _loaded_program(
    digest: str, parts: Mapping[str, bytes], model: Mapping[str, Any]
) -> _Loaded:
    """Deserialize one model's program once and build its two System hooks.

    Hooks are cached by the program's digest, so every save of one model
    shares one apply and init object and therefore one compiled program. The
    input and memory layout is part of the program, so a later file with the
    same program must record the same layout; its memory may have other names,
    because memory goes in by position. The hooks are tiny and fixed:
    saved runs record their code digest, and a test pins it. Raises ValueError
    when a program turns off any of JAX's own safety checks (for example its
    shape assertions), or when a file's record does not fit its program.
    """
    layout: dict[str, Any] = {
        name: model.get(name) for name in ("format_version", "decision_unit", "inputs")
    }
    layout["memory"] = [(row["shape"], row["dtype"]) for row in model["memory"]]
    if model["format_version"] == TEAM_MODEL_FORMAT_VERSION:
        sampling = cast(_Sampling, model.get("sampling"))
    else:
        sampling = _agent_sampling(model.get("method"))
    known = _PROGRAMS.get((digest, sampling))
    if known is not None:
        if known.layout != layout:
            raise ValueError(
                "model.json records another input or memory layout than another "
                "file with the same program"
            )
        return known
    program = _Program(
        _exported_call(parts["decide.jaxexport"]),
        tuple(model["inputs"]["actor_input"]),
        tuple(model["inputs"]["action_mask"]),
        tuple(model["memory"]),
    )
    if model["format_version"] == TEAM_MODEL_FORMAT_VERSION:
        hooks = _team_hooks(program, _exported_call(parts["start.jaxexport"]))
    else:
        hooks = _program(program)
    return _PROGRAMS.setdefault((digest, sampling), _Loaded(*hooks, layout))


def _loaded_parts(
    source: Path, parts: Mapping[str, bytes], model: Mapping[str, Any]
) -> tuple[tuple[Array, ...], tuple[Array, ...], str, _Loaded]:
    """Return a checked file's weights, stored memory, program digest and hooks."""
    weights = _arrays(parts["weights.npz"], model["weights"], f"{source}: weights.npz")
    if model["format_version"] == TEAM_MODEL_FORMAT_VERSION:
        both = model["parts"]["start.jaxexport"] + model["parts"]["decide.jaxexport"]
        digest = hashlib.sha256(both.encode()).hexdigest()
        return weights, (), digest, _loaded_program(digest, parts, model)
    digest = model["parts"]["decide.jaxexport"]
    label = f"{source}: initial_memory.npz"
    memory = _arrays(parts["initial_memory.npz"], model["memory"], label)
    return weights, memory, digest, _loaded_program(digest, parts, model)


def _agent_sampling(method: object) -> _Sampling:
    """Say how a format 1 file of this method chooses; None for a Policy's file."""
    kind = _TEACHER_KINDS.get(str(method))
    if kind is None:
        return None
    return "stochastic" if kind == "log_probabilities" else "deterministic"


def _program(program: _Program) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Build the apply and init hooks of a program that decides for one agent.

    Saved runs record these hooks' code digest, which includes this function's
    name; a test pins it.
    """

    def apply(
        variables: PortableVariables,
        memory: PolicyTree,
        inputs: SystemInput,
        keys: Array,
    ) -> SystemOutput:
        """Choose the team's actions with the portable program (see _portable_apply)."""
        return _portable_apply(program, variables, memory, inputs, keys)

    def init(
        variables: PortableVariables, inputs: SystemInput, keys: Array
    ) -> PolicyTree:
        """Return fresh per-slot memory (see _portable_init)."""
        del keys
        return _portable_init(variables, inputs)

    return _declare_lane_independent(apply), init


def _team_hooks(
    program: _Program, start: Callable[..., Any]
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Build the apply and init hooks of a program that decides for a whole team."""

    def apply(
        variables: PortableVariables,
        memory: PolicyTree,
        inputs: SystemInput,
        keys: Array,
    ) -> SystemOutput:
        """Choose the team's actions with the portable program (see _team_apply)."""
        return _team_apply(program, variables, memory, inputs, keys)

    def init(
        variables: PortableVariables, inputs: SystemInput, keys: Array
    ) -> PolicyTree:
        """Return each game's fresh memory from the file's own start program."""
        rows = _team_rows(program, inputs)
        return tuple(start(tuple(variables.weights), rows, _key_data(keys)))

    return _declare_lane_independent(apply), init


def _portable_sampling(  # pyright: ignore[reportUnusedFunction] - Read by sampling_evidence.
    system: object,
) -> _Sampling:
    """Say how a loaded portable model of a built-in family chooses its actions.

    Parameters
    ----------
    system : object
        Any method. Only a System that ``load_portable_model`` built can get an
        answer: its one ``components`` entry names a loaded program
        (``code_digest``), and its apply hook is that program's own.

    Returns
    -------
    {"deterministic", "stochastic"} or None
        "stochastic" for the PPO families, HAPPO and TarMAC, whose programs
        sample with the given key; "deterministic" for qmix, pqn_vdn, pqn_iql and
        an actor saved with ``greedy=True``, whose programs ignore the key. None
        for a file made from a Policy or a System, a wrapped or copied hook, and
        any other method.

    Notes
    -----
    Host-only; it loads and runs nothing. ``method_sampling_fact`` in
    ``evaluation._recording.sampling_evidence`` uses it.
    """
    if not isinstance(system, System) or len(system.components or ()) != 1:
        return None
    digest = cast(tuple[dict[str, Any]], system.components)[0].get("code_digest")
    for (known, sampling), hooks in _PROGRAMS.items():
        if known == digest and system.apply is hooks.apply:
            return sampling
    return None


def load_portable_model(path: str | Path) -> System:
    """Load a portable model file as an ordinary JAX System for one team.

    Parameters
    ----------
    path : str or Path
        A portable model file (``.zip``), for example a downloaded released
        save. Released names are resolved by ``marl_bgs.load_method``.

    Returns
    -------
    System
        A JAX System that runs the file's program for all B x 5 slots: once per
        agent (format version 1) or once per game (version 2). Its name is the
        file's display name; ``checkpoint`` is the original actor's inference
        digest; its one ``components`` entry records the format and step
        (``version``), the file's SHA-256 (``checkpoint``), the program's
        SHA-256 (``code_digest``) and the weights' digest
        (``parameters_digest``). Learning outputs are the teacher outputs,
        float32 (B,5,198) for the built-in families of version 1, otherwise
        (B,5,0).

    Raises
    ------
    ValueError
        The file fails ``read_portable_model``'s checks, its arrays are
        compressed or do not match ``model.json``, or its program turns off
        JAX's safety checks. A later call refuses inputs whose layout differs
        from the file's record, and non-Threefry typed keys.
    OSError
        The file cannot be read.

    Notes
    -----
    Host-only setup; no program runs here. Loading needs the ``flatbuffers``
    package but not the training extra. In version 1, agent i of game b uses the
    key ``split(keys[b], 5)[i]``, as the built-in learners do; in version 2, game
    b's program gets ``keys[b]``. Memory resets on a
    valid episode start; invalid lanes keep their memory. The apply hook is
    declared lane-independent, so a pool runs it only on its own games. Saves
    of one model share one program and one compiled function; weights stay
    dynamic. Under a GPU's normal (non-deterministic) mode, games can differ
    slightly from the original actor's recorded games; on CPU or in
    deterministic mode the same file and inputs replay the same games.

    Examples
    --------
    >>> import marl_battlegrounds as marl_bgs
    >>> system = marl_bgs.load_method("step-250_675_200.zip")  # doctest: +SKIP
    """
    source = Path(path)
    portable = read_portable_model(source)
    _, parts = _read_parts(source)
    model = portable.model
    try:
        weights, memory, digest, program = _loaded_parts(source, parts, model)
    except ValueError:
        raise
    except Exception as error:
        # A cut or crafted file can fail anywhere in here, inside JAX as well.
        raise ValueError(
            f"{source} is not a complete portable model file: "
            f"{type(error).__name__}: {error}"
        ) from error
    step = model.get("training_step")
    return System(
        str(model.get("display_name") or source.stem),
        program.apply,
        variables=PortableVariables(weights, memory),
        init=program.init,
        components=(
            {
                "name": str(model.get("display_name") or source.stem),
                "version": f"{PORTABLE_MODEL_FORMAT}-{model['format_version']}"
                + (f"@{step}" if step is not None else ""),
                "checkpoint": portable.sha256,
                "code_digest": digest,
                "parameters_digest": str(model.get("actor_digest")),
            },
        ),
        checkpoint=model.get("inference_digest"),
    )


# ---------------------------------------------------------------------------
# Per-agent decision functions for the built-in families
# ---------------------------------------------------------------------------


def _world_vector(values: Array, flag: Array | None) -> Array:
    """Map one 198-wide vector from the reflected frame back to the world frame.

    values is (198,) in the frame the agent decided in; flag is a 0-d Boolean
    (True when that frame was reflected) or None in the world frame. World
    action j is reflected action mirror(j), so entry j reads entry mirror(j).
    """
    if flag is None:
        return values
    from marl_battlegrounds.baselines.actions import mirror_action_indices

    index = jnp.arange(_NUM_ACTIONS, dtype=jnp.int32)
    return values[mirror_action_indices(index, jnp.broadcast_to(flag, index.shape))]


def _agent_view(
    actor: ActorInput,
    mask: ActionMask,
    frame: str,
    schema: int,
) -> tuple[Array, Array, Array | None]:
    """Encode one agent's permitted view in its training frame.

    actor and mask carry one agent with a leading axis of one. Returns the
    encoded features (1,F), the categorical mask (1,198) and the reflection
    flag (1,) or None in the world frame. Obstacle partners are computed from
    the agent's own table, which equals the shared per-game table.
    """
    from marl_battlegrounds.baselines.actions import categorical_action_mask
    from marl_battlegrounds.baselines.inputs import (
        encode_actor_inputs,
        schema_1_actor_input,
        spawn_frame_flag,
    )
    from marl_battlegrounds.policies.input import mirror_team_view

    if schema == 1:
        actor = schema_1_actor_input(actor)
    flag = None
    if frame != "world":
        flag = spawn_frame_flag(actor, frame)
        actor, mask = mirror_team_view(actor, mask, flag)
    return encode_actor_inputs(actor), categorical_action_mask(mask), flag


def _finish(
    index: Array, teacher: Array, flag: Array | None
) -> tuple[ActorAction, Array]:
    """Map a chosen frame index and its teacher vector to world-frame outputs."""
    from marl_battlegrounds.baselines.actions import (
        decode_actions,
        mirror_action_indices,
    )

    world = index if flag is None else mirror_action_indices(index, flag)
    action = decode_actions(world)
    return (
        ActorAction(action.move[0], action.select_target[0], action.use_ultimate[0]),
        _world_vector(teacher[0], None if flag is None else flag[0]),
    )


class _PQNRow:
    """Build PQN-VDN and PQN-IQL's shared per-agent network for any slot count."""

    @staticmethod
    @functools.cache
    def module(input_scale: float, normalization: str) -> PolicyTree:
        """Return a Flax module with PQNNetwork's parameter names and math.

        PQNNetwork reshapes to exactly five slots; this copy reads the slot
        count from its inputs so one agent can run alone. Layers, names,
        constants and order are the same, so the saved variables apply as is.
        """
        import flax.linen as nn

        from marl_battlegrounds.baselines.pqn import (
            _BATCH_NORM_EPSILON,  # pyright: ignore[reportPrivateUsage]
            _BATCH_NORM_MOMENTUM,  # pyright: ignore[reportPrivateUsage]
            _LAYER_NORM_EPSILON,  # pyright: ignore[reportPrivateUsage]
            PQN_HIDDEN_SIZE,
            PQNScannedRNN,
        )

        class PQNAgentNetwork(nn.Module):
            """PQNNetwork's inference path with the slot count taken from active."""

            @nn.compact
            def __call__(
                self,
                memory: Array,
                features: Array,
                episode_start: Array,
                valid: Array,
                active: Array,
            ) -> tuple[Array, Array]:
                """Return memory (games,slots,512) and values (rows,games,slots,198)."""
                rows, games = valid.shape
                slots = active.shape[-1]
                actors = games * slots
                if input_scale != 1.0:
                    features = features * input_scale
                row = valid[..., None] & active
                x = jnp.where(row[..., None], features, 0.0).reshape(rows, actors, -1)

                def normalize(value: Array) -> Array:
                    """Apply one BatchNorm with the saved running statistics."""
                    return nn.BatchNorm(
                        use_running_average=True,
                        momentum=_BATCH_NORM_MOMENTUM,
                        epsilon=_BATCH_NORM_EPSILON,
                    )(value, mask=None)

                x = (
                    nn.LayerNorm(epsilon=_LAYER_NORM_EPSILON)(x)
                    if normalization == "all_layer_norm"
                    else normalize(x)
                )
                for _ in range(2):
                    hidden = nn.Dense(PQN_HIDDEN_SIZE)(x)
                    x = nn.relu(
                        nn.LayerNorm(epsilon=_LAYER_NORM_EPSILON)(hidden)
                        if normalization in ("layer_norm", "all_layer_norm")
                        else normalize(hidden)
                    )

                def per_actor(flags: Array) -> Array:
                    """Broadcast (rows,games) flags to (rows,games*slots) actor rows."""
                    return jnp.broadcast_to(
                        flags[..., None], (rows, games, slots)
                    ).reshape(rows, actors)

                carry, x = PQNScannedRNN(name="ScannedRNN_0")(
                    memory.reshape(actors, PQN_HIDDEN_SIZE),
                    (
                        x,
                        per_actor(episode_start),
                        per_actor(valid),
                        active.reshape(rows, actors),
                    ),
                )
                values = nn.Dense(_NUM_ACTIONS)(x).reshape(
                    rows, games, slots, _NUM_ACTIONS
                )
                values = jnp.where(active[..., None], values, 0.0)
                return carry.reshape(games, slots, PQN_HIDDEN_SIZE), values

        return PQNAgentNetwork()


type _Decide = Callable[
    [Any, tuple[Array, ...], Any, Any, Array],
    tuple[ActorAction, tuple[Array, ...], Array],
]


def _builtin_decide(method: str, settings: Mapping[str, Any]) -> _Decide:
    """Return one agent's decision function for a built-in actor family.

    The function takes (variables, memory leaves, one agent's ActorInput, its
    ActionMask, a typed Threefry key) without batch axes and returns the
    action, the next memory leaves and the 198 teacher outputs in the world
    frame. Episode resets and invalid lanes are the loader's job.
    """
    scale = float(settings["input_scale"])
    frame = str(settings["spawn_frame"])
    schema = int(settings["actor_input_schema"])

    def one(tree: PolicyTree) -> PolicyTree:
        """Give every leaf a leading axis of one."""
        return jax.tree.map(_leading_one, tree)

    off = jnp.zeros((1, 1, 1), jnp.bool_)
    on = jnp.ones((1, 1, 1), jnp.bool_)

    if method in ("mappo", "ippo", "ff_mappo", "ff_ippo"):
        from marl_battlegrounds.baselines.actions import (
            _log_probabilities,  # pyright: ignore[reportPrivateUsage]
            sample_actions,
        )
        from marl_battlegrounds.baselines.ppo import FeedForwardActor, RecurrentActor

        recurrent = method in ("mappo", "ippo")

        def ppo(
            variables: PolicyTree,
            memory: tuple[Array, ...],
            actor: ActorInput,
            mask: ActionMask,
            key: Array,
        ) -> tuple[ActorAction, tuple[Array, ...], Array]:
            """Sample one PPO action and report its log-probabilities."""
            features, legal, flag = _agent_view(one(actor), one(mask), frame, schema)
            if recurrent:
                carry, logits = cast(
                    tuple[Array, Array],
                    RecurrentActor(input_scale=scale).apply(
                        variables, memory[0][None, None], features[None, None], off, on
                    ),
                )
                logits, after = logits[0, 0], (carry[0, 0],)
            else:
                logits = cast(
                    Array,
                    FeedForwardActor(input_scale=scale).apply(variables, features),
                )
                after = ()
            index = sample_actions(logits, legal, key[None])
            action, teacher = _finish(index, _log_probabilities(logits, legal), flag)
            return action, after, teacher

        return ppo

    if method == "qmix":
        from marl_battlegrounds.baselines.qmix import RecurrentQNetwork, greedy_actions

        def qmix(
            variables: PolicyTree,
            memory: tuple[Array, ...],
            actor: ActorInput,
            mask: ActionMask,
            key: Array,
        ) -> tuple[ActorAction, tuple[Array, ...], Array]:
            """Choose one greedy QMIX action and report its action values."""
            del key
            features, legal, flag = _agent_view(one(actor), one(mask), frame, schema)
            carry, values = cast(
                tuple[Array, Array],
                RecurrentQNetwork(input_scale=scale).apply(
                    variables, memory[0][None, None], features[None, None], off, on
                ),
            )
            values = values[0, 0]
            index = greedy_actions(values, legal)
            teacher = jnp.where(legal, values, -jnp.inf)
            action, world = _finish(index, teacher, flag)
            return action, (carry[0, 0],), world

        return qmix

    if method in ("pqn_vdn", "pqn_iql"):
        from marl_battlegrounds.baselines.qmix import greedy_actions
        from marl_battlegrounds.core.types import AGENT_FEATURE_CLASS_ID

        network = _PQNRow.module(scale, str(settings["normalization"]))

        def pqn(
            variables: PolicyTree,
            memory: tuple[Array, ...],
            actor: ActorInput,
            mask: ActionMask,
            key: Array,
        ) -> tuple[ActorAction, tuple[Array, ...], Array]:
            """Choose one greedy PQN-VDN or PQN-IQL action; unused slots stay zero."""
            del key
            # A roster member (alive or dead) has a class; an unused slot's view is
            # all zero.
            active = (actor.observation.self_features[AGENT_FEATURE_CLASS_ID] > 0)[
                None, None, None
            ]
            features, legal, flag = _agent_view(one(actor), one(mask), frame, schema)
            carry, values = cast(
                tuple[Array, Array],
                network.apply(
                    variables,
                    memory[0][None, None],
                    features[None, None],
                    jnp.zeros((1, 1), jnp.bool_),
                    jnp.ones((1, 1), jnp.bool_),
                    active,
                ),
            )
            values = values[0, 0]
            index = greedy_actions(values, legal)
            teacher = jnp.where(legal, values, -jnp.inf)
            action, world = _finish(index, teacher, flag)
            return action, (carry[0, 0],), world

        return pqn

    raise ValueError(f"Unknown built-in actor method {method!r}")


# ---------------------------------------------------------------------------
# Exporting
# ---------------------------------------------------------------------------


@functools.cache
def _example_inputs() -> Callable[[Array], SystemInput]:
    """Return a function that gives two games' inputs of one team, from a random key.

    The two games are both teams' first views of one Map 0 game. Under
    jax.eval_shape the function gives only their shapes and simulates nothing.
    """
    import marl_battlegrounds as marl_bgs

    env = marl_bgs.make("tdm", map_id=0, num_envs=2, metrics="none")

    def prepare(key: Array) -> SystemInput:
        """Reset the game and join its two teams' inputs along the game axis."""
        observations, state = env.reset(key)
        teams = [system_inputs(observations, state, team=team) for team in (0, 1)]

        def together(first: Array, second: Array) -> Array:
            """Take the first parallel game's leaf from both teams."""
            return jnp.stack([first[0], second[0]])

        both = [team._replace(controlled_mask=team.active_mask) for team in teams]
        return cast(SystemInput, jax.tree.map(together, *both))

    return prepare


@functools.cache
def _input_rows(
    axes: int = 2,
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...], Any, Any]:
    """Describe the ActorInput and ActionMask leaves of a real game.

    axes is 2 for one agent's leaves and 1 for a team's five. Returns the
    actor-input and action-mask rows (path, shape without the leading axes,
    dtype) and the two tree structures. Uses jax.eval_shape, so no game is
    simulated.
    """
    inputs = jax.eval_shape(_example_inputs(), jax.random.key(0))

    def rows(tree: PolicyTree) -> tuple[dict[str, Any], ...]:
        """List each leaf's path, shape and dtype."""
        return tuple(
            {
                "path": name,
                "shape": list(leaf.shape[axes:]),
                "dtype": str(leaf.dtype),
            }
            for name, leaf in _named_leaves(tree)
        )

    return (
        rows(inputs.actors),
        rows(inputs.action_mask),
        cast(Any, jax.tree.structure(inputs.actors)),
        cast(Any, jax.tree.structure(inputs.action_mask)),
    )


def _refuse_keys(variables: PolicyTree) -> None:
    """Refuse weights that hold a random key, which NumPy cannot store."""
    for name, leaf in _named_leaves(variables):
        if jnp.issubdtype(jnp.result_type(leaf), jax.dtypes.prng_key):  # pyright: ignore[reportPrivateImportUsage]
            raise ValueError(
                f"{name or 'a weight'} is a random key, which a model file cannot "
                "hold; store jax.random.key_data(key) instead"
            )


def _refuse_64_bits(rows: Sequence[Mapping[str, Any]]) -> None:
    """Refuse weights or memory in 64 bits, because games run in 32 bits.

    JAX makes such arrays when jax_enable_x64 is on. The file would load and
    then fail at its first decision.
    """
    for row in rows:
        if row["dtype"] in ("float64", "int64", "uint64", "complex128"):
            raise ValueError(
                f"{row['path'] or 'an array of its weights or memory'} is "
                f"{row['dtype']}, but games run in 32 bits; save the model with "
                "jax_enable_x64 off"
            )


def _leaf_rows(tree: PolicyTree) -> list[dict[str, Any]]:
    """List a tree's leaves as path, shape and dtype rows in flatten order.

    A file stores and reads each array by its path, so two leaves with one path,
    such as ``{"net/in": a}`` beside ``{"net": {"in": b}}``, raise ValueError.
    """
    rows: dict[str, dict[str, Any]] = {}
    for name, leaf in _named_leaves(tree):
        if name in rows:
            raise ValueError(
                f"two arrays share the stored name {name!r}; rename one of them"
            )
        rows[name] = {
            "path": name,
            "shape": list(np.shape(leaf)),
            "dtype": str(np.asarray(leaf).dtype),
        }
    return list(rows.values())


@contextlib.contextmanager
def _no_source_locations() -> Generator[None]:
    """Leave this computer's file paths and line numbers out of exported programs.

    They would also make two exports of one model differ.
    """
    limit = cast(
        int,
        jax.config.jax_traceback_in_locations_limit,  # pyright: ignore[reportAttributeAccessIssue]
    )
    jax.config.update("jax_traceback_in_locations_limit", 0)
    try:
        yield
    finally:
        jax.config.update("jax_traceback_in_locations_limit", limit)


def _export_program(
    decide: _Decide,
    weights: PolicyTree,
    memory: PolicyTree,
    teacher_width: int,
) -> jax_export.Exported:
    """Export decide over R independent rows with a symbolic R for every platform."""
    from jax import export

    actor_rows, mask_rows, actor_def, mask_def = _input_rows()
    weight_leaves, weight_def = cast(tuple[list[Any], Any], jax.tree.flatten(weights))
    memory_leaves, memory_def = cast(tuple[list[Any], Any], jax.tree.flatten(memory))

    def rows(
        flat_weights: tuple[Array, ...],
        flat_memory: tuple[Array, ...],
        actor_leaves: tuple[Array, ...],
        mask_leaves: tuple[Array, ...],
        key_data: Array,
    ) -> tuple[Array, Array, Array, tuple[Array, ...], Array]:
        """Run decide on every row; rows never see each other."""
        variables = jax.tree.unflatten(weight_def, list(flat_weights))
        actors = jax.tree.unflatten(actor_def, list(actor_leaves))
        masks = jax.tree.unflatten(mask_def, list(mask_leaves))
        keys = jax.random.wrap_key_data(key_data, impl="threefry2x32")

        def agent(
            carry: tuple[Array, ...],
            actor: ActorInput,
            mask: ActionMask,
            key: Array,
        ) -> tuple[Array, Array, Array, tuple[Array, ...], Array]:
            """Decide for one agent and return flat outputs."""
            leaves = jax.tree.leaves(jax.tree.unflatten(memory_def, list(carry)))
            action, after, teacher = decide(variables, tuple(leaves), actor, mask, key)
            if teacher_width == 0:
                teacher = jnp.zeros((0,), jnp.float32)
            return (
                action.move,
                action.select_target,
                action.use_ultimate,
                tuple(jax.tree.leaves(after)),
                teacher.astype(jnp.float32),
            )

        return jax.vmap(agent)(flat_memory, actors, masks, keys)

    (count,) = export.symbolic_shape("r")

    def spec(shape: Sequence[int], dtype: str) -> jax.ShapeDtypeStruct:
        """Give one per-agent leaf the symbolic row axis."""
        return jax.ShapeDtypeStruct((count, *shape), jnp.dtype(dtype))

    with _no_source_locations():
        return export.export(jax.jit(rows), platforms=list(PLATFORMS))(
            tuple(
                jax.ShapeDtypeStruct(np.shape(leaf), np.asarray(leaf).dtype)
                for leaf in weight_leaves
            ),
            tuple(
                spec(np.shape(leaf), str(np.asarray(leaf).dtype))
                for leaf in memory_leaves
            ),
            tuple(spec(row["shape"], row["dtype"]) for row in actor_rows),
            tuple(spec(row["shape"], row["dtype"]) for row in mask_rows),
            jax.ShapeDtypeStruct((count, 2), jnp.uint32),
        )


def _npz(rows: Sequence[Mapping[str, Any]], leaves: Sequence[Any]) -> bytes:
    """Write named arrays to uncompressed .npz bytes in a fixed order."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for row, leaf in zip(rows, leaves, strict=True):
            array = io.BytesIO()
            np.lib.format.write_array(array, np.asarray(leaf), allow_pickle=False)
            info = zipfile.ZipInfo(f"{row['path']}.npy", _ZIP_TIME)
            archive.writestr(info, array.getvalue())
    return buffer.getvalue()


def _write(path: Path, model: dict[str, Any], parts: dict[str, bytes]) -> Path:
    """Write a model's parts into one uncompressed ZIP with fixed timestamps."""
    model = {
        **model,
        "parts": {
            name: hashlib.sha256(blob).hexdigest() for name, blob in parts.items()
        },
    }
    data = {
        "model.json": json.dumps(model, indent=2, sort_keys=True).encode() + b"\n",
        **parts,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED) as archive:
        for name in _PARTS[model["format_version"]]:
            archive.writestr(zipfile.ZipInfo(name, _ZIP_TIME), data[name])
    temporary.replace(path)
    return path


def _base_model(
    display_name: str,
    game_mode: str = "tdm",
    version: int = PORTABLE_MODEL_FORMAT_VERSION,
) -> dict[str, Any]:
    """Return the model.json fields that the files of one format version share.

    game_mode names the mode the model was trained in ("tdm" or "ctf"). It is a
    label: every mode shares one input layout, so the program does not depend on
    it. A file made from a Policy or a System keeps "tdm", because neither names
    a mode.
    """
    team = version == TEAM_MODEL_FORMAT_VERSION
    actor_rows, mask_rows, _, _ = _input_rows(1 if team else 2)
    key = {"shape": [2], "dtype": "uint32", "impl": "threefry2x32"}
    inputs: dict[str, Any] = {
        "actor_input": list(actor_rows),
        "action_mask": list(mask_rows),
    }
    unit: dict[str, Any] = {"message_shape": []}
    if team:
        slots = {"shape": [_TEAM_SLOTS], "dtype": "bool"}
        inputs |= {"active_mask": slots, "controlled_mask": slots}
        inputs["episode_start"] = {"shape": [], "dtype": "bool"}
        unit = {"decision_unit": "team", "input_order": [*inputs, "key_data"]}
    return {
        "format": PORTABLE_MODEL_FORMAT,
        "format_version": version,
        "game_mode": game_mode,
        "display_name": display_name,
        "jax_version": jax.__version__,
        "threefry_partitionable": bool(
            jax.config.jax_threefry_partitionable  # pyright: ignore[reportAttributeAccessIssue, reportUnknownArgumentType]
        ),
        "platforms": list(PLATFORMS),
        "rows": "b" if team else "r",
        "inputs": {**inputs, "key_data": key},
        "action_codes": {"version": 1, "count": _NUM_ACTIONS},
        **unit,
    }


# Serialized programs of built-in actors, keyed by family, settings and layout: one
# agent's program, or a whole team's two programs and the description of its memory.
_BUILTIN_PROGRAMS: dict[str, bytes] = {}
_BUILTIN_TEAM_PROGRAMS: dict[str, tuple[bytes, bytes, list[dict[str, Any]]]] = {}


def _public(text: str) -> str:
    """Return ``text`` with each local folder and GPU id replaced by a label.

    Uses the one rule for "does this reveal someone's computer?"
    (``released_models._local_path_findings``): a full path that goes
    through a home folder or a folder named after this computer's user or
    host becomes "a local folder (not shared)" and a GPU id becomes
    ``GPU-<id>``. Everything else, including other full paths, released
    names, ``hf://`` addresses and relative paths, is kept exactly.
    """
    from marl_battlegrounds.released_models import (
        _local_names,  # pyright: ignore[reportPrivateUsage]
        _public_local_text,  # pyright: ignore[reportPrivateUsage]
    )

    return _public_local_text(text, _local_names())


def _shareable_description(raw: bytes) -> bytes:
    """Return a saved actor description that names no folder on this computer.

    Parameters
    ----------
    raw : bytes
        A checked ``actor_details.json``: compact, sorted JSON plus a newline,
        whose ``checkpoint_id`` is the SHA-256 of the description without it.

    Returns
    -------
    bytes
        ``raw`` itself, byte for byte, when it names no local folder and no
        GPU id. Otherwise the description with each one replaced by a label
        (see _public), the old ``checkpoint_id`` kept as
        ``metadata.derived_from`` and a new ``checkpoint_id`` computed by the
        same rule, so the copy is checked like any saved description. The
        training run's own id, ``metadata.checkpoint_id``, never changes.

    Notes
    -----
    A trainer records each training opponent as the researcher named it,
    for example ``/home/sam/runs/old-model``, and resuming that run needs
    the folder, so the run's own files keep it. Only the shared file gets
    the label. Nothing reads these names from a portable file. The model
    publishing tool re-signed the released models the same way.
    """
    from marl_battlegrounds.training._checkpoint_metadata import (
        _json_bytes,  # pyright: ignore[reportPrivateUsage]
    )

    text = raw.decode("utf-8")
    public = _public(text)
    if public == text:
        return raw
    details = cast(dict[str, Any], json.loads(public))
    original = details.pop("checkpoint_id")
    details["metadata"] = {**details.get("metadata", {}), "derived_from": original}
    details["checkpoint_id"] = hashlib.sha256(_json_bytes(details)).hexdigest()
    return _json_bytes(details)


def _export_builtin(folder: Path, path: Path) -> Path:
    """Export a saved built-in actor folder (see export_model)."""
    from marl_battlegrounds.training._checkpoint_metadata import (
        _actor_greedy,  # pyright: ignore[reportPrivateUsage]
        _actor_input_scale,  # pyright: ignore[reportPrivateUsage]
        _actor_normalization,  # pyright: ignore[reportPrivateUsage]
        _actor_parameter_sharing,  # pyright: ignore[reportPrivateUsage]
        _actor_spawn_frame,  # pyright: ignore[reportPrivateUsage]
        _inference_digest,  # pyright: ignore[reportPrivateUsage]
        _schema_method,  # pyright: ignore[reportPrivateUsage]
    )
    from marl_battlegrounds.training.checkpoints import (
        _actor_system,  # pyright: ignore[reportPrivateUsage]
        _checked_actor_template,  # pyright: ignore[reportPrivateUsage]
        _restore_arrays,  # pyright: ignore[reportPrivateUsage]
        read_checkpoint_details,
    )

    details = read_checkpoint_details(folder)
    if details.get("kind") != "actor":
        raise ValueError(f"{folder} is not a saved actor folder")
    method = _schema_method(details["schemas"])
    sharing = _actor_parameter_sharing(details)
    # One agent's program holds one set of weights that samples or, for a
    # Q-value actor, plays greedily. Every other actor is saved as a whole team.
    team = (
        method not in _TEACHER_KINDS
        or sharing != "all"
        or _actor_greedy(details)
        or details.get("agent_model") is not None
        or details.get("hypermarl") is not None
    )
    settings = {
        "input_scale": _actor_input_scale(details),
        "spawn_frame": _actor_spawn_frame(details),
        "actor_input_schema": int(details["schemas"]["actor_input"]),
        "normalization": _actor_normalization(details),
    }
    template = _checked_actor_template(details)
    actor = _restore_arrays(folder / "actor", template, None)
    if tree_digest(actor) != details["actor_digest"]:
        raise ValueError(f"{folder}: restored weights do not match the actor digest")
    metadata = details.get("metadata", {})
    # Only actors of other modes name their task. A PPO or QMIX actor saved
    # before they did still shows its mode by its training-state version.
    other_mode = details["schemas"].get("training_state", 2) > 2
    game_mode = metadata.get("task", "ctf" if other_mode else "tdm")
    display = _public(str(metadata.get("display_name") or method))
    raw = _shareable_description((folder / "actor_details.json").read_bytes())
    record = {
        "method": method,
        "training_step": metadata.get("env_steps"),
        "checkpoint_id": json.loads(raw)["checkpoint_id"],
        "inference_digest": _inference_digest(details),
        "actor_digest": details["actor_digest"],
    }
    if team:
        greedy = _actor_greedy(details) or method in ("qmix", "pqn_vdn", "pqn_iql")
        record["sampling"] = "deterministic" if greedy else "stochastic"
        system = _actor_system(details, actor)
        # Everything but these fields may change the program; a run's saves share it.
        per_save = ("actor_digest", "checkpoint_id", "files", "metadata")
        same = {name: value for name, value in details.items() if name not in per_save}
        team_key = json.dumps(same, sort_keys=True)
        if team_key not in _BUILTIN_TEAM_PROGRAMS:
            _BUILTIN_TEAM_PROGRAMS[team_key] = _checked_team_programs(system)
        base = _base_model(display, game_mode, TEAM_MODEL_FORMAT_VERSION)
        programs = _BUILTIN_TEAM_PROGRAMS[team_key]
        return _write_team(system, programs, path, {**base, **record}, raw)
    hidden = {
        "mappo": 128,
        "ippo": 128,
        "qmix": 256,
        "pqn_vdn": 512,
        "pqn_iql": 512,
    }.get(method)
    memory = {"memory": np.zeros((hidden,), np.float32)} if hidden else {}
    # The program depends only on the family, its settings and the weight
    # layout, so every save of one model shares it; export it once.
    program_key = json.dumps(
        [method, settings, details["actor_layout"]], sort_keys=True
    )
    if program_key not in _BUILTIN_PROGRAMS:
        decide = _builtin_decide(method, settings)
        exported = _export_program(decide, actor, memory, _NUM_ACTIONS)
        _BUILTIN_PROGRAMS[program_key] = bytes(exported.serialize())
    model = {
        **_base_model(display, game_mode),
        **record,
        "actor_input_schema": settings["actor_input_schema"],
        "input_scale": settings["input_scale"],
        "spawn_frame": settings["spawn_frame"],
        "weights": _leaf_rows(actor),
        "memory": _leaf_rows(memory),
        "outputs": {
            "action": ["move", "select_target", "use_ultimate"],
            "teacher_outputs": {
                "kind": _TEACHER_KINDS[method],
                "shape": [_NUM_ACTIONS],
                "frame": "world",
                "illegal_actions": "-inf",
            },
        },
    }
    return _write(
        path,
        model,
        {
            "decide.jaxexport": _BUILTIN_PROGRAMS[program_key],
            "weights.npz": _npz(_leaf_rows(actor), jax.tree.leaves(actor)),
            "initial_memory.npz": _npz(_leaf_rows(memory), jax.tree.leaves(memory)),
            "actor_details.json": raw,
        },
    )


def _export_policy(policy: Policy, path: Path) -> Path:
    """Export a per-agent JAX Policy (see export_model)."""
    if policy.execution != "jax":
        raise ValueError(
            f"Policy {policy.name!r} runs on the host; "
            "only JAX Policies can be exported"
        )
    _refuse_keys(policy.variables)
    for tree in (policy.variables, policy.initial_carry):
        _refuse_64_bits(_leaf_rows(jax.tree.map(_as_array, tree)))

    def decide(
        variables: PolicyTree,
        memory: tuple[Array, ...],
        actor: ActorInput,
        mask: ActionMask,
        key: Array,
    ) -> tuple[ActorAction, tuple[Array, ...], Array]:
        """Call the Policy's own apply for one agent."""
        carry = jax.tree.unflatten(
            cast(Any, jax.tree.structure(policy.initial_carry)), list(memory)
        )
        action, after = policy.apply(variables, carry, actor, mask, key)
        return action, tuple(jax.tree.leaves(after)), jnp.zeros((0,), jnp.float32)

    exported = _export_program(decide, policy.variables, policy.initial_carry, 0)
    name = _public(policy.name)
    checkpoint = None if policy.checkpoint is None else _public(policy.checkpoint)
    description = {"kind": "policy", "name": name, "checkpoint": checkpoint}
    model = {
        **_base_model(name),
        "method": "policy",
        "training_step": None,
        "checkpoint_id": checkpoint,
        "inference_digest": checkpoint,
        "actor_digest": tree_digest(policy.variables),
        "weights": _leaf_rows(policy.variables),
        "memory": _leaf_rows(policy.initial_carry),
        "outputs": {
            "action": ["move", "select_target", "use_ultimate"],
            "teacher_outputs": None,
        },
    }
    return _write(
        path,
        model,
        {
            "decide.jaxexport": bytes(exported.serialize()),
            "weights.npz": _npz(
                _leaf_rows(policy.variables), jax.tree.leaves(policy.variables)
            ),
            "initial_memory.npz": _npz(
                _leaf_rows(policy.initial_carry), jax.tree.leaves(policy.initial_carry)
            ),
            "actor_details.json": json.dumps(description, sort_keys=True).encode()
            + b"\n",
        },
    )


@contextlib.contextmanager
def _on_the_processor() -> Generator[object]:
    """Run JAX on the CPU for a while, where equal inputs give equal bits.

    A GPU may round differently from run to run. Without a CPU backend, for
    example under ``JAX_PLATFORMS=cuda``, the default device stays.
    """
    try:
        device = cast(Any, jax.devices("cpu")[0])
    except RuntimeError:
        device = cast(Any, jax.devices()[0])
    with jax.default_device(device):
        yield device


def _identical(first: PolicyTree, second: PolicyTree) -> bool:
    """Compare two trees of arrays bit for bit."""

    def raw(leaf: Array) -> tuple[tuple[int, ...], str, bytes]:
        """Return one array's shape, dtype and bytes; a random key by its data."""
        name = str(leaf.dtype)
        if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):  # pyright: ignore[reportPrivateImportUsage]
            leaf = jax.random.key_data(leaf)
        return tuple(leaf.shape), name, np.asarray(leaf).tobytes()

    old, new = jax.tree.leaves(first), jax.tree.leaves(second)
    trees = [str(cast(object, jax.tree.structure(tree))) for tree in (first, second)]
    return trees[0] == trees[1] and all(
        raw(one) == raw(other) for one, other in zip(old, new, strict=True)
    )


def _check_games_stay_apart(system: System, variables: PolicyTree) -> None:
    """Refuse a System whose file would play differently from the System itself.

    The file decides for one game at a time and starts each game with fresh
    memory. This plays the System on two games at once, changes one of them and
    lets it begin again: the other game's actions and memory must stay the same,
    bit for bit. Then it plays 16 games together and each of them alone, as the
    file does: a game must take the same actions both times. Memory is not
    compared there, because one row and many rows may round differently. A custom
    reset_memory must return the fresh memory whole for the
    games that it resets and must not touch the others.
    """
    execution, template = _execution(system), _adapter_template(system)
    key = jax.random.key(0)
    example = _example_inputs()
    games = example(key)
    fresh = jnp.ones(2, bool)
    keys = jax.random.split(key, 2)

    @functools.partial(jax.jit, compiler_options=outer_jit_compiler_options())
    def play(
        weights: PolicyTree, inputs: SystemInput, keys: Array, restarts: Array
    ) -> tuple[list[ActorAction], PolicyTree]:
        """Play three decisions of two games and return actions and memory.

        The games that restarts names begin again at the second decision.
        """
        memory = _initial_memory(execution, weights, template, inputs, keys)
        actions: list[ActorAction] = []
        for tick in range(3):
            again = restarts & inputs.valid & (tick == 1)
            output = _jax_apply(
                execution,
                weights,
                template,
                memory,
                inputs._replace(episode_start=again | (tick == 0)),
                jax.vmap(functools.partial(jax.random.fold_in, data=tick))(keys),
                keys,
                again,
                keep_learning_outputs=False,
                owns_whole_team=False,
            )
            actions.append(output.actions)
            memory = output.next_memory
        return actions, memory

    def third(leaf: Array) -> Array:
        """Make one more game: the first one with its agents and numbers changed."""
        moved = jnp.roll(leaf[0], 1, axis=0)
        if jnp.issubdtype(leaf.dtype, jnp.floating):
            moved += jax.random.uniform(key, moved.shape, moved.dtype)
        return moved

    actors, mask = jax.tree.map(third, (games.actors, games.action_mask))
    before = cast(tuple[PolicyTree, ...], play(variables, games, keys, ~fresh))
    # With its own reset_memory, a System may keep its games on any axis.
    compared = 1 if system.reset_memory is not None else 2

    def unmoved(changed: int, valid: bool, controlled: int) -> bool:
        """Change one of the two games and say whether the other one stayed."""
        new = SystemInput(
            actors=actors,
            action_mask=mask,
            active_mask=games.active_mask[changed],
            episode_start=games.episode_start[changed],
            valid=jnp.asarray(valid),
            controlled_mask=jnp.arange(_TEAM_SLOTS) < controlled,
        )

        def put(leaf: Array, value: Array) -> Array:
            """Put the new game in the changed game's place."""
            return leaf.at[changed].set(value)

        def other(leaf: Array) -> Array:
            """Take the game that was not changed."""
            return leaf[1 - changed]

        others = keys.at[changed].set(jax.random.key(7))
        after = cast(
            tuple[PolicyTree, ...],
            play(
                variables,
                jax.tree.map(put, games, new),
                others,
                jnp.arange(2) == changed,
            ),
        )
        return _identical(
            jax.tree.map(other, before[:compared]),
            jax.tree.map(other, after[:compared]),
        )

    if not all(
        unmoved(changed, valid, controlled)
        for changed in (0, 1)
        for valid, controlled in ((True, 5), (False, 5), (True, 2))
    ):
        raise ValueError(
            "one parallel game changes what another one does, for example by a mean "
            "over the batch axis, by one game's random key for all, or by clearing "
            "every memory when one game starts. Make every game depend only on its "
            "own inputs, memory and key"
        )
    draws = [example(draw) for draw in jax.random.split(key, 8)]

    def joined(*leaves: Array) -> Array:
        """Put the games of all draws on one game axis."""
        return jnp.concatenate(leaves)

    many = cast(SystemInput, jax.tree.map(joined, *draws))
    its_keys, no_restart = jax.random.split(key, 16), jnp.zeros(16, bool)
    together = cast(
        tuple[PolicyTree, ...], play(variables, many, its_keys, no_restart)
    )[0]
    for game in range(16):

        def lone(leaf: Array, game: int = game) -> Array:
            """Keep one game and its axis."""
            return leaf[game : game + 1]

        inputs, own_key, stays = jax.tree.map(lone, (many, its_keys, no_restart))
        alone = cast(tuple[PolicyTree, ...], play(variables, inputs, own_key, stays))
        if not _identical(alone[0], jax.tree.map(lone, together)):
            raise ValueError(
                "a game played alone takes other actions than beside other games, for "
                "example because the System reads its game's place in the batch or the "
                "number of games. Make every game depend only on its own inputs, "
                "memory and key"
            )
    if system.reset_memory is not None:
        reset = system.reset_memory
        old, new = (
            _initial_memory(execution, variables, template, games, its)
            for its in (keys, jax.random.split(jax.random.key(9), 2))
        )
        played = _jax_apply(
            execution, variables, template, old, games, keys, keys, ~fresh
        ).next_memory
        only = [reset(played, new, jnp.arange(2) == game) for game in (0, 1)]

        def same(one: Array, other: Array) -> Array:
            """Compare two arrays number by number; nan equals nan."""
            equal = one == other
            if jnp.issubdtype(one.dtype, jnp.inexact):
                equal |= jnp.isnan(one) & jnp.isnan(other)
            return equal

        def apart(old: Array, new: Array, one: Array, two: Array) -> Array:
            """Say whether every number is reset with exactly one of the games."""
            old, new, one, two = map(_as_array, (old, new, one, two))
            return jnp.all(
                (same(one, new) & same(two, old)) | (same(one, old) & same(two, new))
            )

        if not (
            _identical(reset(played, new, fresh), new)
            and _identical(reset(played, new, ~fresh), played)
            and all(jax.tree.leaves(jax.tree.map(apart, played, new, *only)))
        ):
            raise ValueError(
                "its reset_memory does not follow reset_mask, and a model file starts "
                "every game with fresh memory. Return fresh_memory whole for each game "
                "that reset_mask names, and old memory unchanged for each other game"
            )


def _team_programs(
    system: System, variables: PolicyTree
) -> tuple[bytes, bytes, list[dict[str, Any]]]:
    """Export a System's start and decide programs, and describe its memory.

    Both are written for one game and mapped over an open number of games, so
    no game sees another one and memory may have any layout. The last output,
    where format 1 has its teacher outputs, is empty.
    """
    from jax import export

    execution, template = _execution(system), _adapter_template(system)
    weights, weight_def = cast(tuple[list[Array], Any], jax.tree.flatten(variables))
    shapes = jax.eval_shape(_example_inputs(), jax.random.key(0))
    actor_def = cast(Any, jax.tree.structure(shapes.actors))
    mask_def = cast(Any, jax.tree.structure(shapes.action_mask))

    def one_game(rows: tuple[Any, ...], key_data: Array) -> tuple[SystemInput, Array]:
        """Give one game's inputs and key the batch axis that a System expects."""
        actors, mask, active, controlled, begins = rows
        inputs = SystemInput(
            actors=jax.tree.unflatten(actor_def, list(actors)),
            action_mask=jax.tree.unflatten(mask_def, list(mask)),
            active_mask=active,
            episode_start=begins,
            valid=jnp.asarray(True),
            controlled_mask=controlled,
        )
        key = jax.random.wrap_key_data(key_data, impl="threefry2x32")
        return cast(SystemInput, jax.tree.map(_leading_one, inputs)), key[None]

    def fresh(
        flat_weights: tuple[Array, ...], rows: tuple[Any, ...], key_data: Array
    ) -> PolicyTree:
        """Return one game's fresh memory, as the System's own tree."""
        inputs, keys = one_game(rows, key_data)
        own = jax.tree.unflatten(weight_def, list(flat_weights))
        memory = _initial_memory(execution, own, template, inputs, keys)
        return jax.tree.map(_as_array, memory)

    def start(
        flat_weights: tuple[Array, ...], rows: tuple[Any, ...], key_data: Array
    ) -> tuple[Array, ...]:
        """Return one game's fresh memory as flat leaves."""
        return tuple(jax.tree.leaves(fresh(flat_weights, rows, key_data)))

    def decide(
        flat_weights: tuple[Array, ...],
        flat_memory: tuple[Array, ...],
        rows: tuple[Any, ...],
        key_data: Array,
    ) -> tuple[Array, Array, Array, tuple[Array, ...], Array]:
        """Decide once for one game's team and return flat outputs."""
        inputs, keys = one_game(rows, key_data)
        output = _jax_apply(
            execution,
            jax.tree.unflatten(weight_def, list(flat_weights)),
            template,
            jax.tree.unflatten(memory_def, list(flat_memory)),
            inputs,
            keys,
            keys,
            jnp.zeros(1, bool),
            keep_learning_outputs=False,
            owns_whole_team=False,
        )
        teacher = jnp.zeros((_TEAM_SLOTS, 0), jnp.float32)
        if jax.tree.structure(output.next_memory) != memory_def:
            raise TypeError("the next memory has another structure than the first one")
        move, target, ultimate = (head[0] for head in output.actions)
        after = tuple(jax.tree.leaves(output.next_memory))
        return move, target, ultimate, after, teacher

    def described(tree: PolicyTree) -> PolicyTree:
        """Return the tree unchanged; jax.eval_shape then gives its shapes."""
        return tree

    weight_specs = tuple(jax.eval_shape(described, weights))
    (count,) = export.symbolic_shape("b")

    def spec(leaf: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
        """Put the open number of games in front of one game's shape."""
        return jax.ShapeDtypeStruct(
            (count, *leaf.shape), leaf.dtype, weak_type=leaf.weak_type
        )

    def alone(leaf: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
        """Drop the game axis of the example inputs."""
        return jax.ShapeDtypeStruct(leaf.shape[1:], leaf.dtype)

    rows = jax.tree.map(
        alone,
        (
            tuple(jax.tree.leaves(shapes.actors)),
            tuple(jax.tree.leaves(shapes.action_mask)),
            shapes.active_mask,
            shapes.controlled_mask,
            shapes.episode_start,
        ),
    )
    key_data = jax.ShapeDtypeStruct((2,), jnp.uint32)
    memory = jax.eval_shape(fresh, weight_specs, rows, key_data)
    memory_def = cast(Any, jax.tree.structure(memory))
    leaves = tuple(jax.tree.leaves(memory))
    after = jax.eval_shape(decide, weight_specs, leaves, rows, key_data)[3]
    for (name, first), then in zip(_named_leaves(memory), after, strict=True):
        if first.shape != then.shape or first.dtype != then.dtype:
            raise TypeError(
                f"memory {name or 'leaf'} starts as {first.dtype}{list(first.shape)} "
                f"and is {then.dtype}{list(then.shape)} after a decision"
            )

    def exported(program: Callable[..., Any], *specs: PolicyTree) -> bytes:
        """Export one program over an open number of games for every platform."""
        axes = (None, *(0 for _ in specs))
        mapped = jax.jit(jax.vmap(program, in_axes=axes))
        with _no_source_locations():
            try:
                whole = export.export(mapped, platforms=list(PLATFORMS))(
                    weight_specs, *jax.tree.map(spec, specs)
                )
                return bytes(whole.serialize())
            except Exception as error:
                raise ValueError(
                    "JAX cannot write it as one program for any number of games. The "
                    "usual cause is a call back to Python, such as jax.debug.print "
                    "or jax.pure_callback; remove it from the System that you save"
                ) from error

    described_memory = [
        {"path": name, "shape": list(leaf.shape), "dtype": str(leaf.dtype)}
        for name, leaf in _named_leaves(memory)
    ]
    return (
        exported(start, rows, key_data),
        exported(decide, leaves, rows, key_data),
        described_memory,
    )


def _export_system(system: System, path: Path) -> Path:
    """Export a whole-team JAX System (see export_model)."""
    if system.execution != "jax":
        raise ValueError(
            f"System {system.name!r} runs on the host; only JAX Systems can be exported"
        )
    if system.resource_scope is not None:
        raise ValueError(
            f"System {system.name!r} opens a resource on this computer "
            "(resource_scope), which a model file cannot hold"
        )
    name = _public(system.name)
    checkpoint = None if system.checkpoint is None else _public(system.checkpoint)
    description = {"kind": "system", "name": name, "checkpoint": checkpoint}
    model = {
        **_base_model(name, version=TEAM_MODEL_FORMAT_VERSION),
        "method": "system",
        "training_step": None,
        "checkpoint_id": checkpoint,
        "inference_digest": checkpoint,
        "actor_digest": None,
        "sampling": None,
    }
    details = json.dumps(description, sort_keys=True).encode() + b"\n"
    programs = _checked_team_programs(system)
    return _write_team(system, programs, path, model, details)


def _checked_team_programs(
    system: System,
) -> tuple[bytes, bytes, list[dict[str, Any]]]:
    """Check that a file can play like the System, then export its programs."""
    try:
        _refuse_keys(system.variables)
        variables = jax.tree.map(_as_array, system.variables)
        with _on_the_processor() as device:
            near: PolicyTree = jax.device_put(variables, cast(Any, device))
            _check_games_stay_apart(system, near)
        programs = _team_programs(system, variables)
        _refuse_64_bits([*_leaf_rows(variables), *programs[2]])
        return programs
    except Exception as error:
        raise ValueError(
            f"System {system.name!r} cannot be saved as a model file: {error}"
        ) from error


def _write_team(
    system: System,
    programs: tuple[bytes, bytes, list[dict[str, Any]]],
    path: Path,
    model: dict[str, Any],
    details: bytes,
) -> Path:
    """Write a System's exported programs and weights into one format 2 file.

    model holds every model.json field that does not come from the programs
    or the weights; an actor_digest of None becomes the weights' own digest.
    details is the actor_details.json part.
    """
    start, decide, memory = programs
    variables = jax.tree.map(_as_array, system.variables)
    rows = _leaf_rows(variables)
    model = {
        **model,
        "actor_digest": model["actor_digest"] or tree_digest(system.variables),
        "weights": rows,
        "memory": memory,
        "outputs": {
            "action": ["move", "select_target", "use_ultimate"],
            "teacher_outputs": None,
        },
    }
    return _write(
        path,
        model,
        {
            "start.jaxexport": start,
            "decide.jaxexport": decide,
            "weights.npz": _npz(rows, jax.tree.leaves(variables)),
            "actor_details.json": details,
        },
    )


def export_model(source: Policy | System | str | Path, path: str | Path) -> Path:
    """Write one portable model file from a saved actor, a Policy or a System.

    Parameters
    ----------
    source : Policy, System, str or Path
        One of three:

        - a saved built-in actor folder of any built-in method;
        - a JAX ``Policy``: a per-agent function ``apply(variables, carry,
          actor_input, action_mask, key)`` with fixed memory shapes. Its
          ``variables`` and ``initial_carry`` become the file's weights and
          starting memory;
        - a JAX ``System`` that decides for the whole team, for example because
          teammates send each other messages. Its ``variables`` become the
          weights.
    path : str or Path
        The file to write, normally ending in ``.zip``. Parent folders are
        created. An existing file is replaced.

    Returns
    -------
    Path
        ``path`` as a Path, after the file is complete.

    Raises
    ------
    ValueError
        The folder is not a saved actor, or its weights or digest do not match;
        the Policy or System runs on the host (for example a language-model
        team); or the System cannot be saved: it opens a resource, lets one
        parallel game change what another one does, keeps memory from one game
        to the next, calls back to Python, or changes the shape or dtype of its
        memory.
    TypeError
        source is neither a Policy, a System nor a folder path.
    OSError
        Reading the source or writing the file failed.

    Notes
    -----
    Host-only. Exports for cpu, cuda, rocm and tpu with an open number of parallel
    games, so the same file serves any batch size. A built-in actor whose agents share
    one set of weights also gets teacher outputs (198 log-probabilities or action values
    in the world frame). Exporting the same source twice gives identical bytes. A
    System's file plays each game on its own and starts it with fresh memory. The export
    first plays the System on the CPU and refuses it when a change in one game reaches
    another one, or when a game played alone takes other actions than beside other
    games. A System made with ``shared_policy``, ``independent_policies``, ``team`` or
    ``pool`` that samples its actions has the same chances from its file as live, but
    draws other random numbers, so its games differ. Exporting a built-in actor folder
    needs the training extra. Saves of one built-in model share one program, so the
    process exports it once and reuses it for later saves. Files are written to a
    temporary name first and then renamed.

    Shared files never show the exporter's home folder. A full path in the
    saved description (a training opponent or starting model the researcher
    gave by its full path) that goes through a home folder (``/home/<user>``,
    ``/Users/<user>``, ``/root`` or a Windows ``Users`` folder) or through a
    folder named after this computer's user or host, such as
    ``/home/sam/runs/old-model``, becomes "a local folder (not shared)", and
    a GPU id becomes ``GPU-<id>``. The description is then signed again: its
    new ``checkpoint_id`` follows the usual rule and ``metadata.derived_from``
    keeps the original one. A Policy's name and checkpoint label get the same
    labels. Other full paths, such as ``/data/runs/old-model``, released
    names, ``hf://`` addresses and relative paths are kept. The run's own files are
    never changed, so resuming it still finds its opponents. A description
    with nothing to replace is copied byte for byte.

    Examples
    --------
    >>> import marl_battlegrounds as marl_bgs
    >>> from marl_battlegrounds import training
    >>> run = training.load_run("runs/my-run")  # doctest: +SKIP
    >>> marl_bgs.export_model(run.final_actor, "my-model.zip")  # doctest: +SKIP
    """
    target = Path(path)
    if isinstance(source, Policy):
        return _export_policy(source, target)
    if isinstance(source, System):
        return _export_system(source, target)
    if isinstance(cast(object, source), (str, Path)):
        return _export_builtin(Path(source).expanduser().absolute(), target)
    raise TypeError("export_model needs a Policy, a System or a saved actor folder")
