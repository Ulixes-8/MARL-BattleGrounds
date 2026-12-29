"""Save, find and test the models of one training run of an entry.

A training loop of your own calls ``save_model`` before training and after every
update; nothing else is needed for its models to have the right form.
``chosen_model`` finds the model to enter in any run's folder. Both are public as
``entry.save_model`` and ``entry.chosen_model``.

This module owns the rule for which models a run must hold (``_missing``) and how
one run's folder is read. ``entry`` calls ``_check_saves`` on the short run of
``entry check``; ``entry_runs`` trains and packs the ten runs by the same rules.
"""

from __future__ import annotations

import itertools
import json
import operator
import os
import re
import shutil
import sys
import warnings
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from marl_battlegrounds.evaluation.policy_execution import Policy

STEPS_PER_MODEL = 5_000_000
"""An entry sends the first model of each stretch of this many game steps."""

MAX_GAME_STEPS = 255_000_000
"""The most game steps one run of an entry may use."""

_SAVE = (
    "An entry sends the model saved before training starts and one for every 5 "
    "million game steps. In a training loop of your own, call "
    "entry.save_model(policy, 0) before training and entry.save_model(policy, "
    "steps) after every update. The built-in trainer keeps them all with "
    "retain_all_actors=true."
)
# From here on a step number is a wrong count, not the last update of a run.
_WRONG_COUNT = 260_000_000
_CHOSEN_FILE = "chosen.txt"
_MODEL_FILE = re.compile(r"step-(\d{3})_(\d{3})_(\d{3})\.zip")


class _Run(NamedTuple):
    """The models one seed's run sends.

    ``models`` maps the game steps trained so far to a model file or a saved
    actor folder, in order. ``chosen`` is the step of the model that the run
    chose, always a key of ``models``.
    """

    models: dict[int, Path]
    chosen: int

    def missing(self) -> list[str]:
        """Name what this finished run lacks (see _missing)."""
        return _missing({step: step == self.chosen for step in self.models})


def _missing(saves: Mapping[int, bool], *, finished: bool = True) -> list[str]:
    """Name what one run lacks, one plain phrase each; empty when complete.

    ``saves`` maps each model's game steps to whether it is the chosen one. A
    complete run has a model at step 0, one in each later stretch
    ``[k, k + 1) * STEPS_PER_MODEL`` up to the one its last model lies in, and
    none above MAX_GAME_STEPS. When ``finished`` it also has a model from after
    training started and exactly one chosen model.
    """
    if not saves:
        return ["no models"]
    lines = [
        f"a model at {step:,} steps, but a run has 0 to {MAX_GAME_STEPS:,} game steps "
        "(count the steps of all parallel games, not the steps of agents)"
        for step in saves
        if not 0 <= step <= MAX_GAME_STEPS
    ]
    if 0 not in saves:
        lines.append("no model saved before training starts")
    stretches = sorted({s // STEPS_PER_MODEL for s in saves if s <= MAX_GAME_STEPS})
    millions = STEPS_PER_MODEL // 1_000_000
    lines += [
        f"no model saved from {(before + 1) * millions} to {after * millions} "
        "million steps"
        for before, after in itertools.pairwise([0, *stretches])
        if after > before + 1
    ]
    if finished:
        if set(saves) == {0}:
            lines.append("no model saved after training started")
        chosen = sum(saves.values())
        if chosen != 1:
            lines.append(f"{chosen or 'no'} chosen model{'s' * (chosen > 1)} named")
    return lines


def save_model(policy: Policy, steps: int, *, chosen: bool = False) -> None:
    """Save a model of your own training loop in the form that an entry sends.

    Call it once before training starts, with ``steps=0``, and again after every
    update. It keeps the first model of every 5 million game steps and skips the
    others, so calling it often costs almost nothing. Pass ``chosen=True`` for the
    model you want to enter; do it again whenever you find a better one, and the
    newest one counts. Without any, the last saved model is entered.

    Parameters
    ----------
    policy : Policy
        One agent's decision with the current weights in ``variables``. Make it
        anew from the current weights for every call.
    steps : int
        The game steps this model has trained for, over all parallel games and
        all stages of the run. Validation games do not count here.
    chosen : bool, default=False
        Save this model in any case and name it as the one to enter. ``steps``
        may then be lower than in the call before, for a better model from
        earlier in the run.

    Raises
    ------
    TypeError
        ``policy`` is not a ``Policy``, or ``steps`` is not a whole number, for
        example because the call stands inside ``jit``.
    ValueError
        ``ENTRY_OUTPUT`` is not set; the run could not be entered, because a model
        was never saved or ``steps`` is above the limit of 255 million; ``steps``
        went back without ``chosen=True``, or stood still below 5 million;
        ``policy.variables`` is empty; the weights at step 0 are not finite; or
        ``export_model`` refuses ``policy``.
    OSError
        The file cannot be written.

    Notes
    -----
    Writes ``step-<steps>.zip``, and ``chosen.txt`` for a chosen model, into the
    folder that ``ENTRY_OUTPUT`` names, and loads each file once to check it.
    ``entry train`` and ``entry check`` set that variable. It also keeps the first
    model whose weights differ from those at step 0, which shows ``entry check``
    early that the loop trains. Host-only: call it outside ``jit``, or through
    ``jax.experimental.io_callback``.

    A wrong ``steps`` late in a run warns where a refusal would lose a run that can
    still be entered: the warning says under which step the model stands, or that
    it is not kept. A chosen model that leaves a hole is saved too, but its run
    cannot be entered. At step 0, a line on standard error names another seed's run
    beside this one that started from the same weights.

    Examples
    --------
    >>> from marl_battlegrounds import entry
    >>> entry.save_model(policy, 0)  # doctest: +SKIP
    >>> entry.save_model(policy, 5_324_800)  # doctest: +SKIP
    >>> entry.save_model(best_policy, 4_096_000, chosen=True)  # doctest: +SKIP
    """
    step = _whole_steps(steps)
    _require_policy(policy)
    output = os.environ.get("ENTRY_OUTPUT")
    if not output:
        raise ValueError(
            "ENTRY_OUTPUT is not set. entry train and entry check set it. To try "
            "your loop alone, start it with ENTRY_SEED=0 ENTRY_OUTPUT=runs/try."
        )
    folder = Path(output)
    saved = {_file_step(path.name): path for path in _model_files(folder)}
    place = _step_to_keep(policy, step, folder, saved, chosen=chosen)
    if place is None:
        return
    target = folder / f"step-{place:011_}.zip"
    if place not in saved:
        if place == 0:
            _check_start(policy, folder)
        folder.mkdir(parents=True, exist_ok=True)
        _write_model(policy, target)
    if chosen:
        note = folder / f".{_CHOSEN_FILE}.partial"
        note.write_text(target.name + "\n", encoding="utf-8")
        note.replace(folder / _CHOSEN_FILE)


def _step_to_keep(
    policy: Policy,
    step: int,
    folder: Path,
    saved: Mapping[int, Path],
    *,
    chosen: bool,
) -> int | None:
    """Return the step to save a model under; None when it is not kept.

    A wrong step raises ValueError while little training is lost, or when the run
    could not be entered anyway. A run that is complete without this model is
    never stopped by a chosen one: it gets a free step and a warning.
    """
    missing = _missing(dict.fromkeys([*saved, step], False), finished=False)
    complete = len(saved) > 1 and not _missing(
        dict.fromkeys(saved, False), finished=False
    )
    in_limit = 0 <= step <= MAX_GAME_STEPS
    if step in saved or (chosen and not in_limit):
        digest = _digest(policy)
        same = [each for each, path in saved.items() if _saved_digest(path) == digest]
        if step in same or (chosen and same):
            return step if step in same else max(same)
    if (
        MAX_GAME_STEPS < step < _WRONG_COUNT
        and complete
        and max(saved) >= MAX_GAME_STEPS - STEPS_PER_MODEL
    ):
        run = _own_models(folder)
        assert run is not None
        _warn(
            f"a run must stop itself within {MAX_GAME_STEPS:,} game steps. A model "
            f"from after them is not kept. {_to_enter(folder, run)}"
        )
        return None
    if chosen and complete and (step in saved or not 0 <= step < _WRONG_COUNT):
        near = step if in_limit else max(saved)
        around = itertools.chain(range(near, 0, -1), itertools.count(near + 1))
        free = next(each for each in around if each not in saved)
        _warn(
            f"the model to enter cannot stand at step {step:,}, so it counts as step "
            f"{free:,}. If it had trained for other steps, pass those: "
            "save_model(best_policy, best_steps, chosen=True)."
        )
        return free
    if missing and not (chosen and in_limit and 0 in saved and step not in saved):
        raise ValueError(f"This run cannot be entered: {'; '.join(missing)}. {_SAVE}")
    if missing:
        _warn(f"this run cannot be entered: {'; '.join(missing)}. {_SAVE}")
    if step in saved and step >= STEPS_PER_MODEL:
        _warn(
            f"this model is not kept, because {saved[step]} holds one with other "
            "weights. To enter this one, pass chosen=True."
        )
        return None
    if step in saved or (saved and step < max(saved) and not chosen):
        raise ValueError(
            f"steps went from {max(saved):,} to {step:,}, but they must grow with "
            "every update, over all stages of a run. To enter a better model from "
            "earlier in the run, pass chosen=True. A new run needs a folder without "
            f"models: delete {folder} first."
        )
    new_stretch = step // STEPS_PER_MODEL not in {s // STEPS_PER_MODEL for s in saved}
    return step if chosen or new_stretch or _is_first_change(policy, saved) else None


def _is_first_change(policy: Policy, saved: Mapping[int, Path]) -> bool:
    """Say whether this model is the first with other weights than at step 0.

    It shows ``entry check`` early that the loop trains.
    """
    start = _saved_digest(saved[0])
    trained = [path for step, path in saved.items() if step]
    return all(_saved_digest(path) == start for path in trained) and (
        _digest(policy) != start
    )


def _warn(message: str) -> None:
    """Warn at the line that called save_model; Python shows each text once."""
    warnings.warn(message, stacklevel=4)


def _whole_steps(steps: int) -> int:
    """Return ``steps`` as an int; TypeError for anything but a whole number."""
    from jax.core import Tracer

    if isinstance(steps, Tracer):
        raise TypeError(
            "save_model cannot run inside jit. Call it after the compiled update, or "
            "from inside with jax.experimental.io_callback (see 'Save the Models of "
            "Your Own Training Loop' in docs/tournaments.md)."
        )
    if isinstance(steps, bool):
        raise TypeError("steps must be the number of game steps, not True or False")
    try:
        return operator.index(steps)
    except TypeError:
        raise TypeError(f"steps must be a whole number, not {steps!r}") from None


def _require_policy(policy: object) -> None:
    """Raise unless ``policy`` is a per-agent Policy with its weights in variables."""
    import jax

    from marl_battlegrounds.entry import TEAM_REFUSAL
    from marl_battlegrounds.evaluation.policy_execution import Policy, System

    if isinstance(policy, System):
        raise TypeError(
            "save_model takes one agent's Policy, not a System. If your agents decide "
            "separately, write that decision for one agent as a Policy. For a program "
            f"that decides for the whole team at once: {TEAM_REFUSAL}"
        )
    if not isinstance(policy, Policy):
        raise TypeError(
            f"save_model takes a marl_battlegrounds.Policy, not {type(policy).__name__}"
        )
    if not jax.tree.leaves(policy.variables):
        raise ValueError(
            "This Policy's variables are empty, so the file would hold no weights. "
            "Pass them: Policy(name, act, variables=weights)."
        )


def _check_start(policy: Policy, folder: Path) -> None:
    """Refuse untrained weights that are not finite; warn when the seed looks unused."""
    if not _finite(policy.variables):
        raise ValueError(
            "The weights before training hold nan or infinity. Check how your loop "
            "makes its first weights."
        )
    if not folder.name.startswith("seed-"):
        return
    digest = _digest(policy)
    for path in sorted(folder.parent.glob("seed-*/step-000_000_000.zip")):
        try:
            same = path.parent.name != folder.name and _saved_digest(path) == digest
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            continue  # A broken file of another run does not stop this one.
        if same:
            # Printed, because many programs turn Python's warnings off.
            print(
                f"WARNING: {folder.name} starts from the same weights as "
                f"{path.parent.name}. That is fine if your method starts from fixed or "
                "released weights. Otherwise your loop ignores ENTRY_SEED: stop now "
                "and use it.",
                file=sys.stderr,
                flush=True,
            )
            return


def _finite(weights: object) -> bool:
    """Say whether every floating-point weight in a tree is a finite number."""
    import jax
    import jax.numpy as jnp

    return all(
        bool(jnp.isfinite(leaf).all())
        for leaf in jax.tree.leaves(weights)
        if jnp.issubdtype(jnp.result_type(leaf), jnp.inexact)
    )


def _digest(policy: Policy) -> str:
    """Return the digest of a policy's weights, as its model file records it."""
    from marl_battlegrounds.evaluation.recording_identity import tree_digest

    return tree_digest(policy.variables)


def _saved_digest(path: Path) -> str:
    """Return the digest of the weights that a model file names; checks no weights."""
    with zipfile.ZipFile(path) as file:
        return str(json.loads(file.read("model.json"))["actor_digest"])


def chosen_model(folder: str | os.PathLike[str]) -> Path:
    """Return the model to enter from one run's folder, also while it trains.

    Parameters
    ----------
    folder : str or os.PathLike
        The folder that ``ENTRY_OUTPUT`` named for the run: a run of the built-in
        trainer or the files of ``save_model``.

    Returns
    -------
    Path
        A model file or a saved actor folder; ``load_method(str(path))`` loads
        both. For ``save_model`` it is the model saved with ``chosen=True``, else
        the last one. For the built-in trainer it is ``training.current_choice``.

    Raises
    ------
    ValueError
        The folder holds no model to enter yet, or its records are damaged.

    Examples
    --------
    >>> import marl_battlegrounds as marl_bgs
    >>> from marl_battlegrounds import entry
    >>> run = "runs/entry/seed-232735"
    >>> method = marl_bgs.load_method(str(entry.chosen_model(run)))  # doctest: +SKIP
    """
    source = Path(folder)
    own = _own_models(source)
    if own is not None:
        return own.models[own.chosen]
    from marl_battlegrounds.training import current_choice

    choice = current_choice(source) if (source / "run_details.json").is_file() else None
    if choice is None:
        raise ValueError(f"{source} holds no model to enter yet; train longer first.")
    return choice


def _model_files(folder: Path) -> list[Path]:
    """Return the files in ``folder`` that are named like a saved model."""
    return [path for path in folder.glob("step-*.zip") if path.is_file()]


def _file_step(name: str) -> int:
    """Return the game steps in a name such as ``step-005_324_800.zip``.

    Raises ValueError when the name has another form.
    """
    match = _MODEL_FILE.fullmatch(name)
    if match is None:
        raise ValueError(f"{name!r} is not a name like step-005_324_800.zip")
    return int("".join(match.groups()))


def _own_models(folder: Path) -> _Run | None:
    """Return every model file in ``folder`` and the chosen one; None without any.

    Without ``chosen.txt`` the last model counts as chosen. Raises ValueError when
    a model file has a wrong name or ``chosen.txt`` names no file of the folder.
    """
    saves = {_file_step(path.name): path for path in _model_files(folder)}
    if not saves:
        return None
    note = folder / _CHOSEN_FILE
    if not note.is_file():
        return _Run(saves, max(saves))
    chosen = _file_step(note.read_text(encoding="utf-8").strip())
    if chosen not in saves:
        raise ValueError(f"{_CHOSEN_FILE} names a model that is not in the folder")
    return _Run(saves, chosen)


def _read_run(folder: Path, seed: int, *, finished: bool = True) -> _Run:
    """Pick the models to send from one seed's folder.

    They are the first model in each stretch of STEPS_PER_MODEL steps, which
    is the one saved before training for the first stretch, and the chosen
    model; also the last one, if only the untrained model would be left. Reads
    names and small records only; no model is opened. Gaps are not an error here
    (see _Run.missing). ``finished=False`` reads a built-in run that was stopped,
    with the choice it has so far.

    Raises
    ------
    ValueError
        The folder is missing or holds no models; a model file has a wrong
        name; ``chosen.txt`` names no model of the folder; or the built-in run is
        not finished, has no choice yet, is damaged or used another seed.
    """
    if not folder.is_dir():
        raise ValueError("folder missing")
    details = folder / "run_details.json"
    run = _own_models(folder)
    if run is None and details.is_file():
        from marl_battlegrounds.training import load_run
        from marl_battlegrounds.training._run_io import (
            _EXPORT_STEP,  # pyright: ignore[reportPrivateUsage]
        )

        try:
            used = json.loads(details.read_text(encoding="utf-8"))["config"]["seed"]
            if used != seed:
                raise ValueError(f"this run used seed {used}")
            if finished:
                result = load_run(folder)
                actor = result.selected_actor or result.final_actor
            else:
                actor = chosen_model(folder)
            saves: dict[int, Path] = {}
            # The chosen actor comes last: it wins over another save of its step.
            for path in (*(folder / "actors").iterdir(), actor):
                if match := _EXPORT_STEP.search(path.name):
                    saves[int(match[1])] = path
            run = _Run(saves, next(s for s, path in saves.items() if path == actor))
        except (KeyError, TypeError, StopIteration) as error:
            raise ValueError(f"the saved run is damaged ({error!r})") from error
    if run is None:
        raise ValueError("no models in the folder")
    first: dict[int, int] = {}
    for step in sorted(run.models):
        first.setdefault(step // STEPS_PER_MODEL, step)
    picked = {*first.values(), run.chosen}
    if picked == {0}:
        picked.add(max(run.models))
    return _Run({step: run.models[step] for step in sorted(picked)}, run.chosen)


def _to_enter(folder: Path, run: _Run) -> str:
    """Name the model of a run that is entered, in one sentence."""
    text = f"The one to enter is {run.models[run.chosen].name}"
    if _model_files(folder) and not (folder / _CHOSEN_FILE).is_file():
        text += ", the last one, because none was saved with chosen=True"
    elif run.chosen == 0:
        text += ", the untrained model: the run chose the one from before training"
    return f"{text}."


def _own_faults(run: _Run) -> list[str]:
    """Load every model of a loop of one's own and name what is wrong with them.

    ``run`` holds a model at step 0. Raises ValueError when a file does not load.
    """
    for path in run.models.values():
        _write_model(path, None)
    digests = {step: _saved_digest(path) for step, path in run.models.items()}
    if set(digests.values()) == {digests[0]}:
        return [
            "every saved model still has the weights from before training; make the "
            "Policy anew from the current weights after every update (if your method "
            "trains the actor later, check with a longer --train-minutes)"
        ]
    return [
        f"the weights at step {step:,} hold nan or infinity"
        for step in sorted({run.chosen, max(run.models)})
        if _is_broken(run.models[step])
    ]


def _is_broken(path: Path) -> bool:
    """Say whether the weights in a model file hold nan or infinity."""
    from marl_battlegrounds.portable_models import load_portable_model

    return not _finite(load_portable_model(path).variables)


def _check_saves(  # pyright: ignore[reportUnusedFunction] - entry check's child
    folder: Path, seed: int
) -> dict[str, object]:
    """Test what a short run saved by the rules of ``pack_entry``.

    ``entry check`` calls it in a child process on the run it stopped.

    Returns
    -------
    dict
        ``choice``, the path of the model to enter, or None when a built-in run
        has not chosen one yet; ``newest``, the game steps of its last model;
        ``detail``, one sentence for the report; and ``fault``, what keeps this
        run from being entered, or "".
    """
    result: dict[str, object] = {"choice": None, "newest": 0, "detail": "", "fault": ""}
    try:
        own = _own_models(folder)
        if own is None and (folder / "run_details.json").is_file():
            from marl_battlegrounds.training import current_choice

            if current_choice(folder) is None:
                return result
        run = _read_run(folder, seed, finished=False)
        faults = run.missing()
        if own is not None and not faults:
            faults = _own_faults(own)
    except (ValueError, OSError) as error:
        faults = [str(error)]
        if not _model_files(folder):
            faults.append(
                "if your program changes its working folder, ENTRY_OUTPUT, which "
                "counts from the top of the repository, names another place"
            )
        return {**result, "fault": f"{'; '.join(faults)}. {_SAVE}"}
    if faults:
        return {**result, "fault": f"{'; '.join(faults)}. {_SAVE}"}
    choice = run.models[run.chosen]
    newest = max(run.models)
    detail = (
        f"The run saved {len(run.models)} models to send so far, up to {newest:,} game "
        f"steps. {_to_enter(folder, run)}"
    )
    return {**result, "choice": str(choice), "newest": newest, "detail": detail}


def _write_model(source: Policy | Path, target: Path | None) -> None:
    """Write one model to ``target`` and check that it loads and is clean.

    ``source`` is a model file, which is copied, or a ``Policy`` or a saved actor
    folder, which is exported. With ``target=None`` a model file is only checked.
    The file gets its name only when it passed, so a refused one leaves nothing.

    Raises
    ------
    ValueError
        The model cannot be exported, the file is not a portable model file,
        or it names a folder or GPU of this computer.
    OSError
        Reading or writing failed.
    """
    from marl_battlegrounds.portable_models import export_model, load_portable_model
    from marl_battlegrounds.released_models import (
        _local_path_findings,  # pyright: ignore[reportPrivateUsage]
    )

    if target is None:
        assert isinstance(source, Path)
        written = source
    else:
        written = target.with_name(f".unchecked-{target.name}")
    try:
        if target is not None:
            if isinstance(source, Path) and source.is_file():
                shutil.copyfile(source, written)
            else:
                export_model(source, written)
        load_portable_model(written)
        findings = _local_path_findings(written.name, written.read_bytes())
        if findings:
            raise ValueError(f"the file names {' and '.join(findings)}")
        if target is not None:
            written.replace(target)
    finally:
        if target is not None:
            written.unlink(missing_ok=True)


def _write_chosen(  # pyright: ignore[reportUnusedFunction] - entry train and pack
    source: Policy | Path, target: Path
) -> None:
    """Write the model to enter like _write_model; refuse nan and infinity in it."""
    _write_model(source, target)
    if _is_broken(target):
        raise ValueError("the model to enter holds nan or infinity in its weights")
