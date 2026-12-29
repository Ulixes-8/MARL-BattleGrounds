"""Train an entry's ten runs and pack their models into one folder to upload.

The command line calls ``train_entry`` (``python -m marl_battlegrounds entry
train``) and ``pack_entry`` (``entry pack``). This module owns the layout of the
finished folder and the rule that all ten runs are complete (``missing_models``).
``_entry_models`` owns which models one run must hold and how its folder is read.
``entry`` owns the season's ten seeds, ``entry.yaml``, the names of the runs'
folders, the Git checks and the submission form.

Every seed's run is one folder, such as ``seed-232735``, inside the ``output``
folder that ``entry.yaml`` names. It holds either a run of the built-in
trainer, or what ``entry.save_model`` writes: models such as
``step-005_324_800.zip`` and ``chosen.txt`` with the file name of the chosen one.
Model files win when a folder holds both, so a built-in run that
``export_model`` refuses can bring its own files.
``train_entry`` adds ``commit.txt``, the commit that trained the run.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from marl_battlegrounds._entry_models import (
    _SAVE,  # pyright: ignore[reportPrivateUsage]
    _missing,  # pyright: ignore[reportPrivateUsage]
    _read_run,  # pyright: ignore[reportPrivateUsage]
    _Run,  # pyright: ignore[reportPrivateUsage]
    _to_enter,  # pyright: ignore[reportPrivateUsage]
    _write_chosen,  # pyright: ignore[reportPrivateUsage]
    _write_model,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.entry import (
    _EXPORT_CODE,  # pyright: ignore[reportPrivateUsage]
    SEASON,
    SEEDS,
    _Entry,  # pyright: ignore[reportPrivateUsage]
    _last_json,  # pyright: ignore[reportPrivateUsage]
    _package_version,  # pyright: ignore[reportPrivateUsage]
    _ready_entry,  # pyright: ignore[reportPrivateUsage]
    _run_variables,  # pyright: ignore[reportPrivateUsage]
    _stop_signals_interrupt,  # pyright: ignore[reportPrivateUsage]
    _tail,  # pyright: ignore[reportPrivateUsage]
)

MODELS_FOLDER = "models"
"""The folder ``pack_entry`` writes beside the runs, in the entry's output folder."""

_CARD = """\
---
license: apache-2.0
---

# {method}

A MARL-BattleGrounds leaderboard entry: {written}. The code is
[this commit]({code}/tree/{commit}). Load a downloaded model with
`marl_battlegrounds.load_method(path)`, version {marl_battlegrounds} or later.
"""
_COMMIT_FILE = "commit.txt"


def missing_models(rows: Iterable[Mapping[str, str]]) -> list[str]:
    """Name every model that a ``saves.csv`` lacks, over all ten seeds.

    Parameters
    ----------
    rows : iterable of mapping
        The table's rows as ``csv.DictReader`` gives them. ``seed``, ``step``
        and ``chosen`` (``True`` or ``False``) are read; other columns are not.

    Returns
    -------
    list of str
        One line for each gap, such as ``"seed-232735: no model saved from 45
        to 50 million steps"`` or ``"seed-238987: no models"``. Empty when the
        ten runs are complete.

    Raises
    ------
    KeyError
        A row has no ``seed``, ``step`` or ``chosen``.
    ValueError
        A seed or step is not a whole number.

    Examples
    --------
    >>> from marl_battlegrounds.entry import SEEDS
    >>> from marl_battlegrounds.entry_runs import missing_models
    >>> rows = [
    ...     {"seed": str(seed), "step": step, "chosen": str(step != "0")}
    ...     for seed in SEEDS[:-1]
    ...     for step in ("0", "4096000")
    ... ]
    >>> missing_models(rows)
    ['seed-970858: no models']
    """
    runs: dict[int, dict[int, bool]] = {seed: {} for seed in SEEDS}
    for row in rows:
        saves = runs.setdefault(int(row["seed"]), {})
        saves[int(row["step"])] = row["chosen"] == "True"
    return [
        f"seed-{seed}: {line}"
        for seed, saves in sorted(runs.items())
        for line in (
            _missing(saves) if seed in SEEDS else [f"not a seed of Season {SEASON}"]
        )
    ]


def train_entry(path: str | os.PathLike[str] = ".", *, seed: int | None = None) -> None:
    """Train an entry's runs, one after another, with the season's ten seeds.

    Each run is the ``train`` command of ``entry.yaml``, started at the top of
    the repository with two environment variables: ``ENTRY_SEED``, the run's
    seed, and ``ENTRY_OUTPUT``, the folder it saves into, for example
    ``runs/entry/seed-232735``.

    Parameters
    ----------
    path : str or os.PathLike, default="."
        A folder inside the entry's Git repository.
    seed : int or None, default=None
        Train only this one of ``entry.SEEDS``, for example one on each of
        several cards. None trains all ten and skips the finished ones, so the same
        command goes on after a stop.

    Raises
    ------
    ValueError
        ``seed`` is not one of the season's; the entry is not ready to submit
        (see ``entry.submit_entry``), because a repair after training would
        mean training again; the entry is Scripted, so it trains nothing; a
        run's folder holds an unfinished run; another commit trained one of the
        ten runs; or a run ended without all the models that an entry sends or
        with a chosen model that cannot be exported.
    FileNotFoundError
        There is no ``entry.yaml`` at the top of the repository.
    RuntimeError
        The train command failed, or Git is not installed or failed.

    Notes
    -----
    The train command's output goes to this process's own output. When a run
    has ended, its models are checked by name and the chosen one is exported
    once, so a fault shows after the first run. Then ``commit.txt`` in its
    folder records the commit that trained it, which marks the run as finished.
    No time limit applies here.

    Examples
    --------
    >>> from marl_battlegrounds import entry_runs
    >>> entry_runs.train_entry("my-entry", seed=232735)  # doctest: +SKIP
    """
    if seed is not None and seed not in SEEDS:
        raise ValueError(f"Season {SEASON}'s seeds are {SEEDS}, not {seed}")
    root, commit, entry, _ = _ready_entry(path)
    if not entry.trains:
        raise ValueError("A Scripted entry trains nothing. Run entry pack.")
    waiting: list[int] = []
    for each in SEEDS:
        folder = root / _run_variables(entry.output, each)["ENTRY_OUTPUT"]
        trained = _trained_by(folder)
        if trained == commit:
            print(f"seed-{each}: already trained", flush=True)
        elif trained:
            raise ValueError(
                f"seed-{each}: {_other_commit(trained, commit)}. All ten runs need "
                f"one commit: to train this one again, delete {folder}."
            )
        elif seed in (None, each):
            if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
                raise ValueError(
                    f"{folder} holds an unfinished run. Delete it, then train seed "
                    f"{each} again."
                )
            waiting.append(each)
    print(
        f"Training with the seeds of Season {SEASON}. Every season has new ones, "
        "which come with a newer marl-battlegrounds.",
        flush=True,
    )
    for each in waiting:
        variables = _run_variables(entry.output, each)
        folder = root / variables["ENTRY_OUTPUT"]
        print(f"seed-{each}: training into {folder}", flush=True)
        done = subprocess.run(
            ["/bin/sh", "-c", entry.train],
            cwd=root,
            env={**os.environ, **variables},
            check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"seed-{each}: the train command failed (exit code {done.returncode})."
            )
        try:
            run = _read_run(folder, each)
            missing = run.missing() or _packing_fault(run.models[run.chosen])
        except (ValueError, OSError) as error:
            raise ValueError(_incomplete([f"seed-{each}: {error}"])) from error
        if missing:
            raise ValueError(_incomplete(f"seed-{each}: {line}" for line in missing))
        (folder / _COMMIT_FILE).write_text(commit + "\n", encoding="utf-8")
        print(f"seed-{each}: finished. {_to_enter(folder, run)}", flush=True)


def _trained_by(folder: Path) -> str:
    """Return the commit that trained the finished run in ``folder``, else ""."""
    note = folder / _COMMIT_FILE
    return note.read_text(encoding="utf-8").strip() if note.is_file() else ""


def _other_commit(trained: str, commit: str) -> str:
    """Say that ``trained`` is not ``commit``, and how to go back to it."""
    return (
        f"trained by commit {trained}, but this folder is at {commit} "
        f"(go back with git checkout {trained})"
    )


def _incomplete(lines: Iterable[str]) -> str:
    """Return the message for runs that lack models: the lines, then the rule."""
    return "\n".join(
        [
            "These runs are not complete:",
            *lines,
            _SAVE,
        ]
    )


def _packing_fault(source: Path) -> list[str]:
    """Try to pack one model and return the fault as one line; empty when it works.

    Runs in a child process without a GPU. JAX would otherwise keep most of the
    card's memory in this process, and the next training run would not fit.
    """
    code = (
        "import sys; from pathlib import Path; "
        "from marl_battlegrounds._entry_models import _write_chosen; "
        "_write_chosen(Path(sys.argv[1]), Path(sys.argv[2]))"
    )
    with tempfile.TemporaryDirectory() as work:
        done = subprocess.run(
            [sys.executable, "-P", "-c", code, str(source), f"{work}/chosen.zip"],
            env={**os.environ, "JAX_PLATFORMS": "cpu"},
            capture_output=True,
            text=True,
            check=False,
        )
    if done.returncode == 0:
        return []
    return [f"the chosen model cannot be packed: {_tail(done.stderr, 1)}"]


def _write_runs(output: Path, commit: str, folder: Path) -> str:
    """Write every seed's models and ``saves.csv`` into ``folder``.

    ``output`` holds the ten runs, and ``commit`` is the one that must have
    trained them. Checks that all runs are complete before it writes the first
    model, then prints one line for each seed.

    Returns
    -------
    str
        What was written, for example ``"10 runs, 517 models"``.

    Raises
    ------
    ValueError
        A run is not complete, or another commit trained it: one line for each
        problem, over all seeds. Or a model cannot be written, or two runs hold
        the same last model or chose the same trained one.
    """
    runs: dict[int, _Run] = {}
    problems: list[str] = []
    print("Reading the ten runs. This can take a few minutes.", flush=True)
    for seed in SEEDS:
        source = output / f"seed-{seed}"
        try:
            runs[seed] = _read_run(source, seed)
            lines = runs[seed].missing()
            trained = _trained_by(source)
            if not trained:
                lines.append(
                    f"no {_COMMIT_FILE}; entry train writes it when a run ends"
                )
            elif trained != commit:
                lines.append(_other_commit(trained, commit))
        except (ValueError, OSError) as error:
            lines = [str(error)]
        problems += [f"seed-{seed}: {line}" for line in lines]
    if problems:
        raise ValueError(_incomplete(problems))
    with (folder / "saves.csv").open("w", encoding="utf-8", newline="") as table:
        rows = csv.writer(table, lineterminator="\n")
        rows.writerow(("seed", "step", "chosen", "file", "bytes", "sha256"))
        owners: dict[frozenset[tuple[str, str]], int] = {}
        for seed, run in runs.items():
            (folder / f"seed-{seed}").mkdir()
            for step, source in run.models.items():
                name = f"seed-{seed}/step-{step:011_}.zip"
                try:
                    write = _write_chosen if step == run.chosen else _write_model
                    write(source, folder / name)
                except ValueError as error:
                    raise ValueError(f"{name}: {error}") from error
                data = (folder / name).read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                rows.writerow((seed, step, step == run.chosen, name, len(data), digest))
            start, chosen, last = (
                _parts(folder / f"seed-{seed}/step-{step:011_}.zip")
                for step in (min(run.models), run.chosen, max(run.models))
            )
            # Runs may start from one released model and choose it, also a later save.
            for parts in {last} | ({chosen} - {start}):
                twin = owners.setdefault(parts, seed)
                if twin != seed:
                    raise ValueError(
                        f"seed-{twin} and seed-{seed} hold the same trained model. "
                        "Your train command must use ENTRY_SEED, so that every run is "
                        "a new one"
                    )
            print(
                f"seed-{seed}: {len(run.models)} models, chosen at {run.chosen:,} "
                "steps",
                flush=True,
            )
    return f"{len(runs)} runs, {sum(len(run.models) for run in runs.values())} models"


def _parts(path: Path) -> frozenset[tuple[str, str]]:
    """Return the digests of a model file's program, weights and memory.

    The part with the model's name is left out: a loop may write the seed there.
    """
    with zipfile.ZipFile(path) as file:
        parts: dict[str, str] = json.loads(file.read("model.json"))["parts"]
    return frozenset(item for item in parts.items() if item[0] != "actor_details.json")


def _write_script(root: Path, entry: _Entry, target: Path) -> str:
    """Export a system written by hand to ``target`` and check the file.

    Its ``load`` function runs in a child process at the top of the repository,
    where ``entry check`` runs it too.

    Returns
    -------
    str
        ``"1 model"``, for the closing line.

    Raises
    ------
    ValueError
        ``load`` failed, or the file is not clean.
    """
    exported = target.with_suffix(".export")
    done = subprocess.run(
        [sys.executable, "-c", _EXPORT_CODE, entry.load, str(exported)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    result = _last_json(done.stdout)
    if done.returncode or result is None:
        raise ValueError(f"Exporting {entry.load} failed:\n{_tail(done.stderr)}")
    _write_model(exported, target)
    exported.unlink()
    return "1 model"


def pack_entry(path: str | os.PathLike[str] = ".") -> Path:
    """Build the folder of models that an entry uploads, and check every file.

    For each of the ten runs it picks the model saved before training, the
    first one in each later stretch of 5 million game steps and the chosen
    one. An entry whose ``entry_type`` is Scripted trains nothing, so its
    folder holds the one model that ``load`` returns.

    Parameters
    ----------
    path : str or os.PathLike, default="."
        A folder inside the entry's Git repository. The runs are read from the
        ``output`` folder in its ``entry.yaml``, one folder for each seed.

    Returns
    -------
    Path
        The new ``models`` folder in the output folder, ready to upload. It
        holds ``README.md``, ``config.json`` (the method, its type,
        code address, commit and package version) and, for trained entries,
        ``saves.csv`` (one row for each model) and one folder for each seed. A
        scripted entry has ``script.zip`` instead of the last two.

    Raises
    ------
    ValueError
        The runs are not complete or another commit trained them, with one
        line for each problem; a model cannot be exported or loaded, or names
        a folder of this computer; the entry is not ready to
        submit (see ``entry.submit_entry``); or ``models`` exists and
        is not an empty folder.
    FileNotFoundError
        There is no ``entry.yaml`` at the top of the repository.
    RuntimeError
        Git is not installed, or a Git command failed.

    Notes
    -----
    Reads the runs and changes nothing in them. When it fails or is stopped, it
    removes the ``models`` folder it began. Nothing is uploaded: it prints the
    upload command. Every run must have been trained by the repository's last
    commit, which ``config.json`` names. Runs trained with the built-in trainer
    need the training extra.

    Examples
    --------
    >>> from marl_battlegrounds import entry_runs
    >>> folder = entry_runs.pack_entry("my-entry")  # doctest: +SKIP
    """
    root, commit, entry, code = _ready_entry(path)
    folder = root / entry.output / MODELS_FOLDER
    if folder.is_symlink() or (
        folder.exists() and (not folder.is_dir() or any(folder.iterdir()))
    ):
        raise ValueError(
            f"{folder} is not an empty folder. Move or delete it, then pack again."
        )
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with _stop_signals_interrupt():
            if entry.trains:
                written = _write_runs(root / entry.output, commit, folder)
            else:
                written = _write_script(root, entry, folder / "script.zip")
            config = {
                "method": entry.name,
                "entry_type": entry.entry_type.lower(),
                "code": code,
                "commit": commit,
                "marl_battlegrounds": _package_version(),
            }
            (folder / "config.json").write_text(
                json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            card = _CARD.format(written=written, **config)
            (folder / "README.md").write_text(card, encoding="utf-8")
    except BaseException:
        shutil.rmtree(folder)
        raise
    size = sum(file.stat().st_size for file in folder.rglob("*") if file.is_file())
    amount = f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.1f} MB"
    print(f"Ready to upload: {written}, {amount}.")
    print(
        "Next:\n"
        f"  cd {shlex.quote(str(root))}\n"
        "  uv run hf auth login    # once\n"
        f"  uv run hf upload <your-name>/{entry.repo} "
        f"{shlex.quote(f'{entry.output}/{MODELS_FOLDER}')} .\n"
        "  uv run python -m marl_battlegrounds entry submit "
        f"--models <your-name>/{entry.repo}"
    )
    return folder
