"""Check entry train and entry pack in marl_battlegrounds.entry_runs.

save_model gives a loop's models the right names in ENTRY_OUTPUT, keeps the first
one of every stretch and skips the rest. The newest model saved with chosen=True
counts, else the last one. It refuses a run that could not be entered at the first
wrong call: no model before training, a stretch without one, or another run's
folder. entry check tests a short run by the same rules, for a loop of one's own
and for the built-in trainer. The example loop passes them unchanged.

The entries here are real Git repositories made by new_entry, pushed to a local
remote, whose train command is a small shell loop. It writes portable model
files into ENTRY_OUTPUT and names the chosen one in chosen.txt.

train_entry starts the command once for each of the season's ten seeds with
that seed in ENTRY_SEED and its own folder in ENTRY_OUTPUT, marks a finished run
with the commit that trained it, skips finished runs and trains one seed on
request. It stops at the first run that fails, lacks a model or chose one that
cannot be packed. That is tried in a child process without the GPU, so the card
stays free for the next run; most tests here skip that slow child. train_entry
refuses a folder with an unfinished run, another seed and a Scripted entry. A
run of an earlier commit stops it before it trains anything. train_entry,
pack_entry and submit_entry all refuse the unchanged starter, uncommitted or
unpushed work, an output folder that Git does not ignore and a commit without a
passed entry check, because each repair is a new commit. An output folder may
have spaces in its name or be a link to another disk.

pack_entry copies or exports the step-0 model, the first one of each later
stretch of 5 million steps and the chosen one, and writes saves.csv, config.json
and README.md; every row matches its file. It names each gap of every seed in
one message: a missing folder, step-0 model, stretch, chosen model or commit, a
misnamed file and a run of another commit or seed. It refuses a broken file, one
that names a local folder and a packed folder that is not an empty folder. After
a failure or a stop signal no packed folder is left. The entry's own code folder
named models is never touched. A Scripted entry packs the one Policy that load
returns. A built-in run brings its saved actors, and the selected one wins over
the final one.

missing_models applies the same rule to the rows of a saves.csv. A stretch
starts at its multiple of 5 million steps and ends before the next.
"""

# pyright: reportPrivateUsage=false

import csv
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import warnings
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from examples.your_method import entry_loop
from jax.experimental import io_callback

import marl_battlegrounds as marl_bgs
from marl_battlegrounds import (
    _entry_models,
    entry,
    entry_runs,
    released_models,
    training,
)
from marl_battlegrounds._cli import main
from marl_battlegrounds.evaluation.policy_execution import PolicyTree, SystemInput
from marl_battlegrounds.policies.actor import ActorAction

PACKING_FAULT = entry_runs._packing_fault
RUNS = [f"runs/entry/seed-{seed}" for seed in entry.SEEDS]
PACKED = "runs/entry/models"
LOOP = """\
echo "$ENTRY_SEED $ENTRY_OUTPUT" >> runs/started.txt
mkdir -p "$ENTRY_OUTPUT"
for step in 000_000_000 004_000_000 005_100_000 009_000_000 012_000_000; do
    cp tiny.zip "$ENTRY_OUTPUT/step-$step.zip"
done
for step in 009_000_000 012_000_000; do
    model="$ENTRY_OUTPUT/step-$step.zip"
    if [ -e "$model" ]; then cp "last-$ENTRY_SEED.zip" "$model"; fi
done
echo step-009_000_000.zip > "$ENTRY_OUTPUT/chosen.txt"
"""
POLICY = """\
import jax.numpy as jnp
import marl_battlegrounds as marl_bgs
from marl_battlegrounds.policies.actor import ActorAction

def still(variables, carry, actor_input, mask, key):
    zero = jnp.int32(0)
    return ActorAction(zero, zero, zero), carry

def load():
    return marl_bgs.Policy(
        "still", still, variables={}, initial_carry=jnp.zeros((1,), jnp.float32)
    )
"""


def _git(folder: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=folder, capture_output=True, text=True, check=True
    ).stdout.strip()


def _commit(folder: Path, push: bool = True) -> None:
    _git(folder, "add", "-A")
    _git(folder, "commit", "--quiet", "-m", "Change my entry")
    if push:
        _git(folder, "push", "--quiet", "origin", "HEAD")
        _pass(folder)


def _pass(folder: Path) -> None:
    records = folder / ".git/marl-bgs-entry-check"
    records.mkdir(exist_ok=True)
    commit = _git(folder, "rev-parse", "HEAD")
    (records / f"{commit}.json").write_text('{"passed": true}')


def _set(folder: Path, **change: object) -> None:
    path = folder / "entry.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **change}))


def _still(
    variables: object, carry: object, actor: object, mask: object, key: object
) -> tuple[ActorAction, object]:
    return ActorAction(jnp.int32(0), jnp.int32(0), jnp.int32(0)), carry


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    policy = marl_bgs.Policy(
        "tiny",
        _still,
        variables={},
        initial_carry=jnp.zeros((1,), jnp.float32),
    )
    return marl_bgs.export_model(policy, tmp_path_factory.mktemp("model") / "tiny.zip")


def _ends(path: Path, memory: float, name: str = "tiny") -> Path:
    carry = jnp.full((1,), memory, jnp.float32)
    policy = marl_bgs.Policy(name, _still, variables={}, initial_carry=carry)
    return marl_bgs.export_model(policy, path)


@pytest.fixture(scope="module")
def last_models(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    made = tmp_path_factory.mktemp("last")
    return [
        _ends(made / f"last-{seed}.zip", number + 1.0)
        for number, seed in enumerate(entry.SEEDS)
    ]


@pytest.fixture
def folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: Path,
    last_models: list[Path],
) -> Path:
    config = tmp_path / "gitconfig"
    config.write_text("[user]\n\tname = Test\n\temail = test@example.com\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    which = shutil.which

    def without_uv(name: str) -> str | None:
        return None if name == "uv" else which(name)

    monkeypatch.setattr(entry.shutil, "which", without_uv)

    def no_fault(source: Path) -> list[str]:
        return []

    monkeypatch.setattr(entry_runs, "_packing_fault", no_fault)
    made = entry.new_entry(tmp_path / "my-entry", name="My Loop")
    _set(made, train="sh loop.sh")
    (made / "loop.sh").write_text(LOOP)
    shutil.copyfile(model, made / "tiny.zip")
    for last in last_models:
        shutil.copyfile(last, made / last.name)
    (made / "models").mkdir()
    (made / "models/network.py").write_text("WIDTH = 64\n")
    (made / "runs").mkdir()
    _git(tmp_path, "init", "--quiet", "--bare", "remote.git")
    _git(made, "remote", "add", "origin", str(tmp_path / "remote.git"))
    _commit(made)
    return made


@pytest.fixture
def trained(folder: Path) -> Path:
    entry_runs.train_entry(folder)
    return folder


def test_train_then_pack(
    trained: Path, model: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    started = (trained / "runs/started.txt").read_text().splitlines()
    assert started == [f"{s} {run}" for s, run in zip(entry.SEEDS, RUNS, strict=True)]
    assert len(set(entry.SEEDS)) == 10
    commit = _git(trained, "rev-parse", "HEAD")
    assert (trained / RUNS[6] / "commit.txt").read_text() == f"{commit}\n"
    entry_runs.train_entry(trained)
    assert len((trained / "runs/started.txt").read_text().splitlines()) == 10

    capsys.readouterr()
    packed = entry_runs.pack_entry(trained)
    printed = capsys.readouterr().out
    assert "Ready to upload: 10 runs, 40 models" in printed
    assert f"uv run hf upload <your-name>/my-loop {PACKED} ." in printed
    assert "entry submit --models <your-name>/my-loop" in printed
    assert packed == trained / PACKED
    assert [file.name for file in (trained / "models").iterdir()] == ["network.py"]
    with (packed / "saves.csv").open(newline="") as table:
        rows = list(csv.DictReader(table))
    assert [
        (row["step"], row["chosen"], row["file"])
        for row in rows
        if row["seed"] == str(entry.SEEDS[2])
    ] == [
        ("0", "False", f"seed-{entry.SEEDS[2]}/step-000_000_000.zip"),
        ("5100000", "False", f"seed-{entry.SEEDS[2]}/step-005_100_000.zip"),
        ("9000000", "True", f"seed-{entry.SEEDS[2]}/step-009_000_000.zip"),
        ("12000000", "False", f"seed-{entry.SEEDS[2]}/step-012_000_000.zip"),
    ]
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    same = [row for row in rows if int(row["step"]) < 9_000_000]
    assert {row["sha256"] for row in same} == {digest}
    assert {row["bytes"] for row in same} == {str(model.stat().st_size)}
    assert len({row["sha256"] for row in rows}) == 11
    files = {path.relative_to(packed).as_posix() for path in packed.rglob("*.zip")}
    assert files == {row["file"] for row in rows}
    assert entry_runs.missing_models(rows) == []
    config = json.loads((packed / "config.json").read_text())
    assert config["method"] == "My Loop"
    assert config["entry_type"] == "learned"
    assert config["commit"] == commit
    assert (packed / "README.md").read_text().startswith("---\nlicense: apache-2.0\n")
    assert _git(trained, "status", "--porcelain") == ""
    with pytest.raises(ValueError, match="is not an empty folder"):
        entry_runs.pack_entry(trained)


def test_pack_refuses_two_runs_that_hold_the_same_trained_model(trained: Path) -> None:
    last, chosen = (
        trained / RUNS[4] / f"step-{step}.zip"
        for step in ("012_000_000", "009_000_000")
    )
    _ends(last, 1.0, name="run of another seed")
    message = (
        f"seed-{entry.SEEDS[0]} and seed-{entry.SEEDS[4]} hold the same trained model"
    )
    with pytest.raises(ValueError, match=f"{message}.*ENTRY_SEED"):
        entry_runs.pack_entry(trained)

    def other(
        variables: object, carry: object, actor: object, mask: object, key: object
    ) -> tuple[ActorAction, object]:
        return ActorAction(jnp.int32(1), jnp.int32(0), jnp.int32(0)), carry

    carry = jnp.full((1,), 1.0, jnp.float32)
    own = marl_bgs.Policy("tiny", other, variables={}, initial_carry=carry)
    marl_bgs.export_model(own, last)  # equal numbers in another program
    shutil.copyfile(trained / RUNS[0] / chosen.name, chosen)
    with pytest.raises(ValueError, match=message):
        entry_runs.pack_entry(trained)
    assert not (trained / PACKED).exists()

    for step in ("000_000_000", "005_100_000"):  # five seeds choose one starting model
        for name in RUNS[:5]:
            (trained / name / "chosen.txt").write_text(f"step-{step}.zip")
        shutil.rmtree(entry_runs.pack_entry(trained))


@pytest.mark.parametrize(
    ("name", "content", "line"),
    [
        (".", None, "folder missing"),
        (
            "chosen.txt",
            "step-006_000_000.zip",
            "chosen.txt names a model that is not in the folder",
        ),
        ("step-000_000_000.zip", None, "no model saved before training starts"),
        (
            "step-5100000.zip",
            "",
            "'step-5100000.zip' is not a name like step-005_324_800.zip",
        ),
        ("run_details.json", "{}", "the saved run is damaged (KeyError('config'))"),
        ("commit.txt", None, "no commit.txt"),
        (
            "commit.txt",
            "a" * 40,
            f"trained by commit {'a' * 40}, but this folder is at",
        ),
    ],
)
def test_pack_names_every_gap_and_writes_nothing(
    trained: Path, name: str, content: str | None, line: str
) -> None:
    file = trained / RUNS[3] / name
    if name == "run_details.json":
        for model_file in file.parent.glob("step-*.zip"):
            model_file.unlink()
    if content is not None:
        file.write_text(content)
    elif file.is_dir():
        shutil.rmtree(file)
    else:
        file.unlink()
    shutil.rmtree(trained / RUNS[8])
    with pytest.raises(ValueError) as refused:
        entry_runs.pack_entry(trained)
    lines = str(refused.value).splitlines()
    assert lines[1].startswith(f"seed-{entry.SEEDS[3]}: {line}")
    assert lines[2] == f"seed-{entry.SEEDS[8]}: folder missing"
    assert not (trained / PACKED).exists()


def test_pack_refuses_a_broken_file_and_a_local_folder(
    trained: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = trained / RUNS[9] / "step-012_000_000.zip"
    good = broken.read_bytes()
    broken.write_bytes(good[: len(good) // 2])
    with pytest.raises(
        ValueError, match=rf"seed-{entry.SEEDS[9]}/step-012_000_000\.zip"
    ):
        entry_runs.pack_entry(trained)
    assert not (trained / PACKED).exists()
    broken.write_bytes(good)

    def found(name: str, data: bytes) -> list[str]:
        return ["a folder on this computer: /home/sam/old"]

    monkeypatch.setattr(
        "marl_battlegrounds.released_models._local_path_findings", found
    )
    with pytest.raises(ValueError, match="names a folder on this computer"):
        entry_runs.pack_entry(trained)
    assert not (trained / PACKED).exists()


def test_a_stop_signal_leaves_no_packed_folder(
    trained: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stopped(source: Path, target: Path) -> None:
        os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(entry_runs, "_write_model", stopped)
    with pytest.raises(KeyboardInterrupt):
        entry_runs.pack_entry(trained)
    packed = trained / PACKED
    assert not packed.exists()
    packed.write_text("a file")
    with pytest.raises(ValueError, match="is not an empty folder"):
        entry_runs.pack_entry(trained)
    packed.unlink()
    packed.symlink_to(trained)
    with pytest.raises(ValueError, match="is not an empty folder"):
        entry_runs.pack_entry(trained)


def test_nothing_trains_before_the_entry_is_ready(folder: Path) -> None:
    def refused(message: str) -> None:
        for command in (
            entry_runs.train_entry,
            entry_runs.pack_entry,
            partial(entry.submit_entry, models="someone/my-loop"),
        ):
            with pytest.raises(ValueError, match=message):
                command(folder)
        assert not (folder / "runs/started.txt").exists()

    (folder / ".git/marl-bgs-entry-check").rename(folder.parent / "records")
    refused("has no passing check")
    (folder / "new.py").write_text("")
    refused("uncommitted changes")
    _commit(folder, push=False)
    refused("on no remote branch")
    (folder / ".gitignore").write_text("")
    _commit(folder)
    refused("Git does not ignore runs/entry")
    (folder / ".gitignore").write_text("runs/\n")
    _set(folder, train=entry._STARTER_TRAIN)
    _commit(folder)
    refused("This is the starter")


def test_one_seed_on_the_command_line(folder: Path) -> None:
    seed = entry.SEEDS[2]
    with pytest.raises(ValueError, match=r"Season 2's seeds are .* not 3"):
        entry_runs.train_entry(folder, seed=3)
    assert main(["entry", "train", str(folder), "--seed", str(seed)]) == 0
    assert (folder / "runs/started.txt").read_text() == f"{seed} {RUNS[2]}\n"


def test_a_chosen_model_that_cannot_be_packed_stops_the_first_run(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(entry_runs, "_packing_fault", PACKING_FAULT)
    (folder / "loop.sh").write_text(
        LOOP + 'echo broken > "$ENTRY_OUTPUT/step-009_000_000.zip"\n'
    )
    _commit(folder)
    fault = f"seed-{entry.SEEDS[0]}: the chosen model cannot be packed: ValueError"
    with pytest.raises(ValueError, match=fault):
        entry_runs.train_entry(folder)
    assert not (folder / RUNS[0] / "commit.txt").exists()
    assert not (folder / RUNS[1]).exists()


def test_the_check_after_a_run_leaves_the_card_free(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(source: Path, target: Path) -> None:
        raise AssertionError("JAX must not start in the process that trains")

    monkeypatch.setattr(entry_runs, "_packing_fault", PACKING_FAULT)
    monkeypatch.setattr(entry_runs, "_write_model", never)
    monkeypatch.setenv("JAX_PLATFORMS", "no-such-platform")
    entry_runs.train_entry(folder, seed=entry.SEEDS[0])
    assert (folder / RUNS[0] / "commit.txt").is_file()


def _policy(weight: float = 0.0, **change: object) -> marl_bgs.Policy:
    variables: dict[str, object] = {"weight": jnp.full((2,), weight, jnp.float32)}
    return marl_bgs.Policy(
        "still", _still, variables=change.get("variables", variables)
    )


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ENTRY_OUTPUT", str(tmp_path / "a run"))
    return tmp_path / "a run"


def _names(run: Path) -> list[str]:
    return sorted(path.name for path in run.iterdir())


def _check(run: Path) -> tuple[str, str]:
    checked = _entry_models._check_saves(run, 0)
    return str(checked["fault"]), str(checked["detail"])


def test_save_model_keeps_what_an_entry_sends(run: Path) -> None:
    entry.save_model(_policy(), 0)
    entry.save_model(_policy(), 0)
    # Weights that have not changed yet are skipped; the first changed ones are not.
    for step, weight in ((16_384, 0), (32_768, 1), (49_152, 2), (5_000_000, 3)):
        entry.save_model(_policy(weight), step)
    entry.save_model(_policy(4), np.int64(9_000_000))  # pyright: ignore[reportArgumentType]
    entry.save_model(_policy(5), 10_000_000)
    kept = [f"step-0{name}.zip" for name in ("00_000_000", "00_032_768")]
    kept += [f"step-0{name}.zip" for name in ("05_000_000", "10_000_000")]
    assert _names(run) == kept
    assert entry.chosen_model(run) == run / kept[3]
    fault, detail = _check(run)
    assert not fault and "the last one, because none was saved with chosen" in detail
    assert "saved 3 models to send so far, up to 10,000,000 game steps" in detail

    entry.save_model(_policy(6), 11_000_000, chosen=True)
    entry.save_model(_policy(4), 9_000_000, chosen=True)
    entry.save_model(_policy(7), 15_000_000)
    assert entry.chosen_model(run) == run / "step-009_000_000.zip"
    before = (run / kept[2]).stat().st_mtime_ns
    entry.save_model(_policy(3), 5_000_000, chosen=True)
    assert entry.chosen_model(run) == run / kept[2]
    assert (run / kept[2]).stat().st_mtime_ns == before
    assert not [name for name in _names(run) if name.startswith(".")]
    assert _check(run)[0] == ""


FULL = tuple(range(0, 250_000_001, 5_000_000))
PART = FULL[:4]
TAKEN = "counts as step {:,}. If it had trained for other steps"
PAST = "within 255,000,000 game steps. .* The one to enter is step-250_000_000.zip"
HOLE = "this run cannot be entered: no model saved from {} million steps"
BACK = "must grow with every update, over all stages .* pass chosen=True"


@pytest.mark.parametrize(
    ("saves", "steps", "weight", "chosen", "place", "warning"),
    [
        # A free step without a hole.
        (PART, 12_345_678, 99, True, 12_345_678, ""),
        (PART, 24_999_999, 99, True, 24_999_999, ""),
        (PART, 20_000_000, 99, False, 20_000_000, ""),
        (PART, 16_000_000, 99, False, None, ""),
        (FULL, 255_000_000, 99, False, 255_000_000, ""),
        # Its weights stand in a file already.
        (PART, 15_000_000, 3, True, 15_000_000, ""),
        (PART, 15_000_000, 1, True, 5_000_000, ""),
        (PART, -1, 1, True, 5_000_000, ""),
        (FULL, 255_000_001, 1, True, 5_000_000, ""),
        (PART, 300_000_000, 1, True, 5_000_000, ""),
        ((0,), 0, 0, True, 0, ""),
        (PART, 10_000_000, 2, False, None, ""),
        # Other weights have the step.
        (PART, 15_000_000, 99, True, 14_999_999, TAKEN.format(14_999_999)),
        (PART, 0, 99, True, 1, TAKEN.format(1)),
        (PART, 15_000_000, 99, False, None, "not kept, because .* pass chosen=True"),
        (PART, 10_000_000, 99, False, None, "not kept, because .* pass chosen=True"),
        # A hole: the true step, and the run cannot be entered.
        ((0,), 250_000_000, 99, True, 250_000_000, HOLE.format("5 to 250")),
        (FULL[:15], 250_000_000, 99, True, 250_000_000, HOLE.format("75 to 250")),
        # One update too many.
        (FULL, 255_000_001, 99, False, None, PAST),
        (FULL, 255_027_200, 99, True, None, PAST),
        (FULL, 259_999_999, 99, True, None, PAST),
        # A wrong count, in a run that is complete without this model.
        (PART, 260_000_000, 99, True, 14_999_999, TAKEN.format(14_999_999)),
        (PART, -1, 99, True, 14_999_999, TAKEN.format(14_999_999)),
    ],
)
def test_where_save_model_puts_a_model(
    run: Path,
    saves: tuple[int, ...],
    steps: int,
    weight: int,
    chosen: bool,
    place: int | None,
    warning: str,
) -> None:
    for number, step in enumerate(saves):
        entry.save_model(_policy(number), step)
    before = _names(run)
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        entry.save_model(_policy(weight), steps, chosen=chosen)
    assert len(shown) == bool(warning)
    for each in shown:
        assert re.search(warning, str(each.message)) and each.filename == __file__
    new: set[str] = set()
    if place is not None:
        new = {f"step-{place:011_}.zip"} | ({"chosen.txt"} if chosen else set())
        saved = _entry_models._saved_digest(run / f"step-{place:011_}.zip")
        assert saved == _entry_models._digest(_policy(weight))
    assert set(_names(run)) == {*before, *new}
    if chosen and place is not None:
        assert entry.chosen_model(run) == run / f"step-{place:011_}.zip"
    lacks = _entry_models._read_run(run, 0).missing()
    assert bool(lacks) == (warning.startswith("this run cannot") or saves == (0,))


@pytest.mark.parametrize(
    ("saves", "steps", "chosen", "line"),
    [
        ((), 16_384, False, "no model saved before training starts"),
        ((), 16_384, True, "no model saved before training starts"),
        # Below 5 million steps little is lost.
        ((0,), 0, False, BACK),
        ((0, 16_384), 16_384, False, BACK),
        (PART, 0, False, BACK),
        # Steps that go back.
        (PART, 14_999_999, False, BACK),
        # A hole.
        ((0,), 10_000_000, False, "no model saved from 5 to 10 million"),
        # Past the limit in a run that is not complete up to there.
        (PART, 255_000_001, False, "all parallel games, not the steps of agents"),
        (PART, 255_000_001, True, "all parallel games, not the steps of agents"),
        # A wrong count.
        (FULL, 260_000_000, False, "a model at 260,000,000 steps, but a run has 0"),
        (PART, -1, False, "a run has 0 to 255,000,000 game steps"),
        # No other step for the only trained model of a run.
        ((0,), 1_250_000_000, True, "a model at 1,250,000,000 steps"),
        ((0,), 255_000_001, True, "a model at 255,000,001 steps"),
        ((0,), -1, True, "a model at -1 steps"),
        ((0,), 0, True, "steps went from 0 to 0"),
    ],
)
def test_save_model_refuses_wrong_steps_at_once(
    run: Path, saves: tuple[int, ...], steps: int, chosen: bool, line: str
) -> None:
    for number, step in enumerate(saves):
        entry.save_model(_policy(number), step)
    before = _names(run) if saves else []
    with pytest.raises(ValueError, match=line):
        entry.save_model(_policy(99), steps, chosen=chosen)
    assert (_names(run) if run.exists() else []) == before


def test_a_run_with_a_hole_gives_a_chosen_model_no_other_step(run: Path) -> None:
    entry.save_model(_policy(), 0)
    with pytest.warns(UserWarning, match="no model saved from 5 to 75 million"):
        entry.save_model(_policy(1), 75_000_000, chosen=True)
    for steps in (75_000_000, 300_000_000):
        with pytest.raises(ValueError, match="no model saved from 5 to 75 million"):
            entry.save_model(_policy(2), steps, chosen=True)


def test_the_nearest_free_step_skips_the_taken_ones(run: Path) -> None:
    for step in (0, 1, 2, 5_000_000, 4_999_999):
        entry.save_model(_policy(step), step, chosen=step in (2, 4_999_999))
    for weight, steps, entered in ((7, 5_000_000, 4_999_998), (8, 1, 3), (9, 2, 4)):
        with pytest.warns(UserWarning, match=f"counts as step {entered:,}"):
            entry.save_model(_policy(weight), steps, chosen=True)
    (run / "step-000_000_000.zip").unlink()
    with pytest.raises(ValueError, match="no model saved before training starts"):
        entry.save_model(_policy(10), 5_000_000, chosen=True)


def test_a_loop_that_runs_past_the_limit_warns_once(run: Path) -> None:
    for number, step in enumerate(FULL):
        entry.save_model(_policy(number), step)
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("default")
        for step in range(255_000_001, 259_000_000, 500_000):
            entry.save_model(_policy(99), step)
    assert len(shown) == 1


def test_the_first_changed_weights_are_kept_after_an_early_choice(run: Path) -> None:
    entry.save_model(_policy(), 0, chosen=True)
    entry.save_model(_policy(), 16_384, chosen=True)
    entry.save_model(_policy(), 32_768)
    assert "the weights from before training" in _check(run)[0]
    for step in (49_152, 65_536):
        entry.save_model(_policy(step), step)
    names = [f"step-000_{name}.zip" for name in ("000_000", "016_384", "049_152")]
    assert _names(run) == ["chosen.txt", *names]
    assert _check(run)[0] == ""


def test_a_short_run_that_enters_its_untrained_model_is_complete(run: Path) -> None:
    entry.save_model(_policy(), 0, chosen=True)
    entry.save_model(_policy(1), 16_384)
    sent = _entry_models._read_run(run, 0)
    assert (list(sent.models), sent.chosen, sent.missing()) == ([0, 16_384], 0, [])
    assert _check(run) == (
        "",
        "The run saved 2 models to send so far, up to 16,384 game steps. The one to "
        "enter is step-000_000_000.zip, the untrained model: the run chose the one "
        "from before training.",
    )


def _team_still(
    variables: PolicyTree, memory: PolicyTree, inputs: SystemInput, keys: jax.Array
) -> tuple[ActorAction, PolicyTree]:
    del variables, keys
    still = jnp.zeros(inputs.active_mask.shape, jnp.int32)
    return ActorAction(still, still, still), memory


def test_save_model_takes_a_system_that_decides_for_the_whole_team(run: Path) -> None:
    for weight, step in ((0.0, 0), (1.0, 16_384), (2.0, 5_000_000)):
        weights = {"weight": jnp.full((2,), weight, jnp.float32)}
        entry.save_model(marl_bgs.System("team", _team_still, variables=weights), step)
    sent = _entry_models._read_run(run, 0)
    assert (list(sent.models), sent.missing()) == ([0, 5_000_000], [])
    assert _check(run)[0] == ""
    team = marl_bgs.load_method(str(sent.models[5_000_000]))
    assert team.name == "team"


def test_save_model_refuses_what_is_not_a_model(
    run: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> object:
        raise ValueError("broken program")

    def save(policy: object, steps: object) -> None:
        entry.save_model(policy, steps)  # pyright: ignore[reportArgumentType]

    def compiled(steps: object) -> object:
        save(_policy(), steps)
        return steps

    with pytest.raises(TypeError, match=r"Policy or System, not .*Path"):
        save(model, 0)
    with pytest.raises(ValueError, match="This System's variables are empty"):
        save(marl_bgs.System("team", _team_still), 0)
    whole = "steps must be a whole number, not "
    for steps, line in (
        (True, "not True or False"),
        (0.0, f"{whole}0.0"),
        ("0", f"{whole}'0'"),
    ):
        with pytest.raises(TypeError, match=line):
            save(_policy(), steps)
    with pytest.raises(TypeError, match="cannot run inside jit"):
        jax.jit(compiled)(0)
    with pytest.raises(ValueError, match="variables are empty"):
        save(_policy(variables={}), 0)
    for weight in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="before training hold nan"):
            save(_policy(weight), 0)
    with pytest.raises(ValueError, match="broken program"):
        save(marl_bgs.Policy("broken", cast(Any, broken), variables={"weight": 1.0}), 0)
    assert not run.exists() or _names(run) == []
    monkeypatch.delenv("ENTRY_OUTPUT")
    with pytest.raises(ValueError, match="ENTRY_OUTPUT is not set"):
        save(_policy(), 0)


def test_a_run_that_breaks_later_is_saved_and_named_by_the_check(run: Path) -> None:
    entry.save_model(_policy(), 0)
    entry.save_model(_policy(1), 5_000_000)
    entry.save_model(_policy(float("nan")), 10_000_000)
    assert "step 10,000,000 hold nan or infinity" in _check(run)[0]
    # A run that broke late is sound when it enters an earlier model.
    entry.save_model(_policy(1), 5_000_000, chosen=True)
    source = entry.chosen_model(run)
    _entry_models._write_chosen(source, run / "packed.zip")
    entry.save_model(_policy(2), 15_000_000)
    entry.save_model(_policy(float("nan")), 12_000_000, chosen=True)
    assert "step 12,000,000 hold nan or infinity" in _check(run)[0]
    with pytest.raises(ValueError, match="model to enter holds nan or infinity"):
        _entry_models._write_chosen(entry.chosen_model(run), run / "packed.zip")


def test_a_refused_file_leaves_nothing_behind(
    run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def found(name: str, data: bytes) -> list[str]:
        return ["a folder"]

    monkeypatch.setattr(released_models, "_local_path_findings", found)
    with pytest.raises(ValueError, match="the file names a folder"):
        entry.save_model(_policy(), 0)
    assert _names(run) == []


def test_equal_first_weights_of_two_seeds_give_one_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "seed-0").mkdir()
    (tmp_path / "seed-0/step-000_000_000.zip").write_text("not a model")
    for seed, weight in ((1, 0), (2, 1), (3, 0), (4, 0)):
        monkeypatch.setenv("ENTRY_OUTPUT", str(tmp_path / f"seed-{seed}"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # As many training programs do.
            entry.save_model(_policy(weight), 0)
            entry.save_model(_policy(weight), 0)
        printed = capsys.readouterr().err
        assert printed.count("ignores ENTRY_SEED") == (seed > 2)
        same = f"seed-{seed} starts from the same weights as seed-1"
        assert (same in printed) == (seed > 2)


def test_the_example_loop_passes_the_rules_unchanged(
    run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_entry_models, "STEPS_PER_MODEL", 2048)
    entry_loop.train(entry.SEEDS[0], total_steps=6144, num_envs=64, length=32)
    models = [
        f"step-000_00{steps}.zip" for steps in ("0_000", "2_048", "4_096", "6_144")
    ]
    assert _names(run) == ["chosen.txt", *models]
    assert _check(run)[0] == ""
    assert entry.chosen_model(run) == run / models[3]
    assert _entry_models._read_run(run, entry.SEEDS[0]).missing() == []


def test_a_training_that_is_one_jitted_scan_saves_from_inside(run: Path) -> None:
    def update(weights: jax.Array, steps: jax.Array) -> tuple[jax.Array, None]:
        weights = weights + 1

        def save(now: jax.Array, count: jax.Array) -> None:
            entry.save_model(_policy(variables={"weight": now}), count)  # pyright: ignore[reportArgumentType]

        io_callback(save, None, weights, steps, ordered=True)
        return weights, None

    entry.save_model(_policy(), 0)
    steps = jnp.arange(4_000_000, 13_000_000, 4_000_000)

    def train(first: jax.Array) -> jax.Array:
        return jax.lax.scan(update, first, steps)[0]

    jax.jit(train)(jnp.zeros(2)).block_until_ready()
    jax.effects_barrier()
    assert _check(run)[0] == ""
    assert _names(run) == [f"step-0{n}_000_000.zip" for n in ("00", "04", "08", "12")]


@pytest.mark.parametrize(
    ("name", "content", "line"),
    [
        (".", None, "names another place"),
        ("*", None, "no models in the folder"),
        ("step-000_000_000.zip", None, "no model saved before training starts"),
        ("step-00[15]*.zip", None, "no model saved after training started"),
        ("step-005_100_000.zip", None, "no model saved from 5 to 10 million steps"),
        ("step-005_100_000.zip", "broken", "not a portable model file"),
        ("step-6000000.zip", "", "is not a name like step-005_324_800.zip"),
        ("chosen.txt", "step-7.zip", "is not a name like step-005_324_800.zip"),
    ],
)
def test_entry_check_finds_the_fault_after_the_short_run(
    run: Path, name: str, content: str | None, line: str
) -> None:
    for step in (0, 5_100_000, *(() if "[15]" in name else (12_000_000,))):
        entry.save_model(_policy(step), step)
    assert _check(run)[0] == ""
    if name == ".":
        shutil.rmtree(run)
    elif content is None:
        for path in run.glob(name):
            path.unlink()
    else:
        (run / name).write_text(content)
    fault = _check(run)[0]
    assert line in fault and "entry.save_model(policy, 0) before training" in fault
    assert _entry_models._check_saves(run, 0)["choice"] is None


def test_entry_check_wants_weights_that_changed(run: Path) -> None:
    for step in (0, 5_000_000, 10_000_000):
        entry.save_model(_policy(), step)
    assert "still has the weights from before training" in _check(run)[0]


def test_entry_check_reads_a_built_in_run_that_was_stopped(
    run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    actors = [run / "actors" / f"a_step_{step}_x" for step in (0, 5_324_800)]
    for path in actors:
        path.mkdir(parents=True)
    (run / "run_details.json").write_text('{"config": {"seed": 7}}')
    choice: list[Path | None] = [None]

    def current(folder: Path) -> Path | None:
        return choice[0]

    monkeypatch.setattr(training, "current_choice", current)
    waiting = {"choice": None, "newest": 0, "detail": "", "fault": ""}
    assert _entry_models._check_saves(run, 7) == waiting
    with pytest.raises(ValueError, match="no model to enter yet"):
        entry.chosen_model(run)
    choice[0] = actors[1]
    checked = _entry_models._check_saves(run, 7)
    assert checked["choice"] == str(actors[1]) and checked["fault"] == ""
    assert checked["newest"] == 5_324_800
    assert "used seed 7" in str(_entry_models._check_saves(run, 8)["fault"])
    actors[0].rmdir()
    fault = str(_entry_models._check_saves(run, 7)["fault"])
    assert "no model saved before training starts" in fault
    assert "retain_all_actors=true" in fault


def test_the_starter_loads_the_model_of_a_loop_of_ones_own(
    folder: Path, run: Path
) -> None:
    entry.save_model(_policy(), 0)
    code = "from my_entry import load; print(load().name)"
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=folder,
        env={**os.environ, "ENTRY_OUTPUT": str(run)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "still"


def test_a_run_of_an_earlier_commit_stops_training_at_once(folder: Path) -> None:
    entry_runs.train_entry(folder, seed=entry.SEEDS[7])
    old = _git(folder, "rev-parse", "HEAD")
    (folder / "repair.py").write_text("")
    _commit(folder)
    for seed in (None, entry.SEEDS[0], entry.SEEDS[7]):
        with pytest.raises(ValueError, match=f"git checkout {old}"):
            entry_runs.train_entry(folder, seed=seed)
    assert len((folder / "runs/started.txt").read_text().splitlines()) == 1


@pytest.mark.parametrize("output", ["my runs/entry", "runs/entry"])
def test_an_output_folder_with_spaces_or_behind_a_link(
    folder: Path, output: str
) -> None:
    top = output.split("/")[0]
    shutil.rmtree(folder / "runs")
    (folder / "runs").mkdir()
    if top == "runs":
        (folder / "runs").rmdir()
        (folder.parent / "disk").mkdir()
        (folder / "runs").symlink_to(folder.parent / "disk")
    (folder / ".gitignore").write_text(f"{top}\nruns\n")
    _set(folder, output=output)
    _commit(folder)
    entry_runs.train_entry(folder)
    packed = entry_runs.pack_entry(folder)
    assert packed == folder / output / "models"
    assert len(list(packed.rglob("*.zip"))) == 40


def test_train_names_the_model_to_enter(
    folder: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    entry_runs.train_entry(folder, seed=entry.SEEDS[0])
    line = f"seed-{entry.SEEDS[0]}: finished. The one to enter is step-0"
    assert f"{line}09_000_000.zip.\n" in capfd.readouterr().out
    shutil.rmtree(folder / "runs")
    (folder / "loop.sh").write_text(LOOP + 'rm "$ENTRY_OUTPUT/chosen.txt"\n')
    _commit(folder)
    entry_runs.train_entry(folder, seed=entry.SEEDS[0])
    why = "12_000_000.zip, the last one, because none was saved with chosen=True.\n"
    assert line + why in capfd.readouterr().out


def test_a_run_turns_early_launch_off_and_keeps_the_entrants_flags(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    off = "--xla_gpu_enable_pdl=false --xla_gpu_enable_pdl_launch=false"
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    assert entry._run_variables("runs", 7)["XLA_FLAGS"] == off
    own = "--xla_gpu_deterministic_ops=true --xla_gpu_enable_pdl=true"
    monkeypatch.setenv("XLA_FLAGS", own)
    (folder / "loop.sh").write_text(LOOP + 'echo "$XLA_FLAGS" > runs/flags.txt\n')
    _commit(folder)
    entry_runs.train_entry(folder, seed=entry.SEEDS[0])
    # XLA takes the last setting of a flag, so the entrant's own one counts.
    assert (folder / "runs/flags.txt").read_text() == f"{off} {own}\n"


def test_train_stops_at_the_first_bad_run(folder: Path) -> None:

    (folder / "loop.sh").write_text(LOOP.replace("005_100_000 009_000_000", ""))
    _commit(folder)
    with pytest.raises(
        ValueError, match=rf"seed-{entry.SEEDS[0]}: chosen\.txt names a model"
    ):
        entry_runs.train_entry(folder)
    with pytest.raises(ValueError, match="holds an unfinished run"):
        entry_runs.train_entry(folder)
    (folder / RUNS[1]).write_text("a file")
    with pytest.raises(ValueError, match="holds an unfinished run"):
        entry_runs.train_entry(folder, seed=entry.SEEDS[1])
    (folder / RUNS[1]).unlink()
    assert not (folder / RUNS[1]).exists()

    shutil.rmtree(folder / RUNS[0])
    (folder / "loop.sh").write_text("exit 7\n")
    _commit(folder)
    with pytest.raises(RuntimeError, match=rf"seed-{entry.SEEDS[0]}: .*exit code 7"):
        entry_runs.train_entry(folder)


def test_a_scripted_entry_packs_what_load_returns(folder: Path) -> None:
    (folder / "my_entry/__init__.py").write_text(POLICY)
    _set(folder, entry_type="Scripted")
    _commit(folder)
    with pytest.raises(ValueError, match="trains nothing"):
        entry_runs.train_entry(folder)
    packed = entry_runs.pack_entry(folder)
    names = {path.name for path in packed.iterdir()}
    assert names == {"script.zip", "config.json", "README.md"}
    assert isinstance(marl_bgs.load_method(str(packed / "script.zip")), marl_bgs.System)
    assert json.loads((packed / "config.json").read_text())["entry_type"] == "scripted"


def test_a_built_in_run_brings_its_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "seed-2"
    names = {
        step: f"mappo_actor_step_{step:012d}_{'c' * 64}"
        for step in (0, 409_600, 5_324_800, 5_734_400, 9_830_400, 10_240_000)
    }
    for name in names.values():
        (run / "actors" / name).mkdir(parents=True)
    (run / "run_details.json").write_text(json.dumps({"config": {"seed": 2}}))
    result = SimpleNamespace(
        run_dir=run,
        selected_actor=run / "actors" / names[9_830_400],
        final_actor=run / "actors" / names[10_240_000],
    )

    def load_run(folder: Path) -> SimpleNamespace:
        return result

    monkeypatch.setattr("marl_battlegrounds.training.load_run", load_run)
    read = _entry_models._read_run(run, 2)
    assert (list(read.models), read.chosen) == (
        [0, 5_324_800, 9_830_400, 10_240_000],
        9_830_400,
    )
    assert read.missing() == []
    result.selected_actor = None
    assert _entry_models._read_run(run, 2).chosen == 10_240_000
    with pytest.raises(ValueError, match="this run used seed 2"):
        _entry_models._read_run(run, 3)


@pytest.mark.parametrize(
    ("steps", "chosen", "lines"),
    [
        ([0, 5_000_000, 9_999_999], [0], []),
        (
            [0, 4_999_999, 10_000_000],
            [0],
            ["no model saved from 5 to 10 million steps"],
        ),
        ([0, 20_000_000], [0], ["no model saved from 5 to 20 million steps"]),
        (
            [5_000_000],
            [],
            ["no model saved before training starts", "no chosen model named"],
        ),
        ([0, 5_000_000], [0, 5_000_000], ["2 chosen models named"]),
        ([], [], ["no models"]),
        ([0], [0], ["no model saved after training started"]),
        (
            [0, 255_000_001],
            [0],
            [
                "a model at 255,000,001 steps, but a run has 0 to 255,000,000 game "
                "steps (count the steps of all parallel games, not the steps of "
                "agents)",
            ],
        ),
    ],
)
def test_the_rule_over_a_saves_table(
    steps: list[int], chosen: list[int], lines: list[str]
) -> None:
    rows = [
        {"seed": str(seed), "step": str(step), "chosen": str(step in marked)}
        for seed in entry.SEEDS
        for step, marked in (
            [(step, chosen) for step in steps]
            if seed == entry.SEEDS[3]
            else [(0, [0]), (4_096_000, [0])]
        )
    ]
    assert entry_runs.missing_models(rows) == [
        f"seed-{entry.SEEDS[3]}: {line}" for line in lines
    ]
    extra = {"seed": "3", "step": "0", "chosen": "True"}
    assert "seed-3: not a seed of Season 2" in entry_runs.missing_models([*rows, extra])
