"""Check the leaderboard entry commands in marl_battlegrounds.entry.

new_entry writes a starter whose files parse: pyproject.toml pins the installed
marl-battlegrounds version with the CUDA 13 build on Linux only,
.python-version is 3.14, .gitignore keeps runs/ out, my_entry defines load,
and entry.yaml passes the same validation entry check uses. Its train line
composes through the packaged Hydra configs into the released Recurrent MAPPO
recipe (250,675,200 steps, 512 games, every actor kept), and its README states
that budget. new_entry prints the method's Hugging Face repo name. Without uv
it prints the uv install line and the note that an installer ERROR about
~/.config still leaves uv installed, and writes no uv.lock.

entry.yaml's name is the method name, and its repo part is the name in
lowercase with every other run of characters made one hyphen ("My_MAPPO" gives
"my-mappo"); an empty or over-64-character part is refused. starting_models
lists downloads as strings, released names or hf:// addresses with a full
commit; mapping items such as 1.0.3's {model, sha256} are read by model
alone, paths inside the repository are left out (a released name is kept even
when a folder of that name exists), and 1.0.3's training_maps and config keys
are accepted. Anything else in the list, a bad step suffix, an address without
a full commit, an unknown key, a load that is not module:function and a file
that is not valid YAML are refused with ValueError; a short released name gets
the full name suggested.

Step 4 accepts a uv.lock only when every marl-battlegrounds in it is a release
from PyPI's index, with each file that version's own file on PyPI's file
server; any released version passes, older or newer (1.0.0, 1.0.1, 1.2.0). It
refuses a missing package, a Git, folder or other-index source, and a file
elsewhere or of another package. A missing or bad uv.lock, or one without a
CUDA build of JAX, fails step 4 before anything is installed or downloaded. An
outside hf:// address downloads first, in a child of the check's own isolated
Python behind no sandbox, with nothing of the clone on its PATH, into an
HF_HOME that the check has just made; that child's code fails a path with no
files. So no link that the entry leaves there, to a folder outside the clone or
to nothing, is followed, and a commit that already holds that folder is
refused. Then uv sync runs behind sandbox(clone, True). A released name
downloads through the entry's own models download into the check's HF_HOME,
behind sandbox(clone, True) with the caller's offline settings removed, then
once more offline behind sandbox(clone, False). An entry with no starting
models downloads nothing. A failed download fails step 4, and so does running
past step 4's hour. Children in steps 5 to 7 run behind sandbox(clone, False)
with exactly entry_environment(clone, offline=True), HF_HOME, HF_HUB_OFFLINE
and WANDB_MODE=offline included (online children drop the last two), and step
7's sealed export writes inside the clone before the check copies it to the
work folder's model.zip; a link there is refused, so the check never copies a
file the link points to. The output folder is read by a sealed child, never by
the check itself, so a link that training leaves there shows nothing outside the
seal. A committed link that points outside the repository fails
step 2, while one that stays inside passes.

A Scripted entry trains nothing: steps 5 and 8 pass without a run.

After step 5, step 8 comes first and reads the run's models by the rules of entry
pack (tests/cli/test_entry_runs.py): a missing or damaged model fails it, and
steps 6, 7 and 9 do not run. A built-in run stopped at its time limit without a
choice makes them wait and step 8 "not measured"; one that ended by itself
without a choice fails step 8. A saved run makes step 8 pass even when loading
fails, with the steps still recorded in order; an error in step 9 fails step 9
instead of crashing the check. Step 9 plays the
check's copy of the export in a child of the check's own isolated Python with
deterministic XLA, and passes or fails
only a reading on the desktop RTX 5090 (OFFICIAL_GPU) that reports its memory;
a reading on another GPU (a laptop RTX 5090 included), one without memory, and
a CPU are "not measured". A crash or a timeout fails step 9 only when the
machine is that card, and is "not measured" elsewhere.

check_entry sorts steps 1-7 as must pass and 8-9 as measured here: a failed
measured step never fails the check, a failed must-pass step does. A dirty
tree fails step 1, skips the rest and saves no record. With install, training
and the later steps stubbed (no uv, no training), a clean commit really
clones, validates entry.yaml and saves its record under .git, where
submit_entry reads it. keep_folder keeps the clone and refuses a folder that
already exists. The machine label says no GPU is visible when
CUDA_VISIBLE_DEVICES hides them all.

submit_entry refuses a repository with no commit, uncommitted changes, the
starter's unchanged train command, a commit on no remote branch and a commit
without a passing check. A user name or token inside the remote's address never
reaches the link. Its link fills exactly the form's text fields (read from
.github/ISSUE_TEMPLATE/leaderboard_submission.yml) plus the title. The models
field names the Hugging Face repository at its exact commit. The folder that
entry_runs writes is accepted as it is. submit_entry reads that repository
without a login token and downloads only config.json and saves.csv. It refuses
a name that is no repository, a missing, private or gated repository, a missing
or unreadable config.json or saves.csv, models that another commit trained, a
saves.csv that lacks a model by entry_runs.missing_models, a listed model that
is missing or differs in size or SHA-256, and a .zip file that saves.csv does
not list, as an older upload leaves behind; other files do not matter. A
scripted entry needs script.zip and no saves.csv.
The label workflow knows an entry by two of the form's own fields, adds only the
form's label, and hands no text of the issue to its shell.
play_limits plays 4 self-play games on the CPU through the real evaluate path,
compiles nothing inside its timed call, reports them as not a GPU measurement,
and refuses an odd number of games.

While entry check runs, SIGTERM and SIGHUP raise KeyboardInterrupt like Ctrl-C,
the running child's whole process group is killed, and the old signal handlers
come back afterwards.
"""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import types
import urllib.parse
import zipfile
from collections.abc import Callable, Sequence
from importlib import import_module, metadata
from pathlib import Path
from typing import Any, cast

import jax
import pytest
import yaml

from marl_battlegrounds import entry, entry_runs

FORM = Path(__file__).parents[2] / ".github/ISSUE_TEMPLATE/leaderboard_submission.yml"
POOL = "MARL-BattleGrounds/tdm-season-0-results/training-opponents"
QMIX = "MARL-BattleGrounds/tdm-season-0-qmix@final"
OUTSIDE = f"hf://someone/big-model@{'c' * 40}/weights"
LOCK = """\
version = 1
[[package]]
name = "marl-battlegrounds"
version = "1.0.1"
source = { registry = "https://pypi.org/simple" }
sdist = { url = "https://files.pythonhosted.org/p/marl_battlegrounds-1.0.1.tar.gz" }
[[package]]
name = "jax-cuda13-plugin"
version = "0.8.0"
"""


SEED = f"seed-{entry.SEEDS[0]}"
FIRST_RUN = f"runs/entry/{SEED}"


def _git(folder: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=folder, capture_output=True, text=True, check=True
    ).stdout.strip()


def _write_entry(folder: Path, **change: object) -> None:
    path = folder / "entry.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **change}))


def _checker(
    folder: Path,
    sandbox: Callable[[Path, bool], Sequence[str]] | None = None,
    machine: str = "Test GPU",
) -> entry._Checker:
    checker = entry._Checker(
        str(folder), None, folder.parent, 0.05, None, sandbox, machine
    )
    checker.clone, checker.entry = folder, entry._read_entry(folder)
    checker.hf_home = folder / ".entry-check-hf"
    return checker


MODELS = "someone/test-mappo"
MODELS_LINK = f"https://huggingface.co/{MODELS}/tree/{'d' * 40}"


def _upload(
    folder: Path, monkeypatch: pytest.MonkeyPatch, commit: str = "a" * 40
) -> dict[str, bytes]:
    packed = folder / "packed"
    packed.mkdir()
    for seed in entry.SEEDS:
        run = folder / f"runs/seed-{seed}"
        run.mkdir(parents=True)
        for step in ("000_000_000", "005_324_800"):
            (run / f"step-{step}.zip").write_text(f"weights seed-{seed} {step}")
        (run / "chosen.txt").write_text("step-005_324_800.zip")
        (run / "commit.txt").write_text(commit)
    for write in ("_write_model", "_write_chosen"):
        monkeypatch.setattr(entry_runs, write, shutil.copyfile)
    monkeypatch.setattr(entry_runs, "_parts", Path.read_bytes)
    entry_runs._write_runs(folder / "runs", commit, packed)
    files = {
        path.relative_to(packed).as_posix(): path.read_bytes()
        for path in packed.rglob("*")
        if path.is_file()
    }
    return files | {
        ".gitattributes": b"*.zip filter=lfs\n",
        "README.md": b"# My method\n",
        "config.json": json.dumps({"commit": commit}).encode(),
    }


def _hugging_face(
    monkeypatch: pytest.MonkeyPatch,
    folder: Path,
    files: dict[str, bytes],
    gated: object = False,
) -> None:
    from huggingface_hub import errors
    from huggingface_hub.utils import (
        validate_repo_id,  # pyright: ignore[reportPrivateImportUsage]
    )

    class Api:
        def __init__(self, *, token: object) -> None:
            assert token is False

        def model_info(self, name: str, *, files_metadata: bool) -> object:
            validate_repo_id(name)
            assert files_metadata
            if name != MODELS:
                raise errors.RepositoryNotFoundError(
                    "401",
                    response=cast(Any, types.SimpleNamespace(headers={}, request=None)),
                )
            siblings = [
                types.SimpleNamespace(
                    rfilename=file,
                    size=len(data),
                    lfs=types.SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
                    if file.endswith(".zip")
                    else None,
                )
                for file, data in files.items()
            ]
            return types.SimpleNamespace(
                id=MODELS, sha="d" * 40, gated=gated, siblings=siblings
            )

        def hf_hub_download(self, name: str, file: str, *, revision: str) -> str:
            assert (name, revision) == (MODELS, "d" * 40)
            assert file in ("config.json", "saves.csv")
            (folder / file).write_bytes(files[file])
            return str(folder / file)

    hub = types.SimpleNamespace(HfApi=Api, errors=errors)
    monkeypatch.setattr(entry, "_hub", lambda: hub)


def _link(name: str = MODELS, entry_type: str = "learned") -> str:
    settings = entry._Entry(
        name="Test MAPPO",
        repo="test-mappo",
        train="true",
        output="runs/entry",
        load="my_entry:load",
        entry_type=entry_type,
        starting_models=(),
    )
    return entry._models_link(name, "a" * 40, settings)


def _form_text_fields() -> set[str]:
    body = yaml.safe_load(FORM.read_text())["body"]
    return {f["id"] for f in body if f["type"] in ("input", "textarea")}


def _saved(checker: entry._Checker) -> str:
    return "Four models."


def _no_choice(checker: entry._Checker) -> None:
    return None


@pytest.fixture
def starter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Path:
    config = tmp_path / "gitconfig"
    config.write_text("[user]\n\tname = Test\n\temail = test@example.com\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    real_which = shutil.which

    def which_without_uv(name: str) -> str | None:
        return None if name == "uv" else real_which(name)

    monkeypatch.setattr(entry.shutil, "which", which_without_uv)
    monkeypatch.setattr(entry, "_machine", lambda: "Test GPU")
    folder = entry.new_entry(tmp_path / "my-entry", name="Test MAPPO")
    printed = capsys.readouterr().out
    assert entry.UV_INSTALL in printed
    assert entry.UV_INSTALL_NOTE in printed
    assert "tdm-season-<N>-test-mappo" in printed
    assert not (folder / "uv.lock").exists()
    _git(folder, "add", "-A")
    _git(folder, "commit", "--quiet", "-m", "Start my entry")
    return folder


def test_starter_files_parse_and_match_the_recipe(starter: Path) -> None:
    version = metadata.version("marl-battlegrounds")
    project = tomllib.loads((starter / "pyproject.toml").read_text())["project"]
    package = f"marl-battlegrounds[training,hydra{{}}]=={version}; sys_platform "
    assert project["dependencies"] == [
        package.format(",cuda13") + "== 'linux'",
        package.format("") + "!= 'linux'",
    ]
    assert (starter / ".python-version").read_text() == "3.14\n"
    assert "runs/" in (starter / ".gitignore").read_text().split()
    module = ast.parse((starter / "my_entry/__init__.py").read_text())
    assert "load" in {n.name for n in module.body if isinstance(n, ast.FunctionDef)}
    settings = entry._read_entry(starter)
    assert (settings.name, settings.repo, settings.load, settings.output) == (
        "Test MAPPO",
        "test-mappo",
        "my_entry:load",
        "runs/entry",
    )
    assert settings.starting_models == ()
    line = settings.train.replace("$ENTRY_SEED", "3")
    words = shlex.split(line.replace("$ENTRY_OUTPUT", "my runs/entry/seed-3"))
    launcher = "uv run python -m marl_battlegrounds.experiments.train"
    assert words[:5] == launcher.split()
    from hydra import compose, initialize_config_module

    with initialize_config_module(
        "marl_battlegrounds.experiments.configs", version_base="1.3"
    ):
        recipe = compose("train", overrides=words[5:])
    assert recipe.total_env_steps == 250_675_200 and recipe.num_envs == 512
    assert recipe.retain_all_actors and recipe.seed == 3
    assert recipe.output_dir == "my runs/entry/seed-3"
    readme = (starter / "README.md").read_text()
    assert "250,675,200" in readme and str(entry.SEEDS[9]) in readme
    assert FIRST_RUN in (starter / "my_entry/__init__.py").read_text()


@pytest.mark.parametrize(
    ("name", "repo"),
    [
        ("My_MAPPO", "my-mappo"),
        ("My Team's MAPPO", "my-team-s-mappo"),
        ("hydra-mappo-2", "hydra-mappo-2"),
        ("a" * 64, "a" * 64),
    ],
)
def test_a_method_name_gives_its_repo_name(name: str, repo: str) -> None:
    assert entry._repo_name(name) == repo


@pytest.mark.parametrize(
    "name", ["Fire 🔥 Team", "Équipe", 'a "b" \\c', "x\x7fy\x85z", "~", "a: b #c"]
)
def test_any_method_name_comes_back_from_entry_yaml(name: str) -> None:
    text = entry._starter_files(name, "project", "1.0")["entry.yaml"]
    assert yaml.safe_load(text.encode().decode())["name"] == name


def test_entry_yaml_reads_downloads_and_accepts_1_0_3_files(starter: Path) -> None:
    (starter / "weights.bin").write_bytes(b"small weights")
    (starter / POOL).mkdir(parents=True)
    listed = [
        QMIX,
        {"model": "MARL-BattleGrounds/tdm-season-0-pqn-vdn@100M", "sha256": "a" * 64},
        {"model": POOL, "commit": "b" * 40},
        OUTSIDE,
        {"model": "weights.bin", "sha256": "d" * 64},
        "my_entry",
    ]
    old = {"training_maps": {"training": ["0-41"], "validation": [42]}, "config": "x"}
    _write_entry(starter, starting_models=listed, **old)
    assert entry._read_entry(starter).starting_models == (
        QMIX,
        "MARL-BattleGrounds/tdm-season-0-pqn-vdn@100M",
        POOL,
        OUTSIDE,
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": "!!!"}, "1 to 64"),
        ({"name": "a" * 65}, "1 to 64"),
        ({"load": "my_entry.load"}, "module:function"),
        ({"seed": 7}, "unknown seed"),
        ({"starting_models": ["a.zip"]}, "not a released name"),
        ({"starting_models": [{"sha256": "a" * 64}]}, "a released name or"),
        ({"starting_models": ["hf://someone/model@main/w.bin"]}, "40-character"),
        ({"starting_models": ["MARL-BattleGrounds/tdm-season-0-qmix@main"]}, "@ must"),
        ({"starting_models": ["qmix@final"]}, "Did you mean"),
    ],
)
def test_entry_yaml_refuses_bad_settings(
    starter: Path, change: dict[str, object], message: str
) -> None:
    _write_entry(starter, **change)
    with pytest.raises(ValueError, match=message):
        entry._read_entry(starter)


def test_entry_yaml_that_is_not_yaml_is_a_value_error(starter: Path) -> None:
    (starter / "entry.yaml").write_text("name: [never closed\n")
    with pytest.raises(ValueError, match="not valid YAML"):
        entry._read_entry(starter)


PYPI_FILES = "https://files.pythonhosted.org/packages/89/5d/0d"


def _locked(**change: object) -> dict[str, object]:
    package = {
        "name": "marl-battlegrounds",
        "version": "1.0.1",
        "source": {"registry": "https://pypi.org/simple"},
        "sdist": {"url": f"{PYPI_FILES}/marl_battlegrounds-1.0.1.tar.gz"},
        "wheels": [{"url": f"{PYPI_FILES}/marl_battlegrounds-1.0.1-py3-none-any.whl"}],
    }
    return {
        "package": [{"name": "my-entry", "source": {"virtual": "."}}, package | change]
    }


def test_lock_must_install_a_released_package_from_pypi() -> None:
    assert entry._released_package(_locked()) == "1.0.1"
    for version in ("1.0.0", "1.2.0"):
        older_or_newer: dict[str, object] = {
            "version": version,
            "sdist": {"url": f"{PYPI_FILES}/marl_battlegrounds-{version}.tar.gz"},
            "wheels": [],
        }
        assert entry._released_package(_locked(**older_or_newer)) == version
    refused: list[tuple[dict[str, object], str]] = [
        ({"name": "something-else"}, "does not install"),
        ({"source": {"git": "https://github.com/me/fork"}}, "git https://"),
        ({"source": {"editable": "../marl-bgs"}}, "editable ../marl-bgs"),
        ({"source": {"registry": "https://mirror.example/simple"}}, "not from PyPI"),
        (
            {"wheels": [{"url": "https://example.com/marl_battlegrounds-1.0.1-a.whl"}]},
            "example.com",
        ),
        (
            {"wheels": [{"url": f"{PYPI_FILES}/other_package-1.0.1-a.whl"}]},
            "not its file",
        ),
    ]
    for change, message in refused:
        with pytest.raises(entry._StepFailedError, match=message):
            entry._released_package(_locked(**change))


def test_step_4_refuses_a_bad_lock_before_installing(
    starter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def found(name: str) -> str:
        return f"/usr/bin/{name}"

    def no_install(*args: object, **kwargs: object) -> object:
        raise AssertionError("installed despite a bad uv.lock")

    monkeypatch.setattr(entry.shutil, "which", found)
    monkeypatch.setattr(entry, "_run", no_install)
    checker = _checker(starter)
    with pytest.raises(entry._StepFailedError, match=r"No uv\.lock"):
        checker.step_4()
    lines = "\n".join(
        [
            "version = 1",
            "[[package]]",
            'name = "marl-battlegrounds"',
            'version = "1.0.1"',
            'source = { git = "https://github.com/me/fork" }',
        ]
    )
    (starter / "uv.lock").write_text(lines + "\n")
    with pytest.raises(entry._StepFailedError, match="not from PyPI"):
        checker.step_4()
    (starter / "uv.lock").write_text(LOCK.replace("jax-cuda13-plugin", "jaxlib"))
    with pytest.raises(entry._StepFailedError, match="no CUDA build of JAX"):
        checker.step_4()


def test_downloads_and_children_run_behind_the_sandbox(
    starter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[str], Path, dict[str, str], float]] = []
    reply: list[tuple[int | None, str, str]] = [(0, '{"exported": true}', "")]

    def run(
        command: Sequence[str], *, cwd: Path, env: dict[str, str], timeout: float
    ) -> tuple[int | None, str, str]:
        calls.append((list(command), cwd, env, timeout))
        if command[-1].endswith("model.zip"):
            with zipfile.ZipFile(command[-1], "w") as model:
                model.writestr("model.json", "{}")
        return reply[0]

    def sandbox(folder: Path, online: bool) -> list[str]:
        assert folder == starter
        return ["sealed", "online" if online else "offline"]

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("WANDB_MODE", "online")

    def found(name: str) -> str:
        return f"/usr/bin/{name}"

    monkeypatch.setattr(entry.shutil, "which", found)
    monkeypatch.setattr(entry, "_run", run)
    _write_entry(starter, starting_models=[QMIX, OUTSIDE])
    (starter / "uv.lock").write_text(LOCK)
    checker = _checker(starter, sandbox=sandbox)
    assert "2 starting models downloaded" in checker.step_4()
    outside, (sync, _, _, _), online, offline = calls
    assert sync == ["sealed", "online", "uv", "sync", "--locked"]
    for (command, cwd, env, timeout), sealed in (
        (online, "online"),
        (offline, "offline"),
    ):
        assert command[:2] == ["sealed", sealed] and command[-2:] == ["download", QMIX]
        assert cwd == starter and env["HF_HOME"] == str(checker.hf_home)
        assert ("HF_HUB_OFFLINE" in env) == (sealed == "offline")
        assert env.get("WANDB_MODE") == ("offline" if sealed == "offline" else None)
        assert 0 < timeout <= 3600
    command, cwd, env, _ = outside
    assert command == [sys.executable, "-I", "-c", entry._FETCH_CODE, OUTSIDE]
    assert cwd == starter.parent and env["HF_HUB_OFFLINE"] == "0"
    assert env["PATH"] == os.environ["PATH"] and "VIRTUAL_ENV" not in env
    ours = OUTSIDE.replace("someone", "marl-battlegrounds")
    assert entry._is_outside(OUTSIDE) and not entry._is_outside(ours)
    assert env["HF_HOME"] == str(checker.hf_home)
    calls.clear()
    assert "Exported" in checker.step_7()
    command, _, env, _ = calls[-1]
    assert command[:4] == ["sealed", "offline", "uv", "run"]
    exported = starter / ".entry-check-model.zip"
    assert Path(command[-1]) == exported
    assert (starter.parent / "model.zip").read_bytes() == exported.read_bytes()
    assert env["HF_HUB_OFFLINE"] == "1" and env["HF_HOME"] == str(checker.hf_home)
    assert env == {
        **entry.entry_environment(starter, offline=True),
        "ENTRY_SEED": str(entry.SEEDS[0]),
        "ENTRY_OUTPUT": FIRST_RUN,
        "XLA_FLAGS": entry._run_variables("", 0)["XLA_FLAGS"],
    }
    secret = starter.parent / "secret.txt"
    secret.write_text("hf_not_for_you\n")
    exported.unlink()
    exported.symlink_to(secret)

    def left_a_link(*args: object, **kwargs: object) -> tuple[int, str, str]:
        return 0, '{"exported": true}', ""

    monkeypatch.setattr(entry, "_run", left_a_link)
    with pytest.raises(entry._StepFailedError, match="did not leave a plain file"):
        checker.step_7()
    assert b"hf_not_for_you" not in (starter.parent / "model.zip").read_bytes()
    monkeypatch.setattr(entry, "_run", run)
    reply[0] = (1, "", "no such model")
    with pytest.raises(entry._StepFailedError, match="no such model"):
        checker.fetch_released(QMIX, time.monotonic() + 60)
    reply[0] = (None, "", "")
    with pytest.raises(entry._StepFailedError, match="more than 1 hour"):
        checker.fetch_released(QMIX, time.monotonic() + 60)


@pytest.mark.parametrize("target", ["private", "nothing"])
@pytest.mark.parametrize(
    "place", ["", "hub", "hub/models--someone--big-model/blobs", "hub/.locks"]
)
def test_our_download_follows_no_link_the_install_leaves(
    starter: Path, monkeypatch: pytest.MonkeyPatch, place: str, target: str
) -> None:
    private = starter.parent / "private"
    private.mkdir()
    cache = starter / ".entry-check-hf"
    model = cache / "hub/models--someone--big-model"
    ran: list[str] = []

    def run(
        command: Sequence[str], *, env: dict[str, str], **_: object
    ) -> tuple[int, str, str]:
        if command[0] == sys.executable:
            assert env["HF_HOME"] == str(cache)
            for name in ("blobs/hash", "snapshots/commit/weights"):
                (model / name).parent.mkdir(parents=True, exist_ok=True)
            (cache / "hub/.locks").mkdir(exist_ok=True)
            (model / "blobs/hash").write_text("weights")
            (model / "snapshots/commit/weights").symlink_to("../../blobs/hash")
            ran.append("our download")
        elif "sync" in command:
            planted = cache / place
            if planted.exists():
                planted.rename(starter / "aside")
            planted.parent.mkdir(parents=True, exist_ok=True)
            planted.symlink_to(starter.parent / target)
            ran.append("install")
        return 0, "", ""

    def found(name: str) -> str:
        return f"/usr/bin/{name}"

    monkeypatch.setattr(entry.shutil, "which", found)
    monkeypatch.setattr(entry, "_run", run)
    _write_entry(starter, starting_models=[QMIX, OUTSIDE])
    (starter / "uv.lock").write_text(LOCK)
    assert "2 starting models downloaded" in _checker(starter).step_4()
    assert ran == ["our download", "install"]
    assert not any(private.iterdir()) and not (starter.parent / "nothing").exists()


def test_step_4_makes_the_model_folder_itself(
    starter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[Sequence[str]] = []

    def run(command: Sequence[str], **_: object) -> tuple[int, str, str]:
        commands.append(command)
        return 0, "", ""

    def found(name: str) -> str:
        return f"/usr/bin/{name}"

    monkeypatch.setattr(entry.shutil, "which", found)
    monkeypatch.setattr(entry, "_run", run)
    (starter / "uv.lock").write_text(LOCK)
    checker = _checker(starter)
    for commit in (
        lambda: checker.hf_home.symlink_to("missing"),
        lambda: checker.hf_home.symlink_to("README.md"),
        checker.hf_home.touch,
    ):
        commit()
        with pytest.raises(entry._StepFailedError, match=r"Remove \.entry-check-hf"):
            checker.step_4()
        checker.hf_home.unlink()
    assert commands == []
    assert "0 starting models downloaded" in checker.step_4()
    assert commands == [["uv", "sync", "--locked"]]
    assert checker.hf_home.is_dir() and not any(checker.hf_home.iterdir())
    with pytest.raises(entry._StepFailedError, match=r"Remove \.entry-check-hf"):
        checker.step_4()


def test_an_outside_path_with_no_files_fails_its_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    (tmp_path / "weights").mkdir()

    def downloaded(repo: str, **options: object) -> str:
        assert repo == "someone/big-model" and options["token"] is False
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", downloaded)
    for address, finds in ((OUTSIDE, True), (OUTSIDE + "x", False)):
        monkeypatch.setattr(sys, "argv", ["-c", address])
        if finds:
            exec(entry._FETCH_CODE, {})
        else:
            with pytest.raises(SystemExit, match="has no file or folder weightsx"):
                exec(entry._FETCH_CODE, {})


def test_a_changed_file_is_named_in_full(starter: Path) -> None:
    (starter / "entry.yaml").write_text("changed")
    (starter / "new file.txt").write_text("new")
    with pytest.raises(entry._StepFailedError) as refused:
        entry._Checker(str(starter), None, starter.parent, 0.05, None).step_1(starter)
    assert "first: entry.yaml; " in str(refused.value)
    assert "new file.txt" in str(refused.value)


def test_a_run_with_nothing_saved_waits_only_when_stopped(
    starter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def sandbox(folder: Path, online: bool) -> list[str]:
        assert not online
        return ["env", "MARL_BGS_TEST_SEALED=yes"]

    monkeypatch.setattr(entry._Checker, "step_8", _no_choice)
    line = 'echo "$MARL_BGS_TEST_SEALED $ENTRY_SEED $ENTRY_OUTPUT" > sealed.txt'
    _write_entry(starter, train=f"{line}; sleep 30")
    stopped = _checker(starter, sandbox=sandbox)
    assert "then stopped" in stopped.step_5()
    assert stopped.stopped
    assert (starter / "sealed.txt").read_text() == f"yes {entry.SEEDS[0]} {FIRST_RUN}\n"
    stopped.after_training()
    statuses = ["skipped", "skipped", "not measured", "skipped"]
    assert [stopped.steps[n].status for n in (6, 7, 8, 9)] == statuses
    assert "--train-minutes 60" in stopped.steps[8].detail

    _write_entry(starter, train="true")
    ended = _checker(starter)
    assert "ended by itself" in ended.step_5() and not ended.stopped
    ended.after_training()
    assert ended.steps[8].status == "failed"
    assert "before the run chose a model" in ended.steps[8].detail
    assert [ended.steps[n].status for n in (6, 7, 9)] == ["skipped"] * 3


def test_a_scripted_entry_is_checked_without_a_run(
    starter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def done(checker: entry._Checker) -> str:
        return "Done."

    def played(checker: entry._Checker) -> tuple[str, str]:
        return "passed", "Fast."

    monkeypatch.setattr(entry._Checker, "step_6", done)
    monkeypatch.setattr(entry._Checker, "step_7", done)
    monkeypatch.setattr(entry._Checker, "step_9", played)
    _write_entry(starter, entry_type="Scripted", train="touch trained; exit 1")
    checker = _checker(starter)
    assert "trains nothing" in checker.step_5()
    checker.after_training()
    assert [checker.steps[n].status for n in (6, 7, 8, 9)] == ["passed"] * 4
    assert not (starter / "trained").exists()


def test_a_saved_run_passes_step_8_and_a_step_9_error_fails_step_9(
    starter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def slow(*args: object, **kwargs: object) -> tuple[None, None, str]:
        return None, None, ""

    monkeypatch.setattr(entry._Checker, "python", slow)
    monkeypatch.setattr(entry._Checker, "step_8", _saved)
    checker = _checker(starter)
    checker.after_training()
    assert [number for number in checker.steps if number >= 6] == [6, 7, 8, 9]
    assert checker.steps[6].detail == "Loading took more than 10 minutes."
    assert checker.steps[8].status == "passed"
    assert checker.steps[8].detail == "Four models."

    def done(checker: entry._Checker) -> str:
        return "Done."

    def no_passt(checker: entry._Checker) -> tuple[str, str]:
        raise RuntimeError("install passt")

    monkeypatch.setattr(entry._Checker, "step_6", done)
    monkeypatch.setattr(entry._Checker, "step_7", done)
    monkeypatch.setattr(entry._Checker, "step_9", no_passt)
    checker = _checker(starter)
    checker.after_training()
    assert checker.steps[9].status == "failed"
    assert checker.steps[9].detail == "RuntimeError: install passt"


@pytest.mark.parametrize(
    ("device", "peak", "status"),
    [
        ("cpu", None, "not measured"),
        ("NVIDIA GeForce RTX 4090", 10**9, "not measured"),
        ("NVIDIA GeForce RTX 5090 Laptop GPU", 10**9, "not measured"),
        ("NVIDIA GeForce RTX 5090", None, "not measured"),
        ("NVIDIA GeForce RTX 5090", 10**9, "passed"),
        ("NVIDIA GeForce RTX 5090", 11 * 10**9, "failed"),
    ],
)
def test_step_9_decides_only_on_an_rtx_5090(
    starter: Path,
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    peak: int | None,
    status: str,
) -> None:
    reading = {
        "reference": "model.zip",
        "device": device,
        "on_gpu": device != "cpu",
        "games": 2048,
        "game_steps": 600_000,
        "seconds": 10.0,
        "warmup_seconds": 30.0,
        "peak_memory_bytes": peak,
    }

    def played(
        command: Sequence[str], *, cwd: Path, env: dict[str, str], timeout: float
    ) -> tuple[int, str, str]:
        export = str(starter.parent / "model.zip")
        assert list(command) == [sys.executable, "-I", "-c", entry._PLAY_CODE, export]
        assert "--xla_gpu_deterministic_ops=true" in env["XLA_FLAGS"]
        return 0, json.dumps(reading), ""

    monkeypatch.setattr(entry, "_run", played)
    assert _checker(starter).step_9()[0] == status


@pytest.mark.parametrize(
    ("machine", "code", "status"),
    [
        ("Test GPU", 1, "not measured"),
        ("Test GPU", None, "not measured"),
        (entry.OFFICIAL_GPU, 1, "failed"),
        (entry.OFFICIAL_GPU, None, "failed"),
    ],
)
def test_a_step_9_crash_fails_only_on_our_card(
    starter: Path,
    monkeypatch: pytest.MonkeyPatch,
    machine: str,
    code: int | None,
    status: str,
) -> None:
    def crashed(*args: object, **kwargs: object) -> tuple[int | None, str, str]:
        return code, "", "out of memory"

    monkeypatch.setattr(entry, "_run", crashed)
    assert _checker(starter, machine=machine).step_9()[0] == status


def test_steps_sort_into_must_pass_and_measured_here() -> None:
    def result(failed: int) -> entry.EntryCheck:
        steps = tuple(
            entry.CheckStep(n, name, group, "failed" if n == failed else "passed", "")
            for n, name, group in entry._STEPS
        )
        return entry.EntryCheck("repo", "0" * 40, "GPU", "now", "1", steps)

    def one(status: entry.StepStatus) -> entry.EntryCheck:
        steps = result(0).steps
        eighth = dataclasses.replace(steps[7], status=status)
        return dataclasses.replace(result(0), steps=(*steps[:7], eighth, steps[8]))

    assert one("passed").passed
    assert not one("not measured").passed and not one("skipped").passed
    check = result(failed=9)
    assert [s.number for s in check.must_pass] == list(range(1, 9))
    assert [s.number for s in check.measured_here] == [9]
    assert check.passed and json.loads(json.dumps(check.to_dict()))["passed"]
    assert not result(failed=8).passed and not result(failed=3).passed


def test_a_check_without_a_model_does_not_pass(
    starter: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def ran(checker: entry._Checker) -> str:
        checker.stopped = True
        return "Ran."

    monkeypatch.setattr(entry._Checker, "step_4", ran)
    monkeypatch.setattr(entry._Checker, "step_5", ran)
    monkeypatch.setattr(entry._Checker, "step_8", _no_choice)
    assert not entry.check_entry(starter, train_minutes=7).passed
    printed = capsys.readouterr().out
    assert "chose no model to enter in 7 minutes" in printed
    assert "Not passed yet: the run has not chosen a model (see step 8)." in printed


def test_the_check_says_what_the_counted_steps_make_in_four_hours(
    starter: Path,
) -> None:
    checker = _checker(starter)
    checker.stopped, checker.train_seconds = True, 900.0
    assert "240 to 320 million steps in 4 hours" in checker.pace(15_004_000)
    few = checker.pace(488_281)
    assert "fewer than 80 million steps in 4 hours" in few
    assert "steps must count all parallel games" in few
    checker.stopped = False
    assert checker.pace(488_281) == ""


@pytest.mark.parametrize(
    ("train", "file", "text", "passes"),
    [
        ("uv run python loop.py seed=$ENTRY_SEED", "loop.py", "", True),
        ("uv run python loop.py", "loop.py", 'os.environ["ENTRY_SEED"]', True),
        ("uv run python loop.py", "entry.yaml", "seed: ${oc.env:ENTRY_SEED}", True),
        ("uv run python loop.py", "loop.py", "seed = 7", False),
        ("uv run python loop.py", "README.md", "ENTRY_SEED", False),
    ],
)
def test_an_entry_that_never_names_the_seed_fails_step_3(
    starter: Path, train: str, file: str, text: str, passes: bool
) -> None:
    (starter / "deep").mkdir()
    (starter / "deep" / file).write_text(text)
    (starter / "deep/NOTES.md").write_text("ENTRY_SEED")
    _write_entry(starter, train=train)
    for name in ("entry.yaml", "pyproject.toml", "uv.lock"):
        with (starter / name).open("a") as top:
            top.write("# ENTRY_SEED\n")
    _git(starter, "add", "-A")
    checker = _checker(starter)
    if passes:
        checker.step_3()
    else:
        with pytest.raises(entry._StepFailedError, match="names ENTRY_SEED"):
            checker.step_3()


def _stub_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    def later_steps(checker: entry._Checker) -> None:
        checker.record(6, "passed", "Loaded.")
        checker.record(7, "passed", "Exported.")
        checker.record(8, "passed", "Four models.")
        checker.record(9, "not measured", "No GPU here.")

    def installed(checker: entry._Checker) -> str:
        return "Installed."

    monkeypatch.setattr(entry._Checker, "step_4", installed)
    monkeypatch.setattr(entry._Checker, "step_5", installed)
    monkeypatch.setattr(entry._Checker, "after_training", later_steps)


def test_check_and_submit(
    starter: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    _git(empty, "init", "--quiet")
    with pytest.raises(ValueError, match="no commit yet"):
        entry.submit_entry(empty, models=MODELS, open_browser=False)
    (starter / "notes.txt").write_text("not committed\n")
    with pytest.raises(ValueError, match="uncommitted"):
        entry.submit_entry(starter, models=MODELS, open_browser=False)
    dirty = entry.check_entry(starter)
    assert not dirty.passed and dirty.record is None
    assert [s.status for s in dirty.steps] == ["failed"] + ["skipped"] * 8
    (starter / "notes.txt").unlink()

    _stub_steps(monkeypatch)
    check = entry.check_entry(starter)
    commit = _git(starter, "rev-parse", "HEAD")
    assert check.passed and check.commit == commit
    assert check.steps[2].detail == (
        "Method 'Test MAPPO' (Hugging Face repo tdm-season-<N>-test-mappo); "
        "load my_entry:load."
    )
    record = Path(str(check.record))
    assert record == starter / f".git/marl-bgs-entry-check/{commit}.json"
    assert json.loads(record.read_text())["passed"] is True
    with pytest.raises(ValueError, match="This is the starter"):
        entry.submit_entry(starter, models=MODELS, open_browser=False)

    _write_entry(starter, train=entry._STARTER_TRAIN + " seed=7")
    _git(starter, "commit", "--quiet", "-am", "Change the method")
    commit = _git(starter, "rev-parse", "HEAD")
    assert entry.check_entry(starter).passed
    with pytest.raises(ValueError, match="no remote branch"):
        entry.submit_entry(starter, models=MODELS, open_browser=False)
    _git(tmp_path, "init", "--quiet", "--bare", "remote.git")
    _git(starter, "remote", "add", "origin", str(tmp_path / "remote.git"))
    _git(starter, "push", "--quiet", "origin", "HEAD:refs/heads/main")
    _hugging_face(monkeypatch, tmp_path, _upload(tmp_path, monkeypatch, commit))
    link = urllib.parse.urlsplit(
        entry.submit_entry(starter, models=MODELS, open_browser=False)
    )
    values = dict(urllib.parse.parse_qsl(link.query))
    assert link.geturl().startswith(entry.FORM_URL + "?")
    assert set(values) == {"template", "title", *_form_text_fields()}
    assert (values["template"], values["title"]) == (entry.FORM_TEMPLATE, "Test MAPPO")
    assert (values["commit"], values["models"]) == (commit, MODELS_LINK)

    (starter / "README.md").write_text("Changed.\n")
    _git(starter, "commit", "--quiet", "-am", "Change the README")
    _git(starter, "push", "--quiet", "origin", "HEAD:refs/heads/main")
    with pytest.raises(ValueError, match="no passing check"):
        entry.submit_entry(starter, models=MODELS, open_browser=False)
    _git(starter, "remote", "set-url", "origin", "https://me:FAKE@github.com/t/e.git")
    assert entry._remote_url(starter, commit) == "https://github.com/t/e"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"config.json": None}, r"has no config\.json"),
        ({"saves.csv": None}, r"has no saves\.csv"),
        ({"config.json": b"{"}, "JSONDecodeError"),
        ({"config.json": b"[]"}, "TypeError"),
        ({"saves.csv": b"seed\n1\n"}, "KeyError: 'file'"),
        ({"saves.csv": b"\xff"}, "UnicodeDecodeError"),
        (
            {"saves.csv": b"seed,step,chosen,file,bytes,sha256\n"},
            rf"not complete:\n  {SEED}: no models\n(.|\n)*Run entry pack",
        ),
        (
            {
                "saves.csv": b"seed,step,chosen,file,bytes,sha256\n"
                + b"".join(
                    b"%d,0,False,README.md,12\n%d,1,True,README.md,12\n" % (n, n)
                    for n in entry.SEEDS
                )
            },
            r"README\.md: not the file in saves\.csv",
        ),
        (
            {"config.json": b'{"commit": "b"}'},
            f"Commit b trained .* is at {'a' * 40}. Go back with `git checkout b`",
        ),
        (
            {f"{SEED}/step-005_324_800.zip": None},
            rf"{SEED}/step-005_324_800\.zip: missing",
        ),
        (
            {f"{SEED}/step-000_000_000.zip": b"cut"},
            rf"{SEED}/step-000_000_000\.zip: not the file in saves\.csv",
        ),
        (
            {f"{SEED}/step-000_000_000.zip": f"WEIGHTS {SEED} 000_000_000".encode()},
            rf"{SEED}/step-000_000_000\.zip: not the file in saves\.csv",
        ),
        (
            {f"{SEED}/step-000_409_600.zip": b"old"},
            rf"{SEED}/step-000_409_600\.zip: an old model",
        ),
        (
            {f"old-{number}.zip": b"old" for number in range(12)},
            r"old-7\.zip: an old model .*\n  and 2 more\nRun `uv run hf upload "
            r"someone/test-mappo runs/entry/models \. --delete",
        ),
    ],
)
def test_submit_refuses_an_upload_that_is_not_the_packed_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, bytes | None],
    message: str,
) -> None:
    changed = _upload(tmp_path, monkeypatch) | change
    files = {name: data for name, data in changed.items() if data is not None}
    _hugging_face(monkeypatch, tmp_path, files)
    with pytest.raises(ValueError, match=message):
        _link()


def test_submit_reads_open_repositories_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _upload(tmp_path, monkeypatch) | {"picture.png": b"curve"}
    _hugging_face(monkeypatch, tmp_path, files)
    for name in (MODELS, f" https://huggingface.co/{MODELS}/ "):
        assert _link(name) == MODELS_LINK
    for name, message in (
        ("someone/else", "no open model repository someone/else"),
        ("not a name", "'not a name' is not a Hugging Face repository"),
        ("", "'' is not a Hugging Face repository"),
    ):
        with pytest.raises(ValueError, match=message):
            _link(name)
    _hugging_face(monkeypatch, tmp_path, files, gated="manual")
    with pytest.raises(ValueError, match="without access requests"):
        _link()


def test_a_scripted_entry_has_one_model_and_no_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = json.dumps({"commit": "a" * 40}).encode()
    _hugging_face(monkeypatch, tmp_path, {"config.json": config, "script.zip": b"x"})
    assert _link(entry_type="Scripted") == MODELS_LINK
    with pytest.raises(ValueError, match=r"has no saves\.csv"):
        _link()
    _hugging_face(monkeypatch, tmp_path, {"config.json": config})
    with pytest.raises(ValueError, match=r"script\.zip: missing"):
        _link(entry_type="Scripted")


@pytest.mark.parametrize(
    ("address", "link"),
    [
        (address, "https://github.com/owner/repo")
        for address in (
            "https://github.com/owner/repo",
            "https://github.com/owner/repo.git",
            "https://github.com/owner/repo/",
            "https://github.com/owner/repo.git/",
            "https://me:FAKE@github.com/owner/repo.git/",
            "git@github.com:owner/repo.git",
            "git@github.com:/owner/repo.git/",
            "git@ssh.github.com:owner/repo.git",
            "ssh://git@github.com/owner/repo.git",
            "ssh://git@github.com:22/owner/repo.git",
            "ssh://git@ssh.github.com:443/owner/repo.git",
            "ssh://github.com/owner/repo/",
        )
    ]
    + [
        ("https://git.example.org:8443/a/b.git", "https://git.example.org:8443/a/b"),
        (
            "https://me:FAKE@git.example.org:8443/a/b.git",
            "https://git.example.org:8443/a/b",
        ),
        ("ssh://git@git.example.org:2222/a/b.git", "https://git.example.org/a/b"),
        ("git@git.example.org:a/b/c.git", "https://git.example.org/a/b/c"),
    ],
)
def test_the_web_link_of_every_common_remote_address(
    starter: Path, address: str, link: str
) -> None:
    commit = _git(starter, "rev-parse", "HEAD")
    _git(starter, "remote", "add", "origin", address)
    _git(starter, "update-ref", "refs/remotes/origin/main", commit)
    assert entry._remote_url(starter, commit) == link


def test_the_output_folder_is_read_by_a_sealed_child(
    starter: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    output, private = starter / FIRST_RUN, starter.parent / "private"
    private.mkdir()
    (private / "secret.txt").write_text("secret")
    output.parent.mkdir(parents=True)
    output.symlink_to(private)
    answer: dict[str, Any] = dict(choice=None, newest=0, detail="", fault="")

    def answered(*args: object, **kwargs: object) -> tuple[int, dict[str, Any], str]:
        assert args[1:4] == (entry._SAVES_CODE, str(output), str(entry.SEEDS[0]))
        return 0, answer, ""

    monkeypatch.setattr(entry._Checker, "python", answered)
    checker = _checker(starter)
    assert checker.step_8() is None
    answer.update(choice="/clone/runs/entry/actors/a", detail="One model.")
    assert checker.step_8() == "One model."
    assert checker.choice == Path("/clone/runs/entry/actors/a")
    answer["fault"] = "no models"
    with pytest.raises(entry._StepFailedError, match=f"{FIRST_RUN}: no models"):
        checker.step_8()


def test_a_committed_link_out_of_the_repository_fails_step_2(
    starter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_steps(monkeypatch)
    (starter / "inside").symlink_to("README.md")
    _git(starter, "add", "inside")
    _git(starter, "commit", "--quiet", "-m", "A link inside")
    assert entry.check_entry(starter).passed
    (starter / "entry.yaml").unlink()
    (starter / "entry.yaml").symlink_to("/etc/hostname")
    _git(starter, "commit", "--quiet", "-am", "A link outside")
    check = entry.check_entry(starter)
    assert check.steps[1].status == "failed"
    assert "point outside the repository: entry.yaml" in check.steps[1].detail


def test_a_kept_folder_keeps_the_clone(
    starter: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_steps(monkeypatch)
    kept = tmp_path / "official" / "run"
    assert entry.check_entry(starter, keep_folder=kept).passed
    commit = _git(starter, "rev-parse", "HEAD")
    assert _git(kept / "entry", "rev-parse", "HEAD") == commit
    assert (kept / "entry/entry.yaml").is_file()
    with pytest.raises(ValueError, match="already exists"):
        entry.check_entry(starter, keep_folder=kept)


@pytest.mark.parametrize("visible", ["", "-1", "-1,0"])
def test_the_machine_label_names_no_hidden_gpu(
    visible: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert entry._machine() == "No GPU visible"


def test_the_label_workflow_knows_an_entry_by_the_forms_own_fields() -> None:
    workflow = yaml.safe_load(
        (FORM.parents[1] / "workflows/label-entries.yml").read_text(encoding="utf-8")
    )
    form = yaml.safe_load(FORM.read_text(encoding="utf-8"))
    fields = {row["attributes"].get("label") for row in form["body"]}
    named = re.findall(r"'### ([^']+)'", workflow["jobs"]["label"]["if"])
    assert len(named) == 2 and set(named) <= fields
    assert form["labels"] == ["submission"]
    (step,) = workflow["jobs"]["label"]["steps"]
    assert step["run"].endswith(" --add-label submission")
    assert "github.event.issue.body" not in str(step)
    assert workflow["permissions"] == {"issues": "write"}


def test_play_limits_plays_on_the_cpu_and_times_no_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiled: list[int] = []

    def count(event: str, duration_secs: float, **kwargs: str | int) -> None:
        del duration_secs, kwargs
        if compiled and event.endswith("backend_compile_duration"):
            compiled[-1] += 1

    def counted(*args: Any, **options: Any) -> object:  # noqa: ANN401
        compiled.append(0)
        return evaluate(*args, **options)

    module = import_module("marl_battlegrounds.evaluation.evaluate")
    evaluate = module.evaluate
    monkeypatch.setattr(module, "evaluate", counted)
    jax.monitoring.register_event_duration_secs_listener(count)
    try:
        reading = entry.play_limits("random", games=2, batches=2)
    finally:
        jax.monitoring.unregister_event_duration_listener(count)
    assert len(compiled) == 2 and compiled[0] > 0 and compiled[1] == 0
    assert (reading.on_gpu, reading.games, reading.device) == (False, 4, "cpu")
    assert 4 <= reading.game_steps <= 1200 and reading.seconds > 0
    assert reading.within_limits is None
    assert json.loads(json.dumps(reading.to_dict()))["games"] == 4
    with pytest.raises(ValueError, match="even"):
        entry.play_limits("random", games=3)


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP])
def test_a_stop_signal_interrupts_the_check_and_kills_its_child_group(
    number: signal.Signals,
) -> None:
    before = signal.getsignal(number)
    child = subprocess.Popen(["sleep", "60"], start_new_session=True, text=True)
    with (
        pytest.raises(KeyboardInterrupt),
        entry._stop_signals_interrupt(),
        entry._group_stopped_on_error(child),
    ):
        os.kill(os.getpid(), number)
        child.wait()
    assert child.poll() is not None
    assert signal.getsignal(number) is before
