# Tournaments

Compare any set of methods in a round robin on held-out maps, scored by point margin
and Elo. A recurring official tournament applies the same protocol to submissions
([Enter the Leaderboard](#enter-the-leaderboard)).

Website: https://marl-battlegrounds.com/#round-robin

## Run a Round Robin

```python
import marl_battlegrounds as marl_bgs

result = marl_bgs.run_tournament(
    ["random", "tdm-alpha-v2"], maps=[47], games_per_opponent=4, max_steps=16, num_envs=4, seed=7
)
margins, ranks = result.opponent_matrix(), result.table("tournament_rankings")
print(margins["system_names"], margins["values"])  # point margin, row against column
print(ranks["policy"], ranks["elo"])  # one Elo fit over all games
```

```bash
python -m marl_battlegrounds tournament --entrants random,tdm-alpha-v2,tdm-beta-v2 \
  --games-per-opponent 100 --output-dir runs/tournament
```

Everyone plays everyone. Each pair plays `games_per_opponent` games in total,
spread evenly over the maps and both spawn ends. Entrants can be built-in names,
saved actor folders, model files, released names such as
`MARL-BattleGrounds/tdm-season-0-qmix@final`, `module:function` factories or (in Python)
live Systems.
The tiny example above is a wiring check: four short games prove no skill.

**Watch Out:** the budget must divide by twice the number of maps (ten for five
maps), or the call fails before any game. Every entrant needs its own name.

| Setting | Default | What It Does |
| --- | --- | --- |
| `games_per_opponent` | 100 | Total games per pair over all maps and both spawn ends |
| `maps` | Test maps 47-51 | Map IDs |
| `num_envs` | 128 | Games at once inside one matchup |
| `max_workers` | 1 | Matchups at once, each in its own process on one GPU |
| `metrics` | `"priority"` | `"none"` still gives outcomes and ratings ([Metrics](metrics.md)) |
| `seed` | 0 | Root of the games' random numbers and of the rating resamples |
| `output_dir`, `resume_from` | None | Save a new run, or continue a saved one |

## Stop and Continue

```python
result = marl_bgs.run_tournament(
    ["random", "tdm-alpha-v2"], maps=[47], games_per_opponent=4, max_steps=16, num_envs=4, output_dir="runs/field"
)
same = marl_bgs.run_tournament(resume_from=result.run_dir)  # plays only what is missing
```

A saved tournament writes its result tables after every matchup, and its run record
every few matchups. After Ctrl-C or an error in a method, every finished matchup is kept.
After a kill, a power loss, a cluster's stop signal or a full disk, the run continues from
its last record and plays the later matchups again: at most about three minutes of them,
or one longer matchup. A matchup with a language model writes the record as soon as it
ends, so no finished matchup is paid for twice.

**Watch Out:** a tournament opened while it runs shows its last record, which can be a few
matchups old. Leave out table rows that the record does not count yet; `load_results` does.

## Play Several Matchups at Once

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false        # leave the card's memory to the workers
export CUDA_MPS_PIPE_DIRECTORY=$HOME/.nvidia-mps CUDA_MPS_LOG_DIRECTORY=$HOME/.nvidia-mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"  # folders of your own
nvidia-cuda-mps-control -d                        # NVIDIA's sharing service (MPS)
python -m marl_battlegrounds tournament --config field.json --output-dir runs/field --max-workers 4
echo quit | nvidia-cuda-mps-control               # stop the service afterward
```

One matchup leaves most of a modern GPU idle. `max_workers` plays several matchups at
once, each in its own process on the same GPU. The number of workers changes the time,
never a game, and it may change when you resume. Start with 4 if you have 20 GB of RAM
free: each worker needs about 5 GB. `run_tournament` and `run_canonical_tournament` take
it; `evaluate` does not, because it plays one matchup.

**Watch Out:** workers load every entrant themselves, so enter names, saved folders, model
files or `module:function` factories, not live objects. Language models need one worker.
Without the sharing service the workers take turns on the card. In a notebook, set
`XLA_PYTHON_CLIENT_PREALLOCATE` before the first JAX call. Press Ctrl-C once: each worker
ends its matchup and the run is saved. A second Ctrl-C kills them.

## Save a Field and Reuse It

```json
{"entrants": ["random", "tdm-alpha-v2", "tdm-beta-v2"], "maps": [47, 48, 49, 50, 51],
 "games_per_opponent": 100, "seed": 7}
```

Save it as `field.json`, then run `run_tournament(config="field.json")` or
`python -m marl_battlegrounds tournament --config field.json`. MARL-BGs builds the
identities and a balanced schedule. A field also takes `rosters`, `seeds`, `metrics`,
`score_threshold`, `max_steps`, `red_zone_depth`, `opponent_weights` and `output_dir`.

To enter several runs of one method, name them, because a trained model is named by its
method and step. The tables then show your names. In Python, pass the names and folders
alone: `run_tournament({"mappo run 1": "runs/a/actor", "mappo run 2": "runs/b/actor"})`.

```json
{"entrants": {"mappo run 1": "runs/a/actor", "mappo run 2": "runs/b/actor"}}
```

**Watch Out:** model folders and output paths in a field file are relative to
that file, not to where you run the command (a Python mapping uses the current
folder). Unknown fields fail. A call argument may fill an empty field, but if
both give a value they must agree.

## Compare Methods over Several Runs

```python
runs = {
    f"{method} {seed}": f"runs/{method}-{seed}/actor"
    for method in ("MAPPO", "HAPPO", "Mine")
    for seed in range(1, 11)
}
result = marl_bgs.run_tournament(runs, output_dir="runs/comparison")
table = result.method_rankings({run: run.split()[0] for run in runs})
print(table["method"], table["point_margin"], table["elo"])
```

Train every method several times and enter each run under its own name.
`method_rankings` takes the method of every entrant and gives one row per method: the
averages of its runs' point margins and Elos, each with a 95% interval over the runs
(Student's t, from three runs on), and the shares of games won, drawn and lost.
`by="run"` gives each run's own numbers, for a figure or a test. Saved tournaments work
too: `marl_bgs.load_results("runs/comparison/RUN_ID")`.

**Watch Out:** compare two rows with each other, never one row with zero. Every game
counts once, games between two runs of one method included, so all rows meet the same
field.

## Read the Ratings

```python
ranks = result.table("tournament_rankings")
print(ranks["policy"], ranks["elo"], ranks["elo_ci_low"], ranks["elo_ci_high"])
print(ranks["rank"], ranks["elo_interval_status"])
```

One joint fit rates every entrant from all its wins, draws and losses. The field
average is always 1,200. Ranks follow the unrounded Elo, and equal values share a
rank (1, 1, 3). Rounding can separate two entrants with equal points by less than
0.001 Elo; read them as tied. The same rounding can decide between them in
`select_initial_population`. `matchup_results` holds every pair, `map_results` every entrant on
every map, and `opponent_matrix()` turns one pair column into a grid.

**Watch Out:** an interval needs evidence. When games cannot support one (all
draws, too few spawn pairs, or methods that never sample), the status says why
and the interval stays blank instead of a fake zero width. One entrant that never
wins, or never loses, leaves the Elo interval of the whole field blank; the
expected scores keep theirs.

| Part | What MARL-BGs Does |
| --- | --- |
| Model | Win, draw and loss for every pair in one fit; draws get their own parameter, not half a win |
| Scale | Elo = 1,200 + 400 x strength / ln(10); a small penalty keeps ratings finite |
| Intervals | 5,000 bootstrap resamples that keep whole spawn pairs together; about 95% |
| Expected score | Win 1, draw 0.5, loss 0, with equal map weights |
| Robustness | `worst_20_percent_expected_score`: the mean over the worst 20% of opponent and map cells |
| Your own System | Intervals are kept but marked "Conditional: Sampling not verified" |

## Tiers

```python
print(ranks["policy"], ranks["elo"].round())  # tiers use this rounded Elo
```

Leaderboard tiers are 200-Elo bands. A tier uses the Elo rounded to a whole number,
and each lower edge belongs to its tier: 1,200 is Gold. Tiers are labels only: they
never change rank, rating or admission, and the library does not print them.

| Tier | Elo | Divisions |
| --- | --- | --- |
| Grandmaster | 2,000 and above | None |
| Master, Diamond, Platinum | 1,800-1,999; 1,600-1,799; 1,400-1,599 | Five of 40 Elo each: 5 (lowest) to 1 (highest) |
| Gold, Silver, Bronze | 1,200-1,399; 1,000-1,199; 800-999 | Five of 40 Elo each: Silver 5 is 1,000-1,039, Silver 1 is 1,160-1,199 |
| Iron | Below 800 | Counts down from the top: Iron 1 is 760-799 and Iron 5 is everything below 640 |

## Add a Challenger

```python
challenged = marl_bgs.run_tournament(config="field.json", challenger="tdm-gamma-v2")
print(challenged.table("matchup_results"))
```

The challenger plays Team A against every field member, and the spawn ends swap
between paired games. One joint fit then rates all N + 1 entrants; old Elo is
never carried over. A short field config plays the field's own games too, so a
field of N has N x (N - 1) / 2 matchups and the challenger adds N more.

**Watch Out:** for a weighted field, list the challenger among the entrants with
its weight; a separate `challenger=` leaves its weight undeclared and fails.

## Canonical Tournaments

```bash
python -m marl_battlegrounds canonical --system runs/my-run/checkpoints/CHECKPOINT_ID \
  --metrics priority --output-dir runs/challenge
```

`run_canonical_tournament(system)` adds your method to the released official field.
It reuses the field's checked recorded games, so only your N matchups are played,
then fits everyone together. Play is offline; `models download` fetches files on request.

**Watch Out:** until a release is installed, the call stops with "No released
official tournament snapshot is installed; prepare an approved bundle or use
run_tournament with a custom config". A changed `games_per_opponent` makes a
research run (`protocol_compliant` is False). Local runs never admit or publish.

**From a Checkout:** `python examples/tournaments/canonical_tournament.py command=fixture directory=runs/fixture save=true` runs the route
on artificial records built by [`canonical_fixture.py`](../examples/tournaments/canonical_fixture.py); [`canonical_admission.py`](../examples/tournaments/canonical_admission.py) shows a maintainer admission.

## Select a Field

```python
field = {
    "entrants": ["random", "tdm-alpha-v2", "tdm-beta-v2"], "maps": [42, 43, 44, 45, 46],
    "games_per_opponent": 10, "max_steps": 2,
    "selection": {"size": 2, "failure_policy": "require-complete-field"},
}
games = marl_bgs.run_tournament(config=field, output_dir="selection-games")
decision = marl_bgs.select_initial_population(games, output_dir="population")
```

Declare the rule before any game, play on validation maps, then keep the top
`size` entrants. Ties break by expected score, then by `entrant_order`. The tool
writes `population.json` (with a content hash, `population_id`) and a separate
`refit.json`; a later field with `"selection": {"stage": "test", ...}` tests them on maps 47-51.

**Watch Out:** an unfinished field writes `status="incomplete"` and selects nobody.
The command needs the exact run folder, as [`population_selection.py`](../examples/training/population_selection.py) shows:
`python -m marl_battlegrounds select-population selection-games/RUN_ID --output-dir population`.

## Enter the Leaderboard

You train your method ten times, once with each of the season's ten seeds, and send
your code and your models. Everyone has the same budget: 255 million game steps and
4 hours on one RTX 5090 for each run. So the leaderboard rewards methods that are
efficient in both samples and compute. Read the [Tournament Rules](tournament_rules.md)
first.

| Command | What It Does |
| --- | --- |
| `entry new NAME` | Writes a starter entry in the folder `NAME`: `pyproject.toml`, `entry.yaml`, a `load()` function, a README and, when uv is installed, `uv.lock`, and makes the folder a Git repository. The starter trains the released Recurrent MAPPO recipe against itself, its past saves and the scripted bots. The folder's name is your method's name unless `--name` gives another. |
| `entry check` | Checks that your last commit works: a fresh clone, the install from `uv.lock` (which must install a released marl-battlegrounds from PyPI), the outside models listed under `starting_models` in `entry.yaml`, a 15-minute training test, loading, export to a portable model file and the speed test. |
| `entry train` | Trains your ten runs, or one of them with `--seed`. It starts only when `entry check` has passed for the commit and the commit is pushed. |
| `entry pack` | Picks the models to send, exports and loads each one, and builds the folder to upload, or says what is missing. |
| `entry submit` | Compares the upload with your folder's list and opens the GitHub issue form, filled in (`--no-browser` only prints the link). |

Put your own method into the starter first. `entry train` refuses the unchanged one,
because it is the Recurrent MAPPO baseline. A built-in learner that differs only in
settings, such as seeds, hyperparameters, budget or reward weights, is a duplicate too
([rule 8](tournament_rules.md)), and no command warns you about that.

### Train and Send Your Ten Runs

You send two things: the Git commit with your code, and one public Hugging Face
repository with the models of your ten runs. Five steps:

```bash
python -m marl_battlegrounds entry new my-method     # writes the starter
cd my-method                                         # put your method into it, then:

git add . && git commit -m "My method"               # the commit that trains your models
uv run python -m marl_battlegrounds entry check      # 1. does your code install, train, export and play?
git remote add origin <your GitHub repository URL>   # once: connects your folder to your GitHub repository
git push -u origin HEAD                              # puts your code on GitHub
uv run python -m marl_battlegrounds entry train      # 2. trains the season's ten seeds, one after another
uv run python -m marl_battlegrounds entry pack       # 3. builds runs/entry/models and says what is missing

uv run hf auth login                                 # once: logs you in to Hugging Face
uv run hf upload <your-name>/my-method runs/entry/models .   # 4. puts the folder on Hugging Face
uv run python -m marl_battlegrounds entry submit --models <your-name>/my-method   # 5. checks the upload and opens the form
```

You have entered when you press the button on the GitHub page that step 5 opens. The time
of that issue counts: for Season 2, before 00:00 UK time on March 25, 2027 (midnight at the
end of March 24). A later entry waits for the next season and trains with that season's
seeds.

- **First `entry check`, then train.** The models belong to the commit that trained them, and `entry pack` refuses runs that another commit trained. So every repair after training means training again. `entry train` starts only when `entry check` has passed for your commit and the commit is pushed. Do not commit again before you submit.
- **Start every run with `entry train`,** also in a cluster job, and let it finish in one go. `entry pack` refuses a run that you started by hand or resumed.
- **Did training stop?** Delete the folder of the unfinished run and start the same command again; it skips the finished runs. Each run is checked when it ends, so a missing model shows after the first run.
- **Several GPUs?** `entry train --seed 232735` trains one seed. Run the ten seeds in any order, on any number of machines (run `entry check` once on each), then copy the ten output folders, such as `runs/entry/seed-232735`, next to each other. On a shared folder, start each seed with `--seed`, and never delete the folder of a run that is still training.
- **While you develop,** use any other seed, such as 0. The season's ten seeds are for the runs of the commit you send.
- **The built-in trainer with your own `TrainConfig`:** set `retain_all_actors=true`, or only the chosen model is kept. The starter does this already.
- **The built-in trainer saves the right models by itself.** A loop of your own needs three calls, shown next.

### Save the Models of Your Own Training Loop

If you train with the built-in trainer, skip this part. In a loop of your own, call `entry.save_model`. It gives each model the right file name in the folder that `ENTRY_OUTPUT` names, so there is nothing to name or to copy by hand:

```python
import os

import marl_battlegrounds as marl_bgs
from marl_battlegrounds import entry

seed = int(os.environ["ENTRY_SEED"])          # the season's seed: use it unchanged
total_steps = 250_000_000                     # leaves 5 million for validation games, if you play any

def model(weights):
    return marl_bgs.Policy("My Method", act, variables=weights)

entry.save_model(model(weights), 0)           # once, before training starts

steps = 0
steps_per_update = num_envs * rollout_length  # game steps over all parallel games
while steps + steps_per_update <= total_steps:
    ...                                       # one update of your method
    steps += steps_per_update
    entry.save_model(model(weights), steps)   # after every update

entry.save_model(model(best_weights), best_steps, chosen=True)   # the model to enter
```

- **`act`** is one agent's decision: `act(weights, memory, actor_input, action_mask, key)` returns its action and its next memory. With a recurrent method, also pass one agent's memory at the start of a game, `initial_carry=...`. The name can be anything; the leaderboard shows the one in `entry.yaml`.
- **You may train in any framework. What plays must be JAX.** If you train in PyTorch, for example, write the decision once more in JAX as `act`, and pass `entry.save_model` your current weights as JAX arrays.
- **Is your method a `System` for five agents?** If each agent decides by itself, write that decision for one agent, as `act` above. [entry_loop.py](../examples/your_method/entry_loop.py) trains with such a `Policy`, and `marl_bgs.shared_policy` makes the team from it. [Your Method](your_method.md) explains both. If your loop trains with a `System`, for example because it returns `learning_outputs`, keep it there and pass `entry.save_model` such a `Policy` with the same weights.
- **Call it after every update.** It keeps the first model of every 5 million game steps, and the first one whose weights have changed, and skips the others at almost no cost.
- **`best_steps`** are the steps that this model had trained for, not the current ones, so they are often lower than `steps`. You can mark a better model again and again; the newest mark counts. Without any, the last saved model is entered.
- **The run itself must choose its model,** before it ends. A model that you pick afterward does not count.
- **Stop training at 250 million game steps,** as above: validation games count toward the 255 million too.
- **Several stages in one run?** Count on; `steps` never starts again from 0.
- **A mistake shows early.** `entry.save_model` stops the run and says why if no entry could be made from it, for example when the model from before training was never saved. In a run that has all its models, wrong `best_steps` never stop the last call: a warning says what it did instead. After each run, `entry train` names the model that will be entered.
- **The folder** in `ENTRY_OUTPUT` need not exist. Your loop may save files of its own there, under other names than `step-*.zip`, `chosen.txt` and `run_details.json`; `entry pack` leaves them out.
- **On an RTX 50 card,** such as the RTX 5090 that the limits are set for, an open XLA bug can silently change the results of loops you compile yourself. `entry check` and `entry train` turn its cause off. When you try your loop by hand, do it where you compile, as [entry_loop.py](../examples/your_method/entry_loop.py) does ([why](your_method.md#your-own-compiled-loop)).
- **Is your whole training one jitted scan?** Save from inside it, right after each update, with `steps` that include this update. Save the model you want to enter after the scan, as above:

```python
from jax.experimental import io_callback

io_callback(lambda w, s: entry.save_model(model(w), s), None, weights, steps, ordered=True)
```

**A complete loop to copy:** [entry_loop.py](../examples/your_method/entry_loop.py). Put it at the top of your entry's folder and write `train: uv run python entry_loop.py` in `entry.yaml`. The starter's `load` function finds its models without a change. To try it for a few minutes first:

```bash
ENTRY_SEED=0 ENTRY_OUTPUT=runs/try uv run python entry_loop.py 1000000
```

### Which Models to Send

For each run, send:
- **one model for every 5 million game steps:** the one saved before training starts, then the first one saved from 5 to 10 million steps, the first from 10 to 15 million, and so on up to where your run ends, and
- **the chosen model:** the one that your run chose to enter, or its last saved one if it does not choose. It plays in the tournament.

The built-in trainer and `entry.save_model` both keep these. A run of 250 million steps has up to 51 of these models, plus the chosen one if it is not among them. `entry pack` picks them for you.

### The Folder

```
runs/entry/models/
├── README.md
├── config.json
├── saves.csv
├── seed-232735/
│   ├── step-000_000_000.zip
│   ├── step-005_324_800.zip
│   ├── step-010_240_000.zip
│   ├── ...
│   └── step-250_265_600.zip
├── seed-238987/
│   └── ...
├── ...
└── seed-970858/
    └── ...
```

- **One folder for each of the season's ten seeds.** The tree shows Season 2's; the [rules](tournament_rules.md) list all ten.
- **One file for each model,** `step-` and the game steps that the run has trained so far, nine digits in groups of three. Validation games count toward your budget, but not in this number. The built-in trainer and `entry.save_model` write these files.
- **`config.json`** says what the models are and which code trained them:

```json
{
  "method": "my-method",
  "entry_type": "learned",
  "code": "https://github.com/your-name/my-method",
  "commit": "0123456789abcdef0123456789abcdef01234567",
  "marl_battlegrounds": "1.1.0"
}
```

- **`saves.csv`** has one row for each model. `chosen` is `True` for exactly one model of each seed, and `sha256` is the file's fingerprint (64 characters, shortened here):

```
seed,step,chosen,file,bytes,sha256
232735,0,False,seed-232735/step-000_000_000.zip,3412345,9f86d081...
232735,5324800,False,seed-232735/step-005_324_800.zip,3412345,60303ae2...
232735,235110400,True,seed-232735/step-235_110_400.zip,3412345,fd61a03a...
```

`entry pack` writes both files and a short `README.md`. They stand at the top of your Hugging Face repository. `entry submit` notes the exact version (commit) of that repository, and only this version counts; later changes do not.

- **Size:** a model file has about 3 to 19 MB, so ten runs have 1.5 to 9.5 GB. Upload some days before entries close; if the upload stops, start the same command again. If Hugging Face refuses the size, tell us in your GitHub issue.
- **A system written by hand** has one model, `script.zip`, beside `config.json` with `"entry_type": "scripted"`. Set `entry_type: scripted` in `entry.yaml` and let `load()` return it as a `marl_bgs.Policy`. It trains nothing, so `entry check` skips the training test and you skip step 2.
- **Each class has its own weights?** In a loop of your own, give `entry.save_model` a `Policy` that picks the weights by the agent's own class. A run of the built-in trainer with separate weights for each class, such as HAPPO, cannot be entered yet.
- **One program for the whole team, or messages between teammates?** The rules allow both, but `export_model` cannot write such models yet. Version 1.1.1, planned for January, adds it. We announce it in the [News](https://marl-battlegrounds.com/#news). Develop your method now, but train your ten runs after that update: installing it makes a new commit, and the models belong to the commit that trained them.

### What `entry pack` Tells You

It checks every file by loading it, and it stops with a plain list of what is missing, for example:

```
seed-562873: no model saved from 45 to 50 million steps
seed-613020: no model saved before training starts
seed-831369: folder missing
```

When nothing is missing, it says so, with the number of runs and models and the size: `Ready to upload: 10 runs, 517 models, 1.8 GB.`

### What `entry check` Needs

- **The right models.** The check reads what its 15-minute run saved by the rules of
  `entry pack`: a model from before training, one for each 5 million game steps so far,
  files that load and, in a loop of your own, weights that changed. If something is
  wrong, it says what, before you train for days. It also says what your counted steps
  make in 4 hours: 250 million need about 17,400 steps a second.
- **A model to enter.** Loading, export and the speed test use the model your run would
  enter. With `entry.save_model` that is the last saved one until your loop passes
  `chosen=True`. The built-in trainer chooses its first one at its first validation
  ([`training.current_choice`](training.md#validation-and-the-best-checkpoint)). A slow
  computer may not get there in 15 minutes: then the check has not passed yet, and
  `entry check --train-minutes 60` gives it more time.
- **Your seed.** Your train command or your code must read `ENTRY_SEED`.
- **Ten minutes** at most for loading, and ten more for export. The check exports the model that
  the run chose, not what your load function returns, so a wrapper added in `load()` is
  not what plays. Leave the starter's `load()` as it is, whether you use the built-in
  trainer or `entry.save_model`; only a system written by hand needs its own.
- **An RTX 5090 for the speed test.** On other cards it shows the reading and says "not
  measured". An NVIDIA GPU is recommended for the rest: without one, the check takes
  about 17 minutes on a 16-core CPU, plus the first download of your packages.
- **Every model your runs use.** Commit small outside weights to your repository
  (ordinary Git files of up to 100 MB each). List everything else under
  `starting_models` in `entry.yaml`: every released model your runs start from, train with or play against, for example
  `MARL-BattleGrounds/tdm-season-0-recurrent-ippo@final`, and any public Hugging Face
  model by its address and commit, `hf://<owner>/<repo>@<40-character commit>/<path>`,
  where the path is a file, a folder or `*` for the whole repository. The test run
  trains without internet, so a model missing from the list shows here.

**An entry made with version 1.0.3 or 1.0.4** does not know the season's seeds. Make a
new starter with 1.1.0 and move your method into it, or change `==1.0.4` to `==1.1.0` on
both marl-battlegrounds lines in `pyproject.toml`, run `uv lock`, let your train command
use `$ENTRY_SEED` and `$ENTRY_OUTPUT`, let `load()` read the folder in `ENTRY_OUTPUT`,
and commit.

### How We Score

**The Season.** We publish a new leaderboard at 00:00 UK time (Europe/London) on January
1, April 1, July 1 and October 1. Season 1's table is published on January 1, 2027. Season
2's entries close at 00:00 UK time on March 25, 2027, and its table is published on April
1, 2027. The website's [leaderboard](https://marl-battlegrounds.com/#leaderboard) shows the
current table. Every season's table, games and models are on Hugging Face.

**Your Entry Arrives.** We test that your code installs, trains, exports and plays. If your
entry fails because of a fault, you may repair it once, until 00:00 UK time on March 28.
Commit the repair and train the ten runs again. A weak result is not a fault. If your
repository is private, tick the box on the form: we
reply with a read-only key for that one entry, which you add as a deploy key with write
access off.

**The Games.**

- After the close, every team plays 100 games against every other team, 20 on each test
  map 47 to 51. The spawn ends swap between paired games.
- Both teams use the same five-class roster in the same order (Mage, Warrior, Hunter,
  Rogue and Priest). First to 20 points wins, and a game still running at tick 300 is a
  draw.
- Each agent sees what lies in its own sight plus what its living teammates see, and no
  system ever reads hidden game data. Memory starts fresh every game, and weights never
  change during the games.
- A game step is one tick of one game, and every game a run plays counts toward its 255
  million: training, validation, self-play and games against opponents. 512 games side by
  side make 512 game steps per tick.

**The Ratings.**

- We fit one joint Elo for all teams of the season, as in
  [Read the Ratings](#read-the-ratings). A method's Elo is the average of its ten teams'
  Elos, and a system written by hand has its one team's Elo. The point margin stands
  beside it: Elo counts who won, and margin counts by how much.
- The nine methods with the highest Elo are the season's Big 9. They are entered in the
  next season automatically, with the same models unless new ones are sent. If an entry is
  removed, the next one takes its place.
- [Tiers](#tiers) are labels beside the rank. Elo is counted anew every season, so ratings
  of different seasons cannot be compared.
- Rank 1 of each season joins the Hall of Champions. A method that stays Rank 1 gets one
  banner showing its reign.
- Each table shows every entry's type (Learned, Scripted or Hybrid) and how it
  runs (Execution and Teammate Messages). Neither changes its rank.

**Why These Numbers.**

- **Ten runs with the same seeds for everyone:** every method counts by the average of
  its ten teams.
- **One budget for everyone** means an entry wins by learning more from each game step.
- **The play limits** exist because every entry becomes a downloadable training opponent,
  so a slow or memory-hungry one would slow down everyone who trains against it.

## Next

- [Tournament Rules](tournament_rules.md): the ten rules of the Official Leaderboard.
- [Metrics](metrics.md): compare every entrant's play, each from its own side.
- [`canonical_tournament.py`](../examples/tournaments/canonical_tournament.py): a runnable tour of released fields.
