# robotic-manip-final

A KUKA iiwa14 with a stick pushes a T-shaped block across a table. The block's
friction and the position of a hidden rod inside it are unknown. The robot
estimates them from probing pushes with a grid Bayes filter, then pushes the
block to a goal pose with MPC. The project compares probing strategies (none,
random, and a learned PPO policy) on estimation and placement.

Definitions (units, frames, push space, timing, measurement, models) are in
[the system reference](docs/system.md).

## Setup

On Windows, run everything in WSL. 

```sh
uv sync
uv run pytest
```

### On the MIT Engaging cluster

The cluster's system libraries are older than Drake's Linux wheels need, so the
project runs inside an Apptainer image with `uv` and Python 3.14:

```sh
module load apptainer
apptainer pull ~/uv-py314.sif docker://ghcr.io/astral-sh/uv:python3.14-bookworm
apptainer exec ~/uv-py314.sif uv sync
```

Build the image and the environment inside an allocation with enough memory
(`salloc -p mit_normal -c 4 --mem=16G`); creating the image needs several GB.
Prefix commands with `apptainer exec ~/uv-py314.sif` (add `--nv` on GPU
nodes). Download the trained models into `data/models/` (see Data layout). Batch scripts are in `scripts/cluster/`; create
`logs/` once before submitting.

### Data layout

`src/paths.py` defines where generated files go:

| Folder | In git | Contents |
| --- | --- | --- |
| `data/reference/` | yes | inputs that are costly to regenerate: recorded truth-sim trials, the fitted tip-path family |
| `data/runs/` | yes | simulation and training outputs the report cites: replay reports, transfer and placement episode records, PPO training curve, surrogate logs; written once |
| `data/analysis/` | yes | tables and figures derived from `data/runs/`, one folder per topic, each with a `<script>.provenance.json` (command, inputs, outputs, commit); safe to regenerate |
| `data/models/` | no (GitHub release) | trained surrogate ensemble and PPO policy |
| `data/work/` | no | regenerable intermediates: surrogate shards, PPO checkpoints, caches |

Download the trained models from the
[`models-2026-11-22` release](https://github.com/NoahSchiro/robotic-manip-final/releases/tag/models-2026-11-22)
into `data/models/`:

```sh
mkdir -p data/models
for f in surrogate_ensemble.npz ppo_policy.zip; do curl -L -o data/models/$f https://github.com/NoahSchiro/robotic-manip-final/releases/download/models-2026-11-22/$f; done
sha256sum data/models/*
```

The checksums should match the release notes.

## Usage

Every command is a `main.py` subcommand; `uv run python main.py <command> --help`
lists its options. Commands that open Meshcat print its URL; `--headless`
skips visualization.

### Watch the simulation

```sh
# One demo push
uv run python main.py simulate
```

### Estimate the unknown parameters

```sh
# Random probing pushes with a Bayes update after each
uv run python main.py simulate --estimate --pushes 5
# Fix the truth instead of sampling it from the seed
uv run python main.py simulate --estimate --pushes 5 --seed 123 --mu 0.8 --rod-x 0.0 --rod-y -0.04
# Let the trained policy choose the pushes
uv run python main.py simulate --estimate --policy ppo
# Update the belief with the fast surrogate instead of the Drake model (the truth stays Drake)
uv run python main.py simulate --estimate --predictor surrogate
```

Without `--headless`, the belief is shown after every push. In Meshcat, yellow
discs on the block's top face show where the rod might be (area ∝
probability), beside a red marker at the true rod. A matplotlib window charts
the belief over rod position and friction against the truth, with the entropy,
the most likely hypothesis's probability, and its error in grid steps.

To save a push-by-push belief figure:

```sh
# Run one headless episode in Drake and save the belief after each push
uv run python -m scripts.plot_belief record --seed 123 --pushes 3 --out data/work/belief_seed123.npz
# Plot it (numpy and matplotlib only)
uv run python -m scripts.plot_belief plot data/work/belief_seed123.npz --out data/analysis/belief/belief_seed123.png
```

### Place the block with MPC

```sh
# No probing: MPC from the first push, estimating eta as it goes
uv run python main.py simulate --mpc
# Random probing first: 3 random pushes, then MPC
uv run python main.py simulate --mpc --probe-pushes 3
# Plan with the true eta (the controller alone)
uv run python main.py simulate --mpc --plan-with-true-eta
# Set the start and goal poses (x m, y m, yaw deg)
uv run python main.py simulate --mpc --start 0.55 -0.15 0 --goal 0.55 0.15 130
```

Before each push, the MPC predicts where every candidate push would leave the
block under the current best estimate of eta and takes the cheapest one the
arm can reach. Probe and MPC pushes share one budget (`--max-pushes`). An
episode succeeds within `--position-tolerance` and `--yaw-tolerance` of the
goal. Meshcat shows the goal as a translucent block and the predicted outcome
of each MPC push as a yellow one.

`--record FILE.html` saves a standalone Meshcat replay of the run (open it in
a browser). It is timed by simulation time, so the pauses for planning and
estimation between pushes are skipped. It works with `--headless`, and with
`--estimate` and the single demo push as well. The replay includes the goal,
the belief discs (shown at 8 sizes, so their changes can be recorded) and the
predicted outcome of each MPC push, each updated at the simulation time it was
drawn.

```sh
uv run python main.py simulate --mpc --headless --seed 95001 --probe-pushes 1 --record data/work/episode.html
```

### Evaluate probing strategies

```sh
# Random probing only (no trained assets needed)
uv run python main.py evaluate --random-only --push-budget 3 --episodes 4 --seed 70000 --out data/runs/random_report.json
# Trained policy vs random probing on the same episodes
uv run python main.py evaluate
uv run python main.py evaluation-report
# Narrated episodes of the trained policy
uv run python main.py demo
```

To score a trained policy in the surrogate world and see which pushes it chooses:

```sh
uv run python -m scripts.evaluate_policy
# Rescore the saved episodes (data/runs/ppo_evaluation) without running them
uv run python -m scripts.evaluate_policy --from-json
```

Each `evaluate` episode runs, on identical conditions in the Drake truth sim,
the trained policy until it stops, then two baselines with the same number of
pushes: random pushes from the policy's 396-push lattice, and random pushes
from its long, fast subset (at least 6.8 cm and 11 cm/s). Reports give each
episode's parameter errors, reward, push count, and stop reason. On the
cluster, `scripts/cluster/evaluate_transfer.sbatch` runs one episode per array
task (`FIXED_PUSHES=3` makes every strategy push exactly three times, the
policy choosing which pushes; `--fixed-pushes` does the same for
`evaluate`); combine them into paired statistics (mean difference, standard
error, paired t-test and Wilcoxon signed-rank p-values) with:

```sh
uv run python -m scripts.merge_evaluations data/runs/transfer/episode_*.json --out data/analysis/transfer/summary.json
```

### Probing before placement

```sh
# One placement episode: 3 learned probes, then MPC (Drake truth and filter)
uv run python main.py placement-eval --seed 95000 --condition learned:3 --out data/work/95000_learned_3.json
```

Conditions are `true_eta` (MPC with the true parameters), `none` (no
probing; MPC plans with the estimator's running estimate), `nominal_eta` and
`farthest_eta` (MPC plans with a fixed η, never updated: the grid point
nearest the grid's mean, or the one farthest from the true η), or
`<learned|random|long_fast>:<probes>`. Probes and placement
pushes share `--max-pushes`. The record holds the distance and angle to the
goal after every push, so success at any looser tolerance or smaller budget
can be scored afterwards; run at the tightest tolerance of interest.
`--task` picks where start and goal are drawn: `near` (default; both within
10 cm of (0.55, 0) m, the task the PPO policy was trained on) or `far` (both
0.50–0.65 m from the arm base within ±55°, where the arm reaches every lattice
push, and 0.30–0.45 m apart). A seed has the same true parameters in both.
On the far task the learned prober sees positions shifted so the episode
starts at (0.55, 0) m, inside its training workspace; its action mask uses the
true pose. Records hold the estimator's MAP error after every push.
`scripts/cluster/placement.sbatch` runs one (seed, condition) per array task,
for consecutive seeds or a `SEED_FILE`; its header lists the submissions.
Pick seeds by true friction with:

```sh
uv run python -m scripts.select_seeds --max-mu 0.3 --start 96000 --count 30 --out data/runs/placement/low_mu/seeds.txt
```

### Placement trials

The main comparison varies two factors:

- **Task:** near or far.
- **Condition** (13 per task):
  - Probing, then MPC: learned, random, or long-fast random probes, with 1, 2 or
    3 probes (9 conditions).
  - No probing: there is no probing phase, and the MPC plans with an η from one
    of these sources (4 conditions):
    - the estimator, updated from the MPC's own pushes (`none`)
    - the true parameters (`true_eta`)
    - the grid point nearest the grid's center (`nominal_eta`)
    - the grid point farthest from the true parameters (`farthest_eta`)

Each task and condition is run on the same 30 seeds (95000–95029). A seed fixes
the hidden parameters. Within a task it also fixes the start and goal poses, so
episodes are compared seed by seed. The records are in
`data/runs/placement/main/<task>/<seed>_<condition>.json`.

Additional trials, all on the far task:

| Trial | Seeds | Conditions | Records |
| --- | --- | --- | --- |
| Low friction | 30 seeds with true μ ≤ 0.3 (96000–96101, `low_mu/seeds.txt`) | all 13 | `data/runs/placement/low_mu/far/` |
| High friction | 30 seeds with true μ ≥ 0.6 (97000–97083, `high_mu/seeds.txt`) | the 4 η sources | `data/runs/placement/high_mu/far/` |
| Confirmatory one-probe test | 90 new seeds (98000–98089) | `none`, `learned:1`, `random:1` | `data/runs/placement/confirm_one_probe/far/` |

The confirmatory test's hypotheses were fixed before it ran (`docs/system.md`).
`data/runs/placement/superseded/` keeps runs that later ones replace: a
three-seed pilot from before the MPC's reachability limits, and the first `none`
episodes of the main comparison, which predate per-push estimates (the rerun in
`main/` reproduces them push for push). The submission commands are in the
header of `scripts/cluster/placement.sbatch`.

Score the records into CSV tables: result sets, success by tolerance and push
budget, episode outcomes, paired comparisons (success with the exact McNemar
test; on the seeds both conditions reach, total pushes and placement pushes
after probing, each with a 95% t interval and a paired t-test), the confirmatory run's pre-specified tests, the filter's
error after each push, unpaired and paired, and how placement cost grows with
the error of a fixed η (`sensitivity`, `estimator_error`).
With no `--set`, the script reads the default sets listed in it (the trials
above: near, far, low and high friction, and the confirmatory run); `--set NAME FOLDER...`
names a set of record folders instead. The tables go to `data/analysis/placement/`:

```sh
uv run python -m scripts.summarize_placement
```

The figures are made separately: `success.png` (success by push budget at
tolerances 0.5 cm/5°, 1 cm/10° and 2 cm/20°) and `paired.png` (per seed, the
pushes saved by knowing η: each other η source against the MPC with η known,
`true_eta`), and `estimation.png` (the filter's error after each push, probes
against the MPC's own placement pushes, for the sets that have both), and
`sensitivity.png` (extra pushes against the error of the fixed η, with the
estimator's error after three placement pushes shaded), in the same folder:

```sh
uv run python -m scripts.plot_placement --figures success paired --set near data/runs/placement/main/near --set far data/runs/placement/main/far
uv run python -m scripts.plot_placement --figures estimation sensitivity
```

### Check the arm motion

```sh
# Random pushes: transfer clearance, joint speeds, tracking, release
uv run python -m scripts.diagnose_motion --seed 123 --pushes 2 --out data/runs/motion/motion.json
# The validation push sets, with a Meshcat replay to open in a browser
uv run python -m scripts.diagnose_motion --plan scripts/motion_plans/extremes.json --friction 0.1 --out data/runs/motion/extremes_mu01.json --html data/work/extremes_mu01.html
uv run python -m scripts.diagnose_motion --plan scripts/motion_plans/stress.json --out data/runs/motion/stress.json
```

A plan file lists pushes by side index (0–7 counterclockwise around the outline,
starting with the crossbar's bottom end), position `s` along the side's usable
span (0–1), speed (m/s), and contact time (s); `--friction` overrides the
plan's table friction. `scripts/motion_plans/extremes.json` covers the corners
of the push space (fastest and slowest, shortest and longest, every corner
inset, cross-T transfers), run at friction 0.1, 0.5, and 0.9;
`scripts/motion_plans/stress.json` goes beyond the speed and distance limits.

Each push reports its peak joint speed as a fraction of the joint's limit, its
sideways, along-track, and vertical tracking errors, when the stick clears the
block after the push and whether it touches it again, and how far the block
moves after the measurement ends.

### Compare how informative pushes are

```sh
uv run python -m scripts.push_informativeness --out data/runs/push_informativeness.json
# Plot saved results without re-simulating
uv run python -m scripts.push_informativeness --from-json data/runs/push_informativeness.json --plot data/analysis/push_informativeness
```

For every contact on the MPC grid, at matched push distances (1.5, 4.5, and
9 cm) and several speeds, this predicts the estimator's measurement under a
hypothesis and under its neighbour one grid step away in friction, rod x, or
rod y. It reports how far apart the two predictions are relative to the
estimator's noise (`CALIBRATED_R`): about 1 or more means one push noticeably
shifts the belief between them. The plots show the median over contacts by
speed and distance, and one push type's separation at every contact point.
Planning-only, about 3 minutes on 12 workers.

### Where the block can be pushed

```sh
uv run python -m scripts.plot_reach
```

For each block position on the table, the share of the 396 lattice pushes
whose approach and end points lie in the arm's reach band (0.42–0.78 m from
the base), averaged over block yaw, with the workspace and start/goal disks.
About 30 s.

### Check the prediction model against the truth sim

```sh
uv run python -m scripts.model_bias --out data/runs/model_bias.npz
```

Re-predicts every recorded replay push at the true parameters (at the model's
timestep and at the truth sim's), at the nearest grid hypothesis, and over a
friction sweep, then prints the mismatch by friction band, the mean residual
per measurement component, and the friction each trial's pushes favour. About
12 minutes on 12 workers.

### Data, calibration, and training

| Command | What it does |
| --- | --- |
| `calibrate` | Measures the estimator's prediction-error covariance R from truth-simulation pushes and prints the constant for `estimator.CALIBRATED_R` |
| `record-trials` | Records multi-push trials in the truth simulation to `data/reference/replay_trials.npz` |
| `replay` | Scores the estimator on recorded trials and writes `data/runs/replay_report.json`; `--save-predictions` caches the grid predictions so `--load-predictions` can rescore them (for example with another `--subcells`) in seconds |
| `calibrate-path-family` | Fits how the arm's executed tip path deviates from the commanded one, from recorded trials |
| `gen-surrogate-data` | Generates one shard of surrogate training data from the Drake prediction model, with pushes drawn uniformly from the push space (about 10 samples/s on 12 workers); give each shard its own `--seed` and `--out` |
| `train-surrogate` | Trains the surrogate's MLP ensemble on one or more shards (`--dataset a.npz b.npz ...`); `--device cuda` trains on the GPU |
| `train-ppo` | Trains the probing policy in the surrogate world, choosing among the MPC's 396 lattice pushes or stop; `--resume` continues from the latest checkpoint in `--out` |

## Code layout

`main.py` holds the command-line interface and assembles each run.

| Module | Contents |
| --- | --- |
| `src/world/` | The block and table (`object`, `geometry`); arm, stick, IK and trajectories (`iiwa`, `pdcontroller`); Drake scene and Meshcat drawing (`scene`); a push and the push space every module samples from (`action`, `push_space`); the continuous truth simulation and what a push records (`recording`, `observation`) |
| `src/estimation/` | Unknown parameters and hypothesis grid (`params`); Drake prediction model (`dynamics`); grid Bayes filter (`estimator`); R calibration (`calibration`); recorded trials and their replay (`trials`, `replay`); live belief views (`belief_view`) |
| `src/surrogate/` | Surrogate network and predictor (`model`), data generation (`data`), training (`train`), tip-path deviation family (`path_family`) |
| `src/policy/` | The surrogate-world PPO environment (`env`), training (`train`), and the trained policy as a Drake-world push selector (`deploy`) |
| `src/control/` | The shared Drake push loop and selectors (`probing`); MPC (`mpc`); placement episodes (`episode`) |
| `src/evaluation/` | Drake transfer of the prober (`transfer`), placement under probing conditions (`placement`), training report (`report`) |
| `src/constants.py` | Values shared across modules, defined once: rod mass, simulation timing, workspace, push lattice, MPC cost |
| `src/experiment.py` | The setup built from them: simulation configs, the push lattice, the reference block, the placement tasks, and how a seed becomes an episode |
| `src/demo.py` | The interactive `simulate` command: one demo push, a run of estimation pushes, or a placement episode |
| `src/paths.py`, `src/cli.py`, `src/dataset_file.py`, `src/provenance.py` | Data layout; shared command-line options; dataset files; the code version recorded with results |
| `scripts/diagnose_motion.py` | Motion checks for random or listed pushes: joint speeds, tracking, release, post-measurement motion; optional Meshcat replay |
| `scripts/motion_plans/` | Push lists for the motion checks (extreme pushes, stress pushes) |
| `scripts/model_bias.py` | Prediction model against the truth sim on recorded pushes: mismatch, timestep effect, best-fit friction |
| `scripts/push_informativeness.py` | How well pushes of each speed, distance and contact point separate neighbouring hypotheses |
| `scripts/plot_reach.py` | Where the block can sit: share of lattice pushes the arm reaches at each block position |
| `scripts/evaluate_policy.py` | Trained policy against random probing on paired surrogate episodes: errors, push counts, and the speeds, distances and directions it chooses |
| `scripts/plot_belief.py` | Push-by-push belief figure |
| `scripts/cluster/` | Slurm batch scripts for the Engaging cluster (PPO training, Drake transfer evaluation) |
| `scripts/summarize_placement.py` | Placement records scored into CSV tables: success by tolerance and push budget, paired comparisons, estimation error per push |
| `scripts/plot_placement.py` | Placement figures: success by push budget, pushes saved by knowing η, estimation error per push |
| `scripts/select_seeds.py` | Episode seeds whose true friction lies in a range, for targeted placement runs |
| `scripts/merge_evaluations.py` | Paired statistics over per-episode evaluation reports |

## Implementation notes

- **Simulation time.** Pushes run one after another in one continuous
  simulation; nothing resets between them. The simulation clock and the views
  stop while the filter updates or the MPC plans.
- **Run times.** One truth-simulation push takes about 20–35 s of wall time. A Drake
  belief update over all 405 hypotheses takes roughly 1–2 min, and an MPC
  decision about 35–45 s, on 12 workers (`--workers`).
- **Workspace.** The seed draws start and goal poses within 10 cm of
  (0.55, 0) m. The arm reaches the push height for x between about 0.40 and
  0.75 m, so set wider custom layouts along y.
- **Recalibration.** After changing the prediction model, the measurement (including
  `--settle-time`), the hypothesis grid, or the push space, rerun `calibrate` and paste its constant
  into `src/estimation/estimator.py`; re-record trials after changing the arm motion or
  the push space.
- **Likelihood.** `--nu` sets the Student-t likelihood's degrees of freedom
  (default 3, which keeps one badly mispredicted push from eliminating the
  right hypothesis); `--nu 0` uses a Gaussian.
- **Tests.** Most tests take seconds; surrogate-environment tests need
  `data/models/surrogate_ensemble.npz` and `data/reference/path_family.npz` (about two minutes).
  They do not replace short Drake runs for physics changes.
- **CPU-only PyTorch on Linux.** `uv sync` installs the GPU build from the
  lockfile. For a CPU-only local environment:

  ```sh
  uv venv --python 3.14 .venv
  uv pip install --python .venv/bin/python --torch-backend cpu 'torch>=2.15'
  uv pip install --python .venv/bin/python 'drake>=1.58.0' 'gymnasium>=1.4.0' 'matplotlib>=3.11.2' 'sb3-contrib>=2.9.2' 'stable-baselines3>=2.9.2' 'pytest>=9.2.0' 'mypy>=2.4.1' 'ruff>=0.17.3' 'scipy>=1.18.1'
  ```

  Then use `uv run --no-sync`, since a plain `uv run` re-syncs to the GPU build.
