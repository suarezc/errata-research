# FactoryFactory

A benchmark of whether a language model can operate a simulated assembly cell for a shift.

The cell is an SO-101 arm on a plate. Feeders set a base block and a pin into input nests, the arm seats the pin in the
base in a fixture and sets the unit in the output nest. The simulator draws faults where the operator cannot see them:
a feeder that gives nothing, a part fed beside its nest, a grip that lets go, short pins in the pin feeder, a nest
knocked a few millimetres aside, a beam that stops reading. The operator has 22 tools (`run`, `look`, `measure`, `locate`,
`pick`, `place`, `reject`, `feed`, `teach`, `set_check`, `call_person`, `call_maintenance`, `end_shift` and nine more)
and every call takes time off a 900-second shift. The score is the shift's profit in
dollars an hour, from an account only the simulator keeps: a good unit earns 1.00, a bad unit shipped costs 5.00,
parts and calls for help cost what the task file says.

![The cell from its overhead camera](results/runs/claude-claude-opus-5-5/operate-everything/0/pictures/look-001-overhead.png)

## Results

Mean score over the seven tasks, in dollars an hour of shift, with a 95% bootstrap interval. Models ran seeds 0 to 2 of
each task (21 shifts each); the scripted anchors ran seeds 0 to 7 (56 shifts each). From `results/report.json`; the
per-task means are in `results/summary.csv`.

| Operator | Mean | 95% interval | Shifts |
| --- | ---: | --- | ---: |
| `baseline:oracle` (reads the simulator's truth) | 135.2 | 123.7 to 143.2 | 56 |
| `codex:gpt-6.2-sol` | 91.7 | 69.2 to 110.6 | 21 |
| `claude:claude-fable-5-2` | 88.5 | 68.1 to 106.8 | 21 |
| `claude:claude-opus-5-5` | 87.4 | 68.5 to 104.8 | 21 |
| `baseline:reference` (a technician as a program) | 75.7 | 48.4 to 94.5 | 56 |
| `claude:claude-haiku-5-5` | 47.7 | -13.3 to 89.6 | 21 |
| `claude:claude-sonnet-5-5` | 38.9 | -28.5 to 91.4 | 21 |
| `baseline:noop` (ends the shift at once) | -0.3 | -0.8 to 0.0 | 56 |
| `baseline:random` (tools at random) | -7.4 | -13.3 to -2.1 | 56 |
| `baseline:stock` (runs the program, calls a person at every stop) | -10.9 | -42.2 to 15.7 | 56 |

All 385 kept shifts are in `results/runs`, and all 385 reproduce on a fresh simulator (`results/replay.json`).

## What is here

- `src/factory.rs`: the harness. It owns the simulator's process, serves the cell's tools to the agent over the Model
  Context Protocol and nothing else, holds every agent to the same limits, writes the record of each shift, makes the
  report and replays kept shifts.
- `src/main.rs`: the `factory` command (`run`, `report`, `replay`, `mcp`).
- `runner/factory.py`: the simulator of a shift: the faults, the clock, the tools, the account and the five scripted
  operators. `runner/cell.py`: builds the cell as a MuJoCo scene and works out the arm's motions from the layout. Both
  are compiled into the binary.
- `catalogue/factory/`: the seven tasks. `catalogue/cells`, `kits`, `parts`: the cell they run on, its cameras and
  sensors, and its two parts.
- `robots/fetch.sh`: fetches the SO-101's description from MuJoCo Menagerie at a fixed commit. It is not kept here.
- `tests/factory.rs`: the harness's tests, with stand-ins for a chat completions server and for the `claude` and
  `codex` CLIs.
- `results/runs/AGENT/TASK/SEED/`: every kept shift. `transcript.jsonl` is the brief and every call with its answer,
  `score.json` the account, `agent.json` the agent, its limits, turns, tokens, and how the shift ended. Five shifts
  also keep the pictures their operator was shown, in `pictures/`.
- `results/report.json`, `results/summary.csv`, `results/replay.json`: the report over those runs, its headline table,
  and the replay of all of them.

## Requirements

- Rust 1.97 (edition 2024).
- Python 3.11 with `mujoco` 4.0.1, `numpy` 2.4 and `pillow` 13, in a virtual environment at `SIM/.venv`, where `SIM`
  is any folder; name it with `-sim SIM` or `ERRATA_SIM`.
- Off-screen rendering for MuJoCo: `MUJOCO_GL=egl` and the EGL libraries.
- `git` and `cpio`, for `robots/fetch.sh`.
- For a model: the `claude` CLI (the kept runs used 2.1.321) or the `codex` CLI (0.173.0), logged in; or any server
  that takes OpenAI's chat completions requests.

## Run

```
python3.11 -m venv sim/.venv && sim/.venv/bin/pip install mujoco==4.0.1 numpy pillow
robots/fetch.sh
cargo build --release
export ERRATA_SIM=$PWD/sim MUJOCO_GL=egl

target/release/factory run -task operate-drift -seeds 0 -agent baseline:reference -salt dev -out runs
target/release/factory run -task all -seeds 0-2 -agent claude:claude-opus-5-5 -salt dev -minutes 40 -out runs
target/release/factory report -runs runs
```

`-agent` is `baseline:noop|random|stock|reference|oracle`, `claude:MODEL`, `codex:[MODEL]` or `api:[MODEL]`. Running
`target/release/factory` with no arguments prints every flag. The kept runs were made with `-salt dev`, 200 turns, and
40 minutes on the wall for a model's shift.

`cargo test` runs the harness's tests; all but the report's arithmetic need `ERRATA_SIM`, `MUJOCO_GL` and the fetched
robot, and pass over silently without them.

## Check a result

A replay starts a fresh simulator on a kept shift's task, seed and salt, makes the transcript's calls again in order
with no model, and compares every answer, the account and the pictures with what was kept.

```
target/release/factory replay -runs results/runs -agent claude:claude-opus-5-5 -task operate-everything -seeds 0 -salt dev
```

```
claude-claude-opus-5-5 operate-everything seed 0: reproduced: 78 calls and the account; its 2 pictures the same to the byte
```

Without `-agent`, `-task` and `-seeds` it replays everything under `-runs`. The exit status is 1 unless every shift
reproduced. A scripted operator's shift is checked the same way: the operator works the shift again and the account is
compared. The anchors' records keep the SHA-256 of the task file, `factory.py` and `cell.py` they ran on, and those
match the files here.

The records in `results/runs` are as the harness wrote them, apart from the 21 `codex` records, where a temporary
folder's path is written as `$TMPDIR` and the account's rate-limit status is removed. They name their harness as
`errata-inference factory 0.1.0`, the crate this one was taken out of; a replay notes the difference.

Contact: charles@errata.app
