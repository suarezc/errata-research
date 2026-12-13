# Errata research

Errata is working on AI that runs small automated assembly cells: an arm on a plate with fixed inputs and outputs, and
a model that keeps it producing when parts arrive a few millimetres off, a grip slips or a sensor dies. This repository
holds two pieces of that work. All results are from simulation.

## Recovery fine-tuning

[recovery/](recovery/): a post, the experiment's code and its episode logs.

SmolVLA (`lerobot/smolvla_libero`) is asked to carry a bowl to a plate in LIBERO, and the bowl is put back on the table
as it is lifted. The stock policy recovers in 1 of 40 episodes. Fine-tuned for 1,000 steps on 10 rescue demonstrations
made by a program Claude wrote, it recovers in 37 of 40; on 100, in 38 of 40. With rescues from a program Claude wrote
in one attempt from three failed episodes, 35 of 40. The fine-tune costs the other tasks, 84 of 100 on the standard
suite falling to 45, and adding 120 episodes of the original training set brings it back to 80 with 35 of 40 recovered.
Numbers are in [recovery/results/results.csv](recovery/results/results.csv).

[![Three runs from one start: stock, stock with a rescue program, fine-tuned](recovery/media/three-runs.png)](recovery/media/three-runs.mp4)

```
cd recovery/code
./score.sh stock
./collect.sh && ./train.sh D10 "work/calm work/resc" "--plain 25 --rescues 10 --repeat 10"
./score.sh D10
```

## FactoryFactory

[factoryfactory/](factoryfactory/): a benchmark of whether a language model can operate a simulated assembly cell for a
shift. The model gets the cell's 22 tools and a 900-second shift; the simulator draws faults the model cannot see and
keeps the shift's true account. The score is profit in dollars an hour.

| Operator | Mean score over seven tasks | Shifts |
| --- | ---: | ---: |
| Scripted oracle, reads the simulator's truth | 135.2 | 56 |
| `gpt-6.2-sol` | 91.7 | 21 |
| `claude-fable-5-2` | 88.5 | 21 |
| `claude-opus-5-5` | 87.4 | 21 |
| Scripted reference operator | 75.7 | 56 |
| `claude-haiku-5-5` | 47.7 | 21 |
| `claude-sonnet-5-5` | 38.9 | 21 |
| The cell's program with a person on call | -10.9 | 56 |

Numbers are in [factoryfactory/results/report.json](factoryfactory/results/report.json). Every kept shift is in the
repository and can be replayed on a fresh simulator, call by call.

```
cd factoryfactory
cargo build --release
target/release/factory run -task operate-drift -seeds 0 -agent baseline:reference -salt dev -out runs
target/release/factory replay -runs results/runs -agent claude:claude-opus-5-5 -task operate-everything -seeds 0 -salt dev
```

Each folder's README lists its files, what it needs and how to check a result.

Contact: charles@errata.app
