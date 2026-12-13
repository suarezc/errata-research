# Recovery fine-tuning

How cheaply can a vision-language-action policy be taught to recover from a lost grasp? The post is
[post.md](post.md); this folder holds it, the code of the experiment and the episode logs its numbers rest on.

The policy is SmolVLA, the public `lerobot/smolvla_libero` checkpoint. The task is LIBERO-Spatial task 2, "pick up the
black bowl from table center and place it on the plate". As the bowl is lifted the simulator puts it back where it
started, so the hand closes on nothing. The stock policy carries on as if it held the bowl.

A rescue is an episode in which a program takes the arm after the bowl is put back, goes back for it and finishes the
task. Rescues become demonstrations, and the public checkpoint is fine-tuned on them for 1,000 steps. Both rescue
programs were written by Claude: the tuned one was adjusted over many tries against the simulator, and the one-shot one
came from a single prompt holding three failed episodes.

[![Three runs from one start](media/three-runs.png)](media/three-runs.mp4)

## Results

Recoveries on 40 held-out disturbed starts, and episodes done of 100 on the standard LIBERO-Spatial suite. From
`results/results.csv`.

| Policy | Recovered, of 40 | Suite, of 100 |
| --- | ---: | ---: |
| Stock | 1 | 84 |
| Fine-tuned on 10 rescues from the tuned program | 37 | 33 |
| Fine-tuned on 25 | 37 | |
| Fine-tuned on 50 | 36 | |
| Fine-tuned on 100 | 38 | 45 |
| Fine-tuned on the same 100, trained a second time | 34 | |
| Fine-tuned on 100 rescues from the one-shot program | 35 | 38 |
| Fine-tuned on 100 rescues with 120 episodes of the original training set added | 35 | 80 |
| Controls: fine-tuned on undisturbed episodes only (25, and 191) | 0 and 0 | |
| Stock with a reflex beside it, no weights changed | 38 | 87 |
| Stock with a reflex that keeps no memory of earlier steps | 31 | |

With the bowl put back 4 cm from where it started, which no rescue showed: the 100-rescue fine-tune recovers 32 of 40,
the reflex 30, stock 0. The tuned rescue program itself completes 40 of 40 and the one-shot program 39 of 40.

The same table holds the parts of the weight change added back to stock (attention only: 38 of 40, suite 74) and the
closed-form weight edit (best version: 16 of 40).

![Recoveries against the number of rescue demonstrations](media/dose.svg)

## What is here

- `post.md`, `media/`: the post, its video and its five figures.
- `code/disturb.py`: the disturbance, the episode log, the watcher that notices an empty hand, the reflex (the watcher
  sending the hand home, `VLA_WATCH`), the tuned rescue program (`teach`, used with `VLA_TEACH=1`) and the recorder of
  episodes. Its docstring lists every setting.
- `code/rescue_one_shot.py`, `code/rescue_one_shot_prompt.md`: the one-shot rescue program as Claude Opus 5.5 returned
  it, and the prompt that produced it.
- `code/reflex.py`: the reflex written as a function of the robot state alone, with no memory.
- `code/healed.py`: makes a LeRobot dataset from recorded episodes, cutting out the empty-handed steps.
- `code/partial_delta.py`: adds part of a fine-tune's weight change back to the stock checkpoint.
- `code/paired.py`: counts with Wilson intervals, the exact McNemar test and the dose trend test.
- `code/libero_run.py`: runs LeRobot's evaluation on LIBERO with the patches above installed.
- `code/run.sh`, `fresh.sh`, `score.sh`, `suite.sh`, `collect.sh`, `train.sh`: one evaluation process, a set of fresh
  starts, the 40 and 20 scoring starts, the standard suite, gathering rescues, and a fine-tune.
- `results/logs/`: one line of JSON an episode for each condition (task, episode, success, the step of the change,
  when the watcher fired, the disturbance and its size).
- `results/results.csv`, `results/results.json`: one row a condition, made from the logs by `results/tabulate.py`.
- `results/datasets.json`: what went into each fine-tuning set.

## Requirements

- Python 3.11 with `lerobot[smolvla]` 0.4.4 (torch 2.10, mujoco 4.0.1) in one environment; name its Python in
  `LEROBOT_PYTHON`.
- LIBERO (`hf_libero` 0.1.5, robosuite 1.4.0, mujoco 3.3.0) in a second Python 3.11 environment at `LIBERO_HOME/.venv`.
  Get LIBERO from https://github.com/Lifelong-Robot-Learning/LIBERO and LeRobot from
  https://github.com/huggingface/lerobot. Neither is kept here, nor are the model's weights, which LeRobot fetches from
  the Hugging Face Hub as `lerobot/smolvla_libero`.
- Off-screen rendering for MuJoCo (EGL).
- Evaluation runs on CPU, two threads a process. A fine-tune needs a GPU and took about 17 minutes on one L40S.

## Run

```
cd code
export LEROBOT_PYTHON=/path/to/lerobot-env/bin/python LIBERO_HOME=/path/to/libero

./score.sh stock                      # the stock policy on the 40 disturbed and 20 undisturbed scoring starts
./collect.sh                          # rescues from the tuned program, and undisturbed episodes
./train.sh D10 "work/calm work/resc" "--plain 25 --rescues 10 --repeat 10"
./score.sh D10                        # the fine-tuned policy on the same starts
./suite.sh D10                        # and on the standard suite
```

`./collect.sh rescue_one_shot.py` gathers rescues from the one-shot program instead. The reflex is
`./fresh.sh reflex 2 200000 10 4 "VLA_WORLD=drop VLA_WATCH=0.003"`. `train.sh` lists the options of every set in the
post.

## Check a result

```
python3 results/tabulate.py                                   # rebuilds results.csv and results.json from the logs
python3 code/paired.py count results/logs/sc-D10-d.world.jsonl
python3 code/paired.py pair results/logs/s1-Ad.world.jsonl results/logs/sc-D10-d.world.jsonl
```

```
{"log": "results/logs/sc-D10-d.world.jsonl", "done": 37, "of": 40, "low": 0.801, "high": 0.974, "never_lifted": 0}
```

The second command pairs two conditions episode by episode, since every condition ran the same seeds.

Contact: charles@errata.app
