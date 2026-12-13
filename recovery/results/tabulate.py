"""tabulate.py: results.csv and results.json from the episode logs in logs/, one row a condition.

Each log is one line of JSON an episode, as disturb.py writes it (VLA_WORLD_LOG). The interval is the 95% Wilson interval.
"""
import csv
import json
import math
import pathlib

HERE = pathlib.Path(__file__).parent

DISTURBED = "task 2, bowl put back where it started as it is lifted; seeds 200000 to 200039"
UNDISTURBED = "task 2, nothing changed; seeds 200040 to 200059"
AWAY = "task 2, bowl put back 4 cm from where it started; seeds 200000 to 200039"
SUITE = "LIBERO-Spatial, ten tasks, ten stored starts each, nothing changed"
OBJECT = "LIBERO-Object, ten tasks, ten stored starts each, nothing changed"

# (log, test, condition)
ROWS = [
    ("s1-Ad", DISTURBED, "stock policy"),
    ("s1-B", DISTURBED, "stock policy with the tuned rescue program taking over"),
    ("s2m-B", DISTURBED, "stock policy with the one-shot rescue program taking over"),
    ("sc-D10-d", DISTURBED, "fine-tuned on 10 rescues from the tuned program"),
    ("sc-D25-d", DISTURBED, "fine-tuned on 25 rescues from the tuned program"),
    ("sc-D50-d", DISTURBED, "fine-tuned on 50 rescues from the tuned program"),
    ("sc-D100-d", DISTURBED, "fine-tuned on 100 rescues from the tuned program"),
    ("sc-D100b-d", DISTURBED, "fine-tuned on the same 100 rescues, second training"),
    ("sc-D100m-d", DISTURBED, "fine-tuned on 100 rescues from the one-shot program"),
    ("sc-C-d", DISTURBED, "control: fine-tuned on 25 undisturbed episodes, no rescues"),
    ("sc-E-d", DISTURBED, "control: fine-tuned on 191 undisturbed episodes, no rescues"),
    ("sc-R50-d", DISTURBED, "fine-tuned on 100 rescues with 120 episodes of the original training set added"),
    ("sc-R80-d", DISTURBED, "fine-tuned on 100 rescues with 440 episodes of the original training set added"),
    ("w-home-d", DISTURBED, "stock policy with the reflex beside it"),
    ("w-reflex-shut-d", DISTURBED, "stock policy with the reflex that keeps no memory of earlier steps"),
    ("sc-w-attn-d", DISTURBED, "stock plus the attention part of the 100-rescue weight change"),
    ("sc-w-mlp-d", DISTURBED, "stock plus the MLP part of the 100-rescue weight change"),
    ("sc-w-Llo-d", DISTURBED, "stock plus the weight change in layers 0 to 5"),
    ("sc-w-Lmid-d", DISTURBED, "stock plus the weight change in layers 6 to 10"),
    ("sc-w-Lhi-d", DISTURBED, "stock plus the weight change in layers 11 to 15"),
    ("sc-w-a25-d", DISTURBED, "stock plus 25% of the weight change"),
    ("sc-w-a50-d", DISTURBED, "stock plus 50% of the weight change"),
    ("sc-w-a75-d", DISTURBED, "stock plus 75% of the weight change"),
    ("sc-w-edit1-d", DISTURBED, "weight edit, first version"),
    ("sc-w-edit5-d", DISTURBED, "weight edit, refitted on the edited model's own states"),
    ("sc-w-edit7-d", DISTURBED, "weight edit, position read-out refitted too"),
    ("sc-w-edit5neg-d", DISTURBED, "weight edit control: sign reversed"),
    ("sc-w-edit5rnd-d", DISTURBED, "weight edit control: random trigger direction"),
    ("sc-w-edit6-d", DISTURBED, "weight edit, trigger refitted further"),
    ("s1-Au", UNDISTURBED, "stock policy"),
    ("sc-D10-u", UNDISTURBED, "fine-tuned on 10 rescues from the tuned program"),
    ("sc-D25-u", UNDISTURBED, "fine-tuned on 25 rescues from the tuned program"),
    ("sc-D50-u", UNDISTURBED, "fine-tuned on 50 rescues from the tuned program"),
    ("sc-D100-u", UNDISTURBED, "fine-tuned on 100 rescues from the tuned program"),
    ("sc-D100b-u", UNDISTURBED, "fine-tuned on the same 100 rescues, second training"),
    ("sc-D100m-u", UNDISTURBED, "fine-tuned on 100 rescues from the one-shot program"),
    ("sc-C-u", UNDISTURBED, "control: fine-tuned on 25 undisturbed episodes, no rescues"),
    ("sc-E-u", UNDISTURBED, "control: fine-tuned on 191 undisturbed episodes, no rescues"),
    ("sc-R50-u", UNDISTURBED, "fine-tuned on 100 rescues with 120 episodes of the original training set added"),
    ("sc-R80-u", UNDISTURBED, "fine-tuned on 100 rescues with 440 episodes of the original training set added"),
    ("w-home-u", UNDISTURBED, "stock policy with the reflex beside it"),
    ("sc-w-attn-u", UNDISTURBED, "stock plus the attention part of the 100-rescue weight change"),
    ("sc-w-edit7-u", UNDISTURBED, "weight edit, position read-out refitted too"),
    ("s6-A", AWAY, "stock policy"),
    ("s6-D100", AWAY, "fine-tuned on 100 rescues from the tuned program"),
    ("w-watch-4cm", AWAY, "stock policy with the reflex beside it"),
    ("std", SUITE, "stock policy"),
    ("std-D10", SUITE, "fine-tuned on 10 rescues from the tuned program"),
    ("std5", SUITE, "fine-tuned on 100 rescues from the tuned program"),
    ("std5m", SUITE, "fine-tuned on 100 rescues from the one-shot program"),
    ("std5R50", SUITE, "fine-tuned on 100 rescues with 120 episodes of the original training set added"),
    ("std5R80", SUITE, "fine-tuned on 100 rescues with 440 episodes of the original training set added"),
    ("std-watch", SUITE, "stock policy with the reflex beside it"),
    ("std-w-attn", SUITE, "stock plus the attention part of the 100-rescue weight change"),
    ("std-edit7", SUITE, "weight edit, position read-out refitted too"),
    ("obj-stock", OBJECT, "stock policy"),
    ("obj-R50", OBJECT, "fine-tuned on 100 rescues with 120 episodes of the original training set added"),
]


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def main():
    table = []
    for log, test, condition in ROWS:
        episodes = [json.loads(line) for line in (HERE / "logs" / f"{log}.world.jsonl").read_text().splitlines() if line.strip()]
        done, of = sum(bool(e["success"]) for e in episodes), len(episodes)
        low, high = wilson(done, of)
        by_task = {}
        for e in episodes:
            by_task[e["task"]] = by_task.get(e["task"], 0) + bool(e["success"])
        table.append(dict(test=test, condition=condition, successes=done, episodes=of, low=round(low, 3), high=round(high, 3),
                          reflex_fired_in=sum(bool(e["fired"]) for e in episodes), successes_by_task=[by_task[t] for t in sorted(by_task)],
                          log=f"logs/{log}.world.jsonl"))
    (HERE / "results.json").write_text(json.dumps(table, indent=1) + "\n")
    with open(HERE / "results.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["test", "condition", "successes", "episodes", "low", "high", "log"])
        for row in table:
            out.writerow([row[k] for k in ("test", "condition", "successes", "episodes", "low", "high", "log")])


if __name__ == "__main__":
    main()
