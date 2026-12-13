"""The experiment's tests, on the episode logs disturb.py writes (VLA_WORLD_LOG).

  python paired.py count LOG [LOG ...]         successes of each log, with a 95% Wilson interval
  python paired.py pair A.jsonl B.jsonl        B against A on the same episodes: exact McNemar test
  python paired.py trend 10=D10.jsonl 25=D25.jsonl 50=D50.jsonl 100=D100.jsonl
                                                            is success rising with the logarithm of the dose:
                                                            exact permutation test within episodes, one-sided

Episodes are paired by their number, which with fresh starts is the seed of the start. Two logs that do not hold the
same episodes are refused: nothing is dropped. An episode in which the object was never lifted, so that nothing was
changed, is scored as it ended and counted apart. Every command prints one line of JSON.
"""
import json
import math
import sys


def wilson(k, n, z=1.959964):
    """The 95% Wilson interval of k successes in n."""
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def mcnemar(only_a, only_b):
    """Two-sided exact McNemar: the chance of a split this uneven of the episodes only one of the two did, were they alike."""
    n, least = only_a + only_b, min(only_a, only_b)
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, i) for i in range(least + 1)) / 2 ** n)


def slope(doses):
    """Each dose's weight in the slope of success against log(dose): its log less the mean log."""
    logs = [math.log(d) for d in doses]
    return [x - sum(logs) / len(logs) for x in logs]


def trend(doses, done):
    """(statistic, one-sided p) that success rises with log(dose).

    `done` has one row per episode, with 0 or 1 for each dose. The statistic is the sum over episodes of the weights
    of the doses that succeeded, which is the least-squares slope times a constant. Under no effect of dose an
    episode's outcomes could have fallen on its doses in any order, so the statistic's distribution is each episode's
    own (every way of placing its successes, equally likely) summed over episodes, worked out exactly.
    """
    from itertools import combinations
    w = slope(doses)
    seen = sum(w[j] for row in done for j, y in enumerate(row) if y)
    dist = {0.0: 1.0}
    for row in done:
        k = sum(1 for y in row if y)
        ways = [round(sum(w[j] for j in c), 9) for c in combinations(range(len(w)), k)]
        nxt = {}
        for total, p in dist.items():
            for v in ways:
                key = round(total + v, 9)
                nxt[key] = nxt.get(key, 0.0) + p / len(ways)
        dist = nxt
    return seen, min(1.0, sum(p for total, p in dist.items() if total >= seen - 1e-7))


def read(path):
    """{episode: (succeeded, was lifted)} of a log; an episode written twice is an error."""
    out = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            key = (r["task"], r["episode"])
            if key in out:
                raise SystemExit(f"{path}: episode {key} is there twice")
            out[key] = (bool(r["success"]), r.get("lifted_at") is not None)
    return out


def same(logs):
    keys = set(logs[0])
    for path, log in zip(sys.argv[2:], logs):
        if set(log) != keys:
            raise SystemExit(f"{path}: not the same episodes as the first log ({len(set(log) ^ keys)} differ)")
    return sorted(keys)


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("count", "pair", "trend"):
        raise SystemExit(__doc__)
    what, args = sys.argv[1], sys.argv[2:]
    if what == "count":
        for path in args:
            log = read(path)
            k, n = sum(s for s, _ in log.values()), len(log)
            low, high = wilson(k, n)
            print(json.dumps(dict(log=path, done=k, of=n, low=round(low, 3), high=round(high, 3),
                                  never_lifted=sum(not lifted for _, lifted in log.values()))))
    elif what == "pair":
        a, b = logs = [read(p) for p in args[:2]]
        keys = same(logs)
        only_a, only_b = sum(a[k][0] and not b[k][0] for k in keys), sum(b[k][0] and not a[k][0] for k in keys)
        print(json.dumps(dict(episodes=len(keys), a=sum(a[k][0] for k in keys), b=sum(b[k][0] for k in keys), only_a=only_a, only_b=only_b,
                              p=round(mcnemar(only_a, only_b), 5), never_lifted=[sum(not log[k][1] for k in keys) for log in logs])))
    else:
        doses, logs = [float(x.split("=", 1)[0]) for x in args], [read(x.split("=", 1)[1]) for x in args]
        sys.argv[2:] = [x.split("=", 1)[1] for x in args]
        keys = same(logs)
        seen, p = trend(doses, [[int(log[k][0]) for log in logs] for k in keys])
        print(json.dumps(dict(episodes=len(keys), doses=doses, done=[sum(log[k][0] for k in keys) for log in logs], statistic=round(seen, 4), p=round(p, 5))))


if __name__ == "__main__":
    main()
