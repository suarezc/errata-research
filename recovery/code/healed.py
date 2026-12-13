"""Make a LeRobot dataset of the LIBERO episodes disturb.py kept (VLA_RECORD), leaving out what the policy did wrong.

  python healed.py RECORDED_DIR [RECORDED_DIR ...] OUT_DIR [--like lerobot/smolvla_libero]
      [--rescues N] [--repeat K] [--plain N] [--extra-rows R] [--own] [--only rescued|plain]

An episode that needed the watcher is a demonstration with a mistake in the middle of it: the policy shut the gripper
on nothing, the watcher opened the hand and took it home, and the policy then did the task. Training on all of it
would teach the mistake as well. So an episode is cut where the watcher took over, and each piece goes in as an
episode of its own (an action chunk never runs across a cut):

  the last piece, which ends with the task done       all of it: the trip home, then the task
  a piece in which the world was changed              up to the change: until then the policy was right
  any other piece (it ended shut on nothing again)    only the trip home it began with

--like names the checkpoint the dataset will fine-tune. Its scaling of state and action replaces the dataset's own
in meta/stats.json, because LeRobot's trainer rescales by the dataset it is given, and a policy that is to keep what
it knows has to see the numbers it was trained on. One line of JSON says what went in.

Which recorded episodes go in is by their number (with fresh starts, their seed), lowest first:

  --rescues N      at most N episodes the watcher took over in
  --repeat K       each of those goes in K times, whole (every piece of it), so that a set with fewer different
                   rescues has the same share of rescue rows as one with more
  --plain N        at most N episodes in which nothing was changed
  --extra-rows R   after those N, further such episodes until their rows reach R
  --own            an episode that was disturbed and that the policy finished with no takeover goes in whole, as the
                   policy's own success. Without this it is left out and counted: it is neither an undisturbed
                   episode nor a rescue, and in it the policy carried nothing for a while.
"""
import argparse
import json
import pathlib
import numpy as np

LEAST = 5                                                    # rows; a shorter piece is not worth an episode


def pieces(rows, changed, homed, watcher):
    """(first, end, kind) for each part of an episode of `rows` rows that is worth learning from."""
    starts, out = [0, *homed], []
    for i, (s, e) in enumerate(zip(starts, [*homed, rows])):
        if i == len(starts) - 1:
            out.append((s, e, "rescue" if i else "plain"))
        elif s <= changed < e:
            out.append((s, changed, "rescue" if i else "plain"))
        elif i:
            home = s
            while home < e and watcher[home]:
                home += 1
            out.append((s, home, "home"))
    return [p for p in out if p[1] - p[0] >= LEAST]


def choose(found, rescues=None, plain=None, extra_rows=0, repeat=1, own=False):
    """Which recorded episodes go in: ([(index into `found`, times)], how many unaided recoveries were left out).

    `found` has, for each file, (episode number, rows, step of the change or -1, the steps at which the watcher took over).
    """
    order = sorted(range(len(found)), key=lambda i: found[i][0])
    rescued = [i for i in order if found[i][3]]
    unaided = [i for i in order if not found[i][3] and found[i][2] >= 0]
    calm = [i for i in order if not found[i][3] and found[i][2] < 0]
    first = calm if plain is None else calm[:plain]
    more, rows = [], 0
    for i in ([] if plain is None else calm[plain:]):
        if rows >= extra_rows:
            break
        more.append(i)
        rows += found[i][1]
    took = [(i, 1) for i in first + more] + [(i, repeat) for i in (rescued if rescues is None else rescued[:rescues])]
    return took + ([(i, 1) for i in unaided] if own else []), 0 if own else len(unaided)


def number(path):
    """The episode's number in a recorded file's name, tT-eE.npz."""
    return int(pathlib.Path(path).stem.rsplit("-e", 1)[1])


def scaling(like):
    """The state's and the action's statistics a checkpoint was trained with, as lists."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    d = pathlib.Path(like) if pathlib.Path(like).is_dir() else pathlib.Path(snapshot_download(like, allow_patterns=["policy_preprocessor*"]))
    t = load_file(next(d.glob("policy_preprocessor_step_*_normalizer_processor.safetensors")))
    return {k: v.tolist() for k, v in t.items() if k.split(".")[-1] != "count" and k.rsplit(".", 1)[0] in ("observation.state", "action")}


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recorded", nargs="+"); ap.add_argument("out"); ap.add_argument("--like", default="lerobot/smolvla_libero")
    ap.add_argument("--only", choices=["rescued", "plain"], help="only episodes the watcher took over in, or only undisturbed ones")
    ap.add_argument("--rescues", type=int); ap.add_argument("--repeat", type=int, default=1); ap.add_argument("--plain", type=int)
    ap.add_argument("--extra-rows", type=int, default=0); ap.add_argument("--own", action="store_true")
    ap.add_argument("--name", default="errata/healed"); ap.add_argument("--fps", type=int, default=10); ap.add_argument("--codec", default="libsvtav1")
    a = ap.parse_args()
    files, found = [f for d in a.recorded for f in pathlib.Path(d).glob("*.npz")], []
    for f in files:
        with np.load(f) as z:
            found.append((number(f), len(z["action"]), int(z["changed_at"]), [int(h) for h in z["homed"]]))
    took, left = choose(found, 0 if a.only == "plain" else a.rescues, 0 if a.only == "rescued" else a.plain, a.extra_rows, a.repeat, a.own)
    data, count = None, dict(files=0, repeats=a.repeat, unaided_left_out=left, episodes=0, rows=0, plain=0, rescue=0, home=0, own=0, watcher_rows=0,
                             rescue_file_rows=0)
    for f, times in [(files[i], times) for i, times in took for _ in range(times)]:
        z = np.load(f)
        homed, watcher = [int(h) for h in z["homed"]], z["watcher"]
        count["files"] += 1
        state, action, task, views = z["state"], z["action"], str(z["task"]), {k: z[k] for k in ("image", "image2")}
        if data is None:
            features = {"observation.state": dict(dtype="float32", shape=(state.shape[1],), names=None), "action": dict(dtype="float32", shape=(action.shape[1],), names=None)}
            features.update({f"observation.images.{k}": dict(dtype="video", shape=v.shape[1:], names=["height", "width", "channels"]) for k, v in views.items()})
            data = LeRobotDataset.create(a.name, fps=a.fps, features=features, root=a.out, robot_type="panda", use_videos=True, vcodec=a.codec)
        cut = [(0, len(state), "own")] if not homed and int(z["changed_at"]) >= 0 else pieces(len(state), int(z["changed_at"]), homed, watcher)
        for s, e, kind in cut:
            for i in range(s, e):
                data.add_frame({"observation.state": state[i], "action": action[i], "task": task, **{f"observation.images.{k}": v[i] for k, v in views.items()}})
            data.save_episode()
            count["episodes"] += 1; count["rows"] += e - s; count[kind] += 1; count["watcher_rows"] += int(watcher[s:e].sum())
            count["rescue_file_rows"] += (e - s) if homed else 0
    data.finalize()
    path = pathlib.Path(a.out, "meta/stats.json")
    stats = json.loads(path.read_text())
    for k, v in scaling(a.like).items():
        feature, stat = k.rsplit(".", 1)
        stats[feature][stat] = v
    path.write_text(json.dumps(stats, indent=1))
    print(json.dumps(dict(count, rescue_share=round(count["rescue_file_rows"] / max(count["rows"], 1), 3))))


if __name__ == "__main__":
    main()
