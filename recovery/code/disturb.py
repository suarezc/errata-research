"""A LIBERO episode with the world changed once, partway, for LeRobot's evaluation to score.

libero_run.py calls install() before the evaluation starts when PROBE_PATCH names disturb:install (several patches
are separated by commas: PROBE_PATCH=reflex:install,disturb:install). The tasks this knows are the pick-and-place
ones, where the task's first object of interest is carried to its second (LIBERO-Spatial: a bowl to a plate).

  VLA_WORLD=watch        change nothing; only keep the log below
  VLA_WORLD=plate:0.05   at the moment the carried object is first 6 cm above where it started, the place it is
                         being carried to jumps 5 cm along the table, in a direction fixed by the task and the
                         episode's number and kept clear of the other objects. The arm is mid-carry and what it
                         planned for is no longer true.
  VLA_WORLD=drop         at that same moment the carried object is back where it started, at rest: the arm holds
                         nothing and has to see that and pick it up again.
  VLA_WORLD=drop:0.04    the same, but it is put back 4 cm from where it started, in a direction fixed by the task
                         and the episode's number and kept clear of the other objects.
  VLA_WORLD_LIFT=0.06    the height, in metres, that counts as lifted
  VLA_WORLD_LOG=file     one line of JSON per episode: the task, the episode's number within it, control steps
                         taken, whether it succeeded, the step at which the object was lifted (null if never), the
                         step of the change, and the most the object was ever above its start.

  VLA_WORLD_TRACE=file   one line per control step as well: the gripper's command (above 0 is shut), how far its
                         fingers are apart (metres), how high the carried object is above its start, where the hand is
                         and how it is turned (its rotation matrix, by rows), where the carried object and its place
                         are, and the seven numbers the arm was sent.
  VLA_WATCH=0.004        a watcher beside the policy, which uses only what the arm itself reads: when the gripper has
                         been told to shut for WATCH_HOLD steps running and its fingers are nearer than this (they
                         shut on nothing), the policy's actions are set aside, the hand is opened and sent back to
                         where the episode began, and the policy's queued actions are dropped so it plans again from
                         there. Those steps count against the episode's limit. At most WATCH_MOST times an episode.

  VLA_TEACH=1            with VLA_WATCH: when the watcher fires it does not send the hand home; a written program takes
                         the arm for the rest of the episode and does the task from wherever the arm is: opens, rises,
                         goes over the rim of the carried object, comes down, shuts, lifts, carries it over its place
                         and lowers it. It reads the simulator for where the two objects are, which the policy cannot,
                         and takes the rim the way the policy does (GRASP, measured from the policy's own episodes),
                         so that what it does can be learned from the pictures. If it shuts on nothing it starts again,
                         and if it cannot get down to the rim, or misses twice, it takes the rim's other side.
  VLA_TEACH=program.py   the same, with the program in that file in place of the one written here. The file defines
                         act(seen, memory), called once a control step from the takeover on. `seen` holds step (0 at
                         the takeover), hand (x, y, z of the point between the fingers, metres), apart (how far apart
                         the fingers are, metres), turned and turned_at_start (the hand's rotation matrix now and when
                         the episode began), carried and place (x, y, z of the two objects, from the simulator).
                         `memory` is a dict, empty at the takeover, that the program may keep things in. It returns
                         the seven numbers the arm is sent, each cut to -1..1. If it raises, or returns anything
                         else, the arm is held still with the hand open for the rest of the episode and the log's
                         `taught` carries the error.
  VLA_TEACH_DELAY=30     with VLA_TEACH: the program takes over a number of steps after the watcher fires, drawn from
                         0 to this by the task and the episode's number, and the policy keeps the arm until then. A
                         policy with nothing beside it first sees its empty hand some steps late and somewhere
                         further on; rescues that all begin at the loss would never show it those places.
  VLA_FRESH=0.18         for --env.init_states=false, where LIBERO draws each start from the task's regions by the
                         episode's seed: the episode's number is its seed, and a start whose place (the plate) has
                         a y under this is outside what the task's stored states cover and is drawn again from
                         seeds of 900000 and up. The log gains the start of both objects and the redraws.
  VLA_FIRST=2            which of the task's stored starting states the first episode takes (0 if not given). Episode
                         k of a process takes stored state VLA_FIRST+k, and that is its number in the log. LeRobot by
                         itself moves on one stored state at every reset, and it resets once more after a success, so
                         its ten episodes of a task are not states 0 to 9 but skip one after each success.
  VLA_RECORD=dir         keep every episode that succeeds as dir/tT-eE.npz: at each control step the two pictures and
                         the state as the policy was given them (before it scales them), and the action the arm was
                         sent, which during a watcher's trip home is the watcher's and not the policy's (those rows are
                         marked); with the step of the change and the steps at which the watcher took over. healed.py makes a dataset of them.

The same task and episode number get the same change whatever else differs, so two variants can be compared episode
by episode.
"""
import json
import os

WATCH_HOLD, WATCH_MOST, HOME_STEPS, HOME_NEAR = 8, 3, 60, 0.015
# The teacher's grasp, in metres: the hand's middle is over the rim, GRASP[0] from the carried object's middle along
# the table's y and GRASP[1] above its origin; it travels CLEAR above the object and carries it CARRY above the place.
GRASP, CLEAR, CARRY, FASTEST = (0.040, 0.032), 0.12, 0.10, 0.75


def delay_for(task, episode, most):
    """Steps the program waits after the watcher fires: 0 to `most`, the same for the same task and episode."""
    import numpy as np
    return int(np.random.default_rng(7919 * int(task) + int(episode)).integers(0, int(most) + 1)) if most else 0


def redraw_seed(seed, n):
    """The seed of the n-th redraw of a start: 900000 and up, where no episode's own seed is, and no two episodes share one."""
    return 900000 + int(seed) * 10 + n


def given(path):
    """The act(seen, memory) of a rescue program kept in a file (VLA_TEACH=program.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("rescue_program", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.act


def world(text):
    """(kind, size in metres) of VLA_WORLD: a plate jumps 5 cm unless told, a dropped object goes back exactly unless told."""
    kind, *rest = text.split(":")
    return kind, float(rest[0]) if rest else (0.05 if kind == "plate" else 0.0)


def install():
    import numpy as np
    from lerobot.envs.libero import LiberoEnv

    (kind, size), lift = world(os.environ.get("VLA_WORLD", "watch")), float(os.environ.get("VLA_WORLD_LIFT", 0.06))
    log = open(os.environ["VLA_WORLD_LOG"], "a") if os.environ.get("VLA_WORLD_LOG") else None
    trace = open(os.environ["VLA_WORLD_TRACE"], "a") if os.environ.get("VLA_WORLD_TRACE") else None
    watch, again = float(os.environ.get("VLA_WATCH", 0)), [False]
    teaching, wait = bool(os.environ.get("VLA_TEACH")), int(os.environ.get("VLA_TEACH_DELAY", 0))
    program = given(os.environ["VLA_TEACH"]) if os.environ.get("VLA_TEACH", "").endswith(".py") else None
    fresh = float(os.environ["VLA_FRESH"]) if os.environ.get("VLA_FRESH") else None
    first, record, seen = int(os.environ.get("VLA_FIRST", 0)), os.environ.get("VLA_RECORD"), [None]
    reset, step, init = LiberoEnv.reset, LiberoEnv.step, LiberoEnv.__init__

    def new_init(self, *a, **k):
        init(self, *a, **k)
        if self._reset_stride != 1:
            raise RuntimeError("disturb.py keeps one episode's state at a time: run one environment a process (--eval.batch_size=1)")
        if fresh is not None and self.init_states:
            raise RuntimeError("VLA_FRESH is for starts LIBERO draws: pass --env.init_states=false")
        self.init_state_id += first
        self._w_episode, self._w_begun = first - 1, 0

    LiberoEnv.__init__ = new_init
    if record:
        from lerobot.processor.env_processor import LiberoProcessorStep
        from lerobot.utils.constants import OBS_IMAGES, OBS_STATE
        os.makedirs(record, exist_ok=True)
        process = LiberoProcessorStep._process_observation

        def new_process(self, observation):
            out = process(self, observation)
            seen[0] = {k: v[0].detach().cpu().numpy() for k, v in out.items() if k == OBS_STATE or k.startswith(OBS_IMAGES + ".")}
            return out

        LiberoProcessorStep._process_observation = new_process

    def where(env, name):
        return env.sim.data.get_joint_qpos(env.objects_dict[name].joints[0]).copy()

    def put(env, name, q):
        joint = env.objects_dict[name].joints[0]
        env.sim.data.set_joint_qpos(joint, q)
        env.sim.data.set_joint_qvel(joint, np.zeros(6))
        env.sim.forward()

    def jump(env, name, task, episode, base=None):
        """Move an object `size` along the table from where it is (or from `base`), the first of some seeded directions that takes it no nearer the others."""
        q, rng = where(env, name) if base is None else np.array(base, dtype=float), np.random.default_rng(1000 * task + episode)
        others = [where(env, o)[:2] for o in env.objects_dict if o != name]
        best, room = None, -1.0
        for angle in rng.uniform(0, 2 * np.pi, 24):
            to = q[:2] + size * np.array([np.cos(angle), np.sin(angle)])
            least = min(np.linalg.norm(to - o) - min(np.linalg.norm(q[:2] - o), 0.18) for o in others)
            if least >= 0:
                best = to
                break
            if least > room:
                best, room = to, least
        q[:2] = best
        put(env, name, q)

    def hand(env):
        """Where the hand is, and how far apart its fingers are, as the arm reads them."""
        robot = env.robots[0]
        return env.sim.data.site_xpos[robot.eef_site_id].copy(), float(np.abs(env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes]).sum())

    def lean(r):
        """The turn a rotation matrix makes, as an axis times an angle."""
        angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
        return np.zeros(3) if angle < 1e-6 else angle / (2 * np.sin(angle)) * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])

    def teach(env, w, at, apart):
        """The teacher's action for this step: a move of the hand as a share of 5 cm, a turn back to how the hand began, and the gripper."""
        t = w["teach"]
        carried, place = env.obj_of_interest[:2]
        b, p = where(env, carried)[:3], where(env, place)[:3]
        rim = np.array([b[0], b[1] + t["side"] * GRASP[0]])
        to, grip, t["count"] = at.copy(), -1.0, t["count"] + 1
        if t["stage"] in ("lift", "over", "place") and apart < watch and t["count"] > 5:
            t["stage"], t["count"], t["again"] = "above", 0, t["again"] + 1          # it shut on nothing, or the object slipped out
            if t["again"] % 2 == 0:
                t["side"] = -t["side"]                                                   # twice on one side of the rim: try the other
        if t["stage"] == "above":
            high = b[2] + CLEAR
            if np.linalg.norm(rim - at[:2]) > 0.02 and at[2] < high - 0.03:
                to[2] = high                                                             # straight up first, clear of what is on the table
            else:
                to[:2], to[2] = rim, high
                if np.linalg.norm(rim - at[:2]) < 0.006:
                    t["stage"], t["count"] = "down", 0
        elif t["stage"] == "down":
            to[:2], to[2] = rim, b[2] + GRASP[1]
            if abs(to[2] - at[2]) < 0.005 or (t["count"] > 25 and abs(to[2] - at[2]) < 0.015):
                t["stage"], t["count"] = "shut", 0
            elif t["count"] > 25:                                                        # something is under the hand on this side of the rim
                t["stage"], t["count"], t["again"], t["side"] = "above", 0, t["again"] + 1, -t["side"]
        elif t["stage"] == "shut":
            grip = 1.0
            if t["count"] > 10:
                t["stage"], t["count"], t["rest"] = "lift", 0, b[2]
        elif t["stage"] == "lift":
            grip, to[2] = 1.0, at[2] + 0.05
            if b[2] - t["rest"] > max(CARRY, p[2] + CARRY - t["rest"]):
                t["stage"], t["count"] = "over", 0
        elif t["stage"] == "over":
            grip, to[:2] = 1.0, at[:2] + (p[:2] - b[:2])
            if np.linalg.norm(p[:2] - b[:2]) < 0.008:
                t["stage"], t["count"] = "place", 0
        elif t["stage"] == "place":
            grip, to[:2], to[2] = 1.0, at[:2] + (p[:2] - b[:2]), at[2] - 0.03
            if t["count"] > 60:
                grip = -1.0                                                              # it is down and the task is not counted done: let go
        robot = env.robots[0]
        turn = lean(w["turn"] @ env.sim.data.site_xmat[robot.eef_site_id].reshape(3, 3).T)
        return np.r_[np.clip((to - at) / 0.05, -FASTEST, FASTEST), np.clip(turn / 0.5, -0.3, 0.3), grip]

    def asked(env, w, at, apart):
        """A given program's action for this step, or the hand open and still from the step it first fails."""
        t = w["teach"]
        carried, place = env.obj_of_interest[:2]
        seen = dict(step=t["count"], hand=at.copy(), apart=apart, turned=env.sim.data.site_xmat[env.robots[0].eef_site_id].reshape(3, 3).copy(),
                    turned_at_start=w["turn"].copy(), carried=where(env, carried)[:3], place=where(env, place)[:3])
        t["count"] += 1
        if "error" not in t:
            try:
                out = np.asarray(program(seen, t["memory"]), dtype=float).reshape(-1)
                if out.shape != (7,) or not np.isfinite(out).all():
                    raise ValueError(f"act returned {out.tolist()}: seven finite numbers are wanted")
                return np.clip(out, -1, 1)
            except Exception:
                import traceback
                t["error"] = traceback.format_exc(limit=-3)[-700:]
        return np.r_[np.zeros(6), -1.0]

    def new_reset(self, *a, **k):
        seed = k.get("seed", a[0] if a else None)
        if seed is not None and self.init_states:                           # an episode's own reset: the stored state after the last episode's
            self.init_state_id, self._w_begun = first + self._w_begun, self._w_begun + 1
        out = reset(self, *a, **k)
        env, redraws = self._env.env, 0
        if fresh is not None and seed is not None:                          # an episode's own reset; the one after an episode ends has no seed
            while where(env, env.obj_of_interest[1])[1] < fresh:
                if redraws == 10:
                    raise RuntimeError(f"seed {seed}: ten redraws and the place is still under y = {fresh}")
                out = reset(self, seed=redraw_seed(seed, redraws), **{n: v for n, v in k.items() if n != "seed"})
                redraws += 1
            self._w_episode = int(seed) - 1
        self._w = dict(steps=0, start=where(env, env.obj_of_interest[0]), lifted=None, changed=None, top=0.0, done=False,
                       began=[round(float(v), 4) for o in env.obj_of_interest[:2] for v in where(env, o)[:2]], redraws=redraws, due=None, fired=[],
                       home=hand(env)[0], shut=0, homing=0, homed=[], rows=[], teach=None, side=0.0,
                       turn=env.sim.data.site_xmat[env.robots[0].eef_site_id].reshape(3, 3).copy())
        return out

    def new_step(self, action):
        w, env = self._w, self._env.env
        if w["steps"] == 0:
            self._w_episode += 1
        carried, place = env.obj_of_interest[:2]
        up = float(where(env, carried)[2] - w["start"][2])
        w["top"] = max(w["top"], up)
        if w["lifted"] is None and up > lift:
            w["lifted"] = w["steps"]
            w["side"] = float(np.sign(hand(env)[0][1] - where(env, carried)[1]))        # which side of the rim the policy took
            if kind == "plate":
                jump(env, place, self.task_id, self._w_episode)
                w["changed"] = w["steps"]
            elif kind == "drop":
                if size:
                    jump(env, carried, self.task_id, self._w_episode, base=w["start"])
                else:
                    put(env, carried, w["start"])
                w["changed"] = w["steps"]
        at, apart = hand(env)
        took = False
        if trace:
            robot = env.robots[0]
            line = dict(task=int(self.task_id), episode=self._w_episode, step=w["steps"], grip=round(float(np.ravel(action)[-1]), 2),
                        apart=round(apart, 4), up=round(up, 3), homing=bool(w["homing"]), stage=w["teach"] and w["teach"]["stage"], hand=[round(float(v), 4) for v in at],
                        turned=[round(float(v), 4) for v in env.sim.data.site_xmat[robot.eef_site_id]],
                        carried=[round(float(v), 4) for v in where(env, carried)[:3]], place=[round(float(v), 4) for v in where(env, place)[:3]])
        if watch:
            w["shut"] = w["shut"] + 1 if float(np.ravel(action)[-1]) > 0 else 0
            waiting = w["teach"] is None and not w["homing"] and len(w["homed"]) < WATCH_MOST
            if waiting and w["due"] is None and w["shut"] >= WATCH_HOLD and apart < watch:
                w["fired"].append(w["steps"])
                w["due"] = w["steps"] + (delay_for(self.task_id, self._w_episode, wait) if teaching else 0)
            if waiting and w["due"] is not None and w["steps"] >= w["due"]:
                w["homed"].append(w["steps"])
                w["due"] = None
                if teaching:
                    off = at[1] - where(env, carried)[1]
                    w["teach"] = dict(stage="above", count=0, again=0, side=w["side"] or (float(np.sign(off)) if abs(off) > 0.015 else 1.0))
                    if program:
                        w["teach"] = dict(stage="program", count=0, again=0, memory={})
                else:
                    w["homing"] = HOME_STEPS
            if w["teach"] is not None:
                took, action = True, np.asarray(action, dtype=float).copy()
                action.reshape(-1)[:] = asked(env, w, at, apart) if program else teach(env, w, at, apart)
            if w["homing"]:
                off = w["home"] - at
                w["homing"] = 0 if np.linalg.norm(off) < HOME_NEAR else w["homing"] - 1
                took, action = True, np.array(action, dtype=float, copy=True)
                flat = action.reshape(-1)                # the controller takes the hand's move as a share of 5 cm a step, then its turn, then the gripper
                flat[:3], flat[3:6], flat[6] = np.clip(off / 0.05, -1, 1), 0.0, -1.0
                if not w["homing"]:
                    again[0], w["shut"] = True, 0
        if trace:                                # with what the arm is sent this step, which after a takeover is not the policy's
            trace.write(json.dumps(dict(line, sent=[round(float(v), 3) for v in np.ravel(action)])) + "\n")
        if record and seen[0] is not None:       # the policy was shown this before it gave the action; one environment at a time
            row = {k.split(".")[-1]: (np.moveaxis(v, 0, -1) * 255).round().astype(np.uint8) if v.ndim == 3 else v.astype(np.float32) for k, v in seen[0].items()}
            w["rows"].append(dict(row, action=np.asarray(action, dtype=np.float32).reshape(-1), watcher=np.bool_(took)))
        out = step(self, action)                 # on success this resets the environment, which starts a new count
        w["steps"] += 1
        if (out[2] or w["steps"] >= self._max_episode_steps) and not w["done"]:
            w["done"] = True
            if trace:
                trace.flush()
            if log:
                log.write(json.dumps(dict(task=int(self.task_id), episode=self._w_episode, steps=w["steps"], success=bool(out[4]["is_success"]),
                                          lifted_at=w["lifted"], changed_at=w["changed"], top=round(w["top"], 3), world=kind, size=size, homed=w["homed"],
                                          fired=w["fired"], began=w["began"], redraws=w["redraws"],
                                          taught=w["teach"] and {n: w["teach"][n] for n in ("stage", "again", "error") if n in w["teach"]})) + "\n")
                log.flush()
            if record and out[4]["is_success"] and w["rows"]:
                np.savez_compressed(os.path.join(record, f"t{int(self.task_id)}-e{self._w_episode}.npz"), task=self.task_description, world=kind,
                                    changed_at=-1 if w["changed"] is None else w["changed"], homed=np.array(w["homed"], dtype=int),
                                    **{k: np.stack([r[k] for r in w["rows"]]) for k in w["rows"][0]})
            w["rows"] = []
        return out

    LiberoEnv.reset, LiberoEnv.step = new_reset, new_step
    if watch:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.utils.constants import ACTION
        select = SmolVLAPolicy.select_action

        def select_action(self, *a, **k):
            if again[0]:                         # the watcher has taken the hand home: what was planned before is for a world that is gone
                again[0] = False
                self._queues[ACTION].clear()
            return select(self, *a, **k)

        SmolVLAPolicy.select_action = select_action
