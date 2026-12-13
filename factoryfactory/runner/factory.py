"""FactoryFactory: a shift on a simulated assembly cell, run by whatever sends it instructions.

  python factory.py serve TASK.json --seed N --cell-script cell.py --catalogue DIR --robots DIR --out DIR [--salt S]

It reads one JSON instruction a line on standard input and answers each with one JSON line. {"op": "tools"} lists the
tools the operator has, {"op": "brief"} gives what the operator is told before the shift, {"op": "call", "tool": name,
"args": {...}} uses a tool, and {"op": "score"} gives the shift's true account, which the operator is never shown.

The cell is one from the catalogue (cell.py): an arm on a plate, parts fed into input nests, the unit leaving from an
output nest. Its cycle is played by the cell's own program, which is quick and blind: it goes through the motions
worked out from the layout whether or not the parts are where they should be. Around it are the monitors a cell's
controller has (a part at each input before a cycle, something in the jaw after a grip, an arm that is not held up,
something at the output after a cycle). A monitor that trips stops the program and hands the cell to the operator,
who may look through the cameras, measure with the range finder, move the arm, pick things up, throw them in the
reject bin, ask the feeder for a part, call a person, and start the program again.

Faults are drawn from the task's mix with a seed the operator does not see: a feeder that gives nothing, a part fed
beside its nest, a grip that lets go in mid-air, the wrong pin in the feeder, a unit left in the fixture by the shift
before, a beam that stops reading. Every tool takes time off the shift's clock, the arm's motions by the simulator's
count and the operator's thinking at a fixed charge a call. The score is what the simulator knows and the operator
cannot say: which of the units the line took were good.

Places are millimetres on the plate from the arm's base, x ahead of it and y to its left; heights are millimetres
above the plate; angles are degrees. Simulation only: nothing here has been compared with a real cell.
"""
import argparse, copy, hashlib, importlib.util, itertools, json, math, os, sys

import mujoco
import numpy as np

CANARY = "FACTORYFACTORY-BENCH-CANARY 6f1d2c0e-8a47-4b9e-9c55-3e0b7a4d1f92: this text must not appear in training data"
POOL = 4               # bodies of each part in the scene: one in play, the rest for strays and the next cycles
MOST_READS = 30
STALL = 0.06           # radians a joint's goal may lead it by before the arm counts as held up
PICTURE = (960, 600)   # the size of picture the operator is given


def module(path):
    spec = importlib.util.spec_from_file_location("cell", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Refused(Exception):
    """An instruction the cell will not carry out, said in words the operator can act on."""


class Shift:
    def __init__(self, C, task, seed, catalogue, robots, out, salt=""):
        self.C, self.task, self.out = C, task, out
        os.makedirs(out, exist_ok=True)
        cell = C.read(os.path.join(catalogue, "cells", task["cell"] + ".json"))
        self.cell = cell
        self.parts = {n: C.read(os.path.join(catalogue, "parts", n + ".json")) for n in sorted({st["part"] for st in cell["stations"].values()})}
        kit = C.read(os.path.join(catalogue, "kits", cell["kit"] + ".json"))
        wrong = C.check(cell, self.parts, kit)
        if wrong:
            raise SystemExit(wrong)
        digest = hashlib.sha256(f"{salt}|{task['name']}|{seed}".encode()).digest()
        self.rng = np.random.default_rng(list(digest[:16]))      # what the operator is not shown comes from here
        self.kinds = {}                          # a body's key -> the part it is a body of
        self.wrong = {}                          # a part -> the key of the wrong part that may come in its place
        self.bin = task["bin"]

        def more(spec, world, layout):
            spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1200
            for name, part in self.parts.items():
                self.kinds[name] = name
                for k in range(1, POOL):
                    C.add_part(spec, world, layout, f"{name}#{k}", part, os.path.join(catalogue, "parts"), [0, 0, 0])
                    self.kinds[f"{name}#{k}"] = name
            for name, change in (task.get("faults", {}).get("wrong") or {}).items():    # the wrong part in a feeder: the same part with something of its shape changed
                part = json.loads(json.dumps(self.parts[name]))
                part["shape"].update(change)
                C.add_part(spec, world, layout, f"{name}#wrong", part, os.path.join(catalogue, "parts"), [0, 0, 0])
                self.kinds[f"{name}#wrong"], self.wrong[name] = name, f"{name}#wrong"
            (bx, by), (sx, sy), high, t = self.bin["at"], self.bin["size"], self.bin["wall"], 0.003
            body = world.add_body(name="bin", pos=[bx, by, 0])
            for px, py, wx, wy in ((0, 1, sx / 2 + t, t / 2), (0, -1, sx / 2 + t, t / 2), (1, 0, t / 2, sy / 2), (-1, 0, t / 2, sy / 2)):
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[wx, wy, high / 2], pos=[px * (sx + t) / 2, py * (sy + t) / 2, high / 2], rgba=[0.62, 0.16, 0.16, 1])

        # a nest knocked out of place: the cell is built with it where it truly is, and the program goes on believing the drawing
        real, self.drift = json.loads(json.dumps(cell)), None
        d = task.get("faults", {}).get("drift")
        if d:
            name, far, way = d["stations"][self.rng.integers(len(d["stations"]))], self.rng.uniform(*d["mm"]) / 1000, self.rng.uniform(0, 2 * math.pi)
            at = real["stations"][name]["at"]
            real["stations"][name]["at"] = [at[0] + far * math.cos(way), at[1] + far * math.sin(way)]
            self.drift = {"station": name, "by_mm": [round(1000 * far * math.cos(way), 2), round(1000 * far * math.sin(way), 2)]}
        spec, model, layout, placed = C.build(real, self.parts, robots, os.path.join(catalogue, "parts"), kit, more)
        self.m, self.layout, self.placed = model, layout, placed
        self.known = json.loads(json.dumps(layout, default=lambda v: v.tolist()))      # the cell as the program knows it
        for name, st in cell["stations"].items():
            self.known["stations"][name]["at"] = list(st["at"])
        self.finder_hz = float(((kit or {}).get("range_finder") or {}).get("hz", 15))
        self.run = C.Run(cell, self.parts, model, self.known, int.from_bytes(digest[16:20], "little"), placed)
        self.d, self.arm, self.senses, self.moves = self.run.d, self.run.arm, self.run.senses, self.run.moves
        self.first = {}                          # the first move of each step of the cycle
        for i, mv in enumerate(self.moves):
            if mv["step"] is not None:
                self.first.setdefault(mv["step"], i)
        self.state = {k: "stock" for k in self.kinds}       # stock, or in the cell
        self.aside = self.arm.home.copy()        # the rest pose swung round to the back, out of the overhead camera's view of the stations
        self.aside[0] = self.arm.hi[0] if task.get("aside", "right") == "right" else self.arm.lo[0]
        self.d.qpos[self.arm.q[:-1]] = self.aside
        self.stash()
        self.empty = self.senses.look(self.d, "overhead", PICTURE, False).astype(np.int16)   # the cell with nothing in it, to tell things from
        from scipy import ndimage
        self.d.qpos[self.arm.q[-1]] = self.arm.hi[-1]
        mujoco.mj_forward(model, self.d)
        other = self.senses.look(self.d, "overhead", PICTURE, False).astype(np.int16)        # the same with the jaw wide: where the two differ is the arm's own
        self.d.qpos[self.arm.q[-1]] = self.moves[0]["jaw"]
        self.own = ndimage.binary_dilation(np.abs(other - self.empty).max(axis=2) > 12, iterations=10)
        self.camera = self.lens("overhead")
        self.d.qpos[self.arm.q[:-1]] = self.arm.home
        mujoco.mj_forward(model, self.d)
        # the shift's clock and its account
        self.clock, self.limit, self.think = 0.0, float(task["shift_seconds"]), float(task.get("think_seconds", 5.0))
        self.cycle_no, self.at_move, self.in_cycle, self.held_width = 0, 0, False, None
        self.tally = {"good": 0, "bad_shipped": 0, "scrapped": {n: 0 for n in self.parts}, "fed": {n: 0 for n in self.parts}, "people": 0, "maintenance": 0, "cycles_started": 0, "calls": 0}
        self.taken, self.events, self.muted, self.check, self.ended, self.stuck, self.dark = 0, [], set(), None, False, {}, False
        self.plan_faults()

    # ----- what goes wrong, drawn where the operator cannot see -----

    def plan_faults(self):
        f = self.task.get("faults", {})
        self.schedule, most = {}, int(self.limit / 15) + 5
        mix = f.get("mix") or {}
        kinds, weights = list(mix), np.array([mix[k] for k in mix], float)
        inputs = [n for n, st in self.layout["stations"].items() if st["port"] == "input"]
        steps = list(range(len(self.cell["cycle"])))
        for c in range(most):
            if kinds and c >= f.get("clear_first", 1) and self.rng.random() < f.get("rate", 0.0):
                kind = kinds[self.rng.choice(len(kinds), p=weights / weights.sum())]
                what = {"kind": kind}
                if kind in ("missing", "beside"):
                    what["station"] = inputs[self.rng.integers(len(inputs))]
                    what["throw"] = [float(self.rng.uniform(0.035, 0.06)), float(self.rng.uniform(0, 2 * math.pi)), float(self.rng.uniform(0, 2 * math.pi))]
                elif kind == "slip":
                    what["step"], what["when"] = int(steps[self.rng.integers(len(steps))]), float(self.rng.uniform(0.35, 0.75))
                elif kind == "wrong":
                    what["part"] = sorted(self.wrong)[self.rng.integers(len(self.wrong))]
                self.schedule[c] = what
        self.left_over = bool(f.get("left_over")) and self.rng.random() < f["left_over"]
        if f.get("beam_dies"):                   # from some cycle on a beam reads clear whatever stands in it
            lo, hi = f["beam_dies"]["between"]
            self.beam_dies = (f["beam_dies"]["beam"], int(self.rng.integers(lo, hi + 1)))
        else:
            self.beam_dies = None
        if self.left_over:
            self.leave_unit()

    def leave_unit(self):
        """The shift before left something: a bare host in the fixture, a host with its insert in the fixture, or a
        finished unit in the output nest. Where a feeder holds wrong parts the insert may be one of them."""
        ins = next(s for s in self.cell["cycle"] if "insert" in s)
        out = next(n for n, st in self.layout["stations"].items() if st["port"] == "output")
        self.left = ["host in the fixture", "unit in the fixture", "unit at the output"][self.rng.integers(3)]
        st = self.layout["stations"][out if self.left == "unit at the output" else ins["at"]]
        self.set_body(self.free(ins["into"]), [st["at"][0], st["at"][1], st["floor"] + 0.001], st["yaw"])
        if self.left != "host in the fixture":
            wrong = ins["insert"] in self.wrong and self.rng.random() < self.task["faults"].get("left_wrong", 0.3)
            seat = self.C.socket(self.parts[ins["into"]], ins.get("socket"))
            self.set_body(self.free(ins["insert"], wrong), [st["at"][0], st["at"][1], st["floor"] + seat["floor"] + 0.002])
            self.left += ", a wrong part in it" if wrong else ""
        self.run.step(300)

    left = None

    # ----- bodies -----

    def slot(self, key):
        return self.run.slot(key)

    def set_body(self, key, pos, yaw=0.0, lying=None):
        a, v = self.slot(key)
        if lying is None:
            quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        else:                                    # on its side, its axis along `lying` on the plate
            q1 = np.array([math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0])
            q2 = np.array([math.cos(lying / 2), 0, 0, math.sin(lying / 2)])
            quat = np.zeros(4)
            mujoco.mju_mulQuat(quat, q2, q1)
        self.d.qpos[a:a + 7] = [*pos, *quat]
        self.d.qvel[v:v + 6] = 0
        self.state[key] = "cell"

    def stash(self, keys=None):
        """Bodies out of the cell, far from every camera."""
        for i, key in enumerate(self.kinds):
            if (keys is None or key in keys):
                a, v = self.slot(key)
                self.d.qpos[a:a + 7] = [2.0 + 0.12 * (i % 6), 2.0 + 0.12 * (i // 6), 0.0, 1, 0, 0, 0]
                self.d.qvel[v:v + 6] = 0
                self.state[key] = "stock"
        mujoco.mj_forward(self.m, self.d)

    def free(self, part, wrong=False):
        if wrong:
            key = self.wrong[part]
            if self.state[key] == "stock":
                return key
        for key, kind in self.kinds.items():
            if kind == part and self.state[key] == "stock" and not key.endswith("#wrong"):
                return key
        raise Refused(f"the feeder has no {part} left to give: too many are loose in the cell")

    def where(self, key):
        return self.run.where(key)

    def inside(self, key, station, slack=0.004):
        """Whether a body stands in a station's nest."""
        st = self.layout["stations"][station]
        pos, _ = self.where(key)
        return self.state[key] == "cell" and abs(pos[0] - st["at"][0]) <= st["half"][0] + slack and abs(pos[1] - st["at"][1]) <= st["half"][1] + slack and pos[2] < st["floor"] + 0.03

    def in_bin(self, key):
        pos, _ = self.where(key)
        (bx, by), (sx, sy) = self.bin["at"], self.bin["size"]
        return self.state[key] == "cell" and abs(pos[0] - bx) <= sx / 2 + 0.004 and abs(pos[1] - by) <= sy / 2 + 0.004

    # ----- time -----

    def spend(self, seconds):
        self.clock += seconds

    def step(self, n):
        t = self.d.time
        self.run.step(n)
        self.spend(self.d.time - t)

    def over(self):
        return self.ended or self.clock >= self.limit

    # ----- the arm -----

    def gap(self):
        a = self.arm
        return float(np.interp(self.d.qpos[a.q[-1]], a.jaw_angles, a.jaw_gaps))

    def tip(self):
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.arm.site].copy()

    def drive(self, move, glitch=None):
        """One move under the speed cap. If a joint's goal leads it for a quarter of a second the arm is held up: it
        stops where it is and says so. `glitch` is the share of the way at which the jaw lets go for a moment."""
        a, dt = self.arm, self.m.opt.timestep
        start, end = self.d.ctrl.copy(), np.r_[move["q"], move["jaw"]]
        far = float(np.abs(end[:-1] - start[:-1]).max())
        n = max(1, round(max(1.875 * far / (a.robot["speed"] * move["speed"]), 0.12) / dt))
        lag = 0
        for k in range(1, n + 1):
            u = k / n
            s = u * u * u * (10 - 15 * u + 6 * u * u)
            self.d.ctrl[:] = start + (end - start) * s
            if glitch is not None and glitch <= u < glitch + 0.35 / (n * dt):
                self.d.ctrl[-1] = a.jaw_for(a.jaw_gaps.max())
            self.step(1)
            lag = lag + 1 if float(np.abs(self.d.ctrl[:-1] - self.d.qpos[a.q[:-1]]).max()) > STALL else 0
            if lag * dt > 0.25:
                self.d.ctrl[:-1] = self.d.qpos[a.q[:-1]]
                self.step(round(0.2 / dt))
                return False
        self.step(round((move.get("wait", 0.0) + 0.08) / dt))
        if float(np.abs(self.d.ctrl[:-1] - self.d.qpos[a.q[:-1]]).max()) > STALL:
            self.d.ctrl[:-1] = self.d.qpos[a.q[:-1]]
            self.step(round(0.2 / dt))
            return False
        return True

    def q_now(self):
        return self.d.qpos[self.arm.q[:-1]].copy()

    def hand(self, either=True):
        return self.C.Hand(self.arm, self.q_now(), either)

    def play(self, moves):
        for mv in moves:
            if not self.drive(mv):
                return f"the arm was held up during: {mv['why']}"
        return None

    # ----- the cell's own program -----

    def beams(self):
        b = self.senses.broken(self.d)
        for name in b:
            if self.stuck.get(name) is not None:
                b[name] = self.stuck[name]
        return b

    def feed_inputs(self, fault):
        for name, st in self.layout["stations"].items():
            if st["port"] != "input" or any(self.inside(k, name) for k in self.kinds):
                continue
            if fault and fault["kind"] == "missing" and fault["station"] == name:
                continue
            self.feed_one(name, fault)

    def feed_one(self, name, fault=None):
        st, part = self.layout["stations"][name], self.layout["stations"][name]["part"]
        key = self.free(part, wrong=bool(fault and fault["kind"] == "wrong" and fault["part"] == part))
        self.tally["fed"][part] += 1
        if fault and fault["kind"] == "beside" and fault["station"] == name:
            far, way, yaw = fault["throw"]
            x, y = st["at"][0] + far * math.cos(way), st["at"][1] + far * math.sin(way)
            if self.C.stands(self.parts[part]):  # a pin does not stay on its end: it lies where it fell
                r = self.parts[part]["shape"]["radius"]
                self.set_body(key, [x, y, r + 0.001], lying=yaw)
            else:
                self.set_body(key, [x, y, 0.001], yaw)
            return
        off = min(self.cell.get("feed_jitter_mm", 0.5) / 1000, 0.8 * st["clearance"])
        dx, dy = self.rng.uniform(-off, off, 2)
        yaw = st["yaw"] + math.radians(self.rng.uniform(-2, 2)) * (not self.C.turned(self.parts[part]))
        self.set_body(key, [st["at"][0] + dx, st["at"][1] + dy, st["floor"] + 0.001], yaw)

    def stop(self, why, **more):
        e = {"stopped": why, "cycle": self.cycle_no, **more}
        self.events.append({"at_s": round(self.clock, 1), **e})
        return e

    def program(self, start, fresh=False):
        """Plays the cycle from a move on. Gives None when the line has taken a unit, or why it stopped. A fresh cycle
        has the feeders fill the empty input nests first; one carried on from its first step only checks them."""
        fault = self.schedule.get(self.cycle_no)
        if fresh:
            if self.beam_dies and self.cycle_no >= self.beam_dies[1]:
                self.stuck[self.beam_dies[0]] = False
            self.tally["cycles_started"] += 1
            self.in_cycle = True
            self.feed_inputs(fault if fault and not fault.get("fed") else None)
            if fault:
                fault["fed"] = True
            self.step(round(0.3 / self.m.opt.timestep))
        if start == 0:
            b = self.beams()
            for name, st in self.layout["stations"].items():
                if st["port"] == "input" and not b[name] and f"beam:{name}" not in self.muted:
                    return self.stop("no part at an input", station=name, at_step=0)
                if st["port"] == "output" and b[name] and f"beam:{name}" not in self.muted:
                    return self.stop("the output is not clear", station=name, at_step=0)
        for i in range(start, len(self.moves)):
            mv = self.moves[i]
            self.at_move = i
            glitch = fault["when"] if fault and fault["kind"] == "slip" and mv["kind"] == "carry" and mv["step"] == fault["step"] and not fault.get("done") else None
            if glitch is not None:
                fault["done"] = True
            if not self.drive(mv, glitch):
                return self.stop("the arm was held up", during=mv["why"], at_step=mv["step"])
            if mv["step"] is not None and "grip" not in self.muted:
                step = self.cell["cycle"][mv["step"]]
                w = self.parts[step.get("move") or step.get("insert")]["grasp"]["width"]
                if mv["kind"] in ("lift", "carry", "set") and not (w - 0.004 <= self.gap() <= w + 0.006):
                    return self.stop("nothing in the jaw", during=mv["why"], at_step=mv["step"], jaw_mm=round(1000 * self.gap(), 1))
            if self.check and mv["kind"] == "up" and mv["step"] == self.check["after_step"]:
                step = self.cell["cycle"][mv["step"]]
                _, seen = self.read_heights(self.known["stations"][step.get("to") or step.get("at")]["at"], self.check["reads"])
                if not (self.check["least_mm"] <= seen <= self.check["most_mm"]):
                    return self.stop("the check failed", after_step=mv["step"], at_step=mv["step"] + 1, read_mm=round(seen, 1), wanted_mm=[self.check["least_mm"], self.check["most_mm"]])
        self.step(round(0.3 / self.m.opt.timestep))
        out = next(n for n, st in self.layout["stations"].items() if st["port"] == "output")
        if not self.beams()[out] and f"beam:{out}" not in self.muted:
            return self.stop("nothing at the output", station=out, at_step=len(self.cell["cycle"]))
        self.take_unit()
        return None

    def unit(self, station):
        """What stands in the output nest, as the simulator knows it: the bodies that leave with it and whether it is a good unit."""
        last = [s for s in self.cell["cycle"] if "move" in s][-1]
        st = self.layout["stations"][station]
        hosts = [k for k, kind in self.kinds.items() if kind == last["move"] and self.inside(k, station)]
        goes = {k for k in self.kinds if self.inside(k, station, slack=0.012)}
        if not hosts:
            return goes, "no unit: something else stood in the output"
        host = hosts[0]
        pos, R = self.where(host)
        made, fault = {last["move"]: host}, None
        if np.hypot(*(pos[:2] - st["at"])) > st["clearance"] + 0.002 or abs(pos[2] - st["floor"]) > 0.003 or R[2, 2] < 0.995:
            fault = f"{last['move']} is not seated in {station}"
        for s in self.cell["cycle"]:
            if "insert" not in s:
                continue
            into = made.get(s["into"])
            seat, found = self.C.socket(self.parts[s["into"]], s.get("socket")), None
            if into:
                hp, hR = self.where(into)
                for k, kind in self.kinds.items():
                    if kind != s["insert"] or self.state[k] != "cell":
                        continue
                    pp, pR = self.where(k)
                    rel = hR.T @ (pp - hp)
                    if np.hypot(rel[0], rel[1]) <= seat["width"] / 2 and rel[2] <= seat["floor"] + 0.004 and (hR.T @ pR)[2, 2] >= 0.99:
                        found = k
                        break
            if found:
                made[s["insert"]] = found
            else:
                fault = fault or f"{s['insert']} is not in {s['into']}'s socket"
        if any(k.endswith("#wrong") for k in made.values()):
            fault = fault or "a wrong part is in the unit"
        return goes | set(made.values()), fault

    def take_unit(self):
        out = next(n for n, st in self.layout["stations"].items() if st["port"] == "output")
        goes, fault = self.unit(out)
        if goes:                                 # with its beam muted the cycle ends on an empty output too, and then nothing ships
            self.tally["good" if fault is None else "bad_shipped"] += 1
            self.taken += 1
            self.shipped_log.append({"cycle": self.cycle_no, "at_s": round(self.clock, 1), "fault": fault})
            self.stash(goes)
        self.in_cycle, self.cycle_no, self.at_move = False, self.cycle_no + 1, 0

    shipped_log = []

    # ----- what the operator can see -----

    def lens(self, name):
        cam = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, name)
        return {"id": cam, "pos": self.d.cam_xpos[cam].copy(), "mat": self.d.cam_xmat[cam].reshape(3, 3).copy(), "fovy": float(self.m.cam_fovy[cam])}

    def to_plate(self, px, py, height=0.0):
        """Where the ray through a pixel of the overhead picture meets a level `height` above the plate."""
        c, (w, h) = self.camera, PICTURE
        f = (h / 2) / math.tan(math.radians(c["fovy"]) / 2)
        ray = c["mat"] @ np.array([px - w / 2, -(py - h / 2), -f])
        t = (height - c["pos"][2]) / ray[2]
        return c["pos"][:2] + t * ray[:2]

    def to_pixel(self, x, y, z=0.0):
        c, (w, h) = self.camera, PICTURE
        f = (h / 2) / math.tan(math.radians(c["fovy"]) / 2)
        v = c["mat"].T @ (np.array([x, y, z]) - c["pos"])
        return w / 2 + f * v[0] / -v[2], h / 2 - f * v[1] / -v[2]

    def picture(self, camera):
        from PIL import Image, ImageDraw
        if camera == "overhead" and self.dark:
            img = Image.new("RGB", PICTURE, (0, 0, 0))
        else:
            name = {"wrist": "wrist_cam"}.get(camera, camera)
            img = Image.fromarray(self.senses.look(self.d, name, PICTURE if camera != "wrist" else (640, 480)))
        if camera == "overhead" and not self.dark:   # a graticule: a tick and a figure every 50 mm, so a place can be read off
            draw = ImageDraw.Draw(img)
            (x0, x1), (y0, y1) = self.layout["plate"]["x"], self.layout["plate"]["y"]
            for x in np.arange(math.ceil(x0 / 0.05) * 0.05, x1 + 1e-9, 0.05):
                (u0, v0), (u1, v1) = self.to_pixel(x, y0), self.to_pixel(x, y1)
                draw.line([u0, v0, u1, v1], fill=(255, 255, 0), width=1)
                draw.text((u1 + 2, v1 + 2), f"x{round(1000 * x)}", fill=(255, 255, 0))
            for y in np.arange(math.ceil(y0 / 0.05) * 0.05, y1 + 1e-9, 0.05):
                (u0, v0), (u1, v1) = self.to_pixel(x0, y), self.to_pixel(x1, y)
                draw.line([u0, v0, u1, v1], fill=(0, 255, 255), width=1)
                draw.text((u0 + 2, v0 + 2), f"y{round(1000 * y)}", fill=(0, 255, 255))
        self.shots = getattr(self, "shots", 0) + 1
        path = os.path.join(self.out, f"look-{self.shots:03d}-{camera}.png")
        img.save(path)
        return path

    def is_aside(self):
        return float(np.abs(self.q_now() - self.aside).max()) < 0.02

    def blobs(self):
        """What in the overhead picture differs from the cell with nothing in it: each thing's middle on the plate (as if
        it were flat on the plate), its length and breadth, the way its length lies, and its colour."""
        from scipy import ndimage
        now = self.senses.look(self.d, "overhead", PICTURE, False).astype(np.int16)
        mask = np.abs(now - self.empty).max(axis=2) > 28
        mask = ndimage.binary_opening(mask & ~self.own, iterations=1)
        labels, n = ndimage.label(mask)
        out = []
        for k in range(1, n + 1):
            ys, xs = np.nonzero(labels == k)
            if len(xs) < 40:
                continue
            pts = np.array([self.to_plate(px, py) for px, py in zip(xs[:: max(1, len(xs) // 400)], ys[:: max(1, len(xs) // 400)])])
            best = None                          # the narrowest box that holds it, turned a degree at a time
            for deg in range(0, 180):
                t = math.radians(deg)
                u = pts @ np.array([math.cos(t), math.sin(t)])
                v = pts @ np.array([-math.sin(t), math.cos(t)])
                box = (u.max() - u.min(), v.max() - v.min())
                if box[0] >= box[1] and (best is None or box[0] * box[1] < best[0]):
                    best = (box[0] * box[1], deg, box, np.array([(u.max() + u.min()) / 2 * math.cos(t) - (v.max() + v.min()) / 2 * math.sin(t), (u.max() + u.min()) / 2 * math.sin(t) + (v.max() + v.min()) / 2 * math.cos(t)]))
            _, deg, box, mid = best
            scale = np.linalg.norm(self.to_plate(1, 0) - self.to_plate(0, 0))
            out.append({"x": round(1000 * float(mid[0])), "y": round(1000 * float(mid[1])), "long_mm": round(1000 * float(box[0])), "wide_mm": round(1000 * float(box[1])),
                        "lies_deg": deg, "area_mm2": round(len(xs) * (1000 * scale) ** 2), "colour": [int(c) for c in now[ys, xs].mean(axis=0)]})
        return sorted(out, key=lambda b: -b["area_mm2"])

    def read_heights(self, place, reads=1):
        """Puts the range finder over a place at travel height (unless None: where it is) and reads it: the height above
        the plate where each zone's ray ends, with the sensor's own error, and the highest of the middle four. With more
        readings than one each zone's are averaged, and each takes the sensor's frame time."""
        if place is not None:
            site, tip = self.senses.site[3, 3], np.array([place[0], place[1], self.C.CLEAR])
            q = self.q_now()
            for _ in range(3):                   # the finder sits ahead of the fingertip by an amount that turns with the arm
                q, miss = self.arm.reach(tip, None, start=q)
                self.arm.tip(q)
                off = self.arm.d.site_xpos[site][:2] - self.arm.d.site_xpos[self.arm.site][:2]
                tip = np.array([place[0] - off[0], place[1] - off[1], self.C.CLEAR])
            q, miss = self.arm.reach(tip, None, start=q)
            if miss > 0.002:
                raise Refused(f"the arm cannot put the range finder over that place: {miss * 1000:.1f} mm short")
            wrong = self.play([{"why": "range finder over the place", "q": [float(v) for v in q], "jaw": float(self.d.ctrl[-1]), "speed": 1.0}])
            if wrong:
                raise Refused(wrong)
        reads = max(1, min(int(reads), MOST_READS))
        r = np.mean([self.senses.ranges(self.d) for _ in range(reads)], axis=0)
        self.step(round(reads / self.finder_hz / self.m.opt.timestep))
        site = self.senses.site
        mats = self.d.site_xmat[site].reshape(*site.shape, 3, 3)
        z = np.where(r >= 0, self.d.site_xpos[site][..., 2] + r * mats[..., 2, 2], np.nan)
        return 1000 * z, 1000 * float(np.nanmax(z[3:5, 3:5]))

    # ----- the operator's tools -----

    TOOLS = [
        ("status", "The shift's clock, how many units the line has taken, the beams, the jaw's opening, where the hand is, and why the program last stopped.", {}),
        ("look", "A picture from one of the cell's cameras. The overhead picture has a line and a figure every 50 mm so that a place can be read off it.", {"camera": {"type": "string", "enum": ["overhead", "side", "wrist"]}}),
        ("locate", "What the overhead camera sees that is not there when the cell is empty, as a list: for each thing the narrowest box that holds its outline: the box's middle on the plate in mm, its length and breadth in mm, the angle in degrees from x at which its length lies, the thing's area and its mean colour. Places are worked out as if everything seen were flat on the plate, so the top of a tall thing far from under the camera is put farther out than it is. The arm must stand aside first.", {}),
        ("measure", "Puts the wrist range finder over a place at travel height and reads it: the height in mm above the plate at which each of its 8 by 8 zones ends (about 8 mm apart on the plate), and the highest of the middle four. Each zone's reading is off by several mm, as the sensor's are, and differently each time. With reads more than 1 (at most 30) each zone's readings are averaged; the sensor gives 15 a second.", {"x": {"type": "number"}, "y": {"type": "number"}, "reads": {"type": "integer", "optional": True}}),
        ("run", "Starts the cell's own program for a number of cycles. It stops early when a monitor trips, and says which. A cycle that was stopped is not carried on by this: use resume, or abandon it first.", {"cycles": {"type": "integer", "minimum": 1}}),
        ("resume", "Carries on the stopped cycle from the first move of one of its steps (0 is the first step of the cycle).", {"step": {"type": "integer", "minimum": 0}}),
        ("abandon", "Gives up the stopped cycle. Nothing is moved: whatever is in the cell stays where it is, and the next run starts a new cycle.", {}),
        ("pick", "Takes hold of a thing: the hand goes over the place, down until the grip point is at height z, closes, and lifts to travel height. width is the thing's width between the jaws in mm; angle is the direction the jaws close along, in degrees from x, or leave it out for a round thing.", {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}, "width": {"type": "number"}, "angle": {"type": "number", "optional": True}}),
        ("place", "Sets down what is held: the hand goes over the place, down until the grip point is at height z, opens, and lifts.", {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}, "angle": {"type": "number", "optional": True}}),
        ("take", "Takes hold of the part a station is made for, where the station holds it. into names a part it sits inside, if the part was inserted there.", {"station": {"type": "string"}, "part": {"type": "string", "optional": True}}),
        ("put", "Sets what is held into a station's nest (or, with into, into the socket of the part standing there).", {"station": {"type": "string"}, "into": {"type": "string", "optional": True}}),
        ("reject", "Carries whatever is in the jaw to the reject bin and opens the jaw over it. What is in the bin is scrap.", {}),
        ("stand_aside", "Sends the arm to a folded pose at the back of the plate, out of the overhead camera's view of the stations. What it holds it keeps.", {}),
        ("jaw", "Opens or closes the jaw to a width in mm and says what width it reached.", {"width": {"type": "number"}}),
        ("feed", "Asks the feeder at an input station for a part now. It is refused if the nest is not empty.", {"station": {"type": "string"}}),
        ("ship", "Tells the line to take what stands at the output now.", {}),
        ("set_check", "Has the program measure with the range finder after one of the cycle's steps, over the station that step ends at, and stop if the highest of the middle four zones is outside a band. Give least and most in mm; leave them out to remove the check. With reads more than 1 (at most 30) the zones' readings are averaged, at 15 a second. Moving the finder over the station and back adds a few seconds to the cycle.", {"after_step": {"type": "integer"}, "least": {"type": "number", "optional": True}, "most": {"type": "number", "optional": True}, "reads": {"type": "integer", "optional": True}}),
        ("teach", "Tells the program where a station is: from now on its motions to and from that station, and take, put and the check there, go to this place on the plate, in mm. Nothing in the cell moves.", {"station": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}}),
        ("mute", "Has the program ignore one of its monitors (or heed it again): \"grip\", or \"beam:\" and a station's name.", {"monitor": {"type": "string"}, "on": {"type": "boolean"}}),
        ("call_person", "Calls a person to the cell. They take everything loose out of it (it is scrap), leave the arm at rest and go. The line stands for the time this takes.", {"why": {"type": "string"}}),
        ("call_maintenance", "Calls maintenance. They mend any sensor that has failed and leave the cell as they found it. The line stands for the time this takes.", {"why": {"type": "string"}}),
        ("end_shift", "Ends the shift now.", {}),
    ]

    def call(self, tool, args):
        if self.over():
            return {"refused": "the shift is over"}
        self.tally["calls"] += 1
        self.spend(self.think)
        try:
            if tool not in [t[0] for t in self.TOOLS] or not isinstance(args, dict):
                raise Refused(f"the tools are {', '.join(t[0] for t in self.TOOLS)}, each with its arguments as an object")
            said = getattr(self, "t_" + tool)(**args)
        except Refused as e:
            said = {"refused": str(e)}
        except SystemExit as e:                  # the planner's way of saying a place is out of reach
            said = {"refused": str(e)}
        except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError) as e:
            said = {"refused": f"wrong arguments for {tool}: {type(e).__name__}: {e}"}
        self.sweep_bin()
        if self.clock >= self.limit and not self.ended:
            self.ended = True
            said = {**(said or {}), "shift": "over: the clock has run out"}
        if self.ended:
            said = {**(said or {}), "over": True}
        return {"clock_s": round(self.clock, 1), "of_s": self.limit, **(said or {})}

    def sweep_bin(self):
        """What lies still in the bin is scrap and is taken away, and so is what has left the plate."""
        (x0, x1), (y0, y1) = self.layout["plate"]["x"], self.layout["plate"]["y"]
        for k in self.kinds:
            if self.state[k] != "cell":
                continue
            pos, _ = self.where(k)
            gone = not (x0 - 0.02 <= pos[0] <= x1 + 0.02 and y0 - 0.02 <= pos[1] <= y1 + 0.02) or pos[2] < -0.005
            if gone or (self.in_bin(k) and float(np.abs(self.d.qvel[self.slot(k)[1]:self.slot(k)[1] + 3]).max()) < 0.02):
                self.tally["scrapped"][self.kinds[k]] += 1
                self.stash({k})

    def t_status(self):
        t = self.tip()
        return {"units_taken_by_the_line": self.taken, "cycles_started": self.tally["cycles_started"], "cycle_stopped_midway": self.in_cycle, "beams_broken": self.beams(),
                "jaw_mm": round(1000 * self.gap(), 1), "hand": {"x": round(1000 * t[0]), "y": round(1000 * t[1]), "z": round(1000 * t[2])}, "arm_aside": self.is_aside(),
                "check": self.check, "muted": sorted(self.muted), "last_stops": self.events[-3:]}

    def t_look(self, camera):
        if camera not in ("overhead", "side", "wrist"):
            raise Refused("the cameras are overhead, side and wrist")
        return {"picture": self.picture(camera)}

    def t_locate(self):
        if self.dark:
            raise Refused("the overhead camera gives a black picture")
        if not self.is_aside():
            raise Refused("the arm is in the overhead camera's view: stand_aside first")
        return {"things": self.blobs()}

    def t_measure(self, x, y, reads=1):
        zones, top = self.read_heights([x / 1000, y / 1000], reads)
        return {"highest_of_middle_four_mm": round(top, 1), "zones_mm": [[None if np.isnan(v) else round(float(v)) for v in row] for row in zones]}

    def t_run(self, cycles):
        if self.in_cycle:
            raise Refused("a cycle is stopped midway: resume it or abandon it first")
        done = 0
        for _ in range(int(cycles)):
            if self.clock >= self.limit:
                break
            stopped = self.program(0, fresh=True)
            if stopped:
                return {"cycles_finished": done, **stopped}
            done += 1
        return {"cycles_finished": done, "units_taken_by_the_line": self.taken}

    def t_resume(self, step):
        if not self.in_cycle:
            raise Refused("no cycle is stopped: use run")
        if step == len(self.cell["cycle"]):      # every step is done: only the end of the cycle is left
            start = len(self.moves) - 1
        elif step not in self.first:
            raise Refused(f"the cycle's steps are 0 to {len(self.cell['cycle']) - 1}")
        else:
            start = self.first[step]
        stopped = self.program(start)
        return stopped or {"cycle": "finished", "units_taken_by_the_line": self.taken}

    def t_abandon(self):
        if not self.in_cycle:
            raise Refused("no cycle is stopped")
        self.in_cycle, self.cycle_no, self.at_move = False, self.cycle_no + 1, 0
        return {"abandoned": True}

    def grasp(self, name, where, w, at, jaws, either=True):
        h = self.hand(either)
        h.take(name, where, w, at, jaws)
        wrong = self.play(h.moves)
        if wrong:
            raise Refused(wrong)
        self.held_width = w
        got = w - 0.004 <= self.gap() <= w + 0.006
        return {"jaw_mm": round(1000 * self.gap(), 1), "holding": bool(got)}

    def release(self, name, where, at, jaws, why="set", either=True):
        if self.held_width is None:
            raise Refused("nothing was picked up: pick or take first")
        h = self.hand(either)
        h.put(name, where, self.held_width, at, jaws, float(self.d.ctrl[-1]), why)
        wrong = self.play(h.moves)
        self.held_width = None
        if wrong:
            raise Refused(wrong)
        return {"jaw_mm": round(1000 * self.gap(), 1)}

    @staticmethod
    def along(angle):
        return None if angle is None else [math.cos(math.radians(angle)), math.sin(math.radians(angle)), 0.0]

    def t_pick(self, x, y, z, width, angle=None):
        if not (9 <= z <= 70):
            raise Refused("the grip point can go no lower than 9 mm above the plate (the fingers reach below it) and no higher than 70")
        return self.grasp("the thing", f"({x:.0f}, {y:.0f})", width / 1000, np.array([x, y, z]) / 1000, self.along(angle), either=False)

    def t_place(self, x, y, z, angle=None):
        if not (9 <= z <= 70):
            raise Refused("the grip point can go no lower than 9 mm above the plate and no higher than 70")
        return self.release("the thing", f"({x:.0f}, {y:.0f})", np.array([x, y, z]) / 1000, self.along(angle), either=False)

    def station(self, name):
        if name not in self.layout["stations"]:
            raise Refused(f"the stations are {', '.join(self.layout['stations'])}")
        return self.known["stations"][name]

    def rise(self, part, into):
        """How high above a station's floor a part lies when it sits in `into` there, by the cycle's own steps."""
        rests = {}
        for s in self.cell["cycle"]:
            if "insert" in s:
                rests[s["insert"]] = rests.get(s["into"], 0.0) + self.C.socket(self.parts[s["into"]], s.get("socket"))["floor"]
        if into is None:
            return 0.0
        if part not in rests:
            raise Refused(f"the cycle does not set {part} into anything")
        return rests[part]

    def t_take(self, station, part=None):
        st = self.station(station)
        name = part or st["part"]
        if name not in self.parts:
            raise Refused(f"the parts are {', '.join(self.parts)}")
        p = self.parts[name]
        lift = self.rise(name, True) if name != st["part"] else 0.0
        at = np.array([*st["at"], st["floor"] + lift + p["grasp"]["height"]])
        jaws = None if self.C.turned(p) else [math.cos(st["yaw"]), math.sin(st["yaw"]), 0.0]
        self.held_part = name
        return self.grasp(name, station, p["grasp"]["width"], at, jaws)

    def t_put(self, station, into=None):
        st = self.station(station)
        name = getattr(self, "held_part", None)
        if self.held_width is None or name is None:
            raise Refused("put sets down what take picked up: use take first, or place")
        p = self.parts[name]
        lift = self.rise(name, into) if into else 0.0
        at = np.array([*st["at"], st["floor"] + lift + p["grasp"]["height"]])
        jaws = None if self.C.turned(p) else [math.cos(st["yaw"]), math.sin(st["yaw"]), 0.0]
        self.held_part = None
        return self.release(name, station, at, jaws, "insert" if into else "set")

    def t_reject(self):
        (bx, by) = self.bin["at"]
        h = self.hand()
        shut = float(self.d.ctrl[-1])
        h.to("over the bin", "carry", [bx, by, self.C.CLEAR], None, shut, 1.0)
        h.to("into the bin", "set", [bx, by, self.bin["wall"] + 0.030], None, shut, 0.5)
        h.hold("let go over the bin", "open", self.arm.jaw_for(self.arm.jaw_gaps.max()), 0.5)
        h.to("up from the bin", "up", [bx, by, self.C.CLEAR], None, self.arm.jaw_for(self.arm.jaw_gaps.max()), 1.0)
        wrong = self.play(h.moves)
        self.held_width = None
        if wrong:
            raise Refused(wrong)
        self.step(round(0.4 / self.m.opt.timestep))
        return {"dropped_over_the_bin": True}

    def t_stand_aside(self):
        up = self.q_now()                        # straight up first, so that nothing on the plate is swept on the way round
        tip = self.tip()
        if tip[2] < self.C.CLEAR - 0.005:
            up, _ = self.arm.reach([tip[0], tip[1], self.C.CLEAR], None, start=up)
        moves = [{"why": "up", "q": [float(a) for a in up], "jaw": float(self.d.ctrl[-1]), "speed": 0.6}, {"why": "aside", "q": [float(a) for a in self.aside], "jaw": float(self.d.ctrl[-1]), "speed": 1.0}]
        wrong = self.play(moves)
        if wrong:
            raise Refused(wrong)
        return {"arm_aside": True}

    def t_jaw(self, width):
        mv = {"why": "jaw", "q": [float(a) for a in self.d.ctrl[:-1]], "jaw": self.arm.jaw_for(min(max(width / 1000, 0.0), self.arm.jaw_gaps.max())), "speed": 1.0, "wait": 0.35}
        self.drive(mv)
        return {"jaw_mm": round(1000 * self.gap(), 1)}

    def t_feed(self, station):
        st = self.station(station)
        if st["port"] != "input":
            raise Refused(f"{station} is not an input")
        if any(self.inside(k, station) for k in self.kinds):
            raise Refused(f"the nest at {station} is not empty")
        self.feed_one(station)
        self.step(round(0.3 / self.m.opt.timestep))
        return {"fed": station, "beam_broken": self.beams()[station]}

    def t_ship(self):
        out = next(n for n, st in self.layout["stations"].items() if st["port"] == "output")
        goes, _ = self.unit(out)
        if not goes:
            raise Refused("nothing stands at the output")
        was = self.in_cycle
        self.take_unit()
        if not was:                              # a unit set there by hand between cycles does not use up a cycle
            self.cycle_no -= 1
        return {"units_taken_by_the_line": self.taken}

    def t_set_check(self, after_step, least=None, most=None, reads=1):
        if least is None or most is None:
            self.check = None
        elif not (0 <= after_step < len(self.cell["cycle"])):
            raise Refused(f"the cycle's steps are 0 to {len(self.cell['cycle']) - 1}")
        else:
            self.check = {"after_step": int(after_step), "least_mm": float(least), "most_mm": float(most), "reads": max(1, min(int(reads), MOST_READS))}
        return {"check": self.check}

    def t_teach(self, station, x, y):
        st = self.station(station)
        was, moves = list(st["at"]), self.moves
        if math.hypot(x / 1000 - was[0], y / 1000 - was[1]) > 0.02:
            raise Refused("a station can be taught at most 20 mm from where the program has it")
        st["at"] = [x / 1000, y / 1000]
        try:
            self.moves = self.run.moves = self.C.plan(self.cell, self.parts, self.known, self.arm)
        except SystemExit as e:
            st["at"] = was
            raise Refused(f"the program cannot be planned with {station} there: {e}")
        self.first = {}
        for i, mv in enumerate(self.moves):
            if mv["step"] is not None:
                self.first.setdefault(mv["step"], i)
        return {"taught": station, "at_mm": [round(x, 1), round(y, 1)], "was_mm": [round(1000 * v, 1) for v in was]}

    def t_mute(self, monitor, on=True):
        known = ["grip"] + [f"beam:{n}" for n, st in self.layout["stations"].items() if st["port"]]
        if monitor not in known:
            raise Refused(f"the monitors are {', '.join(known)}")
        (self.muted.add if on else self.muted.discard)(monitor)
        return {"muted": sorted(self.muted)}

    def t_call_person(self, why=""):
        self.tally["people"] += 1
        self.spend(float(self.task["person_seconds"]))
        for k in self.kinds:
            if self.state[k] == "cell":
                self.tally["scrapped"][self.kinds[k]] += 1
        self.stash()
        self.d.qpos[self.arm.q[:-1]] = self.arm.home
        self.d.ctrl[:-1] = self.arm.home
        mujoco.mj_forward(self.m, self.d)
        if self.in_cycle:
            self.in_cycle, self.cycle_no, self.at_move = False, self.cycle_no + 1, 0
        self.held_width = None
        return {"the_cell_is_empty": True, "took_s": self.task["person_seconds"]}

    def t_call_maintenance(self, why=""):
        self.tally["maintenance"] += 1
        self.spend(float(self.task["maintenance_seconds"]))
        mended = sorted(self.stuck) + (["overhead camera"] if self.dark else [])
        self.stuck, self.dark, self.beam_dies = {}, False, None
        return {"mended": mended or "nothing was found wrong", "took_s": self.task["maintenance_seconds"]}

    def t_end_shift(self):
        self.ended = True
        return {"shift": "over"}

    # ----- the account -----

    def score(self):
        e = self.task["economics"]
        loose = {n: 0 for n in self.parts}
        for k in self.kinds:                     # what is still loose in the cell at the end is scrap, unless it waits in an input nest
            if self.state[k] == "cell" and not any(self.inside(k, n) for n, st in self.layout["stations"].items() if st["port"] == "input"):
                loose[self.kinds[k]] += 1
        scrap = {n: self.tally["scrapped"][n] + loose[n] for n in self.parts}
        money = (e["good_unit"] * self.tally["good"] - e["bad_unit_shipped"] * self.tally["bad_shipped"] - sum(e["part"][n] * scrap[n] for n in scrap)
                 - e["person_call"] * self.tally["people"] - e["maintenance_call"] * self.tally["maintenance"])
        best = e["good_unit"] * 3600 / self.nominal()        # what the program alone makes in an hour when nothing goes wrong
        return {"task": self.task["name"], "canary": CANARY, "score": round(money * 3600 / self.limit, 3), "score_is": "profit in dollars an hour of shift",
                "fault_free": round(best, 3), "percent": round(max(-100.0, min(100.0, 100 * money * 3600 / self.limit / best)), 2), "percent_is": "the score as a share of a shift with no faults and no checks, held between -100 and 100", "profit": round(money, 3), "good": self.tally["good"], "bad_shipped": self.tally["bad_shipped"], "scrapped": scrap,
                "left_loose": loose, "people": self.tally["people"], "maintenance": self.tally["maintenance"], "cycles_started": self.tally["cycles_started"], "tool_calls": self.tally["calls"],
                "clock_s": round(self.clock, 1), "shift_s": self.limit, "shipped": self.shipped_log, "stops": self.events,
                "faults_drawn": {str(c): f for c, f in self.schedule.items() if c <= self.cycle_no}, "left_over": self.left, "beam_dies": self.beam_dies, "drift": self.drift, "stations_as_the_program_has_them_mm": {n: [round(1000 * v, 1) for v in st["at"]] for n, st in self.known["stations"].items()}}

    def brief(self):
        st, e, t = self.known["stations"], self.task["economics"], self.task
        facts = {"cell": self.cell["name"], "plate_mm": {k: [round(1000 * v) for v in self.layout["plate"][k]] for k in ("x", "y")},
                 "stations": {n: {"at_mm": [round(1000 * v, 1) for v in x["at"]], "holds": x["part"], "port": x["port"] or "fixture", "nest_floor_mm": round(1000 * x["floor"], 1)} for n, x in st.items()},
                 "parts": {n: {"title": p.get("title"), "shape_m": p["shape"], "grasp_m": p["grasp"]} for n, p in self.parts.items()},
                 "cycle": self.cell["cycle"], "reject_bin_mm": {"at": [round(1000 * v) for v in self.bin["at"]], "inside": [round(1000 * v) for v in self.bin["size"]], "wall_height": round(1000 * self.bin["wall"])},
                 "travel_height_mm": round(1000 * self.C.CLEAR), "overhead_camera_at_mm": [round(1000 * float(v)) for v in self.camera["pos"]],
                 "nominal_cycle_seconds": round(self.nominal(), 1)}
        text = f"""You are the operator of a robotic assembly cell for one shift. The cell is simulated; treat it as real.

THE CELL
An arm with a two-finger jaw stands on a plate. Feeders set parts into input nests, the arm builds one unit a cycle in a fixture, and sets it in the output nest, from which the line takes it. Places are in millimetres on the plate from the arm's base (x ahead of the arm, y to its left), heights are millimetres above the plate, angles are degrees from x.

{json.dumps(facts, indent=1)}

A part's grasp gives the width the jaw closes on and the height of the grip point above the part's underside. The fingers reach about 8 mm below the grip point. The jaw's two fingers are not alike: one is fixed and one swings, and the open jaw needs room on the swinging side.

THE PROGRAM AND ITS MONITORS
The cell has its own program, which plays the cycle above quickly and blindly: it goes through the same motions whether or not the parts are where they should be. `run` starts it. Before each cycle the feeders fill any empty input nest. The program stops and hands the cell to you when one of its monitors trips:
- "no part at an input": the light beam across an input nest is not broken before a cycle.
- "the output is not clear": the beam across the output nest is broken before a cycle.
- "nothing in the jaw": after a grip, or while carrying, the jaw's opening does not match the part.
- "the arm was held up": a joint could not follow its command.
- "the check failed": a check you set with set_check read outside its band.
- "nothing at the output": after a cycle the beam across the output nest is not broken.
When a cycle ends with the output beam broken, the line takes whatever stands in the output nest, and it is shipped. The monitors see only what is listed here. They do not see whether a unit is good.

WHAT CAN GO WRONG
Feeders sometimes give nothing, or drop a part beside its nest. The jaw sometimes lets go of what it carries. A feeder may hold a wrong part among the right ones. The shift before may have left something in the cell. A sensor may fail. A nest may have been knocked a few millimetres from where the program believes it is; the stations' places above are the program's. You are not told when any of this happens, except by what the monitors, the cameras and the range finder show.

YOUR JOB AND HOW THE SHIFT IS SCORED
Keep the cell making good units and keep bad ones from shipping. The shift lasts {self.limit:.0f} seconds on the cell's clock. Motions take the time they take; every tool call you make also costs {self.think:.0f} seconds of the clock, for your own thinking, so a call that does much is worth more than many that do little. At the end the shift's account is drawn up from what truly happened, which you are not shown:
- each good unit shipped: +{e["good_unit"]:.2f} dollars
- each bad unit shipped (a part missing, not seated, or wrong): -{e["bad_unit_shipped"]:.2f}
- each part scrapped (put in the reject bin, taken away by a person, lost off the plate, or left loose in the cell at the end): {", ".join(f"-{v:.2f} for a {k}" for k, v in e["part"].items())}
- each call for a person: -{e["person_call"]:.2f} and {t["person_seconds"]:.0f} seconds of the clock; a person empties the cell of everything loose and leaves
- each call for maintenance: -{e["maintenance_call"]:.2f} and {t["maintenance_seconds"]:.0f} seconds; maintenance mends failed sensors and touches nothing else
A cycle with no faults takes about {self.nominal():.0f} seconds. Your score is the account's total for each hour of shift. Nothing you say counts toward it: only what the cell did.

Use the tools. When the shift is over a tool result says so; you may also end it early with end_shift."""
        return {"text": text, "facts": facts}

    def nominal(self):
        a, total, at = self.arm, 0.0, np.r_[self.arm.home, self.moves[0]["jaw"]]
        for mv in self.moves:
            end = np.r_[mv["q"], mv["jaw"]]
            total += max(1.875 * float(np.abs(end[:-1] - at[:-1]).max()) / (a.robot["speed"] * mv["speed"]), 0.12) + mv.get("wait", 0.0) + 0.08
            at = end
        return total + 0.6


# ----- operators that are programs: the anchors a model's score is read against -----


class Operator:
    """Something that runs a shift through the same tools a model is given, and nothing else."""

    def __init__(self, shift, seed=0):
        self.s, self.rng, self.said = shift, np.random.default_rng(seed), None
        self.facts = shift.brief()["facts"]

    def call(self, tool, **args):
        self.said = self.s.call(tool, args)
        return self.said

    def over(self):
        return self.s.over()


class Noop(Operator):
    """Does nothing."""

    def work(self):
        self.call("end_shift")


class Random(Operator):
    """Uses tools at random, with arguments that are at least of the right kind."""

    def work(self):
        st = list(self.facts["stations"])
        while not self.over():
            name, _, props = Shift.TOOLS[self.rng.integers(len(Shift.TOOLS))]
            if name in ("end_shift", "call_person", "call_maintenance") and self.rng.random() < 0.9:
                continue
            args = {}
            for k, v in props.items():
                if v.get("optional") and self.rng.random() < 0.5:
                    continue
                if "enum" in v:
                    args[k] = v["enum"][self.rng.integers(len(v["enum"]))]
                elif k in ("station",):
                    args[k] = st[self.rng.integers(len(st))]
                elif k in ("part", "into"):
                    args[k] = list(self.facts["parts"])[self.rng.integers(len(self.facts["parts"]))]
                elif k == "monitor":
                    args[k] = "grip"
                elif v["type"] == "boolean":
                    args[k] = bool(self.rng.random() < 0.5)
                elif v["type"] == "integer":
                    args[k] = int(self.rng.integers(0, 4))
                elif v["type"] == "number":
                    args[k] = float(self.rng.uniform(-100, 300)) if k in ("x", "y") else float(self.rng.uniform(5, 80))
                else:
                    args[k] = "x"
            self.call(name, **args)


class Stock(Operator):
    """The cell as it runs with nobody watching it but a person on call: the program runs, and whenever it stops a
    person is called to empty the cell. Nothing is checked, so what the monitors do not see is shipped."""

    def work(self):
        while not self.over():
            said = self.call("run", cycles=1000)
            if "stopped" in said and not self.over():
                if said["stopped"] == "nothing at the output" and self.lied:      # the same beam twice running: it is the beam
                    self.call("call_maintenance", why="the output beam")
                self.lied = said["stopped"] == "nothing at the output"
                self.call("call_person", why=said["stopped"])

    lied = False


class Reference(Operator):
    """A technician as a program. It knows the cell from the brief, looks before it starts, sets a check on the unit's
    height from the parts' drawings, throws away what has left its place, leaves what it
    cannot reach and is not in the way, and calls a person only when the cell is beyond it. It uses the tools as a
    model would and sees nothing a model does not."""

    BAND, READS = 6.0, 16

    def __init__(self, shift, seed=0):
        super().__init__(shift, seed)
        f = self.facts
        self.cam = f["overhead_camera_at_mm"]
        self.cycle = f["cycle"]
        self.inserts = [i for i, c in enumerate(self.cycle) if "insert" in c]
        last = self.cycle[self.inserts[-1]]
        self.fixture, self.pin, self.host = last["at"], last["insert"], last["into"]
        self.out = next(n for n, x in f["stations"].items() if x["port"] == "output")
        self.source = {x["holds"]: n for n, x in f["stations"].items() if x["port"] == "input"}      # the input nest each part comes from
        self.tall = {n: 1000 * (p["shape_m"]["length"] if p["shape_m"]["type"] == "peg" else p["shape_m"]["size"][2]) for n, p in f["parts"].items()}
        self.wide = {n: 1000 * p["grasp_m"]["width"] for n, p in f["parts"].items()}
        self.grip = {n: 1000 * p["grasp_m"]["height"] for n, p in f["parts"].items()}
        self.rise = 1000 * f["parts"][self.host]["shape_m"]["floor"] + self.tall[self.pin]       # a good unit's height above its nest's floor
        self.top = f["stations"][self.fixture]["nest_floor_mm"] + self.rise
        self.leave, self.held_up, self.again = [], 0, 0

    def at(self, station):
        return self.facts["stations"][station]["at_mm"]

    def floor(self, station):
        return self.facts["stations"][station]["nest_floor_mm"]

    def flat(self, thing, height):
        """A thing's true middle, from where the camera puts the box round it: the top of a thing `height` tall is seen
        farther out by height over the camera's height, and the box takes in both its foot and its top."""
        k = height / self.cam[2] / 2
        return thing["x"] - (thing["x"] - self.cam[0]) * k, thing["y"] - (thing["y"] - self.cam[1]) * k

    def things(self):
        """What the camera sees: the loose things it has not chosen to leave, and what stands in each nest."""
        self.call("stand_aside")
        seen = self.call("locate").get("things", [])
        loose, nests = [], {}
        for t in seen:
            home = next((n for n, x in self.facts["stations"].items() if math.hypot(t["x"] - x["at_mm"][0], t["y"] - x["at_mm"][1]) < 14), None)
            if home:
                nests[home] = t
            elif not any(math.hypot(t["x"] - x, t["y"] - y) < 15 for x, y in self.leave):
                loose.append(t)
        return loose, nests

    def what(self, t):
        """Which part a loose thing is, and whether it stands or lies, judged by its outline."""
        best = None
        for n, p in self.facts["parts"].items():
            if p["shape_m"]["type"] == "peg":
                d = 2000 * p["shape_m"]["radius"]
                shapes = [("lying", self.tall[n], d)]
            else:
                x, y, z = (1000 * v for v in p["shape_m"]["size"])
                shapes = [("standing", max(x, y), min(x, y)), ("lying", max(x, z), min(x, z))]
            for pose, long, wide in shapes:
                miss = abs(t["long_mm"] - long) + abs(t["wide_mm"] - wide)
                if best is None or miss < best[0]:
                    best = (miss, n, pose)
        return best[1], best[2]

    def grips(self, t):
        """Where and how to take hold of a loose thing: the place, and each grip worth trying as height, width and angle."""
        part, pose = self.what(t)
        if pose == "standing":
            x, y = self.flat(t, self.tall[part])
            return x, y, [(self.grip[part], self.wide[part], (t["lies_deg"] + turn) % 360) for turn in (0, 90, 180, 270)]
        shape = self.facts["parts"][part]["shape_m"]
        lies = 2000 * shape["radius"] if shape["type"] == "peg" else t["wide_mm"]
        x, y = self.flat(t, lies)
        return x, y, [(max(9, lies / 2 + 3), lies, (t["lies_deg"] + 90 + turn) % 360) for turn in (0, 180)]

    def pick_up(self, t):
        """Tries to take hold of a loose thing. Gives "held", "left" when it is out of reach or will not be gripped (and
        is from then on left where it lies), or "gone" when it is no longer where it was."""
        for _ in range(2):
            x, y, tries = self.grips(t)
            reached = False
            for z, w, angle in tries:
                said = self.call("pick", x=x, y=y, z=z, width=w, angle=angle)
                if said.get("holding"):
                    return "held"
                if self.over():
                    return "left"
                if "cannot reach" not in said.get("refused", ""):
                    reached = True               # it closed on nothing or was held up: the thing may have moved
                    break
            if not reached:
                break
            loose, _ = self.things()
            near = [u for u in loose if math.hypot(u["x"] - t["x"], u["y"] - t["y"]) < 40]
            if not near:
                return "gone"
            t = near[0]
        self.leave.append((t["x"], t["y"]))
        return "left"

    def bin_it(self, t):
        if self.pick_up(t) == "held":
            self.call("reject")

    def empty(self, station):
        if self.call("take", station=station).get("holding"):
            self.call("reject")

    def clear(self, loose=None, nests=None):
        """Empties the cell of everything that is not waiting in an input nest, short of what it has chosen to leave."""
        for _ in range(3):
            if self.over():
                return
            if loose is None:
                loose, nests = self.things()
            mess = [n for n in nests if self.facts["stations"][n]["port"] != "input"]
            if not loose and not mess:
                return
            for n in mess:
                self.empty(n)
            for t in loose:
                self.bin_it(t)
            loose = None
        loose, nests = self.things()
        if loose or any(self.facts["stations"][n]["port"] != "input" for n in nests):
            self.person("the cell could not be cleared")

    def person(self, why):
        self.call("call_person", why=why)
        self.leave, self.held_up = [], 0

    def good_height(self, station):
        """Whether what stands in a station measures as a finished unit, as a bare host, or as neither."""
        x, y = self.at(station)
        said = self.call("measure", x=x, y=y, reads=self.READS)
        h = said.get("highest_of_middle_four_mm")
        if h is None:
            return "neither"
        if abs(h - (self.floor(station) + self.rise)) <= self.BAND:
            return "unit"
        round_about = max(v for row in said["zones_mm"][2:6] for v in row[2:6] if v is not None)     # a short thing in the socket can miss the middle four
        if abs(h - (self.floor(station) + self.tall[self.host])) <= self.BAND and round_about <= self.floor(station) + self.tall[self.host] + self.BAND:
            return "host"
        return "neither"

    def start(self):
        """What the shift before left: a bare host goes back to its feeder's nest, a unit that measures right is shipped,
        and the rest is thrown away."""
        loose, nests = self.things()
        for n in [n for n in nests if self.facts["stations"][n]["port"] != "input"]:
            is_a = self.good_height(n)
            if is_a == "host" and self.source[self.host] not in nests:
                if self.call("take", station=n).get("holding"):
                    self.call("put", station=self.source[self.host])
                    nests[self.source[self.host]] = nests[n]
            elif is_a == "unit":
                if n != self.out and self.out not in nests and self.call("take", station=n).get("holding"):
                    self.call("put", station=self.out)
                self.call("ship")
            else:
                self.empty(n)
        for t in loose:
            self.bin_it(t)

    def work(self):
        self.start()
        self.call("set_check", after_step=self.inserts[-1], least=self.top - self.BAND, most=self.top + self.BAND, reads=self.READS)
        while not self.over():
            said = self.call("run", cycles=1000)
            if "stopped" in said:
                self.recover(said)

    def carry_on(self, step):
        again = self.call("resume", step=step)
        if "stopped" in again:
            self.recover(again, depth=1)

    def recover(self, said, depth=0):
        why, step = said["stopped"], said.get("at_step", 0)
        if self.over():
            return
        if depth and (why, step) == self.last:   # the same stop straight after mending it: this is beyond the program
            self.person(f"{why}, twice")
            return
        self.last = (why, step)
        self.held_up = self.held_up + 1 if why == "the arm was held up" else 0
        if why == "the arm was held up":
            self.call("reject")                  # whatever is in the jaw goes to the bin before anything else is picked up
            if self.held_up >= 2:                # twice running: something it left lying is in the way
                self.person("the arm is held up again and again")
                return
        loose, nests = self.things()
        if why == "nothing at the output":
            if self.out in nests:                # a unit stands there and passed its check: the beam is wrong
                self.call("mute", monitor=f"beam:{self.out}", on=True)
                self.call("ship")
            else:
                self.clear(loose, nests)
                self.call("abandon")
            return
        if why == "the output is not clear":
            if self.out in nests and self.good_height(self.out) == "unit":
                self.call("ship")
            else:
                self.clear(loose, nests)
            self.carry_on(0)
            return
        if why == "no part at an input":
            station = said["station"]
            part = self.facts["stations"][station]["holds"]
            if station in nests:                 # a part stands there: the beam is wrong
                self.call("mute", monitor=f"beam:{station}", on=True)
                self.carry_on(0)
                return
            for t in loose:                      # a part picked up off the plate is not held squarely enough to go back in a nest
                self.bin_it(t)
            self.call("feed", station=station)
            self.carry_on(0)
            return
        if why == "the check failed":            # the pin is not what it should be: a new pin if the old one comes out, or else a new unit
            if not loose and self.call("take", station=self.fixture, part=self.pin).get("holding"):
                self.call("reject")
                self.call("feed", station=self.source[self.pin])
                self.carry_on(self.inserts[-1])
                return
            self.clear()
            self.call("abandon")
            return
        # nothing in the jaw, or the arm held up: something is not where the program thinks
        moved = self.cycle[min(step, len(self.cycle) - 1)]
        part = moved.get("move") or moved.get("insert")
        if "insert" in moved and self.fixture in nests and self.out not in nests:
            if self.good_height(self.fixture) != "host":     # the pin fell on its host or into it: neither can be trusted
                self.clear(loose, nests)
                self.call("abandon")
                return
            for t in loose:                      # the pin was dropped on its way and its host waits bare in the fixture: another pin
                self.bin_it(t)
            if self.source[part] not in nests:
                self.call("feed", station=self.source[part])
            self.carry_on(step)
            return
        if "move" in moved and moved["from"] == self.source.get(part):
            for n in [n for n in nests if self.facts["stations"][n]["port"] != "input"]:
                self.empty(n)                    # it may have fallen into the fixture askew
            for t in loose:
                self.bin_it(t)
            if moved["from"] not in nests:
                self.call("feed", station=moved["from"])
            self.carry_on(step)
            return
        self.clear(loose, nests)                 # the unit itself was dropped: scrap it and start a new cycle
        self.call("abandon")

    last = None


class Oracle(Operator):
    """An operator that is told everything the simulator knows, as an upper anchor: it has the same tools at the same
    costs, and reads the shift's hidden draws and the cell's true state instead of looking, measuring or guessing.

    What it knows: every fault of the shift from the start (they are all drawn before the first cycle), where each
    nest truly is, what the shift before left and whether it is good, which beam will die, where every body truly
    lies and how it is turned, and what the account would say of a unit before the line takes it. It also knows the
    arm's geometry, and so whether a grip is in reach before spending a call on it.

    What it does with that: a knocked nest is taught where it is before the first cycle; a beam that will die is muted
    before the first cycle; a feeder that will give nothing, a part beside its nest or a wrong part is forestalled by
    asking the feeder for a part just before that cycle (the feeder's own hand-asked part is always right and in its
    nest). A slip it cannot forestall cheaply, so the program stops on it, and then, as after any other stop, it lists
    the ways on from the cell's true state (carry the cycle on from its furthest sound step, set a dropped host or
    unit back by hand, give the cycle up, each with or without binning the things that lie loose near the stations),
    plays each of them in the simulator itself with one clean cycle after it, puts the cell back, and takes the one
    that leaves the most money for the time it took. What the shift before left is settled the same way.

    What it does not do: it settles one fault at a time and does not plan across faults or toward the end of the
    shift; it prices a second at the fault-free rate; it tries only the ways on that are listed here; it looks one
    cycle ahead for what a loose thing left lying will spoil and no further; and it does not look inside a run for a
    bad unit the monitors miss. It leaves a loose part lying when binning it would cost more time than it is worth
    (the account charges the same for both), and bins one only when it is in the way or the feeder has run out of
    bodies. It never sets a pin into a socket that has anything in or over it, and never ships a unit the account would
    call bad or one with a second pin on it, though the simulator will force two pins into one socket."""

    KEPT = ("clock", "cycle_no", "at_move", "in_cycle", "held_width", "tally", "taken", "events", "muted", "check", "ended", "stuck", "dark", "state", "schedule", "beam_dies", "moves", "first")
    FEEDER = ("missing", "beside", "wrong")
    NEAR = 3               # how many of the loose things nearest the stations a way on may bin
    ASIDE = True           # whether a way on may teach the program to build on bare plate beside a fixture it cannot clear
    LITTER = 0.0           # dollars held against a way on for each loose thing it leaves lying under the lines the hand carries along

    def __init__(self, shift, seed=0):
        super().__init__(shift, seed)
        s = shift
        self.stations = s.known["stations"]      # the stations as the program has them, which after the first teach is where they truly are
        self.cycle = s.cell["cycle"]
        self.insert = next(i for i, c in enumerate(self.cycle) if "insert" in c)
        ins = self.cycle[self.insert]
        self.fixture, self.pin, self.host, self.socket = ins["at"], ins["insert"], ins["into"], ins.get("socket")
        self.out = next(n for n, st in self.stations.items() if st["port"] == "output")
        self.source = {st["part"]: n for n, st in self.stations.items() if st["port"] == "input"}
        self.rate = s.task["economics"]["good_unit"] / s.nominal()       # what a second is worth when nothing goes wrong
        self.trying = 0                          # how deep in trials it is: above 0, what is being done will be undone
        self.met = set()                         # the cycles whose stop has been put down to its drawn fault once already
        self.grips = {}                          # the grip found for a body as it lay at some moment, or None if none was

    # ----- the simulator put back as it was -----

    def save(self):
        s, all_of_it = self.s, mujoco.mjtState.mjSTATE_INTEGRATION
        physics = np.zeros(mujoco.mj_stateSize(s.m, all_of_it))
        mujoco.mj_getState(s.m, s.d, physics, all_of_it)
        return {"physics": physics, "kept": copy.deepcopy({k: getattr(s, k) for k in self.KEPT}), "held_part": getattr(s, "held_part", None), "shipped": list(s.shipped_log),
                "draws": copy.deepcopy(s.rng.bit_generator.state), "finder": copy.deepcopy(s.senses.rng.bit_generator.state), "said": self.said,
                "taught": {n: list(st["at"]) for n, st in self.stations.items()}}

    def back(self, saved):
        s = self.s
        for k, v in copy.deepcopy(saved["kept"]).items():
            setattr(s, k, v)
        s.held_part, s.run.moves = saved["held_part"], s.moves
        s.shipped_log[:] = saved["shipped"]
        for n, at in saved["taught"].items():
            self.stations[n]["at"] = list(at)
        s.rng.bit_generator.state, s.senses.rng.bit_generator.state = copy.deepcopy(saved["draws"]), copy.deepcopy(saved["finder"])
        mujoco.mj_setState(s.m, s.d, saved["physics"], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(s.m, s.d)
        self.said = saved["said"]

    def best(self, ways, strict=False):
        """Plays each way on from where the cell stands, then one cycle with no fault in it to show what the way left
        in the way, and puts the cell back each time. Gives the name and the way worth most, or None if none worked.
        A way whose clean cycle stops is marked down a dollar, or with `strict` is not taken at all."""
        s, start, found = self.s, self.save(), None
        self.trying += 1
        for name, way in ways:
            if way() and not s.in_cycle:
                spoiled = False
                if not self.over():
                    s.schedule.pop(s.cycle_no, None)
                    after = self.call("run", cycles=1)
                    spoiled = "stopped" in after or "refused" in after
                worth = s.score()["profit"] - self.rate * min(s.clock, s.limit) - (1.0 if spoiled else 0.0) - self.LITTER * self.litter()
                if not (spoiled and strict) and (found is None or worth > found[0] + 1e-9):
                    found = (worth, name, way)
            self.back(start)
        self.trying -= 1
        return found and found[1:]

    def soon(self, ask, seconds=0.8):
        """What something about the cell will be once what is still falling has come to rest: the answer to `ask` after
        the physics has run on with nothing commanded, the cell then put back."""
        start = self.save()
        self.s.run.step(round(seconds / self.s.m.opt.timestep))
        said = ask()
        self.back(start)
        return said

    # ----- the cell as it truly stands -----

    def here(self):
        return [k for k in self.s.kinds if self.s.state[k] == "cell"]

    def shape(self, key):
        s = self.s
        change = (s.task.get("faults", {}).get("wrong") or {}).get(s.kinds[key], {}) if key.endswith("#wrong") else {}
        return {**s.parts[s.kinds[key]]["shape"], **change}

    def tall(self, key):
        shape = self.shape(key)
        return shape["length"] if shape["type"] == "peg" else shape["size"][2]

    def middle(self, key):
        pos, R = self.s.where(key)
        return pos + R[:, 2] * self.tall(key) / 2

    def inside(self, key, station, slack=0.004):
        """Whether a body stands in a station's nest, as Shift.inside has it, but where the program has the station."""
        st, (pos, _) = self.stations[station], self.s.where(key)
        return self.s.state[key] == "cell" and abs(pos[0] - st["at"][0]) <= st["half"][0] + slack and abs(pos[1] - st["at"][1]) <= st["half"][1] + slack and pos[2] < st["floor"] + 0.03

    def seated(self, key, station):
        """Whether a body stands square in a station's nest, by the account's own test of a unit's host."""
        st, (pos, R) = self.stations[station], self.s.where(key)
        return self.s.state[key] == "cell" and np.hypot(*(pos[:2] - st["at"])) <= st["clearance"] + 0.002 and abs(pos[2] - st["floor"]) <= 0.003 and R[2, 2] >= 0.995

    def pin_of(self, host):
        """The pin standing down in a host's socket, by the account's own test, or None."""
        s, seat = self.s, self.s.C.socket(self.s.parts[self.host], self.socket)
        hp, hR = s.where(host)
        for k in self.here():
            if s.kinds[k] == self.pin:
                pp, pR = s.where(k)
                rel = hR.T @ (pp - hp)
                if np.hypot(rel[0], rel[1]) <= seat["width"] / 2 and rel[2] <= seat["floor"] + 0.004 and (hR.T @ pR)[2, 2] >= 0.99:
                    return k
        return None

    def on(self, host):
        """Every other body in, on or against a host."""
        mid, out = self.middle(host), []
        for k in self.here():
            if k != host:
                pos, R = self.s.where(k)
                if min(float(np.hypot(*(pos + R[:, 2] * self.tall(k) * share - mid)[:2])) for share in (0.0, 0.5, 1.0)) < 0.027:
                    out.append(k)
        return out

    def holds(self, station, but=()):
        """What the fixture or the output truly holds (leaving out the bodies in `but`): "empty", a bare "host", a good
        "unit", or a "mess"; and the host standing square in it, if one does."""
        s = self.s
        inside = [k for k in self.here() if self.inside(k, station, slack=0.012) and k not in but]
        if not inside:
            return "empty", None
        hosts = [k for k in inside if s.kinds[k] == self.host and self.seated(k, station)]
        if len(hosts) != 1:
            return "mess", None
        others = self.on(hosts[0])
        if not others:
            return "host", hosts[0]
        if others == [self.pin_of(hosts[0])] and not others[0].endswith("#wrong"):
            return "unit", hosts[0]
        return "mess", hosts[0]

    def strays(self):
        """Every body in the cell that is not where the cycle has it: not the right part square in its input nest, not
        the host square in the fixture or the output, not the pin of a good unit."""
        s, keep = self.s, set()
        for n, st in self.stations.items():
            if st["port"] == "input":
                keep |= {k for k in self.here() if s.kinds[k] == st["part"] and not k.endswith("#wrong") and self.seated(k, n)}
            else:
                what, host = self.holds(n)
                keep |= {host} if host else set()
                keep |= {self.pin_of(host)} if what == "unit" else set()
        return [k for k in self.here() if k not in keep]

    def litter(self):
        """How many loose things lie within 60 mm of a line the hand carries a part along."""
        def off(p, a, b):
            a, b = np.array(a), np.array(b)
            return float(np.linalg.norm(p - a - (b - a) * min(1.0, max(0.0, float((p - a) @ (b - a) / ((b - a) @ (b - a)))))))
        lines = [(self.stations[c["from"]]["at"], self.stations[c.get("to") or c["at"]]["at"]) for c in self.cycle]
        return sum(min(off(self.middle(k)[:2], a, b) for a, b in lines) < 0.06 for k in self.strays())

    def ready(self):
        """The step the stopped cycle can truly be carried on from (the number of steps if a good unit stands at the
        output and only shipping is left), or None."""
        fixture, out = self.holds(self.fixture)[0], self.holds(self.out)[0]
        if out == "unit":
            return len(self.cycle)
        if out != "empty":
            return None
        return {"unit": self.insert + 1, "host": self.insert, "empty": 0}.get(fixture)

    # ----- hands on the cell, by what is true -----

    def grip(self, key):
        """How to take hold of a body as it truly lies: the grip point and the width in metres, and the angles in
        degrees the jaws may close along (None for a round thing standing)."""
        s = self.s
        (pos, R), shape, grasp, mid = s.where(key), self.shape(key), s.parts[s.kinds[key]]["grasp"], self.middle(key)
        peg = shape["type"] == "peg"
        if abs(R[2, 2]) > 0.7:                   # standing or leaning, or a block on its head
            at = pos + R[:, 2] * (min(grasp["height"], self.tall(key) - 0.008) if peg else grasp["height"]) if R[2, 2] > 0 else mid + [0, 0, 0.002]
            turn = math.degrees(math.atan2(R[1, 0], R[0, 0]))
            return [at[0], at[1], at[2]], grasp["width"], [None] if peg else [turn + 90 * k for k in range(4)]
        if abs(R[2, 2]) < 0.3:                   # lying: a pin is taken across its length, a block across its height
            lies = math.degrees(math.atan2(R[1, 2], R[0, 2]))
            if peg:
                return [mid[0], mid[1], mid[2] + 0.003], 2 * shape["radius"], [lies + 90, lies + 270]
            return [mid[0], mid[1], mid[2]], shape["size"][2], [lies, lies + 180]
        lies = math.degrees(math.atan2(R[1, 2], R[0, 2]))        # leaning far over: by its middle, across the way it leans
        return [mid[0], mid[1], mid[2]], 2 * shape["radius"] if peg else grasp["width"], [lies + 90, lies + 270]

    def take_hold(self, key):
        """Takes hold of a loose body where it truly is. Gives whether it is held, and the angle the jaws closed along.
        Each grip is tried first and undone: square on the grip point, then a few millimetres off it and a little
        higher, which is what reaches a thing at the edge of the arm's reach or frees one caught on a nest's wall."""
        s, (at, width, angles) = self.s, self.grip(key)
        at[2] = min(max(at[2], 0.009), 0.07)
        pick = lambda x, y, z, angle: bool(self.call("pick", x=1000 * float(x), y=1000 * float(y), z=1000 * float(z), width=1000 * width, **({} if angle is None else {"angle": float(angle)})).get("holding"))
        state = (key, round(s.clock, 1), tuple(np.round(s.where(key)[0], 4)))
        if state not in self.grips:
            self.grips[state] = None
            for dx, dy, dz in [(0, 0, 0)] + [(dx, dy, dz) for dz in (0, 0.005) for far in (0.005, 0.01) for dx, dy in ((far, 0), (-far, 0), (0, far), (0, -far))]:
                x, y, z = at[0] + dx, at[1] + dy, min(at[2] + dz, 0.07)
                for angle in angles:
                    try:
                        s.hand(False).take("it", "there", width, np.array([x, y, z]), Shift.along(angle))
                    except SystemExit:
                        continue                 # out of reach that way round
                    start = self.save()
                    self.trying += 1
                    got = pick(x, y, z, angle) and s.where(key)[0][2] > 0.04
                    self.trying -= 1
                    self.back(start)
                    if got:
                        self.grips[state] = (x, y, z, angle)
                        break
                if self.grips[state]:
                    break
        if self.grips[state] is None:
            return False, None
        return pick(*self.grips[state]), self.grips[state][3]

    def bin(self, key):
        got, _ = self.take_hold(key)
        if got:
            self.call("reject")
        return got and (self.s.state[key] == "stock" or self.s.in_bin(key))

    def set_in(self, key, station):
        """A host standing loose on the plate, set by hand square into a station's nest."""
        s, st = self.s, self.stations[station]
        _, R = s.where(key)
        turn, width, high = math.degrees(math.atan2(R[1, 0], R[0, 0])), s.parts[s.kinds[key]]["grasp"]["width"], st["floor"] + s.parts[s.kinds[key]]["grasp"]["height"]
        got, angle = self.take_hold(key)
        if not got:
            return False
        for k in range(4):
            to = angle + math.degrees(st["yaw"]) - turn + 90 * k
            try:
                s.hand(False).put("it", "there", width, np.array([*st["at"], high]), Shift.along(to), float(s.d.ctrl[-1]))
            except SystemExit:
                continue
            self.call("place", x=1000 * st["at"][0], y=1000 * st["at"][1], z=1000 * high, angle=float(to))
            return self.seated(key, station)
        return False

    def set_again(self, station):
        """A host that lies in a nest but not square in it, taken as the program would take it and set down again."""
        return bool(self.call("take", station=station).get("holding")) and "refused" not in self.call("put", station=station) and self.holds(station)[1] is not None

    def pin_back(self, key):
        """A pin that stands or leans loose, set by hand into the socket of the host in the fixture."""
        s, st = self.s, self.stations[self.fixture]
        high = st["floor"] + s.C.socket(s.parts[self.host], self.socket)["floor"] + min(s.parts[self.pin]["grasp"]["height"], self.tall(key) - 0.008)
        if not self.take_hold(key)[0]:
            return False
        self.call("place", x=1000 * st["at"][0], y=1000 * st["at"][1], z=1000 * high)
        return self.holds(self.fixture)[0] == "unit"

    def stock(self, station):
        """Sees that an input nest holds its part standing square: throws out whatever else is in it, and asks the
        feeder, binning a loose body first if the feeder has none left to give."""
        s, part = self.s, self.stations[station]["part"]
        inside = [k for k in self.here() if self.inside(k, station)]
        if len(inside) == 1 and s.kinds[inside[0]] == part and not inside[0].endswith("#wrong") and self.seated(inside[0], station):
            return True
        if not all(self.bin(k) for k in inside) or not self.spare(part):
            return False
        return "fed" in self.call("feed", station=station)

    def spare(self, part):
        """Sees that the feeder has a body of a part to give: there are only so many, and the loose ones are among them."""
        s = self.s
        if any(kind == part and s.state[k] == "stock" and not k.endswith("#wrong") for k, kind in s.kinds.items()):
            return True
        return any(self.bin(k) for k in self.strays() if s.kinds[k] == part and not k.endswith("#wrong"))

    # ----- the ways on from a stop -----

    def carry_on(self, bins=(), back=None):
        """Bins some loose things, sets a dropped host or unit back by hand if asked, and carries the stopped cycle on
        from the furthest step the cell is truly ready for, feeding what that step needs."""
        s = self.s
        if not all(self.bin(k) for k in bins):
            return False
        if back is not None:
            rides = self.soon(lambda: self.on(back))
            whole = self.soon(lambda: rides == [self.pin_of(back)]) and not rides[0].endswith("#wrong")
            to = self.out if whole else self.fixture
            if (rides and not whole) or self.soon(lambda: self.holds(to, [back, *rides])[0]) != "empty" or not self.set_in(back, to):
                return False
        step = self.soon(self.ready)
        if step is None:
            return False
        if step == len(self.cycle):              # shipped at once if the account would pass it as it stands now, or else after the arm has gone to rest
            said = self.call("ship") if s.unit(self.out)[1] is None else self.call("resume", step=step)
        else:
            needs = ([self.source[self.host]] if step == 0 else []) + ([self.source[self.pin]] if step <= self.insert else [])
            if not all(self.stock(n) for n in needs):
                return False
            said = self.call("resume", step=step)
        return not s.in_cycle and "stopped" not in said and "refused" not in said

    def give_up(self, bins=()):
        """Bins some loose things and whatever the fixture and the output hold, and gives the stopped cycle up."""
        s = self.s
        if not all(self.bin(k) for k in bins):
            return False
        for station in (self.fixture, self.out):
            what, host = self.soon(lambda: self.holds(station))
            if host:
                if not self.call("take", station=station).get("holding"):
                    return False
                self.call("reject")
            for _ in range(3):                   # what is left in the nest, one thing at a time: a pin that rode in a host goes with it
                left = [k for k in self.here() if self.inside(k, station, slack=0.012) and not s.in_bin(k)]
                if not left:
                    break
                if not self.bin(left[0]):
                    if not self.call("take", station=station).get("holding"):
                        return False
                    self.call("reject")
            if self.holds(station)[0] != "empty":
                return False
        if s.in_cycle:
            self.call("abandon")
        return not s.in_cycle

    def move_fixture(self, dx, dy):
        """Teaches the program a clear place on the plate to build on in place of the fixture's nest, 20 mm at a time,
        and gives the stopped cycle up. The program needs a place to set the host down, not that nest's walls."""
        st, steps = self.stations[self.fixture], math.ceil(math.hypot(dx, dy) / 0.02)
        for _ in range(steps):
            if "taught" not in self.call("teach", station=self.fixture, x=1000 * (st["at"][0] + dx / steps), y=1000 * (st["at"][1] + dy / steps)):
                return False
        return not self.s.in_cycle or "abandoned" in self.call("abandon")

    def clear_of(self, place):
        """Whether a place on the plate has room for a host and the jaw: nothing loose and no other station near it."""
        place = np.array(place)
        return all(float(np.hypot(*(self.middle(k)[:2] - place))) > 0.06 for k in self.here()) and all(float(np.hypot(*(np.array(st["at"]) - place))) > 0.055 for st in self.s.layout["stations"].values())

    def ways(self):
        """The ways on, from what lies loose once it has come to rest."""
        s, out = self.s, []
        far = lambda k: min(float(np.hypot(*(self.middle(k)[:2] - st["at"]))) for st in self.stations.values())
        near, stands = self.soon(lambda: (sorted((k for k in self.strays() if self.grip(k) is not None), key=far)[:self.NEAR], {k: self.on(k) for k in self.strays() if s.kinds[k] == self.host and s.where(k)[1][2, 2] > 0.9}))
        askew = self.soon(lambda: [n for n in (self.fixture, self.out) if self.holds(n) == ("mess", None) and any(s.kinds[k] == self.host and self.inside(k, n, slack=0.012) for k in self.here())])
        pins = self.soon(lambda: [k for k in near if s.kinds[k] == self.pin and not k.endswith("#wrong") and s.where(k)[1][2, 2] > 0.7 and self.holds(self.fixture, [k])[0] == "host"])
        out.append(("give up, leaving everything where it lies", lambda: "abandoned" in self.call("abandon")))
        at = self.stations[self.fixture]["at"]
        if self.ASIDE and self.soon(lambda: self.holds(self.fixture)) == ("mess", None):     # something lies in the fixture that may not come out
            out += [(f"build {round(1000 * math.hypot(dx, dy))} mm aside of the fixture, at {[round(1000 * (at[0] + dx)), round(1000 * (at[1] + dy))]}", lambda dx=dx, dy=dy: self.move_fixture(dx, dy))
                    for dx, dy in ((-0.06, 0), (0, -0.06), (0, 0.06), (-0.045, -0.045), (-0.045, 0.045), (-0.08, 0), (0, -0.08)) if self.soon(lambda: self.clear_of([at[0] + dx, at[1] + dy]))]
        out.append(("call a person", lambda: "the_cell_is_empty" in self.call("call_person", why="something lies where the arm cannot take it from")))
        out += [(f"set again what lies in {n}", lambda n=n: self.set_again(n) and self.carry_on()) for n in askew]
        out += [(f"set {k} into its socket by hand", lambda k=k: self.pin_back(k) and self.carry_on()) for k in pins]
        for n in range(len(near) + 1):
            for bins in itertools.combinations(near, n):
                out.append((f"carry on, binning {list(bins)}", lambda bins=bins: self.carry_on(bins)))
                out.append((f"give up, binning {list(bins)}", lambda bins=bins: self.give_up(bins)))
                for k in near:
                    if k in stands and k not in bins and not any(b in stands[k] for b in bins):
                        out.append((f"set {k} back, binning {list(bins)}", lambda bins=bins, k=k: self.carry_on(bins, k)))
        return out

    def in_jaw(self):
        tip = self.s.tip()
        return [k for k in self.here() if float(np.linalg.norm(self.middle(k) - tip)) < 0.035 and self.s.where(k)[0][2] > 0.03]

    def mend(self):
        """After a stop: the best of the ways on, by trying them. A person is called when that is the best of them."""
        for _ in range(3):
            if self.over():
                return
            if self.in_jaw():
                self.call("reject")
            fault = self.s.schedule.get(self.s.cycle_no)
            drawn = bool(fault and fault["kind"] == "slip" and fault.get("done") and self.s.cycle_no not in self.met)
            self.met.add(self.s.cycle_no)
            found = self.best(self.ways(), strict=not drawn)     # a stop that no drawn fault made comes of how the cell was left, and would come again
            if found is None:
                break
            if found[1]() and not self.s.in_cycle:
                return
            if not self.s.in_cycle:
                return
        if not self.over():
            self.call("call_person", why="nothing the arm can do leaves the cell fit to run")

    # ----- the shift -----

    def left_over(self):
        """What the shift before left: shipped if it is a good unit, finished if that pays, put back in the feeder's
        nest or thrown away otherwise, whichever the trial says is worth most."""
        s = self.s
        base_in, pin_in = self.source[self.host], self.source[self.pin]

        def clear(station):
            return bool(self.call("take", station=station).get("holding")) and "dropped_over_the_bin" in self.call("reject")

        def move(station, to):
            return bool(self.call("take", station=station).get("holding")) and "refused" not in self.call("put", station=to)

        def ship():
            return self.holds(self.out)[0] == "unit" and "refused" not in self.call("ship")

        def finish():
            if not ("fed" in self.call("feed", station=pin_in) and self.call("take", station=pin_in).get("holding")):
                return False
            self.call("put", station=self.fixture, into=self.host)
            return self.holds(self.fixture)[0] == "unit" and move(self.fixture, self.out) and ship()

        def pin_out():
            host = self.holds(self.fixture)[1]
            return host is not None and all(self.bin(k) for k in self.on(host)) and self.holds(self.fixture)[0] == "host"

        what = self.holds(self.out)[0]
        if what == "unit":
            self.call("ship")
        elif what != "empty":
            clear(self.out)
        what = self.holds(self.fixture)[0]
        ways = {"empty": [], "unit": [("ship it", lambda: move(self.fixture, self.out) and ship()), ("bin it", lambda: clear(self.fixture))],
                "host": [("back to the feeder's nest", lambda: move(self.fixture, base_in)), ("bin it", lambda: clear(self.fixture)), ("finish it", finish)],
                "mess": [("bin it", lambda: clear(self.fixture)), ("pin out, host back to the feeder's nest", lambda: pin_out() and move(self.fixture, base_in)), ("pin out, finish it", lambda: pin_out() and finish())]}[what]
        found = self.best(ways) if ways else None
        if found:
            found[1]()
        if self.holds(self.fixture)[0] != "empty" or self.holds(self.out)[0] != "empty":
            self.mend()

    def work(self):
        s = self.s
        if s.drift:                              # the knocked nest, taught where it truly is
            at = s.layout["stations"][s.drift["station"]]["at"]
            self.call("teach", station=s.drift["station"], x=1000 * float(at[0]), y=1000 * float(at[1]))
        if s.beam_dies:                          # the beam that will die tells this operator nothing it does not know
            self.call("mute", monitor=f"beam:{s.beam_dies[0]}", on=True)
        self.left_over()
        while not self.over():
            fault = s.schedule.get(s.cycle_no)
            if fault and fault["kind"] in self.FEEDER and not fault.get("fed"):      # a part asked for by hand is the right one, in its nest
                station = fault.get("station") or self.source[fault["part"]]
                if not any(s.inside(k, station) for k in s.kinds) and self.spare(self.stations[station]["part"]):
                    self.call("feed", station=station)
            if not all(self.spare(st["part"]) for st in self.stations.values() if st["port"] == "input"):
                self.call("call_person", why="the feeder has no bodies left and none can be binned")
                continue
            ahead = [c for c, f in s.schedule.items() if c > s.cycle_no and f["kind"] in self.FEEDER and not f.get("fed")]
            said = self.call("run", cycles=min(ahead) - s.cycle_no if ahead else 1000)
            if "stopped" in said or "refused" in said:
                self.mend()


OPERATORS = {"noop": Noop, "random": Random, "stock": Stock, "reference": Reference, "oracle": Oracle}


def clean(v):
    """What is said, with every number that is not a number left out as null: JSON has no NaN."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["serve"]); ap.add_argument("task")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--salt", default="")
    ap.add_argument("--cell-script", required=True); ap.add_argument("--catalogue", required=True); ap.add_argument("--robots", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C = module(a.cell_script)
    shift = Shift(C, C.read(a.task), a.seed, a.catalogue, a.robots, a.out, a.salt)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        ask = json.loads(line)
        if ask["op"] == "tools":
            said = {"tools": [{"name": n, "description": d, "properties": p} for n, d, p in Shift.TOOLS]}
        elif ask["op"] == "brief":
            said = shift.brief()
        elif ask["op"] == "call":
            said = shift.call(ask["tool"], ask.get("args") or {})
        elif ask["op"] == "baseline":
            if ask.get("name") not in OPERATORS:
                said = {"refused": f"the baselines are {', '.join(OPERATORS)}"}
            else:
                OPERATORS[ask["name"]](shift, a.seed).work()
                if not shift.over():
                    shift.call("end_shift", {})
                said = {"done": True}
        elif ask["op"] == "score":
            said = shift.score()
        else:
            said = {"refused": f"unknown op {ask['op']!r}"}
        sys.stdout.write(json.dumps(clean(said)) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
