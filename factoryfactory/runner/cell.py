"""A modular assembly cell in MuJoCo: one arm on a plate, parts arriving in fixed nests, the finished unit leaving from one.

  python cell.py build CELL.json --parts DIR --robots DIR --out DIR      scene.xml, layout.json and cell.png in DIR (and kit.json, with a kit)
  python cell.py run   CELL.json --parts DIR --robots DIR --out DIR [--cycles 100] [--seed 0] [--film 1]
                                                                         the same, then run.json and, with --film, cycle.webp;
                                                                         with a kit, what each camera and the range finder saw

A cell is a JSON file: the plate, the arm, and its stations, each a nest that holds one catalogue part at a known place.
Places are in metres from the arm's base, x ahead of it. A station with "port": "input" is a nest a feeder fills, one with
"port": "output" is a nest the line empties, and one with neither is a fixture the arm works in. `cycle` lists what the
arm does to make one unit: {"move": part, "from": station, "to": station} carries a part between nests, and
{"insert": part, "from": station, "into": part, "at": station} sets one part into the socket of another. A part is a
catalogue file: a shape, a mass, a friction, and where a jaw takes hold of it. The shape is primitives (a block, a block
with a socket, a round pin) or a mesh: the file a part is printed from, with the convex pieces `part.py` cut it into.

Nothing is taught by hand. The arm's motions are worked out from the layout: for each pick and place, the joint angles
that put the fingertip there with the fingers pointing down, joined by smooth moves under the real controller's speed cap.
Moving a nest in the file moves the motions with it, and build says so if the arm cannot reach, a station is off the
plate or two stations overlap.

A cell may name a kit: what stands around the plate to see it. A kit is a catalogue file too: a frame of 20 mm extrusion
over the plate, a camera under its cross-member looking down, perhaps a second on a post and the one on the wrist, a
range finder of 8 by 8 zones on the hand, a light beam across each port's nest, and the bill for all of it. The build
stands the frame and the cameras in the scene, puts the range finder's 64 rays and the beams in it as sensors, works out
the angle the overhead lens must take in to see the whole plate, and writes kit.json: what was placed where, what a
policy would be given to look at, and what it costs. A range-finder zone here is one ray down the middle of the zone,
without noise; the real sensor gathers light over the whole zone.

A run feeds the inputs (each part set in its nest, off by up to `feed_jitter_mm` within the nest's clearance), plays the
cycle in physics, and judges the unit from where the parts end: the last move's part seated in its nest, and every
inserted part down in its socket and upright. It reports units, faults and seconds a cycle. Every number comes from the
simulator: a part marked "measured": false has not been weighed or measured, and nothing here has been compared with a
real arm.
"""
import argparse, json, math, os, sys

import mujoco
import numpy as np

# What is particular to a make of arm: its fingertip point, its jaw, a folded pose to rest in, and the speed the
# real arm's controller is capped at (1000 counts a second of 4096 to the turn).
ROBOTS = {"so101": {"file": "so101.xml", "tip": "gripperframe", "jaw_joint": "gripper", "fixed_pad": "fixed_jaw_box4", "moving_pad": "moving_jaw_box2",
                    "home": [0.0, -1.22, 0.87, 1.21, 0.0], "speed": 1.53, "jaw_torque_share": 0.5}}
CLEAR = 0.075          # how high the fingertip travels between stations, metres above the plate: about as high as this arm holds its fingers straight down
STAND_OFF = 0.004      # the fixed finger comes down this far from the part's side, then closes the gap
ROBOTS["so101"].update({"hand": "gripper", "wrist_camera": "wrist_cam",
                        # The range finder sits beside the palm, on the side away from the camera, looking the way the fingers point.
                        # In the hand's frame the fingers run along -z, the jaws close along x, and the camera is on +y.
                        "range_at": [-0.0025, -0.030, -0.036]})
ZONES, ZONE_SPAN = 8, math.radians(45.0)     # the range finder's zones each way, and the angle they span together
LOOK = {"overhead": (320, 200), "side": (320, 200), "wrist": (320, 240)}   # the size of picture a policy is given from each camera
BIG = {"overhead": (960, 600), "side": (960, 600), "wrist": (640, 480)}    # and the size kept to look at
CAMERA = {"wrist": "wrist_cam"}              # a camera's name in the scene, where it is not the kit's name for it
COLOURS = {"frame": [0.24, 0.25, 0.28, 1], "sheet": [0.80, 0.69, 0.50, 1], "sensor": [0.75, 0.12, 0.14, 1], "plate": [0.86, 0.87, 0.89, 1], "nest": [0.17, 0.19, 0.22, 1], "input": [0.16, 0.47, 0.84, 1], "output": [0.10, 0.62, 0.44, 1], "table": [0.36, 0.38, 0.42, 1]}


def read(path):
    with open(path) as f:
        return json.load(f)


# ----- parts -----


def boxes(part):
    """A part's shape as primitives in its own frame, origin at the middle of its underside: (type, size, pos) each."""
    s = part["shape"]
    if s["type"] == "block":
        x, y, z = s["size"]
        return [("box", [x / 2, y / 2, z / 2], [0, 0, z / 2])]
    if s["type"] == "socket_block":            # a block with a square socket in its top
        (x, y, z), h, f = s["size"], s["socket"], s["floor"]
        wall_y, wall_x = (y - h) / 4, (x - h) / 4
        return [("box", [x / 2, y / 2, f / 2], [0, 0, f / 2]),
                ("box", [x / 2, wall_y, (z - f) / 2], [0, (y + h) / 4, (z + f) / 2]), ("box", [x / 2, wall_y, (z - f) / 2], [0, -(y + h) / 4, (z + f) / 2]),
                ("box", [wall_x, h / 2, (z - f) / 2], [(x + h) / 4, 0, (z + f) / 2]), ("box", [wall_x, h / 2, (z - f) / 2], [-(x + h) / 4, 0, (z + f) / 2])]
    if s["type"] == "peg":                     # a round pin with a rounded lower end
        r, n = s["radius"], s["length"]
        return [("cylinder", [r, (n - r) / 2, 0], [0, 0, r + (n - r) / 2]), ("sphere", [r, 0, 0], [0, 0, r])]
    if s["type"] == "turned":                  # rings stacked on one axis, as a lathe leaves them
        return bars(s["rings"])
    raise SystemExit(f"part {part['name']}: unknown shape {s['type']!r}")


def bars(rings, n=12):
    """Turned rings (millimetres: z from and to, outer and inner radius, each one number or one at each end) as
    primitives with a turn each: a solid ring is a cylinder, with tilted bars round it where it tapers; a hollow one is n
    flat bars round the axis. A bar's inner face touches the true bore and its outer corners lie on the true outside,
    so a hole is never smaller than drawn and the part never wider; a tapered face is a tilted bar, true on the side that tapers more."""
    two = lambda v: (v[0] / 1000, v[1] / 1000) if isinstance(v, (list, tuple)) else (v / 1000, v / 1000)
    out, c, s = [], math.cos(math.pi / n), math.sin(math.pi / n)
    for r in rings:
        (z0, z1), (o0, o1), (i0, i1) = two(r["z"]), two(r["outer"]), two(r.get("inner", 0))
        if max(i0, i1) <= 0:                                      # solid: a cylinder, and round a taper's core the bars that make its slope
            out.append(("cylinder", [min(o0, o1), (z1 - z0) / 2, 0], [0, 0, (z0 + z1) / 2], [1, 0, 0, 0]))
            if o0 == o1:
                continue
            i0 = i1 = 0.45 * min(o0, o1)
        inner = abs(i1 - i0) >= abs(o1 - o0)                      # which face is kept true
        f0, f1 = (i0, i1) if inner else (o0 * c, o1 * c)
        tilt, side = math.atan2(f1 - f0, z1 - z0), 1 if inner else -1
        thick, long = min(o0 * c - i0, o1 * c - i1) * math.cos(tilt), math.hypot(f1 - f0, z1 - z0)
        rad, z = (f0 + f1) / 2 + side * thick / 2 * math.cos(tilt), (z0 + z1) / 2 - side * thick / 2 * math.sin(tilt)
        for k in range(n):
            a = 2 * math.pi * k / n
            quat = [math.cos(a / 2) * math.cos(tilt / 2), -math.sin(a / 2) * math.sin(tilt / 2), math.cos(a / 2) * math.sin(tilt / 2), math.sin(a / 2) * math.cos(tilt / 2)]
            out.append(("box", [thick / 2, max(o0, o1) * s, long / 2], [rad * math.cos(a), rad * math.sin(a), z], quat))
    return out


def socket(part, name=None):
    """A part's socket, if it has one: its width and the height of its floor above the underside. A part with more
    than one seat names them under "sockets", and a step of the cycle says which."""
    if name:
        return part.get("sockets", {}).get(name)
    if part["shape"]["type"] == "socket_block":
        return {"width": part["shape"]["socket"], "floor": part["shape"]["floor"]}
    return part.get("socket")


def stands(part):
    """Whether the part stands in a holder (a pin) and not between a nest's walls."""
    return part["shape"]["type"] == "peg" or bool(part.get("holder"))


def turned(part):
    """Whether the part is round where it is held, so a jaw may close on it from any side."""
    return part["shape"]["type"] == "peg" or bool(part.get("round"))


def volume(kind, size):
    return {"box": 8 * size[0] * size[1] * size[2], "cylinder": math.pi * size[0] ** 2 * 2 * size[1], "sphere": 4 / 3 * math.pi * size[0] ** 3}[kind]


def check(cell, parts, kit=None):
    """Why this cell cannot be built, or None: each station holds a catalogue part on the plate clear of the others, and each step of the cycle names stations that hold its part."""
    if cell.get("arm", {}).get("robot") not in ROBOTS:
        return f"the arm must be one of {sorted(ROBOTS)}"
    if cell.get("kit") and not kit:
        return f"the kit {cell['kit']!r} is not in the catalogue"
    stations, (x0, x1), (y0, y1) = cell.get("stations") or {}, cell["plate"]["x"], cell["plate"]["y"]
    if not stations or not cell.get("cycle"):
        return "a cell needs stations and a cycle"
    reach = {}
    for name, st in stations.items():
        if st.get("part") not in parts:
            return f"station {name} holds {st.get('part')!r}, which is not in the catalogue"
        px, py, _ = footprint(parts[st["part"]])
        reach[name] = math.hypot(px, py) / 2 + 0.012
        if not (x0 + reach[name] <= st["at"][0] <= x1 - reach[name] and y0 + reach[name] <= st["at"][1] <= y1 - reach[name]):
            return f"station {name} is not wholly on the plate"
        if st.get("port") not in (None, "input", "output"):
            return f"station {name}: a port is input or output"
    names = list(stations)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if math.dist(stations[a]["at"], stations[b]["at"]) < reach[a] + reach[b]:
                return f"stations {a} and {b} overlap"
    stacked = {}                                 # what has been set into the part a station holds, so that a later part may be set into one of those
    for step in cell["cycle"]:
        part = step.get("move") or step.get("insert")
        places = [step.get("from"), step.get("to") if "move" in step else step.get("at")]
        if part is None or any(p not in stations for p in places):
            return f"a step of the cycle names a station the cell does not have: {step}"
        hosts = [stations[places[1]]["part"]] + stacked.get(places[1], [])
        if stations[places[0]]["part"] != part or (part if "move" in step else step.get("into")) not in (hosts[:1] if "move" in step else hosts):
            return f"a step of the cycle takes a part from or to a station made for another: {step}"
        if "insert" in step:
            if step["into"] not in parts or not socket(parts[step["into"]], step.get("socket")):
                return f"{step['into']} has no socket {step.get('socket') or ''} to insert into".replace("  ", " ")
            stacked.setdefault(places[1], []).append(part)
    return None


def footprint(part):
    """How wide the part is along x and y where it sits in a nest, and how tall it stands."""
    s = part["shape"]
    if s["type"] == "peg":
        return 2 * s["radius"], 2 * s["radius"], s["length"]
    if s["type"] in ("mesh", "turned") and len(s.get("size", [])) != 3:
        raise SystemExit(f"part {part['name']}: a mesh says its size")
    return tuple(s["size"])


# ----- the scene -----


def add_part(spec, world, layout, key, part, parts_dir, pos):
    """A free body for a part, under a key of its own in the layout, so that a scene may hold more than one of a part."""
    body = world.add_body(name=f"part_{key}", pos=pos)
    body.add_freejoint(name=f"free_{key}")
    layout["parts"][key] = {"joint": f"free_{key}", "body": f"part_{key}"}
    if part["shape"]["type"] == "mesh":        # the printed shape to look at, and its convex pieces to collide with
        files = [part["shape"]["visual"]] + part["shape"]["pieces"]
        for k, file in enumerate(files):
            if not any(m.name == f"{part['name']}_{k}" for m in spec.meshes):
                spec.add_mesh(name=f"{part['name']}_{k}", file=os.path.abspath(os.path.join(parts_dir, file)))
            if k == 0:
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{part['name']}_{k}", rgba=part.get("rgba", [0.2, 0.55, 0.85, 1]), contype=0, conaffinity=0, mass=0, group=1)
            else:
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{part['name']}_{k}", density=part["mass_kg"] / part["shape"]["pieces_volume_m3"], friction=[part["friction"], 0.005, 0.0001], condim=4, group=3)
        return
    shapes = boxes(part)
    total, seen = sum(volume(k, s) for k, s, *_ in shapes), part["shape"].get("visual")
    if seen:                                 # a turned part is looked at as it was drawn and collided with as its bars
        if not any(m.name == f"{part['name']}_seen" for m in spec.meshes):
            spec.add_mesh(name=f"{part['name']}_seen", file=os.path.abspath(os.path.join(parts_dir, seen)))
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{part['name']}_seen", rgba=part.get("rgba", [0.7, 0.72, 0.75, 1]), contype=0, conaffinity=0, mass=0, group=1)
    for kind, size, pos, *quat in shapes:
        body.add_geom(type=getattr(mujoco.mjtGeom, "mjGEOM_" + kind.upper()), size=size, pos=pos, quat=quat[0] if quat else [1, 0, 0, 0], mass=part["mass_kg"] * volume(kind, size) / total,
                      friction=[part["friction"], 0.005, 0.0001], rgba=part.get("rgba", [0.9, 0.6, 0.15, 1]), condim=4, group=3 if seen else 0)


def build(cell, parts, robots, parts_dir=".", kit=None, more=None):
    """The cell as a MuJoCo spec, its layout (where each station holds its part and each part's free joint) and, with a kit, what of the kit was placed.
    `more`, if given, is called with the spec, the world and the layout before the scene is compiled, to add to it."""
    robot = ROBOTS[cell["arm"]["robot"]]
    spec = mujoco.MjSpec.from_file(os.path.join(robots, cell["arm"]["robot"], robot["file"]))
    spec.option.timestep = 0.002
    spec.option.impratio = 10          # stiffer friction than normal force, so a pinched part does not creep between the pads
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.meshdir = os.path.join(os.path.abspath(robots), cell["arm"]["robot"], spec.meshdir or "")
    for g in spec.geoms:                 # the finger pads decide how their contacts behave; as shipped a light part sinks millimetres into them
        if g.priority > 0:
            g.solref, g.solimp = [0.004, 1], [0.97, 0.995, 0.0005, 0.5, 2]
    world = spec.worldbody
    (x0, x1), (y0, y1), thick = cell["plate"]["x"], cell["plate"]["y"], cell["plate"].get("thickness", 0.012)
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.01], pos=[0, 0, -thick], rgba=COLOURS["table"])
    plate = world.add_geom(name="plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, (y1 - y0) / 2, thick / 2], pos=[(x0 + x1) / 2, (y0 + y1) / 2, -thick / 2], rgba=COLOURS["plate"])
    base = (kit or {}).get("base", {})
    if base.get("kind") == "sheet":
        plate.rgba = COLOURS["sheet"]
    elif base.get("kind") == "breadboard":       # black plate with a mark at every tapped hole
        spec.add_texture(name="holes", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, mark=mujoco.mjtMark.mjMARK_CROSS, rgb1=[0.11, 0.115, 0.125], markrgb=[0.55, 0.56, 0.58], width=96, height=96)
        holes = spec.add_material(name="holes", texrepeat=[1 / base.get("grid", 0.025)] * 2, texuniform=True, specular=0.1, shininess=0.1)
        holes.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "holes"
        plate.material, plate.rgba = "holes", [1, 1, 1, 1]
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse, spec.visual.headlight.specular = [0.38] * 3, [0.30] * 3, [0.0] * 3
    world.add_light(pos=[0.3, -0.5, 1.2], dir=[0, 0.35, -1], diffuse=[0.45, 0.45, 0.45], specular=[0.1, 0.1, 0.1])
    layout = {"plate": {"x": [x0, x1], "y": [y0, y1]}, "stations": {}, "parts": {}}
    nests = {}
    for name, st in cell["stations"].items():
        part = parts[st["part"]]
        px, py, _ = footprint(part)
        gap, wall, high = st.get("clearance", 0.0015), 0.004, st.get("wall", 0.006)
        yaw = math.radians(st.get("yaw_deg", 0.0))
        body = world.add_body(name=f"station_{name}", pos=[*st["at"], 0], quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        floor = 0.0
        if stands(part):                         # a pin stands in a holder: a block with a socket of its own
            floor, depth, side = 0.003, st.get("depth", 0.018), 0.030
            h = px + 2 * gap
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[side / 2, side / 2, floor / 2], pos=[0, 0, floor / 2], rgba=COLOURS["nest"])
            for sx, sy, wx, wy in ((0, 1, side / 2, (side - h) / 4), (0, -1, side / 2, (side - h) / 4), (1, 0, (side - h) / 4, h / 2), (-1, 0, (side - h) / 4, h / 2)):
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[wx, wy, depth / 2], pos=[sx * (side + h) / 4, sy * (side + h) / 4, floor + depth / 2], rgba=COLOURS["nest"])
        else:                                    # four low walls around the part's footprint
            ix, iy = px / 2 + gap, py / 2 + gap
            for sx, sy, wx, wy in ((0, 1, ix + wall, wall / 2), (0, -1, ix + wall, wall / 2), (1, 0, wall / 2, iy), (-1, 0, wall / 2, iy)):
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[wx, wy, high / 2], pos=[sx * (ix + wall / 2), sy * (iy + wall / 2), high / 2], rgba=COLOURS["nest"])
        if st.get("port") in ("input", "output"):  # a coloured strip from the nest to the plate's edge marks a port
            edge = y1 if st["at"][1] > (y0 + y1) / 2 else y0
            near = st["at"][1] + math.copysign(py / 2 + gap + wall + 0.004, edge - st["at"][1])
            world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, abs(edge - near) / 2, 0.0004], pos=[st["at"][0], (edge + near) / 2, 0.0004], rgba=COLOURS[st["port"]], contype=0, conaffinity=0)
        outer = [side / 2, side / 2] if stands(part) else [px / 2 + gap + wall, py / 2 + gap + wall]
        nests[name] = (body, floor + depth / 2 if stands(part) else high / 2)       # the nest, and the height a beam crosses it at
        layout["stations"][name] = {"at": [float(st["at"][0]), float(st["at"][1])], "yaw": yaw, "floor": floor, "part": st["part"], "port": st.get("port"), "clearance": gap, "half": [round(v, 5) for v in outer]}
    for name in sorted({st["part"] for st in cell["stations"].values()}):
        add_part(spec, world, layout, name, parts[name], parts_dir, [x1 + 0.1, 0, 0.0])
    if more:                                     # whatever else stands in this scene: more bodies of a part, a bin
        more(spec, world, layout)
    # The camera looks at the middle of the stations from the side the arm faces, a little above the plate.
    mid = np.mean([st["at"] for st in cell["stations"].values()], axis=0)
    world.add_body(name="look", pos=[mid[0] - 0.04, mid[1], 0.07])
    seat = [0.52, -0.16, 0.42] if (kit or {}).get("frame") else [0.44, -0.34, 0.40]      # under a frame, from between two posts
    world.add_camera(name="overview", pos=[mid[0] + seat[0], mid[1] + seat[1], seat[2]], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="look", fovy=40)
    world.add_camera(name="above", pos=[(x0 + x1) / 2, (y0 + y1) / 2, 0.95], quat=[0.7071068, 0, 0, -0.7071068], fovy=36)
    placed = fit(spec, cell, kit, robot, layout, nests, mid) if kit else None
    model = spec.compile()
    jaw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, robot["jaw_joint"])
    model.actuator_forcerange[jaw] *= robot["jaw_torque_share"]      # the real arm's jaw is run at half its torque
    return spec, model, layout, placed


# ----- the kit: what stands around the plate to see it -----


def turn(a, b):
    """The quaternion that turns direction a onto direction b."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    q = np.r_[1.0 + a @ b, np.cross(a, b)]
    return (q / np.linalg.norm(q)).tolist()


def ray(spec, name, reach):
    """A sensor that gives how far it is along a site's z axis to the first thing not on the site's own body, or -1."""
    s = spec.add_sensor(name=name, type=mujoco.mjtSensor.mjSENS_RANGEFINDER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=name, cutoff=reach)
    s.intprm[0] = 1 << int(mujoco.mjtRayDataField.mjRAYDATA_DIST)


def fit(spec, cell, kit, robot, layout, nests, mid):
    """Stands the kit in the scene and says what was placed: the frame's bars, each camera, the range finder's zones and the beams."""
    world, box = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX
    (x0, x1), (y0, y1) = cell["plate"]["x"], cell["plate"]["y"]
    placed = {"cuts": [], "cameras": {}, "range_finder": None, "beams": {}}
    frame, top = kit.get("frame"), 0.0
    if frame:
        w, top = frame.get("profile", 0.02), frame["height"]
        bars = [(f"post_{i}", [w / 2, w / 2, top / 2], [px, py, top / 2]) for i, (px, py) in enumerate(((x0 + w / 2, y0 + w / 2), (x0 + w / 2, y1 - w / 2), (x1 - w / 2, y0 + w / 2), (x1 - w / 2, y1 - w / 2)))]
        bars += [(f"rail_x{i}", [(x1 - x0) / 2 - w, w / 2, w / 2], [(x0 + x1) / 2, py, top - w / 2]) for i, py in enumerate((y0 + w / 2, y1 - w / 2))]
        bars += [(f"rail_y{i}", [w / 2, (y1 - y0) / 2 - w, w / 2], [px, (y0 + y1) / 2, top - w / 2]) for i, px in enumerate((x0 + w / 2, x1 - w / 2))]
        bars += [("cross", [w / 2, (y1 - y0) / 2 - w, w / 2], [float(mid[0]), (y0 + y1) / 2, top - w / 2])]      # the camera hangs from this one, over the stations
        for name, size, pos in bars:
            world.add_geom(name=name, type=box, size=size, pos=pos, rgba=COLOURS["frame"])
            placed["cuts"].append(round(2000 * max(size)))
    cams = kit.get("cameras", {})
    if "overhead" in cams:
        c = cams["overhead"]
        wide, tall = c["resolution"]
        at = [float(mid[0]), (y0 + y1) / 2, (top - frame.get("profile", 0.02) if frame else c["height"]) - c.get("drop", 0.03)]
        # Looking straight down with the picture's long side along x. The lens must take in the plate's width across the
        # picture and its length along it; the angle given is the picture's short side, as lenses and MuJoCo both say it.
        need_y = 2 * math.atan((y1 - y0) / 2 / at[2])
        need_x = 2 * math.atan(max(at[0] - x0, x1 - at[0]) / at[2] * tall / wide)
        need = math.degrees(max(need_y, need_x))
        fovy = c.get("fovy_deg") or need + 1.0
        world.add_camera(name="overhead", pos=at, fovy=fovy, resolution=[wide, tall])
        placed["cameras"]["overhead"] = {"at": [round(v, 4) for v in at], "looks": "straight down", "resolution": [wide, tall], "fovy_deg": round(fovy, 1),
                                         "fovx_deg": round(math.degrees(2 * math.atan(math.tan(math.radians(fovy) / 2) * wide / tall)), 1),
                                         "whole_plate_needs_fovy_deg": round(need, 1), "lens": "the angle is set by the build so the whole plate is in the picture" if not c.get("fovy_deg") else "as the kit gives it"}
    if "side" in cams:
        c = cams["side"]
        wide, tall = c["resolution"]
        w = (frame or {}).get("profile", 0.02)
        at = [x1 - w - 0.025, y0 + w + 0.025, c["height"]]            # on the post at the corner ahead of the arm on the output's side
        world.add_camera(name="side", pos=at, mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="look", fovy=c["fovy_deg"], resolution=[wide, tall])
        placed["cameras"]["side"] = {"at": [round(v, 4) for v in at], "looks": "at the middle of the stations", "resolution": [wide, tall], "fovy_deg": c["fovy_deg"], "lens": "as the kit gives it"}
    if kit.get("wrist_camera"):
        cam = next(c for c in spec.cameras if c.name == robot["wrist_camera"])
        placed["cameras"]["wrist"] = {"at": "on the hand, as the arm's description has it", "looks": "past the fingers", "resolution": [640, 480], "fovy_deg": float(cam.fovy), "lens": "as the arm's description gives it"}
    finder = kit.get("range_finder")
    if finder:
        hand, at = spec.body(robot["hand"]), robot["range_at"]
        hand.add_geom(type=box, size=[0.0127, 0.0008, 0.00635], pos=[at[0], at[1] - 0.001, at[2] + 0.007], rgba=COLOURS["sensor"], contype=0, conaffinity=0, mass=0)   # the board, to look at
        hand.add_geom(type=box, size=[0.006, 0.008, 0.0015], pos=[at[0], at[1] / 2 - 0.007, at[2] + 0.012], rgba=COLOURS["frame"], contype=0, conaffinity=0, mass=0)   # and its bracket
        angle = lambda k: (k - (ZONES - 1) / 2) * ZONE_SPAN / ZONES
        for r in range(ZONES):
            for c in range(ZONES):
                name = f"range_{r}_{c}"
                hand.add_site(name=name, pos=at, quat=turn([0, 0, 1], [math.tan(angle(c)), math.tan(angle(r)), -1.0]), size=[0.0004] * 3, group=4)
                ray(spec, name, finder.get("reach", 4.0))
        placed["range_finder"] = {"model": finder.get("model"), "zones": [ZONES, ZONES], "span_deg": round(math.degrees(ZONE_SPAN), 1), "reach_m": finder.get("reach", 4.0), "on": robot["hand"], "at_in_hand": at,
                                  "looks": "the way the fingers point", "error": finder.get("error"),
                                  "modelled_as": "one ray down the middle of each zone" + (", each reading off by a draw of its own from the datasheet's error" if finder.get("error") else ", no error")}
    if kit.get("beams") == "ports":
        for name, st in layout["stations"].items():
            if not st["port"]:
                continue
            body, z = nests[name]
            half = st["half"][0] + 0.003             # across x: a port's parts come and go along y
            body.add_site(name=f"beam_{name}", pos=[-half, 0, z], quat=turn([0, 0, 1], [1, 0, 0]), size=[0.0004] * 3, group=4)
            for side in (-1, 1):                 # the lamp and the eye, outside the nest's walls and no taller than them
                body.add_geom(type=box, size=[0.0015, 0.002, 0.002], pos=[side * (half + 0.0015), 0, z], rgba=COLOURS["sensor"], contype=0, conaffinity=0, mass=0)
            ray(spec, f"beam_{name}", 1.0)
            placed["beams"][name] = {"across": "x", "height": round(z, 4), "gap": round(2 * half, 4), "port": st["port"]}
    return placed


def bill(kit, placed, layout):
    """The kit's bill with its quantities worked out, what it comes to, and whether the frame's cuts come out of the bars bought."""
    ports = sum(1 for st in layout["stations"].values() if st["port"])
    lines, total, unpriced = [], 0.0, 0
    for line in kit.get("bill", []):
        qty = ports if line.get("per") == "port" else line.get("qty", 1)
        out = {**{k: v for k, v in line.items() if k != "per"}, "qty": qty}
        if line.get("unit_usd") is None:
            unpriced += 1
        else:
            out["usd"] = round(qty * line["unit_usd"], 2)
            total += out["usd"]
        lines.append(out)
    said = {"lines": lines, "usd": round(total, 2), "unpriced": unpriced}
    stock = kit.get("frame", {}).get("stock")
    if stock and placed["cuts"]:
        bars = []                                # first fit, longest cut first
        for cut in sorted(placed["cuts"], reverse=True):
            for b in bars:
                if sum(b) + cut <= stock["length_mm"]:
                    b.append(cut)
                    break
            else:
                bars.append([cut])
        said["frame"] = {"cuts_mm": sorted(placed["cuts"], reverse=True), "bars_needed": len(bars), "bars_bought": stock["count"], "bar_mm": stock["length_mm"]}
    return said


class Senses:
    """What the kit's sensors read in a scene: the range finder's zones, the beams, and the pictures."""

    def __init__(self, model, placed, seed=0):
        self.m, self.placed = model, placed
        self.rng, self.error = np.random.default_rng([seed, 7]), (placed["range_finder"] or {}).get("error")
        self.plain = mujoco.MjvOption()          # a camera does not see the simulator's drawing of the rays
        self.plain.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        where = lambda name: int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)])
        self.zone = np.array([[where(f"range_{r}_{c}") for c in range(ZONES)] for r in range(ZONES)]) if placed["range_finder"] else None
        self.site = np.array([[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"range_{r}_{c}") for c in range(ZONES)] for r in range(ZONES)]) if placed["range_finder"] else None
        self.beam = {name: (where(f"beam_{name}"), b["gap"]) for name, b in placed["beams"].items()}
        self.renderers = {}

    def ranges(self, d, exact=False):
        """Metres along each zone's ray to the first thing it meets, -1 where it meets nothing. Unless exact is asked
        for, each reading is off by a draw from the datasheet's error: so many millimetres near, a share of the range far."""
        r = d.sensordata[self.zone].copy()
        if self.error and not exact:
            e = self.error
            sigma = np.where(r <= e["near_to_m"], e["near_mm"] / 1000, e["far_share"] * r) / e["sigmas"]
            r = np.where(r >= 0, np.maximum(r + self.rng.normal(0, 1, r.shape) * sigma, 0.0), r)
        return r

    def hits(self, d):
        """Where each zone's ray truly ends, in the world, and whether it met anything."""
        r = self.ranges(d, exact=True)
        return d.site_xpos[self.site] + r[..., None] * d.site_xmat[self.site].reshape(ZONES, ZONES, 3, 3)[..., 2], r >= 0

    def broken(self, d):
        """Each beam, and whether something stands in it."""
        return {name: bool(0 <= d.sensordata[adr] < gap - 1e-4) for name, (adr, gap) in self.beam.items()}

    def look(self, d, camera, size, shadows=True):
        """The picture a camera takes, at a size."""
        if size not in self.renderers:
            self.renderers[size] = mujoco.Renderer(self.m, size[1], size[0])
        r = self.renderers[size]
        r.update_scene(d, camera=camera, scene_option=self.plain)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(shadows)
        return r.render().copy()

    def close(self):
        for r in self.renderers.values():
            r.close()


# ----- the arm -----


class Arm:
    """The arm's geometry in a scene: where the fingertip is, joint angles for a place, and how wide the jaw stands."""

    def __init__(self, model, robot):
        self.m, self.d, self.robot = model, mujoco.MjData(model), robot
        m = model
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, robot["tip"])
        self.n = m.nu
        self.joint = [int(m.actuator_trnid[i, 0]) for i in range(self.n)]
        self.q = [int(m.jnt_qposadr[j]) for j in self.joint]
        self.v = [int(m.jnt_dofadr[j]) for j in self.joint]
        self.lo, self.hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        self.home = np.array(robot["home"], float)
        fixed, moving = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, robot[k]) for k in ("fixed_pad", "moving_pad"))
        # The jaw's opening against its joint angle, measured between the two pads along the direction the jaws close in.
        angles, gaps = np.linspace(self.lo[-1], self.hi[-1], 60), []
        for a in angles:
            self.d.qpos[:] = 0
            self.d.qpos[self.q[-1]] = a
            mujoco.mj_kinematics(m, self.d)
            z = self.d.site_xmat[self.site].reshape(3, 3)[:, 2]
            gaps.append(float((self.d.geom_xpos[moving] - self.d.geom_xpos[fixed]) @ z) - 0.002)
        self.jaw_angles, self.jaw_gaps = angles, np.array(gaps)
        self.d.qpos[:] = 0
        mujoco.mj_kinematics(m, self.d)
        z = self.d.site_xmat[self.site].reshape(3, 3)[:, 2]
        self.pad = float((self.d.site_xpos[self.site] - self.d.geom_xpos[fixed]) @ z) - 0.001   # from the fixed finger's face to the fingertip point

    def jaw_for(self, gap):
        return float(np.interp(gap, self.jaw_gaps, self.jaw_angles))

    def tip(self, q5):
        self.d.qpos[self.q[:-1]] = q5
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def reach(self, pos, jaws=None, start=None, either=True):
        """Angles for the five arm joints that put the fingertip at pos with the fingers pointing down and, if asked,
        the jaws closing along `jaws` (a direction on the plate; either sense is taken unless `either` is False, when
        it is the way from the fixed finger to the moving one). Gives the angles and the miss in metres."""
        pos, down = np.asarray(pos, float), np.array([0.0, 0.0, -1.0])
        dofs, best = self.v[:-1], None
        seeds = [start] if start is not None else []
        seeds += [np.r_[-math.atan2(pos[1], pos[0]), s] for s in ([-0.3, 0.6, 1.2, 0.0], [0.3, 0.3, 1.0, 0.0], [-1.0, 1.2, 1.3, 0.0], [0.6, -0.2, 1.1, 0.0])]
        wants = [None] if jaws is None else [np.asarray(jaws, float), -np.asarray(jaws, float)][:2 if either else 1]
        for want in wants:
            for seed in seeds:
                q = np.array(seed, float)
                for _ in range(300):
                    self.d.qpos[self.q[:-1]] = q
                    mujoco.mj_kinematics(self.m, self.d)
                    mujoco.mj_comPos(self.m, self.d)
                    p, R = self.d.site_xpos[self.site], self.d.site_xmat[self.site].reshape(3, 3)
                    turn = np.cross(R[:, 0], down) + (np.cross(R[:, 2], want) if want is not None else 0)
                    e = np.r_[pos - p, 0.08 * turn]
                    if np.linalg.norm(e) < 1e-6:
                        break
                    jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
                    mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
                    J = np.vstack([jp[:, dofs], 0.08 * jr[:, dofs]])
                    step = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), e)
                    q = np.clip(q + np.clip(step, -0.15, 0.15), self.lo[:-1], self.hi[:-1])
                p, R = self.tip(q)
                miss = float(np.linalg.norm(pos - p)) + 0.02 * float(np.linalg.norm(np.cross(R[:, 0], down))) + (0.02 * float(np.linalg.norm(np.cross(R[:, 2], want))) if want is not None else 0)
                cost = miss + 1e-4 * abs(q[4]) + (1e-4 * float(np.linalg.norm(q - start)) if start is not None else 0)
                if best is None or cost < best[0]:
                    best = (cost, q, miss)
                if miss < 1e-4:
                    break
        return best[1], best[2]


# ----- the cycle, worked out from the layout -----


class Hand:
    """Works out the moves that take a thing from one place and put it at another: each move is what it is for, its
    kind (over, down, touch, close, lift, carry, set, open, off, up or rest), the five joint angles, the jaw's angle and
    a share of the speed cap. Raises if a place is out of reach."""

    def __init__(self, arm, q=None, either=True):
        self.arm, self.q, self.moves, self.at_step, self.either = arm, arm.home.copy() if q is None else np.asarray(q, float), [], 0, either

    def to(self, why, kind, pos, jaws, jaw, speed):
        target = np.asarray(pos, float)
        angles, miss = self.arm.reach(target, jaws, start=self.q, either=self.either)
        if miss > 0.002:
            raise SystemExit(f"the arm cannot reach {why}: {miss * 1000:.1f} mm short at {np.round(target, 3).tolist()}")
        self.q = angles
        self.moves.append({"why": why, "kind": kind, "step": self.at_step, "q": [round(float(a), 5) for a in angles], "jaw": round(float(jaw), 5), "speed": speed})

    def hold(self, why, kind, jaw, wait):
        self.moves.append({"why": why, "kind": kind, "step": self.at_step, "q": self.moves[-1]["q"], "jaw": round(float(jaw), 5), "speed": 1.0, "wait": wait})

    def offset(self, w, q_now, extra):
        """Where the fingertip point goes so that the fixed finger's face is `extra` from the thing's side: the point
        sits `pad` from that face, so it is put off-centre by the difference from half the thing's width."""
        _, R = self.arm.tip(q_now)
        z = R[:, 2].copy()
        z[2] = 0
        z /= np.linalg.norm(z)
        return z * (self.arm.pad - w / 2 - extra)      # along the direction from the fixed finger to the moving one

    def wide(self, w):
        return self.arm.jaw_for(min(w + 2 * STAND_OFF + 0.012, self.arm.jaw_gaps.max()))

    def take(self, thing, place, w, at, jaws):
        """From over it, down, the fixed finger against it, close, lift. `at` is the grip point; `jaws` the direction
        the jaws close along, or None for a round thing. Gives the jaw's angle when shut."""
        arm, wide = self.arm, self.wide(w)
        # The direction the jaws close in depends on the pose, so the offset is settled over two passes.
        guess, _ = arm.reach([at[0], at[1], CLEAR], jaws, start=self.q, either=self.either)
        off = self.offset(w, guess, STAND_OFF)
        guess, _ = arm.reach([at[0] + off[0], at[1] + off[1], CLEAR], jaws, start=guess, either=self.either)
        off, touch = self.offset(w, guess, STAND_OFF), self.offset(w, guess, 0.0005)
        self.to(f"over {thing} in {place}", "over", [at[0] + off[0], at[1] + off[1], CLEAR], jaws, wide, 1.0)
        self.to(f"down to {thing} in {place}", "down", [at[0] + off[0], at[1] + off[1], at[2]], jaws, wide, 0.5)
        self.to(f"fixed finger against {thing}", "touch", [at[0] + touch[0], at[1] + touch[1], at[2]], jaws, wide, 0.3)
        self.hold(f"close on {thing}", "close", arm.jaw_for(max(w - 0.006, 0.0)), 0.35)
        self.to(f"lift {thing} from {place}", "lift", [at[0] + touch[0], at[1] + touch[1], CLEAR], jaws, self.moves[-1]["jaw"], 0.6)
        return self.moves[-1]["jaw"]

    def put(self, thing, place, w, at, jaws, shut, why="set"):
        """Over the place, down, let go, the fixed finger off it, up. `at` is where the grip point ends."""
        arm, wide = self.arm, self.wide(w)
        guess, _ = arm.reach([at[0], at[1], CLEAR], jaws, start=self.q, either=self.either)
        touch = self.offset(w, guess, 0.0)
        guess, _ = arm.reach([at[0] + touch[0], at[1] + touch[1], CLEAR], jaws, start=guess, either=self.either)
        touch, away = self.offset(w, guess, 0.0), self.offset(w, guess, STAND_OFF)
        self.to(f"over {place} with {thing}", "carry", [at[0] + touch[0], at[1] + touch[1], CLEAR], jaws, shut, 1.0)
        self.to(f"{why} {thing} in {place}", "set", [at[0] + touch[0], at[1] + touch[1], at[2] + 0.002], jaws, shut, 0.4)
        self.hold(f"let go of {thing}", "open", wide, 0.3)
        self.to(f"fixed finger off {thing}", "off", [at[0] + away[0], at[1] + away[1], at[2] + 0.002], jaws, wide, 0.3)
        self.to(f"up from {place}", "up", [at[0] + away[0], at[1] + away[1], CLEAR], jaws, wide, 1.0)


def plan(cell, parts, layout, arm):
    """The cycle as a list of moves, worked out from the layout. Raises if a place is out of reach."""
    hand, rests = Hand(arm), {}                 # rests: how high above its station's floor a part set into another lies

    def grip(part, station, lift):
        st, p = layout["stations"][station], parts[part]
        return st, p["grasp"]["width"], np.array([*st["at"], st["floor"] + lift + p["grasp"]["height"]])

    def along(part, st):
        return None if turned(parts[part]) else [math.cos(st["yaw"]), math.sin(st["yaw"]), 0.0]

    for hand.at_step, step in enumerate(cell["cycle"]):
        part = step.get("move") or step.get("insert")
        if part is None:
            raise SystemExit(f"a cycle step needs move or insert: {step}")
        st, w, at = grip(part, step["from"], 0.0)
        shut = hand.take(part, step["from"], w, at, along(part, st))
        if "move" in step:
            st, _, at = grip(part, step["to"], 0.0)
            hand.put(part, step["to"], w, at, along(part, st), shut)
        else:
            rests[part] = rests.get(step["into"], 0.0) + socket(parts[step["into"]], step.get("socket"))["floor"]
            st, _, at = grip(part, step["at"], rests[part])
            hand.put(part, step["at"], w, at, along(part, st), shut, why="insert")
    hand.moves.append({"why": "back to rest", "kind": "rest", "step": None, "q": [round(float(a), 5) for a in arm.home], "jaw": hand.moves[-1]["jaw"], "speed": 1.0})
    return hand.moves


# ----- running it -----


class Run:
    def __init__(self, cell, parts, model, layout, seed, placed=None):
        self.cell, self.parts, self.m, self.layout = cell, parts, model, layout
        self.senses = Senses(model, placed, seed) if placed else None
        self.d = mujoco.MjData(model)
        self.arm = Arm(model, ROBOTS[cell["arm"]["robot"]])
        self.rng = np.random.default_rng(seed)
        self.moves = plan(cell, parts, layout, self.arm)
        self.frames, self.renderer, self.every, self.filming = [], None, 0, False
        self.snap = None                         # set to {} to keep what the kit saw the first time the hand is over a part
        a = self.arm
        self.d.qpos[a.q[:-1]] = a.home
        self.d.qpos[a.q[-1]] = self.moves[0]["jaw"]
        self.d.ctrl[:] = np.r_[a.home, self.moves[0]["jaw"]]
        self.park()
        mujoco.mj_forward(model, self.d)

    def slot(self, part):
        j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, self.layout["parts"][part]["joint"])
        return int(self.m.jnt_qposadr[j]), int(self.m.jnt_dofadr[j])

    def park(self):
        for i, part in enumerate(self.layout["parts"]):
            a, v = self.slot(part)
            self.d.qpos[a:a + 7] = [self.cell["plate"]["x"][1] + 0.15 + 0.08 * i, 0.3, 0.0, 1, 0, 0, 0]
            self.d.qvel[v:v + 6] = 0

    def feed(self):
        """Each input nest gets its part, off by up to the feeder's tolerance and turned by up to two degrees."""
        for st in self.layout["stations"].values():
            if st["port"] != "input":
                continue
            a, v = self.slot(st["part"])
            off = min(self.cell.get("feed_jitter_mm", 0.5) / 1000, 0.8 * st["clearance"])     # a nest's walls bound where its part can be
            dx, dy = self.rng.uniform(-off, off, 2)
            yaw = st["yaw"] + math.radians(self.rng.uniform(-2, 2)) * (not turned(self.parts[st["part"]]))
            self.d.qpos[a:a + 7] = [st["at"][0] + dx, st["at"][1] + dy, st["floor"] + 0.001, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            self.d.qvel[v:v + 6] = 0

    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            if self.filming and self.renderer is not None:
                self.tick += 1
                if self.tick % self.every == 0:
                    self.renderer.update_scene(self.d, camera="overview")
                    self.frames.append(self.renderer.render().copy())

    def play(self, move):
        """One move: the arm's goals follow a smooth path under the speed cap, then a short pause for it to arrive."""
        a, dt = self.arm, self.m.opt.timestep
        start, end = self.d.ctrl.copy(), np.r_[move["q"], move["jaw"]]
        far = float(np.abs(end[:-1] - start[:-1]).max())
        seconds = max(1.875 * far / (a.robot["speed"] * move["speed"]), 0.12)
        n = max(1, round(seconds / dt))
        for k in range(1, n + 1):
            u = k / n
            s = u * u * u * (10 - 15 * u + 6 * u * u)
            self.d.ctrl[:] = start + (end - start) * s
            self.step()
        self.step(round((move.get("wait", 0.0) + 0.08) / dt))

    def where(self, part):
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, self.layout["parts"][part]["body"])
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def judge(self):
        """Why this cycle did not make a unit, or None: the carried part in the last station and each inserted part down in its socket and upright."""
        last = [s for s in self.cell["cycle"] if "move" in s][-1]
        st = self.layout["stations"][last["to"]]
        pos, R = self.where(last["move"])
        if np.hypot(*(pos[:2] - st["at"])) > st["clearance"] + 0.002 or abs(pos[2] - st["floor"]) > 0.003 or R[2, 2] < 0.995:
            return f"{last['move']} is not seated in {last['to']}"
        for s in self.cell["cycle"]:
            if "insert" in s:
                host, (hp, hR) = self.parts[s["into"]], self.where(s["into"])
                pp, pR = self.where(s["insert"])
                rel = hR.T @ (pp - hp)
                seat = socket(host, s.get("socket"))
                if np.hypot(rel[0], rel[1]) > seat["width"] / 2 or rel[2] > seat["floor"] + 0.004 or (hR.T @ pR)[2, 2] < 0.99:
                    return f"{s['insert']} is not in {s['into']}'s socket"
        return None

    def top(self, part, station):
        """What the range finder makes of what stands in a station, from over it: how many zones end on it, how far the
        highest of them truly is from the top of the tallest part there (the pin's, once it is in), and how far that
        zone's reading puts it, in millimetres."""
        pos, _ = self.where(part)
        px, py, _ = footprint(self.parts[part])
        near = math.hypot(px, py) / 2 + 0.001
        tops = [p[2] + footprint(self.parts[n])[2] for n in self.layout["parts"] for p in [self.where(n)[0]] if np.hypot(*(p[:2] - pos[:2])) <= near]
        ends, met = self.senses.hits(self.d)
        on = met & (np.hypot(ends[..., 0] - pos[0], ends[..., 1] - pos[1]) <= near) & (ends[..., 2] > self.layout["stations"][station]["floor"] + 0.008)
        if not on.any():
            return {"zones": 0, "top_mm": None, "top_off_mm": None, "read_off_mm": None}
        k = np.unravel_index(np.where(on, ends[..., 2], -1).argmax(), on.shape)
        exact, read = self.senses.ranges(self.d, exact=True)[k], self.senses.ranges(self.d)[k]
        z = float(ends[k][2])
        along = float(self.d.site_xmat[self.senses.site[k]].reshape(3, 3)[2, 2])       # how much of a metre along the ray is a metre up
        return {"zones": int(on.sum()), "top_mm": round(1000 * z, 2), "top_off_mm": round(1000 * (z - max(tops)), 2), "read_off_mm": round(1000 * (z + (read - exact) * along - max(tops)), 2)}

    def cycle(self):
        self.feed()
        self.step(round(0.3 / self.m.opt.timestep))
        began, steps, saw = self.d.time, [], None
        if self.senses:
            saw = {"fed": self.senses.broken(self.d), "over": {}, "held": {}}
        for move in self.moves:
            t = self.d.time
            self.play(move)
            steps.append({"why": move["why"], "step": move["step"], "seconds": round(self.d.time - t, 3)})
            if self.senses and self.senses.zone is not None and move["step"] is not None:
                step = self.cell["cycle"][move["step"]]
                part = step.get("move") or step.get("insert")
                if move["why"] == f"over {part} in {step['from']}":
                    saw["over"][step["from"]] = self.top(part, step["from"])
                    if self.snap is not None and not self.snap:
                        self.snap.update({"why": move["why"], "ranges": self.senses.ranges(self.d), "pictures": {c: self.senses.look(self.d, CAMERA.get(c, c), BIG[c]) for c in self.senses.placed["cameras"]}})
                if move["why"] == f"lift {part} from {step['from']}":      # with the part in the hand, the zones on its side of the hand end on it
                    r = self.senses.ranges(self.d)
                    saw["held"][part + " from " + step["from"]] = int(((r >= 0) & (r < 0.07)).sum())
        self.step(round(0.3 / self.m.opt.timestep))
        fault = self.judge()
        if self.senses:
            saw["left"] = self.senses.broken(self.d)
        return {"seconds": round(self.d.time - began, 3), "fault": fault, "steps": steps, **({"saw": saw} if saw else {})}


def kit_saw(run, cycles, placed, layout, out_dir):
    """What the kit's sensors made of the run, against what happened: whether the beams at the inputs saw every part fed
    and the beam at the output agreed with the judge, what the range finder read over each part, and how long the
    simulator takes to give a policy one look. Keeps the pictures and the range finder's zones from the first cycle."""
    import time
    from PIL import Image
    s, d, m = run.senses, run.d, run.m
    ins = [n for n, b in placed["beams"].items() if b["port"] == "input"]
    outs = [n for n, b in placed["beams"].items() if b["port"] == "output"]
    said = {"cycles": len(cycles)}
    if placed["beams"]:
        said["beams"] = {"inputs_seen_fed": sum(all(c["saw"]["fed"][n] for n in ins) for c in cycles),
                         "output_agrees_with_judge": sum(all(c["saw"]["left"][n] == (c["fault"] is None) for n in outs) for c in cycles),
                         "inputs_clear_after": sum(not any(c["saw"]["left"][n] for n in ins) for c in cycles)}
    if placed["range_finder"]:
        over = {}
        for station in cycles[0]["saw"]["over"]:
            zones = [c["saw"]["over"][station]["zones"] for c in cycles]
            span = lambda key: (lambda v: {"least": min(v), "most": max(v)} if v else None)([c["saw"]["over"][station][key] for c in cycles if c["saw"]["over"][station][key] is not None])
            over[station] = {"part": layout["stations"][station]["part"], "zones_on_part": {"least": min(zones), "most": max(zones)}, "top_mm": span("top_mm"),
                             "top_off_mm": span("top_off_mm"), "read_off_mm": span("read_off_mm"), "cycles_with_a_zone_on_it": sum(z > 0 for z in zones)}
        held = {k: {"least": min(c["saw"]["held"][k] for c in cycles), "most": max(c["saw"]["held"][k] for c in cycles)} for k in cycles[0]["saw"]["held"]}
        said["range_finder"] = {"over": over, "zones_within_70mm_when_holding": held}
    # What one look costs the simulator: each picture at the size a policy is given, with shadows and without, and all
    # the rays (the simulator works them out in every step; this is their share of it). And one step of physics, for scale.
    def clock(f, n):
        f()
        t = time.perf_counter()
        for _ in range(n):
            f()
        return 1000 * (time.perf_counter() - t) / n
    cost = {c: {"shadows": round(clock(lambda: s.look(d, CAMERA.get(c, c), LOOK[c]), 15), 1), "no_shadows": round(clock(lambda: s.look(d, CAMERA.get(c, c), LOOK[c], False), 15), 1)} for c in placed["cameras"]}
    rays = round(clock(lambda: mujoco.mj_sensorPos(m, d), 2000), 3)
    said["one_look_ms"] = {"pictures": cost, "range_finder_and_beams": rays, "all": round(sum(v["shadows"] for v in cost.values()) + rays, 1), "all_no_shadows": round(sum(v["no_shadows"] for v in cost.values()) + rays, 1)}
    said["physics_step_ms"] = round(clock(lambda: mujoco.mj_step(m, d), 400), 3)
    try:
        from OpenGL import GL
        drawn = GL.glGetString(GL.GL_RENDERER).decode()
    except Exception:
        drawn = os.environ.get("MUJOCO_GL", "default")
    said["timed_on"] = "this machine, pictures drawn by " + drawn
    snap = run.snap or {}
    for c, picture in snap.get("pictures", {}).items():
        Image.fromarray(picture).save(os.path.join(out_dir, c + ".png"))
    if "ranges" in snap:
        r = snap["ranges"]
        near, far = float(r[r >= 0].min()), float(r[r >= 0].max())
        shade = np.where(r >= 0, 235 - 200 * (r - near) / max(far - near, 1e-6), 0).astype(np.uint8)     # near is light, nothing met is black
        Image.fromarray(shade[::-1]).resize((320, 320), Image.NEAREST).save(os.path.join(out_dir, "range.png"))
        said["first_look"] = {"when": snap["why"], "range_mm": [[round(1000 * float(v)) if v >= 0 else None for v in row] for row in r], "nearest_mm": round(1000 * near), "farthest_mm": round(1000 * far)}
    s.close()
    return said


def picture(model, data, path, size=(960, 720)):
    from PIL import Image
    r = mujoco.Renderer(model, size[1], size[0])
    r.update_scene(data, camera="overview")
    Image.fromarray(r.render()).save(path)
    r.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["build", "run"]); ap.add_argument("cell")
    ap.add_argument("--parts", required=True); ap.add_argument("--robots", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--kits", default=None, help="the folder of kit files (default: kits beside the parts folder)")
    ap.add_argument("--cycles", type=int, default=100); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--film", type=int, default=1)
    a = ap.parse_args()
    cell, parts = read(a.cell), {}
    for name in sorted({st.get("part") for st in cell.get("stations", {}).values()} - {None}):
        if os.path.isfile(os.path.join(a.parts, name + ".json")):
            parts[name] = read(os.path.join(a.parts, name + ".json"))
    kit, kits = None, a.kits or os.path.join(os.path.dirname(os.path.abspath(a.parts)), "kits")
    if cell.get("kit") and os.path.isfile(os.path.join(kits, cell["kit"] + ".json")):
        kit = read(os.path.join(kits, cell["kit"] + ".json"))
    wrong = check(cell, parts, kit)
    if wrong:
        raise SystemExit(wrong)
    os.makedirs(a.out, exist_ok=True)
    spec, model, layout, placed = build(cell, parts, a.robots, a.parts, kit)
    with open(os.path.join(a.out, "scene.xml"), "w") as f:
        f.write(spec.to_xml())
    run = Run(cell, parts, model, layout, a.seed, placed)  # working out the motions is what says whether the arm can reach
    robot = ROBOTS[cell["arm"]["robot"]]
    with open(os.path.join(a.out, "layout.json"), "w") as f:
        json.dump({"cell": cell["name"], "plate": layout["plate"], "stations": layout["stations"], "travel_height": CLEAR, "moves": run.moves}, f, indent=1)
    run.feed()
    mujoco.mj_forward(model, run.d)
    picture(model, run.d, os.path.join(a.out, "cell.png"))
    built = {"built": cell["name"], "stations": len(layout["stations"]), "moves": len(run.moves)}
    if kit:
        given = [{"name": c, "is": "picture", "shape": [LOOK[c][1], LOOK[c][0], 3]} for c in placed["cameras"]]
        given += [{"name": "range", "is": "metres, -1 where nothing is met", "shape": [ZONES, ZONES]}] if placed["range_finder"] else []
        given += [{"name": "beams", "is": "broken or not: " + ", ".join(placed["beams"]), "shape": [len(placed["beams"])]}] if placed["beams"] else []
        given += [{"name": "joints", "is": "radians", "shape": [model.nu]}]
        sheet = {"kit": kit["name"], "title": kit.get("title"), "about": kit.get("about"), "base": kit.get("base"), "cell": cell["name"], "placed": {k: v for k, v in placed.items() if k != "cuts"},
                 "given_to_a_policy": given, "bill": bill(kit, placed, layout),
                 "note": "simulation only: the cameras' lenses, the range finder's noise and the beams' alignment have not been compared with the real parts"}
        with open(os.path.join(a.out, "kit.json"), "w") as f:
            json.dump(sheet, f, indent=1)
        built["kit"] = {"name": kit["name"], "usd": sheet["bill"]["usd"], "unpriced": sheet["bill"]["unpriced"]}
    if a.what == "build":
        print(json.dumps(built))
        return
    if kit:
        run.snap = {}
    if a.film:
        run.renderer, run.every, run.tick = mujoco.Renderer(model, 480, 640), round(1 / (12 * model.opt.timestep)), 0
    cycles = []
    for k in range(a.cycles):
        run.filming = k < a.film
        cycles.append(run.cycle())
    seconds, faults = [c["seconds"] for c in cycles], {}
    for c in cycles:
        if c["fault"]:
            faults[c["fault"]] = faults.get(c["fault"], 0) + 1
    units = sum(c["fault"] is None for c in cycles)
    senses = kit and kit_saw(run, cycles, placed, layout, a.out)
    for c in cycles:
        c.pop("saw", None)
    out = {"cell": cell["name"], "seed": a.seed, "cycles": len(cycles), "units": units, "faults": faults,
           "cycle_seconds": {"mean": round(float(np.mean(seconds)), 2), "least": round(min(seconds), 2), "most": round(max(seconds), 2)},
           "units_per_hour": round(3600 * units / sum(seconds), 1), "steps": cycles[0]["steps"],
           "arm": {"robot": cell["arm"]["robot"], "speed_cap_rad_s": robot["speed"], "jaw_torque_share": robot["jaw_torque_share"]},
           "simulator": {"name": "MuJoCo " + mujoco.__version__, "timestep": model.opt.timestep},
           "parts": {n: {"measured": bool(p.get("measured"))} for n, p in parts.items()},
           "note": "simulation only: nothing here has been compared with a real arm, and a part not marked measured has nominal size, mass and friction"}
    if senses:
        out["kit"] = senses
    with open(os.path.join(a.out, "run.json"), "w") as f:
        json.dump(out, f, indent=1)
    if run.frames:
        from PIL import Image
        frames = [Image.fromarray(f) for f in run.frames]
        frames[0].save(os.path.join(a.out, "cycle.webp"), save_all=True, append_images=frames[1:], duration=round(1000 / 12 / 2), loop=0, quality=60, method=4)   # shown at twice real speed
    print(json.dumps({**built, **{k: out[k] for k in ("cycles", "units", "faults", "cycle_seconds", "units_per_hour")}, **({"saw": {k: senses[k] for k in ("beams", "one_look_ms") if k in senses}} if senses else {})}))


if __name__ == "__main__":
    main()
