"""LeRobot's own evaluation on the LIBERO simulator, with the simulator borrowed from another Python environment.

  LIBERO_HOME=DIR python libero_run.py --policy.path=lerobot/smolvla_libero --env.type=libero --env.task=libero_spatial \
         --eval.n_episodes=10 --eval.batch_size=1 --policy.device=cpu --output_dir=DIR

LeRobot is installed in one environment (the one this is run with) and LIBERO in another, LIBERO_HOME/.venv, both
Python 3.11. This puts LIBERO's packages at the END of the search path, so LeRobot's own torch and numpy are the ones
used, sets what LIBERO and the off-screen renderer need, and hands everything else to lerobot-eval unchanged.

PROBE_PATCH=module:function names a function called with no arguments before the evaluation starts; it is how an
experiment changes what the policy does at inference, or what happens in the world, without touching LeRobot.
Several are separated by commas: PROBE_PATCH=reflex:install,disturb:install.
"""
import importlib
import os
import sys
import tempfile

LIBERO = os.environ.get("LIBERO_HOME", "")
ENV = {"LIBERO_CONFIG_PATH": LIBERO, "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "TOKENIZERS_PARALLELISM": "false"}

if __name__ == "__main__":
    if not os.path.isdir(f"{LIBERO}/.venv"):
        raise SystemExit("LIBERO_HOME must name a folder whose .venv has LIBERO installed")
    if os.environ.get("LIBERO_CONFIG_PATH") != LIBERO:
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, **ENV})
    site = f"{LIBERO}/.venv/lib/python3.11/site-packages"
    # robosuite 1.4 compares joint types in a way MuJoCo 4 no longer allows, so MuJoCo comes from LIBERO's environment
    # (3.3) ahead of LeRobot's (4.0); everything else LeRobot's environment has wins.
    shim = os.path.join(tempfile.gettempdir(), "libero-shim")
    os.makedirs(shim, exist_ok=True)
    if not os.path.islink(f"{shim}/mujoco"):
        os.symlink(f"{site}/mujoco", f"{shim}/mujoco")
    sys.path.insert(0, shim)
    sys.path.append(site)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    for patch in filter(None, os.environ.get("PROBE_PATCH", "").split(",")):
        module, name = patch.split(":")
        getattr(importlib.import_module(module), name)()
    from lerobot.scripts.lerobot_eval import main
    main()
