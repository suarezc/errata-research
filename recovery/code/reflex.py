"""An empty-hand reflex written as a function of the robot state alone, standing where the policy's action chunk is made.

PROBE_PATCH=...,reflex:install. It is what a weight edit would have to compute, tried before any weight is edited: no
count of steps, no memory within an episode, decided once for a chunk from the state the policy is given.

  VLA_REFLEX=0.003       when a chunk is asked for and the fingers are nearer than this (metres, the sum of the two
                         finger joints as the state gives them), the chunk the policy would have made is set aside
                         and every row of it is: hand open, no turn, and a move toward HOME of one N-th of the way
                         a step as a share of 5 cm, cut to -1..1. Otherwise the policy's own chunk is passed on.
  VLA_REFLEX_STEPS=10    N, the rows of a chunk that are played.
  VLA_REFLEX_SHUT=0.03   the hand stays shut on the way and opens, without moving, only within this distance (metres) of
                         HOME. Fingers that stay shut keep the reflex on from one chunk to the next with nothing
                         remembered; without this the hand opens at once and the next chunk is the policy's again.
  VLA_REFLEX_HOME=x,y,z  HOME in the state's own coordinates. Not given: the hand's place in the first state this
                         process sees, kept for every episode after (a constant, as a bias in the weights would be).
  VLA_REFLEX_STATS=file  the normaliser's file of a checkpoint (policy_preprocessor_step_5_normalizer_processor.safetensors),
                         for the state's and the action's mean and deviation.
  VLA_REFLEX_LOG=file    one line of JSON for each chunk the reflex made, and one for HOME.
"""
import json
import os


def install():
    import torch
    from safetensors.torch import load_file
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.utils.constants import OBS_STATE

    near, steps = float(os.environ.get("VLA_REFLEX", 0)), int(os.environ.get("VLA_REFLEX_STEPS", 10))
    shut = float(os.environ.get("VLA_REFLEX_SHUT", 0))
    only = bool(os.environ.get("VLA_REFLEX_ONLYLOG"))       # change nothing: log what the policy made beside what the rule would send
    if not near:
        return
    stats = load_file(os.environ["VLA_REFLEX_STATS"])
    sm, ss, am, as_ = (stats[k].float() for k in ("observation.state.mean", "observation.state.std", "action.mean", "action.std"))
    home = [torch.tensor([float(v) for v in os.environ["VLA_REFLEX_HOME"].split(",")]) if os.environ.get("VLA_REFLEX_HOME") else None]
    log = open(os.environ["VLA_REFLEX_LOG"], "a") if os.environ.get("VLA_REFLEX_LOG") else None
    chunk, calls = SmolVLAPolicy._get_action_chunk, [0]

    def new_chunk(self, batch, noise=None, **k):
        state = batch[OBS_STATE].detach().float().cpu().reshape(-1, batch[OBS_STATE].shape[-1])[-1][:8] * ss + sm
        calls[0] += 1
        if home[0] is None:
            home[0] = state[:3].clone()
            if log:
                log.write(json.dumps(dict(home=[round(float(v), 4) for v in home[0]])) + "\n"); log.flush()
        out = chunk(self, batch, noise, **k)
        apart = float(state[6].abs() + state[7].abs())
        if apart < near:
            row, off = torch.zeros(7), home[0] - state[:3]
            row[:3], row[6] = (off / (steps * 0.05)).clamp(-1, 1), -1.0
            if shut:                              # stay shut until the hand is back, so the next chunk's state still says "empty"
                row[6] = 1.0
                if float(off.norm()) < shut:
                    row[:3], row[6] = 0.0, -1.0
            made = (out.detach().float().cpu()[0, :steps, :7] * as_[:7] + am[:7])
            if not only:
                out = ((row - am) / as_).to(out.dtype).to(out.device).expand_as(out).clone()
            if log and only:
                log.write(json.dumps(dict(call=calls[0], apart=round(apart, 4), at=[round(float(v), 4) for v in state[:3]], rule=[round(float(v), 2) for v in row],
                                          made_first=[round(float(v), 2) for v in made[0]], made_mean=[round(float(v), 2) for v in made.mean(0)], made_sd=[round(float(v), 2) for v in made.std(0)])) + "\n"); log.flush()
            elif log:
                log.write(json.dumps(dict(call=calls[0], apart=round(apart, 4), at=[round(float(v), 4) for v in state[:3]], sent=[round(float(v), 3) for v in row])) + "\n"); log.flush()
        return out

    SmolVLAPolicy._get_action_chunk = new_chunk
