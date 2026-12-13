import numpy as np

# Grasp point relative to the bowl's body origin, taken from the policy's own grasps in the traces:
# the hand pinches the rim on the bowl's +y side, about 4.5-5 cm out and 3.1 cm above the origin.
OFFSETS = [(-0.005, 0.050), (-0.005, 0.044), (-0.002, 0.056)]
GZ = 0.031          # hand height above bowl origin when closing
HOVER = 0.10        # hand height above bowl origin before descending
CARRY = 0.10        # bowl origin height above plate origin while carrying
HELD_APART = 0.0033 # apart above this after closing means something is between the fingers
EMPTY_APART = 0.0028


def _f(x):
    return np.asarray(x, dtype=float).reshape(-1)


def _rot(R, R0):
    # world-frame axis-angle taking the current hand rotation to the start rotation
    E = R0 @ R.T
    v = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    s = float(np.linalg.norm(v))
    c = (float(np.trace(E)) - 1.0) / 2.0
    if s < 1e-9:
        return np.zeros(3)
    ang = np.arctan2(s, c)
    return np.clip(v / s * ang / 0.5, -0.3, 0.3)


def _move(hand, target, gain=1.6, cap=1.0, zcap=None):
    d = np.clip((np.asarray(target, float) - hand) / 0.05 * gain, -cap, cap)
    if zcap is not None:
        d[2] = float(np.clip(d[2], -zcap, zcap))
    return d


def _grasp_target(m, bowl):
    dx, dy = OFFSETS[m['tries'] % len(OFFSETS)]
    return np.array([bowl[0] + dx, bowl[1] + dy, bowl[2] + GZ])


def _lost(hand, bowl, apart):
    return apart < EMPTY_APART or float(np.linalg.norm(hand - bowl)) > 0.10


def _phase(m, hand, apart, bowl, plate, pb, ph, pa):
    p = m['phase']
    t = m['t']
    if t == 0:
        m['stall'] = 0

    if p == 'clear':
        # open, rise if low, then go above the grasp point
        g = _grasp_target(m, bowl)
        hover = np.array([g[0], g[1], bowl[2] + HOVER])
        target = hover.copy()
        if hand[2] < hover[2] - 0.03:
            target[:2] = hand[:2]
        xy_ok = float(np.linalg.norm(hover[:2] - hand[:2])) < 0.01
        if apart > 0.05 and xy_ok and abs(hover[2] - hand[2]) < 0.015:
            return 'descend'
        if t > 50 and apart > 0.04:
            return 'descend'
        return _move(hand, target), -1.0

    if p == 'descend':
        g = _grasp_target(m, bowl)
        xy_err = float(np.linalg.norm(g[:2] - hand[:2]))
        target = g.copy()
        if xy_err > 0.015:
            target[2] = max(hand[2], g[2] + 0.045)
        pos = _move(hand, target, zcap=0.6)
        if t > 6 and abs(hand[2] - ph[2]) < 0.0005 and pos[2] < -0.2:
            m['stall'] += 1
        else:
            m['stall'] = 0
        if (abs(hand[2] - g[2]) < 0.005 and xy_err < 0.007) or m['stall'] >= 3 or t > 45:
            return 'close'
        return pos, -1.0

    if p == 'close':
        if t == 0:
            m['hold'] = hand.copy()
            m['bz0'] = float(bowl[2])
        pos = _move(hand, m['hold'])
        if (t >= 13 and (pa - apart) < 0.00025) or t >= 24:
            if apart > HELD_APART:
                return 'lift'
            m['tries'] += 1
            return 'clear'
        return pos, 1.0

    if p == 'lift':
        if t == 0:
            m['z0'] = float(hand[2])
        rise = float(bowl[2]) - m['bz0']
        if apart < EMPTY_APART or (hand[2] - m['z0'] > 0.035 and rise < 0.012) or t > 35:
            m['tries'] += 1
            return 'clear'
        if rise > 0.03:
            m['off'] = hand - bowl
            return 'carry'
        target = np.array([m['hold'][0], m['hold'][1], m['z0'] + 0.10])
        return _move(hand, target, zcap=0.6), 1.0

    if p == 'carry':
        m['off'] = 0.7 * m['off'] + 0.3 * (hand - bowl)
        if _lost(hand, bowl, apart):
            m['tries'] += 1
            return 'clear'
        bt = np.array([plate[0], plate[1], plate[2] + CARRY])
        if float(np.linalg.norm(bt[:2] - bowl[:2])) < 0.015:
            return 'lower'
        target = bt + m['off']
        s = float(np.clip((bowl[2] - m['bz0'] - 0.03) / 0.03, 0.3, 1.0))
        target[:2] = hand[:2] + s * (target[:2] - hand[:2])
        return _move(hand, target, zcap=0.8), 1.0

    if p == 'lower':
        m['off'] = 0.7 * m['off'] + 0.3 * (hand - bowl)
        if _lost(hand, bowl, apart):
            m['tries'] += 1
            return 'clear'
        txy = plate[:2] + m['off'][:2]
        xy_err = float(np.linalg.norm(plate[:2] - bowl[:2]))
        pos = _move(hand, np.array([txy[0], txy[1], hand[2]]))
        if xy_err > 0.025:
            pos[2] = 0.0
        else:
            zc = 1.6 * (plate[2] + 0.005 - bowl[2]) / 0.05
            pos[2] = float(np.clip(zc, -0.45, -0.15))
        vz = float(bowl[2] - pb[2])
        if t >= 4 and bowl[2] < plate[2] + 0.05 and vz > -0.0006 and pos[2] < 0:
            m['stall'] += 1
        else:
            m['stall'] = 0
        if m['stall'] >= 2 or t > 50 or bowl[2] < plate[2] + 0.004:
            return 'release'
        return pos, 1.0

    if p == 'release':
        if t == 0:
            m['rel'] = hand.copy()
        pos = _move(hand, m['rel'])
        if (t >= 10 and apart > 0.04) or t > 20:
            return 'rise'
        return pos, -1.0

    if p == 'rise':
        if t == 0:
            m['rel'] = hand.copy()
        if t > 25 and float(np.linalg.norm(bowl[:2] - plate[:2])) > 0.05:
            m['tries'] += 1
            return 'clear'
        target = m['rel'] + np.array([0.0, 0.0, 0.08])
        return _move(hand, target, zcap=0.5), -1.0

    return 'clear'


def _act(seen, m):
    hand = _f(seen['hand'])[:3]
    apart = float(seen['apart'])
    bowl = _f(seen['carried'])[:3]
    plate = _f(seen['place'])[:3]
    R = np.asarray(seen['turned'], dtype=float).reshape(3, 3)
    R0 = np.asarray(seen['turned_at_start'], dtype=float).reshape(3, 3)
    if 'phase' not in m:
        m.update(phase='clear', t=0, tries=0, stall=0,
                 pb=bowl.copy(), ph=hand.copy(), pa=apart)
    pb, ph, pa = m['pb'], m['ph'], m['pa']
    pos, grip = None, -1.0
    for _ in range(4):
        res = _phase(m, hand, apart, bowl, plate, pb, ph, pa)
        if isinstance(res, str):
            m['phase'] = res
            m['t'] = 0
            continue
        pos, grip = res
        break
    if pos is None:
        pos, grip = np.zeros(3), -1.0
    m['t'] += 1
    m['pb'] = bowl.copy()
    m['ph'] = hand.copy()
    m['pa'] = apart
    rot = _rot(R, R0)
    return list(pos) + list(rot) + [grip]


def act(seen, memory):
    try:
        out = [float(x) for x in _act(seen, memory)]
        if len(out) != 7 or not all(np.isfinite(out)):
            raise ValueError('bad action')
        out = [max(-1.0, min(1.0, x)) for x in out]
        memory['last_grip'] = out[6]
        return out
    except Exception:
        try:
            g = float(memory.get('last_grip', -1.0))
            if not np.isfinite(g):
                g = -1.0
        except Exception:
            g = -1.0
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, g]
