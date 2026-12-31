"""USE: change one variable inside [z, h] and see who reacts.

twin swap    replace the state by the one M reaches in a second game that differs in one
             variable (activation patching / interchange intervention)
probe nudge  shift the state along the linear probe's direction (steering), and compare
             with random shifts of the same size
"""
import torch

from game import (FRICTION, IMG, MAX_PUSH, WALL, ball_centre, device, render,
                  teacher_A, teacher_B)
from world_model import Z_DIM

BACK = 8          # frames M watches before the moment we test
CHANGE = {"position": 0.10, "velocity": 0.04, "target": 0.10, "colour": 0.30}
CONSUMERS = ("M", "A", "B")

# Twin swap: a variable counts as used if the effect exceeds a cut-off that is the same for every variable.
CUTOFF = {"M": 0.25, "A": 5.0, "B": 5.0}      # a quarter pixel, or 5% of the strongest push
# Probe nudge: it counts as used if the effect beats at least 99% of the random shifts.
BEATS = 0.99

# What physics and the two teachers really depend on.
REALLY_USED = {("position", "M"), ("position", "A"), ("position", "B"), ("velocity", "M"),
               ("velocity", "A"), ("target", "A"), ("target", "B")}


def state_after(v, m, pos, vel, target, colour):
    """Let the ball coast for BACK frames so that it ends at exactly (pos, vel).
    Return what z and h hold at that moment."""
    p, u, past = pos, vel, []
    for _ in range(BACK):
        p = p - u; u = u / FRICTION
        past.append(p)
    assert max(q.abs().max() for q in past) < WALL, "a coasting ball left the table"
    h, no_push = m.start(len(pos)), torch.zeros_like(pos)
    for q in reversed(past):
        z, _ = v.encode(render(q, target, colour))
        _, h = m(z, no_push, h)
    z, _ = v.encode(render(pos, target, colour))
    return torch.cat([z, h], 1)


@torch.no_grad()
def use_test(v, m, policies, probes, n=500, n_random=256, seed=7):
    def react(s):
        """What each consumer does with state s. M: ball position in its decoded prediction
        (pixels). Policies: push (% of the maximum)."""
        nxt, _ = m(s[:, :Z_DIM], torch.zeros(len(s), 2, device=device), s[:, Z_DIM:])
        ball, ok = ball_centre(v.decode(nxt))
        return {"M": ball * IMG / 2, **{k: p(s) / MAX_PUSH * 100 for k, p in policies.items()}}, ok

    def known(b):
        """What physics and the two teachers would do."""
        p, w, g = b["position"], b["velocity"], b["target"]
        return {"M": (p + FRICTION * w) * IMG / 2, "A": teacher_A(p, w, g) / MAX_PUSH * 100,
                "B": teacher_B(p, w, g) / MAX_PUSH * 100}

    torch.manual_seed(seed)
    u = lambda size: (torch.rand(n, 2, device=device) * 2 - 1) * size
    base = {"position": u(0.25), "velocity": u(0.025)}
    base["target"] = base["position"] + u(0.25)
    base["colour"] = torch.rand(n, 1, device=device) * 0.7
    build = lambda b: state_after(v, m, b["position"], b["velocity"], b["target"], b["colour"])
    s0 = build(base)
    r0, ok0 = react(s0)

    def effect(s):
        """Average shift caused by the change, for each consumer."""
        r, ok = react(s)
        good = ok & ok0
        return {k: (r[k] - r0[k])[good if k == "M" else slice(None)].mean(0) for k in r}

    noise = torch.randn(n_random, s0.shape[1], device=device)
    noise = noise / noise.norm(dim=1, keepdim=True)
    rows = []
    for name, size in CHANGE.items():
        for axis in range(base[name].shape[1]):
            changed = dict(base); changed[name] = base[name].clone(); changed[name][:, axis] += size
            before, after = known(base), known(changed)
            w = probes[name][2][:, axis]
            nudge = (w / (w @ w) * size).float().to(device)
            for method, s in [("twin swap", build(changed)), ("probe nudge", s0 + nudge)]:
                strength = (s - s0).norm(dim=1).mean()
                got = effect(s)
                placebos = [effect(s0 + d * strength) for d in noise]
                for who in CONSUMERS:
                    want = (after[who] - before[who]).mean(0)
                    sizes = torch.stack([r[who].norm() for r in placebos])
                    misses = torch.stack([(r[who] - want).norm() for r in placebos])
                    rows.append(dict(
                        variable=name, axis=axis, method=method, who=who,
                        got=got[who].norm().item(), expected=want.norm().item(), size=strength.item(),
                        beats=(got[who].norm() > sizes).float().mean().item(),
                        closer=((got[who] - want).norm() < misses).float().mean().item()))
    return rows


def value(rows, name, method, who, key):
    """Average over the x and y axes."""
    vals = [r[key] for r in rows if (r["variable"], r["method"], r["who"]) == (name, method, who)]
    return sum(vals) / len(vals)


def says_used(rows, name, who, method):
    if method == "twin swap":
        return value(rows, name, method, who, "got") > CUTOFF[who]
    return value(rows, name, method, who, "beats") >= BEATS
