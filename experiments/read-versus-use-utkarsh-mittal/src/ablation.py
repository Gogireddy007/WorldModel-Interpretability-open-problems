"""ABLATION: take velocity out of the state and see what breaks.

velocity directions   erase every direction a linear probe could use (LEACE, Belrose et al. 2023)
still-ball memory     replace h by the memory of a ball that has been standing still at the same spot
"""
import torch

from game import IMG, STEPS, ball_centre, device, render
from policies import play_policy
from probes import fit_probe, nonlinear_r2, score_probe
from use_test import BACK
from world_model import Z_DIM, states_of


def make_eraser(x, y=None, rank=2):
    """LEACE eraser for y. With y=None it removes random directions instead (the placebo).

    For each direction, s -> s - ((s - mean) . w) d, where w reads the variable and d is how the
    state shifts with it."""
    x = x.cpu().double(); mx = x.mean(0); xc = x - mx
    val, vec = torch.linalg.eigh(xc.T @ xc / len(x))
    keep = val > val.max() * 1e-8
    val, vec = val[keep], vec[:, keep]
    white, unwhite = (vec / val.sqrt()) @ vec.T, (vec * val.sqrt()) @ vec.T
    if y is None:
        found = white @ torch.randn(x.shape[1], rank, dtype=x.dtype)
    else:
        y = y.cpu().double()
        found = white @ (xc.T @ (y - y.mean(0)) / len(x))
    q, _ = torch.linalg.qr(found)
    P = (unwhite @ q @ q.T @ white).float().to(device)
    mx = mx.float().to(device)
    return lambda s, *_: s - (s - mx) @ P.T


@torch.no_grad()
def ablation_test(v, m, policies, train_games, val_games, n_games=500, n_moving=3000):
    x, y = states_of(m, train_games)
    x_val, y_val = states_of(m, val_games)

    def still_ball(s, pos, target, colour):
        z, _ = v.encode(render(pos, target, colour))
        h, no_push = m.start(len(pos)), torch.zeros_like(pos)
        for _ in range(BACK):
            _, h = m(z, no_push, h)
        return torch.cat([z, h], 1)

    # M is scored on balls that are really moving and do not hit a wall
    T = STEPS - 1
    flat = lambda a: a[:, 1:T].flatten(0, 1)
    vel, push, hit = (flat(val_games[k]) for k in ("vel", "push", "hit"))
    following = val_games["pos"][:, 2:T + 1].flatten(0, 1)
    k = torch.where((vel.norm(dim=1) > 0.03) & ~hit)[0][:n_moving]

    def m_error(change):
        s = change(x_val[k], y_val["position"][k], y_val["target"][k], y_val["colour"][k])
        guess, _ = m(s[:, :Z_DIM], push[k], s[:, Z_DIM:])
        ball, ok = ball_centre(v.decode(guess))
        return ((ball - following[k]).norm(dim=1)[ok].median() * IMG / 2).item()

    changes = {"nothing": lambda s, *_: s,
               "random directions": make_eraser(x),
               "colour direction": make_eraser(x, y["colour"]),
               "velocity directions": make_eraser(x, y["velocity"]),
               "velocity, by still-ball memory": still_ball}
    rows = []
    for name, change in changes.items():
        linear = nonlinear = None                      # gone by design for the still-ball memory
        if change is not still_ball:
            linear = score_probe(fit_probe(change(x), y["velocity"]), change(x_val), y_val["velocity"])
            nonlinear = nonlinear_r2(change(x_val), y_val["velocity"])
        rows.append(dict(removed=name, linear_r2=linear, nonlinear_r2=nonlinear, m_error=m_error(change),
                         **{f"stops_{p}": play_policy(v, m, policies[p], n_games, seed=1, change=change)[0]
                            for p in policies}))
    return rows
