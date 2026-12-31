"""READ: what can be decoded from the state [z, h]?"""
import torch
import torch.nn as nn

from game import STEPS, device
from world_model import M, V, encode_games, states_of

VARIABLES = ("position", "velocity", "target", "colour")


def fit_probe(x, y, ridge=1e-2):
    """Linear probe: y = (x - mean) @ w + mean"""
    x, y = x.cpu().double(), y.cpu().double()
    mx, my = x.mean(0), y.mean(0)
    c = (x - mx).T @ (x - mx) / len(x)
    c = c + ridge * c.diagonal().mean() * torch.eye(len(c), dtype=c.dtype)
    return mx, my, torch.linalg.solve(c, (x - mx).T @ (y - my) / len(x))


def score_probe(probe, x, y):
    """R2 on data the probe has not seen (1 = perfect, 0 = nothing)."""
    mx, my, w = probe
    x, y = x.cpu().double(), y.cpu().double()
    return (1 - ((y - my - (x - mx) @ w) ** 2).mean(0) / y.var(0)).mean().item()


def nonlinear_r2(x, y, steps=1500):
    """R2 of a small network with one hidden layer. Fitted on half the games, scored on the other half."""
    per_game = STEPS - 2
    order = torch.randperm(len(x) // per_game, device=device)
    mixed = lambda a: a.view(len(order), per_game, -1)[order].flatten(0, 1)
    x, y = mixed(x), mixed(y)
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    y = (y - y.mean(0)) / y.std(0)
    half = len(order) // 2 * per_game
    with torch.enable_grad():
        net = nn.Sequential(nn.Linear(x.shape[1], 128), nn.SiLU(), nn.Linear(128, y.shape[1])).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-5)
        for _ in range(steps):
            k = torch.randint(half, (512,), device=device)
            loss = ((net(x[k]) - y[k]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return (1 - ((net(x[half:]) - y[half:]) ** 2).mean(0) / y[half:].var(0)).mean().item()


@torch.no_grad()
def read_test(m, train_games, val_games):
    """Fit one probe per variable. Two controls: an untrained model, and shuffled answers."""
    x, y = states_of(m, train_games)
    x_val, y_val = states_of(m, val_games)

    blank_v, blank_m = V().to(device).eval(), M().to(device).eval()
    pick = torch.randperm(len(train_games["pos"]), device=device)[:1000]
    blank_train, blank_val = {k: a[pick] for k, a in train_games.items()}, dict(val_games)
    encode_games(blank_v, blank_train); encode_games(blank_v, blank_val)
    xb, yb = states_of(blank_m, blank_train)
    xb_val, yb_val = states_of(blank_m, blank_val)

    per_game = STEPS - 2
    def shuffled(a):                       # give each game another game's answers
        a = a.view(-1, per_game, a.shape[1])
        return a[torch.randperm(len(a), device=device)].flatten(0, 1)

    probes, scores = {}, {}
    for name in VARIABLES:
        probes[name] = fit_probe(x, y[name])
        scores[name] = dict(
            trained=score_probe(probes[name], x_val, y_val[name]),
            untrained=score_probe(fit_probe(xb, yb[name]), xb_val, yb_val[name]),
            shuffled=score_probe(fit_probe(x, shuffled(y[name])), x_val, shuffled(y_val[name])))
    return probes, scores
