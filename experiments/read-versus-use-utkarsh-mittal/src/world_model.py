"""V (picture -> z) and M (memory h that predicts the next z)."""
import time

import torch
import torch.nn as nn

from game import (IMG, MAX_PUSH, STEPS, WALL, ball_centre, cross_centre, device,
                  frames_of, render)

Z_DIM = 16
H_DIM = 256


# ---------------------------------------------------------------- V

class V(nn.Module):
    """Variational autoencoder: picture -> z (16 numbers) -> redrawn picture."""

    def __init__(self):
        super().__init__()
        down = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.SiLU())
        up = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        self.enc = nn.Sequential(down(5, 32), down(32, 64), down(64, 128), down(128, 128),
                                 nn.Flatten(), nn.Linear(128 * 16, 256), nn.SiLU())
        self.mu, self.logvar = nn.Linear(256, Z_DIM), nn.Linear(256, Z_DIM)
        self.dec_in = nn.Sequential(nn.Linear(Z_DIM, 256), nn.SiLU(),
                                    nn.Linear(256, 128 * 16), nn.SiLU())
        self.dec = nn.Sequential(up(128, 128), up(128, 64), up(64, 32),
                                 nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())
        # two extra channels tell V where each pixel is (its x and its y)
        axis = (torch.arange(IMG) + 0.5) / IMG * 2 - 1
        yy, xx = torch.meshgrid(-axis, axis, indexing="ij")
        self.register_buffer("where", torch.stack([xx, yy])[None])

    def encode(self, img):
        h = self.enc(torch.cat([(img - 0.5) * 4, self.where.expand(len(img), -1, -1, -1)], 1))
        return self.mu(h), self.logvar(h).clamp(-10, 5)

    def decode(self, z):
        return self.dec(self.dec_in(z).view(-1, 128, 4, 4))


def v_loss(img, out, mu, logvar, kl_weight):
    # the ball and cross are tiny, so mistakes on them count more (cross most: it is the smallest)
    background = img.flatten(2).median(dim=-1).values[:, :, None, None]
    thing = ((img - background).abs().amax(1, keepdim=True) > 0.05).float()
    cross = (img.amax(1, keepdim=True) < 0.2).float()
    redraw = ((1 + 19 * thing + 40 * cross) * (out - img) ** 2).sum(dim=(1, 2, 3)).mean()
    kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(1).mean()
    return redraw + kl_weight * kl


def random_frames(games, n):
    g = torch.randint(len(games["pos"]), (n,), device=device)
    t = torch.randint(STEPS, (n,), device=device)
    return frames_of(games, g, t), g, t


def practice_frames(games, n):
    """Half real game frames, half with ball and cross placed independently,
    so V cannot assume that the ball is usually sitting on the cross."""
    real, _, _ = random_frames(games, n // 2)
    k = n - n // 2
    pos = (torch.rand(k, 2, device=device) * 2 - 1) * WALL
    target = (torch.rand(k, 2, device=device) * 2 - 1) * 0.7
    return torch.cat([real, render(pos, target, torch.rand(k, 1, device=device))])


def train_v(games, steps=6000, batch=128):
    v = V().to(device)
    opt = torch.optim.Adam(v.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-5)
    start = time.time()
    for i in range(1, steps + 1):
        img = practice_frames(games, batch)
        mu, logvar = v.encode(img)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        # KL penalty: off for the first 20%, full by 60%. If it starts early, V gives up on z
        kl_weight = min(1.0, max(0.0, (i / steps - 0.2) / 0.4))
        loss = v_loss(img, v.decode(z), mu, logvar, kl_weight)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(v.parameters(), 10.0)
        opt.step(); sched.step()
        if i == 1 or i % max(1, steps // 6) == 0:
            print(f"    V step {i:5d}  loss {loss.item():8.1f}  {time.time() - start:4.0f}s", flush=True)
    return v.eval()


@torch.no_grad()
def check_v(v, games, strict=True):
    """Does V redraw the ball and the cross, and in the right place?"""
    img, _, _ = random_frames(games, 4000)
    out = torch.cat([v.decode(v.encode(b)[0]) for b in img.split(500)])
    report = {}
    for name, find in [("ball", ball_centre), ("cross", cross_centre)]:
        (real, _), (drawn, ok) = find(img), find(out)
        if strict:
            assert ok.float().mean() > 0.5, f"V is not drawing the {name}. Train it again before going on."
        miss = (real - drawn).norm(dim=1)[ok] * IMG / 2
        report[name] = dict(drawn=ok.float().mean().item(),
                            error_px=miss.median().item() if len(miss) else float("nan"))
    return report


@torch.no_grad()
def encode_games(v, games):
    """Add z (and its spread) to every game, so M never has to look at pictures."""
    mus, sds = [], []
    for g in torch.arange(len(games["pos"]), device=device).split(20):
        gg = g.repeat_interleave(STEPS)
        tt = torch.arange(STEPS, device=device).repeat(len(g))
        mu, logvar = v.encode(frames_of(games, gg, tt))
        mus.append(mu.view(len(g), STEPS, Z_DIM))
        sds.append((0.5 * logvar).exp().view(len(g), STEPS, Z_DIM))
    games["z"], games["z_sd"] = torch.cat(mus), torch.cat(sds)


# ---------------------------------------------------------------- M

class M(nn.Module):
    """memory h + (z, push) -> new memory h -> guess of the next z.

    The game has no randomness, so M predicts one next z and not a mixture of Gaussians."""

    def __init__(self):
        super().__init__()
        self.read_in = nn.Sequential(nn.Linear(Z_DIM + 2, 256), nn.SiLU())
        self.memory = nn.GRUCell(256, H_DIM)
        self.guess = nn.Sequential(nn.Linear(H_DIM, 256), nn.SiLU(), nn.Linear(256, Z_DIM))

    def start(self, n):
        return torch.zeros(n, H_DIM, device=device)

    def forward(self, z, push, h):
        h = self.memory(self.read_in(torch.cat([z, push / MAX_PUSH], -1)), h)
        return z + self.guess(h), h          # predict the CHANGE in z


def run(m, z, push, watch):
    """Play through games. For the first `watch` steps M sees the real z.
    After that its eyes are closed: it is fed its own guesses."""
    h, guess, guesses, hs = m.start(len(z)), None, [], []
    for t in range(z.shape[1] - 1):
        hs.append(h)                                  # memory BEFORE seeing frame t
        now = z[:, t] if t < watch else guess
        guess, h = m(now, push[:, t], h)
        guesses.append(guess)
    return torch.stack(guesses, 1), torch.stack(hs, 1)    # guesses[:, t] is about frame t+1


def train_m(games, steps=10000, batch=256):
    m = M().to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2e-5)
    start = time.time()
    for i in range(1, steps + 1):
        g = torch.randint(len(games["z"]), (batch,), device=device)
        t0 = torch.randint(STEPS - 25 + 1, (1,)).item()            # a random 25-step clip
        clip = slice(t0, t0 + 25)
        z, sd, push = (games[k][g, clip] for k in ("z", "z_sd", "push"))
        noisy = z + sd * torch.randn_like(z)                       # so M copes with small errors
        watch = 25 if i % 2 else torch.randint(5, 20, (1,)).item() # half the time, close its eyes
        guesses, _ = run(m, noisy, push, watch)
        loss = ((guesses[:, 2:] - z[:, 3:]) ** 2).mean()           # first frames: speed not knowable yet
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        if i == 1 or i % max(1, steps // 8) == 0:
            print(f"    M step {i:5d}  loss {loss.item():.4f}  {time.time() - start:4.0f}s", flush=True)
    return m.eval()


@torch.no_grad()
def prediction_error(v, m, games, watch=10):
    """Watch 10 frames, then predict with eyes closed. Median ball error in pixels."""
    guesses, _ = run(m, games["z"], games["push"], watch)
    out = {}
    for ahead in (1, 10):
        t = watch - 1 + ahead
        spot, ok = ball_centre(v.decode(guesses[:, t - 1]))
        out[ahead] = ((spot - games["pos"][:, t]).norm(dim=1)[ok].median() * IMG / 2).item()
    return out


@torch.no_grad()
def states_of(m, games):
    """The state [z, h] at every step, with the true variables behind it.
    Step 0 is skipped because nothing has been seen yet. Whole games stay together."""
    T = STEPS - 1
    hs = torch.cat([run(m, z, p, STEPS)[1] for z, p in
                    zip(games["z"].split(500), games["push"].split(500))])
    keep = lambda a: a[:, 1:T].flatten(0, 1)
    wide = lambda a: a[:, None].expand(-1, T, -1)
    truth = {"position": keep(games["pos"]), "velocity": keep(games["vel"]),
             "target": keep(wide(games["target"])), "colour": keep(wide(games["colour"]))}
    return torch.cat([keep(games["z"]), keep(hs)], 1), truth
