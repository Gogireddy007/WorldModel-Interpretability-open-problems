"""The ball game: a 2D ball with friction that has to come to rest on a cross.

The background colour is a decoy. It is drawn at random for each game and has
no effect on the physics or on the task.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # a few operations are missing on Apple GPUs
import torch

device = ("cuda" if torch.cuda.is_available() else
          "mps" if torch.backends.mps.is_available() else "cpu")

STEPS = 50        # every game lasts exactly 50 steps
FRICTION = 0.95   # keep 95% of the speed each step
MAX_PUSH = 0.02   # strongest push per step, in each direction
BOUNCE = 0.8      # keep 80% of the speed after hitting a wall
RADIUS = 0.12     # ball size (the table runs from -1 to 1)
WALL = 1 - RADIUS
IMG = 64          # frames are 64 x 64 pixels


def new_games(n):
    """Random start for n games: ball position, velocity, target, background colour."""
    pos = (torch.rand(n, 2, device=device) * 2 - 1) * 0.8
    vel = (torch.rand(n, 2, device=device) * 2 - 1) * 0.08
    target = (torch.rand(n, 2, device=device) * 2 - 1) * 0.7
    colour = torch.rand(n, 1, device=device)
    return pos, vel, target, colour


def step(pos, vel, push):
    """One tick of physics. Returns the new position, the new velocity, and whether a wall was hit."""
    push = push.clamp(-MAX_PUSH, MAX_PUSH)
    vel = FRICTION * vel + push
    pos = pos + vel
    hit = pos.abs() > WALL
    pos = torch.where(hit, 2 * WALL * pos.sign() - pos, pos)
    vel = torch.where(hit, -BOUNCE * vel, vel)
    return pos, vel, hit.any(dim=-1)


def teacher_A(pos, vel, target):
    """Pushes towards the cross and brakes. Uses position, target AND velocity."""
    return (0.06 * (target - pos) - 0.40 * vel).clamp(-MAX_PUSH, MAX_PUSH)


def teacher_B(pos, vel, target):
    """The same rule without the velocity term, so it never brakes."""
    return (0.06 * (target - pos)).clamp(-MAX_PUSH, MAX_PUSH)


def render(pos, target, colour):
    """Draw frames. Inputs (N,2), (N,2), (N,1) -> images (N,3,64,64) in 0..1."""
    axis = (torch.arange(IMG, device=pos.device) + 0.5) / IMG * 2 - 1
    Y, X = torch.meshgrid(-axis, axis, indexing="ij")           # up is +y
    dx = lambda p: X[None] - p[:, 0, None, None]
    dy = lambda p: Y[None] - p[:, 1, None, None]
    px = 2 / IMG

    blue = torch.tensor([0.25, 0.40, 0.70], device=pos.device)
    orange = torch.tensor([0.75, 0.50, 0.25], device=pos.device)
    img = (blue + colour * (orange - blue))[:, :, None, None].expand(-1, -1, IMG, IMG)

    # white ball with soft edges, so sub-pixel movement is visible
    dist = (dx(pos) ** 2 + dy(pos) ** 2).sqrt()
    ball = ((RADIUS - dist) / px + 0.5).clamp(0, 1)[:, None]
    img = img * (1 - ball) + ball

    # black cross for the target, drawn on top so it is never hidden
    ax, ay = dx(target).abs(), dy(target).abs()
    bar = lambda a, half: ((half - a) / px + 0.5).clamp(0, 1)
    cross = torch.maximum(bar(ax, 0.10) * bar(ay, 0.025),
                          bar(ay, 0.10) * bar(ax, 0.025))[:, None]
    return img * (1 - cross)


def play(n, player):
    """Play n games at once with 'random' pushes or with 'teacher_A'."""
    pos, vel, target, colour = new_games(n)
    log = {"pos": [], "vel": [], "push": [], "hit": []}
    push = torch.zeros(n, 2, device=device)
    for _ in range(STEPS):
        if player == "random":      # smooth random pushes, not pure jitter
            push = (0.8 * push + 0.6 * MAX_PUSH * torch.randn_like(push)).clamp(-MAX_PUSH, MAX_PUSH)
        else:
            push = teacher_A(pos, vel, target)
        new_pos, new_vel, hit = step(pos, vel, push)
        for key, value in zip(log, (pos, vel, push, hit)):
            log[key].append(value)
        pos, vel = new_pos, new_vel
    games = {k: torch.stack(a, dim=1) for k, a in log.items()}    # (games, steps, ...)
    games["target"], games["colour"] = target, colour
    return games


def make_data(n_random, n_teacher):
    a, b = play(n_random, "random"), play(n_teacher, "teacher_A")
    return {k: torch.cat([a[k], b[k]]) for k in a}


def frames_of(games, g, t):
    """Draw the frames for game numbers g at time steps t."""
    return render(games["pos"][g, t], games["target"][g], games["colour"][g])


def ball_centre(img):
    """Find the white ball in a picture. Returns (x, y) and whether one was found."""
    axis = (torch.arange(IMG, device=img.device) + 0.5) / IMG * 2 - 1
    white = (img.amin(1) - 0.75).clamp(min=0)
    total = white.sum((1, 2))
    x = (white.sum(1) * axis).sum(1) / total.clamp(min=1e-6)
    y = (white.sum(2) * -axis).sum(1) / total.clamp(min=1e-6)
    return torch.stack([x, y], 1), total > 2


def cross_centre(img):
    """Same for the black cross."""
    axis = (torch.arange(IMG, device=img.device) + 0.5) / IMG * 2 - 1
    black = (0.2 - img.amax(1)).clamp(min=0)
    total = black.sum((1, 2))
    x = (black.sum(1) * axis).sum(1) / total.clamp(min=1e-6)
    y = (black.sum(2) * -axis).sum(1) / total.clamp(min=1e-6)
    return torch.stack([x, y], 1), total > 0.5
