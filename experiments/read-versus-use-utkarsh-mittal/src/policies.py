"""C, the policy. Two copies with the same design and inputs, trained by different teachers."""
import time

import torch
import torch.nn as nn

from game import MAX_PUSH, STEPS, device, new_games, render, step, teacher_A, teacher_B
from world_model import H_DIM, Z_DIM

TEACHERS = {"A": teacher_A, "B": teacher_B}


class Policy(nn.Module):
    """[z, h] -> push."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(Z_DIM + H_DIM, 256), nn.SiLU(),
                                 nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2), nn.Tanh())

    def forward(self, state):
        return MAX_PUSH * self.net(state)


@torch.no_grad()
def play_policy(v, m, policy, n=500, seed=None, change=None):
    """Play the real game from pictures only.

    `change` (used by the ablation) edits the state just before the policy sees it.
    M's own memory is never touched."""
    if seed is not None:
        torch.manual_seed(seed)          # same starting positions for everyone
    pos, vel, target, colour = new_games(n)
    h, seen = m.start(n), []
    for t in range(STEPS):
        z, _ = v.encode(render(pos, target, colour))
        state = torch.cat([z, h], 1)
        if change is not None:
            state = change(state, pos, target, colour)
        push = policy(state)
        if t > 0:
            seen.append((state, pos, vel, target))
        _, h = m(z, push, h)
        pos, vel, _ = step(pos, vel, push)
    stopped = ((pos - target).norm(dim=1) < 0.10) & (vel.norm(dim=1) < 0.02)
    return stopped.float().mean().item(), [torch.cat(a) for a in zip(*seen)]


def train_policies(v, m, x, truth, rounds=5, steps=4000, new_games_per_round=1000):
    """Imitation with corrections (DAgger). After each round both policies play, and the
    teachers label the moments they got into. Both policies learn from the same pool."""
    policies = {k: Policy().to(device) for k in TEACHERS}
    pool = [x, truth["position"], truth["velocity"], truth["target"]]
    start = time.time()
    for r in range(1, rounds + 1):
        for k, policy in policies.items():
            goal = TEACHERS[k](*pool[1:])
            opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
            for _ in range(steps):
                j = torch.randint(len(goal), (1024,), device=device)
                loss = (((policy(pool[0][j]) - goal[j]) / MAX_PUSH) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        print(f"    round {r}: {len(goal):7d} states  {time.time() - start:4.0f}s", flush=True)
        if r < rounds:
            extra = [play_policy(v, m, p, new_games_per_round)[1] for p in policies.values()]
            pool = [torch.cat(parts) for parts in zip(pool, *extra)]
    return {k: p.eval() for k, p in policies.items()}
