"""Run the whole experiment: train V, M and both policies, then test read, use and ablation.

    python src/main.py                    # three seeds, as in the paper
    python src/main.py --seeds 1          # one seed
    python src/main.py --quick            # tiny models, only checks that the code runs
"""
import argparse
import json
import time
from pathlib import Path

import torch

from ablation import ablation_test
from game import device, make_data
from policies import play_policy, train_policies
from probes import read_test
from report import report
from use_test import use_test
from world_model import check_v, encode_games, prediction_error, states_of, train_m, train_v

FULL = dict(games=2000, v_steps=6000, m_steps=10000, rounds=5, p_steps=4000, n=500, n_random=256)
QUICK = dict(games=200, v_steps=150, m_steps=60, rounds=2, p_steps=100, n=100, n_random=8)


def one_seed(seed, cfg, out, strict=True):
    torch.manual_seed(1000 + seed)
    say = lambda text: print(f"  seed {seed}: {text}", flush=True)

    say("playing games")
    train_games = make_data(cfg["games"], cfg["games"])
    val_games = make_data(200, 200)
    say("training V"); v = train_v(train_games, cfg["v_steps"])
    v_report = check_v(v, val_games, strict)
    encode_games(v, train_games); encode_games(v, val_games)
    say("training M"); m = train_m(train_games, cfg["m_steps"])
    say("training policies A and B")
    x, truth = states_of(m, train_games)
    policies = train_policies(v, m, x, truth, cfg["rounds"], cfg["p_steps"])
    torch.save({"V": v.state_dict(), "M": m.state_dict(),
                **{k: p.state_dict() for k, p in policies.items()}}, out / f"models_seed{seed}.pt")

    say("read test"); probes, read = read_test(m, train_games, val_games)
    say("use test"); use = use_test(v, m, policies, probes, cfg["n"], cfg["n_random"])

    say("ablation test")                       # on games that nothing was trained on
    torch.manual_seed(2000)
    fresh, fresh_val = make_data(cfg["games"] // 2, cfg["games"] // 2), make_data(200, 200)
    encode_games(v, fresh); encode_games(v, fresh_val)
    ablation = ablation_test(v, m, policies, fresh, fresh_val, cfg["n"])

    error = prediction_error(v, m, val_games)
    quality = dict(error_1=error[1], error_10=error[10], v=v_report,
                   **{f"stops_{k}": play_policy(v, m, p, 500, seed=1)[0] for k, p in policies.items()})
    return dict(quality=quality, read=read, use=use, ablation=ablation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--quick", action="store_true", help="tiny models, results mean nothing")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print("device:", device)
    results = {}
    for seed in args.seeds:
        start = time.time()
        results[str(seed)] = one_seed(seed, QUICK if args.quick else FULL, args.out, strict=not args.quick)
        (args.out / "results.json").write_text(json.dumps(results, indent=1))
        print(f"  seed {seed} done in {(time.time() - start) / 60:.1f} min\n", flush=True)
    report(results, args.out)
