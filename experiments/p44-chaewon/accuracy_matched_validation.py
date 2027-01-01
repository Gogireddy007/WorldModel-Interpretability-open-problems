"""Follow-up validation: step-matched and validation-accuracy-matched P44 models.

Supervised latent directions and random controls are retained from Experiment 3.
Random controls are additionally calibrated to the target edit's output energy
using a separate calibration sample, never the held-out evaluation sample.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch as t
from run import Model, data
from experiment import HORIZONS, SEEDS, WIDTHS, AMOUNTS, change, physics, random_orthogonal

DIRECTION_CAL_SEED = 441003
RESPONSE_CAL_SEED = 441007
SELECTION_VAL_SEED = 441006
TEST_SEED = 441008
METHODS = ('targeted', 'full_target', 'random_latent_norm', 'random_response_norm')


def model_predictions(model, state, actions):
    return model.multi(model.enc(state).tanh(), actions, HORIZONS)


def mse_on_validation(model, state, actions, target):
    with t.no_grad():
        return float((model_predictions(model, state, actions) - target).square().mean())


def train_checkpoint(width, seed, out, max_steps, val):
    model_path = out / 'models' / f'w{width}_s{seed}.pt'
    if model_path.exists():
        result = t.load(model_path, map_location='cpu', weights_only=True)
        assert result['width'] == width and result['seed'] == seed and result['max_steps'] == max_steps
        return result

    t.manual_seed(seed)
    model = Model(width)
    optimizer = t.optim.Adam(model.parameters(), lr=0.003)
    generator = t.Generator().manual_seed(100000 + seed)
    val_x, val_a, val_y = val
    target = val_y[:, [h - 1 for h in HORIZONS]]
    trace = []
    winner = None
    if width == 32:
        reference = None
    else:
        reference_path = out / 'models' / f'w32_s{seed}.pt'
        if not reference_path.exists():
            raise RuntimeError(f'Run width 32 before width {width}; missing {reference_path}')
        reference = float(t.load(reference_path, map_location='cpu', weights_only=True)['final_validation_mse'])

    training_loss = math.nan
    for step in range(1, max_steps + 1):
        x, actions, y = data(64, generator)
        prediction = model.multi(model.enc(x).tanh(), actions, tuple(range(1, 21)))
        loss = (prediction - y).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        training_loss = float(loss.detach())
        if step % 10 == 0 and step >= 30 or step == max_steps:
            model.eval()
            val_mse = mse_on_validation(model, val_x, val_a, target)
            trace.append(dict(step=step, validation_mse=val_mse, training_loss=training_loss))
            if width != 32 and (winner is None or abs(val_mse - reference) < abs(winner['validation_mse'] - reference)):
                winner = dict(step=step, validation_mse=val_mse,
                              state_dict={k: v.detach().clone() for k, v in model.state_dict().items()})
            model.train()

    model.eval()
    final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    final_validation_mse = mse_on_validation(model, val_x, val_a, target)
    if width == 32:
        winner = dict(step=max_steps, validation_mse=final_validation_mse, state_dict=final_state)
    assert winner is not None
    record = dict(width=width, seed=seed, max_steps=max_steps,
                  final_state_dict=final_state, matched_state_dict=winner['state_dict'],
                  final_validation_mse=final_validation_mse,
                  matched_validation_mse=winner['validation_mse'],
                  matched_step=winner['step'], target_validation_mse=reference if reference is not None else final_validation_mse,
                  trace=trace)
    model_path.parent.mkdir(exist_ok=True, parents=True)
    temporary = model_path.with_suffix('.pt.tmp')
    t.save(record, temporary)
    temporary.replace(model_path)
    print(f'TRAIN w={width} seed={seed} matched_step={winner["step"]} '
          f'val_mse={winner["validation_mse"]:.6g} target={record["target_validation_mse"]:.6g}', flush=True)
    return record


def multi_random(model, latent, actions, coeff, directions, scales, hs=HORIZONS):
    n, width = latent.shape
    count = directions.shape[0]
    edits = latent[:, None, :] + (coeff[:, None, None] * directions[None, :, :] * scales[None, :, None])
    repeated_actions = actions[:, None, :, :].expand(-1, count, -1, -1).reshape(n * count, *actions.shape[1:])
    pred = model.multi(edits.reshape(n * count, width), repeated_actions, hs)
    return pred.reshape(n, count, len(hs), 3)


def calibrated_scales(model, zcal, actions, xtcal, direction, directions, base_cal):
    coeff = (xtcal - zcal) @ direction
    target = model.multi(zcal + coeff[:, None] * direction, actions, HORIZONS) - base_cal
    target_energy = target.square().sum(-1).mean()
    scales = t.ones(directions.shape[0])
    for _ in range(7):
        pred = multi_random(model, zcal, actions, coeff, directions, scales)
        random_energy = (pred - base_cal[:, None, :, :]).square().sum(-1).mean(dim=(0, 2))
        ratio = (target_energy / random_energy.clamp_min(1e-12)).sqrt()
        scales = (scales * ratio).clamp(0.10, 32.0)
    matched_pred = multi_random(model, zcal, actions, coeff, directions, scales)
    achieved = (matched_pred - base_cal[:, None]).square().sum(-1).mean(dim=(0, 2)) / target_energy.clamp_min(1e-12)
    return scales, achieved, float(target_energy)


def evaluate(model, width, seed, regime, selection, ncal, ntest, nrandom):
    direction_x, _, _ = data(ncal, t.Generator().manual_seed(DIRECTION_CAL_SEED))
    response_x, response_a, _ = data(ncal, t.Generator().manual_seed(RESPONSE_CAL_SEED))
    test_x, test_a, test_y = data(ntest, t.Generator().manual_seed(TEST_SEED))
    rows = []
    with t.no_grad():
        model.eval()
        zd = model.enc(direction_x).tanh()
        zr = model.enc(response_x).tanh()
        zt = model.enc(test_x).tanh()
        base_r = model.multi(zr, response_a, HORIZONS)
        base_t = model.multi(zt, test_a, HORIZONS)
        physics_t = physics(test_x, test_a)
        assert t.allclose(physics_t, test_y[:, [h - 1 for h in HORIZONS]], rtol=3e-5, atol=3e-5)
        dirs = {}
        for variable, epsilon in (('angle', 0.02), ('velocity', 0.10)):
            vec = (model.enc(change(direction_x, variable, epsilon)).tanh() - zd).mean(0)
            assert vec.norm() > 1e-9
            dirs[variable] = vec / vec.norm()

        baseline_mse = float((base_t - physics_t).square().mean())
        for iv, variable in enumerate(('angle', 'velocity')):
            direction = dirs[variable]
            controls = random_orthogonal(width, direction, nrandom, 51000 + width * 100 + seed * 13 + iv)
            own = [0, 1] if variable == 'angle' else [2]
            off = [2] if variable == 'angle' else [0, 1]
            for amount in AMOUNTS[variable]:
                zr_target = model.enc(change(response_x, variable, amount)).tanh()
                zt_target = model.enc(change(test_x, variable, amount)).tanh()
                coeff_t = (zt_target - zt) @ direction
                pr = physics(change(test_x, variable, amount), test_a) - physics_t
                full_pred = model.multi(zt_target, test_a, HORIZONS)
                targeted_pred = model.multi(zt + coeff_t[:, None] * direction, test_a, HORIZONS)
                scale, cal_ratio, cal_energy = calibrated_scales(model, zr, response_a, zr_target,
                                                               direction, controls, base_r)
                raw_pred = multi_random(model, zt, test_a, coeff_t, controls, t.ones_like(scale))
                matched_pred = multi_random(model, zt, test_a, coeff_t, controls, scale)
                variants = [('targeted', 0, targeted_pred[:, None]),
                            ('full_target', -1, full_pred[:, None]),
                            ('random_latent_norm', None, raw_pred),
                            ('random_response_norm', None, matched_pred)]
                target_output_energy = float((targeted_pred - base_t).square().sum(-1).mean())
                for method, fixed_control_id, preds in variants:
                    for control_id in range(preds.shape[1]):
                        prediction = preds[:, control_id]
                        response = prediction - base_t
                        for hi, horizon in enumerate(HORIZONS):
                            delta = response[:, hi]
                            truth = pr[:, hi]
                            rows.append(dict(width=width, seed=seed, regime=regime,
                                selected_step=int(selection['step']), selection_val_mse=float(selection['validation_mse']),
                                selection_target_val_mse=float(selection['target_validation_mse']),
                                test_baseline_prediction_mse=baseline_mse,
                                variable=variable, amount=amount, horizon=horizon, method=method,
                                control_id=fixed_control_id if fixed_control_id is not None else control_id,
                                parameters=sum(p.numel() for p in model.parameters()),
                                physical_response_mse=float((delta - truth).square().mean()),
                                own_physical_mse=float((delta[:, own] - truth[:, own]).square().mean()),
                                off_target_physical_mse=float((delta[:, off] - truth[:, off]).square().mean()),
                                response_energy=float(delta.square().sum(-1).mean()),
                                target_output_energy=target_output_energy,
                                calibration_target_energy=cal_energy,
                                calibration_energy_ratio=float(cal_ratio[control_id]) if method == 'random_response_norm' else float('nan'),
                                scale_factor=float(scale[control_id]) if method == 'random_response_norm' else 1.0,
                                n_cal=ncal, n_test=ntest))
    return rows


def csv_out(path, rows):
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--stop-after', type=int, default=0, help='Pause after this many new width-seed evaluations')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--ncal', type=int)
    parser.add_argument('--ntest', type=int)
    parser.add_argument('--nrandom', type=int)
    args = parser.parse_args()
    max_steps = args.steps or (100 if args.pilot else 500)
    ncal = args.ncal or (32 if args.pilot else 128)
    ntest = args.ntest or (32 if args.pilot else 128)
    nrandom = args.nrandom or (3 if args.pilot else 16)
    seeds = (42,) if args.pilot else SEEDS
    config = dict(widths=list(WIDTHS), seeds=list(seeds),
                  steps=max_steps, ncal=ncal, ntest=ntest, nrandom=nrandom,
                  checkpoint_selection='closest validation MSE to width-32 model at final step, per seed; fixed_steps always at final step',
                  random_control='independent-calibration response-energy normalization (seven multiplicative iterations, scale bound 32), one scale per direction and variable/magnitude across horizons',
                  validation_seed=SELECTION_VAL_SEED, direction_seed=DIRECTION_CAL_SEED,
                  matching_seed=RESPONSE_CAL_SEED, test_seed=TEST_SEED)
    args.out.mkdir(exist_ok=True, parents=True)
    config_file = args.out / 'configuration.json'
    if config_file.exists():
        assert json.loads(config_file.read_text()) == config, 'Output configuration mismatch'
    else:
        assert not any(args.out.iterdir()), 'Existing output without configuration; choose another --out path'
        config_file.write_text(json.dumps(config, indent=2))
    t.set_num_threads(2)
    try:
        t.set_num_interop_threads(1)
    except RuntimeError:
        pass
    start = time.time()
    validation = data(128 if not args.pilot else 32, t.Generator().manual_seed(SELECTION_VAL_SEED))
    rows = []
    parts = args.out / 'parts'
    parts.mkdir(exist_ok=True)
    expected_per_regime = 2 * 3 * len(HORIZONS) * (2 + 2 * nrandom)
    completed_new = 0
    for width in WIDTHS:
        for seed in seeds:
            if all((parts / f'w{width}_s{seed}_{regime}.csv').exists() for regime in ('fixed_steps', 'validation_mse_matched')):
                print(f'RESUMED complete w={width} seed={seed}', flush=True)
                continue
            result = train_checkpoint(width, seed, args.out, max_steps, validation)
            for regime, state_key, step_key, mse_key in (
                    ('fixed_steps', 'final_state_dict', 'max_steps', 'final_validation_mse'),
                    ('validation_mse_matched', 'matched_state_dict', 'matched_step', 'matched_validation_mse')):
                part = parts / f'w{width}_s{seed}_{regime}.csv'
                if part.exists():
                    cached = pd.read_csv(part)
                    assert len(cached) == expected_per_regime
                    print(f'RESUMED w={width} seed={seed} regime={regime}', flush=True)
                    continue
                model = Model(width).eval().requires_grad_(False)
                model.load_state_dict(result[state_key])
                sel = dict(step=result[step_key], validation_mse=result[mse_key],
                           target_validation_mse=result['target_validation_mse'])
                part_rows = evaluate(model, width, seed, regime, sel, ncal, ntest, nrandom)
                assert len(part_rows) == expected_per_regime
                csv_out(part, part_rows)
                print(f'EVALUATED w={width} seed={seed} regime={regime} '
                      f'steps={sel["step"]} rows={len(part_rows)}', flush=True)
            completed_new += 1
            if args.stop_after and completed_new >= args.stop_after:
                print(f'CHECKPOINTED {completed_new} new model configurations; resume with the same command', flush=True)
                return
    combined = []
    for width in WIDTHS:
        for seed in seeds:
            for regime in ('fixed_steps', 'validation_mse_matched'):
                p = parts / f'w{width}_s{seed}_{regime}.csv'
                combined.append(pd.read_csv(p))
    df = pd.concat(combined, ignore_index=True)
    expected = len(WIDTHS) * len(seeds) * 2 * expected_per_regime
    assert len(df) == expected
    assert not df.duplicated(['width', 'seed', 'regime', 'variable', 'amount', 'horizon', 'method', 'control_id']).any()
    df.to_csv(args.out / 'metrics.csv', index=False)
    metadata = dict(status='COMPLETE', expected_rows=expected,
                    rows=len(df), complete_model_training_runs=len(WIDTHS) * len(seeds),
                    runtime_seconds_this_invocation=time.time() - start, **config)
    (args.out / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'PASS {expected}', flush=True)


if __name__ == '__main__':
    main()
