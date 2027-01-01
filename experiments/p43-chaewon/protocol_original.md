# P43: Controlled latent-width scaling

This study tests how the cost and reliability of mixed-gradient pair screening change with the width of a recurrent pendulum world model. It extends the existing P43 experiments using the same intervention objective and screening methods.

## Run the study

Use Python with CPU PyTorch and NumPy installed. The pilot used Python 3.13, PyTorch 2.10.0+cpu and NumPy 2.3.5 on Linux with two CPU threads. The study is self-contained and requires no external datasets or checkpoints. See `requirements.txt` for the tested package versions. CPU PyTorch can be installed using its official package index.

From this directory:

```sh
python run.py --out scaling_results
python summarize.py scaling_results
```

The full run comprises 15 width/seed configurations. `COMPLETE` indicates that execution finished; the summary script then checks the saved results and should report `PASS` with all 15 configurations. Use a new output directory for a new experiment. To resume an interrupted run, retain the same environment and thread count:

```sh
python run.py --out scaling_results --resume
python summarize.py scaling_results
```

Resume checks checkpoint digests and skips completed configurations; a saved reference marker also allows timing to resume without retraining. An interruption before that marker requires repeating the configuration. The default thread count is two (`--threads 2`). The larger configurations require substantial CPU work and disk space for exhaustive reference arrays. Run on a single machine without competing compute-heavy tasks.

## Experimental protocol

| Setting | Configuration |
|---|---|
| Architecture | Linear tanh encoder, action-conditioned GRUCell, linear state-prediction head |
| Latent widths | 32, 64, 128 |
| Training seeds | 42 through 46 |
| Training | 500 Adam steps, batch size 64, learning rate 0.003, 20-step state-prediction MSE |
| Evaluation | 128 common held-out recipient/action trajectories and donor initial states |
| Rollout horizons | 1, 5, 10, 20 |
| Intervention objective | Predicted cosine response |
| Screening methods | Individual-gradient clique, gradient product, uniform random pairs, mixed gradient |
| Reference | Exhaustive pairwise patching; exact-pair oracle as a diagnostic |

The simulator and training recipe follow the earlier pendulum reconstruction. A dedicated seed-specific generator supplies identical training batches across widths. Model initialization depends on width. All widths receive the same number of training steps, not equal training FLOPs. Prediction MSE, cosine MSE and persistence MSE are reported to assess differences in prediction quality. Evaluation cases use a separate fixed generator and the same simulator distribution as training.

The intervention replaces selected initial latent coordinates with donor values while retaining the recipient's actions. The interaction residual is the joint effect minus both individual effects, each measured relative to the unpatched rollout. Mixed-gradient ranking uses symmetrized finite differences of gate gradients at half-strength patches. Exact residuals are evaluated at all four horizons; exhaustive effects are not used for screening. The evaluator limits each batch to 4,096 patched states for the prescribed case counts.

### Recovery and efficiency

| Width | Possible pairs | Near-6% budget | Evaluated budgets |
|---:|---:|---:|---|
| 32 | 496 | 28 | 6, 28, 120 |
| 64 | 2,016 | 120 | 28, 120, 496 |
| 128 | 8,128 | 496 | 120, 496, 2,016 |

The grid compares fixed budget 120 and approximately equal fractions of the available pairs. Recall is the mean per-case recovery of the 20 largest absolute interaction residuals. Coverage is the mean per-case fraction of absolute residual magnitude recovered. Cases with total absolute interaction magnitude at or below 1e-12 are excluded. Uniform random curves use the exact sampling expectation; timing uses a fixed random ranking. The oracle is an upper bound, not an executable screening method. Budgets below 20 cap recall below 100%.

End-to-end CPU timing uses horizon 10, the first 16 cases, one warmup per configuration and three interleaved repetitions. It includes fresh ranking, endpoint singles, selected joint interventions and residual assembly; training, loading and metric calculation are excluded. Endpoint counts are padded to a common batch width. Every timed residual is checked against the exhaustive reference, and selected indices and effects are saved. The matched-runtime analysis selects the largest measured budget within the near-6% mixed-gradient median latency for each width and seed. It is a descriptive comparison over the measured grid, not a calibrated latency guarantee.

Linux runs also measure total process peak RSS in fresh subprocesses at seed 42, horizon 10, 16 cases and the near-6% budget, with exhaustive evaluation as a reference. The measure includes interpreter and allocator overhead; the pre-pipeline high-water mark is recorded. Windows skips RSS measurement. No GPU or peak tensor-memory comparison is included.

## Pilot and validation

The included CPU pilot uses one seed (42), eight shared cases and one timed repetition on four cases at horizon 10. It is a functional test, not the full scaling experiment.

| Width | Mixed-gradient recall across horizons | Coverage across horizons | Exhaustive / mixed time |
|---:|---:|---:|---:|
| 32 | 91.25–100% | 32.70–40.47% | 0.55x |
| 64 | 97.50–100% | 31.50–44.09% | 0.93x |
| 128 | 96.88–100% | 35.08–46.95% | 6.33x |

The ratios are single measurements, not robust speedup estimates. The pilot suggests that screening overhead deserves attention; the five-seed study is needed to assess the pattern.

```sh
python verify_results.py pilot_results
python audit_pilot.py --check-timing-grid
```

The offline verifier reproduced 180 budget-curve rows and five timing-associated recovery rows. The original timing arrays for widths 32 and 64 were not archived; those ten historical timing rows receive structural checks only. The subsequent pilot audit independently checks shared evaluation inputs, all 12 accuracy rows and 288 sampled joint-effect values, and exercises the 13-configuration timing grid at width 32 on four pilot cases. The Linux memory worker was also exercised on eight pilot cases at width 32. These checks do not reproduce historical elapsed times or validate the full-size summary and memory loop. See `pilot_audit.json`, `memory_worker_test.json` and `pilot_execution.log`.

To execute a fresh small pilot, use `python run.py --pilot --out new_pilot`. Keep pilot results separate from full-study outputs.

## Results and interpretation

Each width/seed configuration saves the checkpoint, exhaustive and ranking arrays, recovery curves, accuracy, timing data and validation markers. `summarize.py` verifies the results before writing:

- `seed_summary.csv` and `prediction_accuracy_summary.csv`
- `timing_medians.csv`, `matched_runtime.csv` and `speedup_by_seed.csv`
- `offline_verification.json`

`memory.csv` is produced on Linux. The full study has not yet been executed. The summary reports seed-level descriptive statistics; shared evaluation cases are not independent training replicates. The study tests latent width in one architecture and task, not general model-size scaling or physical causal faithfulness. Five seeds provide limited statistical precision. The mixed-gradient candidate scores remain dense in the pair space.

## Provenance

`archived_screening.py` is the analysis implementation from `P43_Interaction_Aware_Results_v2.zip`, with its SHA-256 recorded separately. `run.py` reuses its ranking, mixed-gradient and pipeline functions with a width-generalized bounded-batch evaluator. The pilot artifacts and original execution log are retained, including the resumed 128-width run. No existing repository or manuscript files are modified by this package.
