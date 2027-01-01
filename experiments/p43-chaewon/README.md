# P43: Controlled latent-width scaling

This extension studies pairwise intervention recovery in a recurrent pendulum world model at latent widths 32, 64 and 128, with five training seeds per width (42–46). All widths use matched seed-specific training batches, 500 Adam updates and 128 common held-out cases. Horizons are 1, 5, 10 and 20. The intervention target is predicted cosine. Screening methods and exact joint verification follow the earlier P43 implementation.

## Results

| Width | Near-6% pair budget | Individual-gradient top-20 recall (%) | Mixed-gradient top-20 recall (%) | Mixed-gradient coverage (%) | CPU speedup |
|---:|---:|---:|---:|---:|---:|
| 32 | 28/496 | 33.88–52.61 | 85.28–99.12 | 33.09–39.03 | 1.28x |
| 64 | 120/2,016 | 47.11–76.38 | 97.57–100.00 | 34.63–43.61 | 3.67x |
| 128 | 496/8,128 | 49.93–89.74 | 99.23–100.00 | 35.82–47.92 | 8.08x |

Recovery ranges are five-seed means across horizons. Coverage is the mean per-case fraction of absolute interaction residual magnitude. CPU speedups are medians of per-seed ratios of median exhaustive runtime to median mixed-gradient runtime. Timing uses horizon 10, the first 16 cases, one warmup and three interleaved repetitions per configuration; it includes fresh ranking and exact selected-pair verification. Speedup ranges across seeds are 1.01–1.31x, 3.39–3.82x and 7.93–9.13x respectively.

At 120 pairs, mixed-gradient recall remains high: 97.92–99.98%, 97.57–100.00% and 97.98–100.00%. Coverage falls from 72.61–76.52% to 34.63–43.61% and 13.83–22.33%. The descriptive matched-runtime grid compares the largest measured budget within each seed's near-6% mixed-gradient median latency. Mixed-gradient screening has higher mean recall than gradient-product screening at all three widths on the timing subset; magnitude coverage is lower at widths 32 and 64 and higher at 128. The grid is not a calibrated latency guarantee.


## Scaling figure

A reviewed [SVG figure](p43_scaling_results.svg) is included in this branch for collaborator review. It shows the same metrics as the plotting script below; the script regenerates PNG and SVG outputs from the committed curve CSVs. The committed SVG is a separately rendered presentation of those values, not a byte-for-byte copy of the script's SVG output.

Generate the publication-style figure directly from the committed per-seed curve CSVs:

```sh
python plot_scaling_figure.py
```

The script writes `p43_scaling_results_final.png` (300 DPI) and `p43_scaling_results_final.svg` beside the script. It requires NumPy and Matplotlib. Blue solid bars and orange hatched bars remain distinguishable in grayscale.

**Suggested caption:** Interaction screening across latent widths. (a) Top-20 absolute-interaction recall for mixed-gradient screening and the clique baseline. (b) Fraction of total absolute interaction magnitude recovered by mixed-gradient screening and by the oracle selecting the strongest interactions at the same budget. Pair budgets are 28, 120 and 496 for widths 32, 64 and 128, respectively. Bars show means across five training seeds, after averaging the four horizons within each seed; error bars show standard deviations across the five seed-level means. All configurations use 128 held-out cases. The oracle is a reference upper bound, not a practical screening method.

## Reproduction and verification

The full run used Windows, PyTorch 2.15.0+cpu, NumPy 2.5.5 and two CPU threads. For the full experiment, install those versions from the appropriate CPU PyTorch index and PyPI, then run:

```sh
python run.py --out new_results
python summarize.py new_results
```

`requirements.txt` records the original pilot environment; the full run's exact package versions and hardware metadata are in `results/metadata.json`. `protocol_original.md` retains the original pre-run protocol and pilot instructions. `results/` contains the per-seed recovery curves, seed summary, speedup summary and full-run metadata. Additional measurements are retained in the separate archive. The original full results ZIP is retained separately by the contributor; large checkpoint and intervention arrays are intentionally excluded from this repository bundle. Its SHA-256 and individual raw-file digests are in `provenance.json`. To verify the original archive, extract it on Windows, or normalize backslashes in ZIP member names on other operating systems, then run `python verify_results.py <path-to-extracted-scaling_results>`. The original offline verification reported 900 curve rows and 585 timing-associated recovery rows recomputed. The packaging audit checked all checkpoint digests, 180 seed-summary rows and 15 speedup ratios; it did not independently rerun inference or timing. Pilot artifacts are separate from the full study.

## Scope

Equal training steps do not imply equal training FLOPs. Prediction error varies with width; the study tests latent-width scaling within one architecture and task, not a universal scaling law. All evaluation cases are in-distribution, and five seeds give limited statistical precision. Mixed-gradient scores are dense in the pair space. Windows skipped peak RSS measurement. The results do not establish physical causal faithfulness or downstream safety.
