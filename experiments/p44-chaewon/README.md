# P44: Latent intervention fidelity

Tests whether predictive accuracy and physical-state intervention fidelity improve together in recurrent pendulum world models. The experiments compare latent widths 32, 64 and 128, with five training seeds per width, supervised latent edits and random controls.

Run `python experiment.py --pilot --out pilot_results` from this directory for a reduced experiment, or omit `--pilot` for the full run. See `results/P44_MANUSCRIPT_SECTION.md` for findings and limitations. The training summary tables cover the original, independent-seed and coupled-pendulum cohorts. The [research archive](https://drive.google.com/file/d/1E0XhLtGsUe95WiYyn1VjiIO5CjuI7lpv/view) contains additional analysis code and measurements (access required). Dependency versions are not yet pinned to a verified environment.
