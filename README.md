# Open Problems in World Model Interpretability

This repository contains code and experiments for *Open Problems in World Model Interpretability*, a collaborative research effort by [Elemental Research](https://elemental-research-group.github.io/).

The project studies what learned world models represent, where they fail, and how interpretability methods can inform the safety of embodied and physical AI systems.

## Structure

```
experiments/
  _template/                  starting point for a new contribution
  <direction>-<contributor>/
    README.md
    requirements.txt
    src/
    results/
references/
  references.bib
```

Each folder in `experiments/` holds one self-contained contribution. All citations go in `references/references.bib`.

## Contributing

1. Create a branch named `<direction>-<contributor>`.
2. Copy `experiments/_template/` to `experiments/<direction>-<contributor>/` and fill in its README with the question being tested, how to run the code, and the expected outputs.
3. Add your references to `references/references.bib`.
4. Open a pull request.

Please keep changes inside your own folder.

## Reproducibility

- Pin dependency versions in `requirements.txt`.
- Fix random seeds and document the hardware used.
- Do not commit datasets or model checkpoints. Link to them instead.

## Contact

For questions, join the [Elemental Research Discord](https://discord.gg/cW8hTuMk4).

## License

Released under the [MIT License](LICENSE).
