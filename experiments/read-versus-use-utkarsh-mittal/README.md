# A model can encode a variable it does not use

**Direction:** 1, Read versus use (problem P1)

**Contributor:** Utkarsh Mittal

## Question

A probe can show that a world model's latent state contains a variable, but not that anything uses it. Does the answer depend on who reads the state? We test this on a small world model where the right answer is known in advance: one frozen V and M, and two policies on top of them, one trained to use velocity and one trained without it.

![Effect of changing each variable, for M and for the two policies](results/figures/read_vs_use_seeds.png)

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python src/main.py --quick --seeds 0   # tiny models, only checks that the code runs
python src/main.py                     # the full experiment, three seeds
```

## The experiment

A ball with friction has to come to rest on a cross. The model only sees 64×64 images. The background colour is a decoy that affects nothing.

- **V** is an autoencoder (image to `z`, 16 numbers). **M** is a recurrent network with memory `h` (256 numbers) that predicts the next `z`.
- **Policy A** copies a teacher that brakes, so it needs velocity. **Policy B** copies a teacher that never brakes, so it does not. Both read the same `[z, h]`.

| Test | How |
|---|---|
| Read | Linear probe, with an untrained model and shuffled labels as controls |
| Twin swap | Replace `[z, h]` with the state from a second game that differs in one variable (activation patching) |
| Probe nudge | Shift `[z, h]` along the probe direction (steering), compared with random shifts of the same size |
| Ablation | Erase the velocity directions (LEACE), or replace `h` with the memory of a ball that stands still |

## Expected outputs

`src/main.py` prints the tables and saves the trained models, `results.json` and the figure in `runs/`, which git ignores. The reported results are in `results/`:

| File | Contents |
|---|---|
| `model_quality.csv` | Prediction error of M, and how often each policy stops on the target |
| `read.csv` | Probe R² for each variable, trained and untrained |
| `use.csv` | Effect of the twin swap and the probe nudge, with the known answer |
| `verdicts.csv` | How many verdicts each method gets right |
| `ablation.csv` | What breaks when velocity is removed |
| `figures/` | The figure above, and pictures of the game and the models |

Main numbers, as means over three seeds:

- **Velocity is readable** (R² = 0.83). Swapping it changes policy A's push by 60% of the maximum and policy B's by 0.6%. The known answers are 66% and 0%.
- **The twin swap** gives the right verdict in 36 of 36 cases. **The probe nudge** finds 2 of the 21 real uses.
- **Without velocity**, policy A stops on the target in 9% of games instead of 100%. Policy B hardly changes (8% to 10%).
- **After linear erasure**, a linear probe finds no velocity, but a nonlinear one still does (R² = 0.86), and policy A still stops in 100% of games.

## Notes

- **Hardware:** Google Colab, T4 GPU. One seed took about 11 minutes, not counting the ablation.
- **Seeds:** 0, 1 and 2. Each seed trains its own V, M and policies on its own games.
- **Where the numbers come from:** `notebooks/world_models_P1.ipynb`, which includes its outputs. `src/` is the same code organized into files. In a small CPU run with the same seed, both gave identical weights and identical read and use results. The full three-seed training has not been repeated with `src/`. Seed 0 in the notebook was seeded differently from seed 0 in `src/main.py`.
- **Versions:** `requirements.txt` lists the versions `src/` was tested with. The Colab versions were not recorded.
- **Data and checkpoints:** none are needed. The code generates the games and trains the models.
- **Limits:** one small architecture in one simple game. The twin swap and its cut-offs were chosen on smaller pilot models, and the ablation was added after seeing the main results. The velocity swap and the still-ball memory change the remembered motion as a whole, not velocity alone. Only one probe regularisation strength was tested.
