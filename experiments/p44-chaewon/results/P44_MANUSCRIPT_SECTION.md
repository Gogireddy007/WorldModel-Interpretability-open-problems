# P44. Scaling laws and the emergence of world-model structure

**Empirical investigation.** We examine whether predictive improvement is accompanied by improved fidelity of low-dimensional latent interventions. Recurrent world models are trained on a torque-driven pendulum with latent widths of 32, 64 and 128. Intervention fidelity is measured as the mean squared difference between the predicted response to a latent edit and the corresponding physical intervention response, over horizons of 1, 5, 10 and 20 steps. This measure tests restricted intervention faithfulness; it does not establish causal disentanglement.

**Width and predictive accuracy.** At equal training steps, increasing width from 32 to 128 reduces baseline prediction MSE from 0.001382 to 0.000492. Targeted intervention MSE changes from 0.023573 to 0.024307. Comparisons using approximately validation-accuracy-matched checkpoints likewise show no monotonic improvement in intervention fidelity. All six exploratory paired width-contrast confidence intervals include zero (five training seeds). These results do not establish equivalence or a scaling exponent.

**Intervention controls.** Orthogonal random directions are calibrated on separate trajectories to approximate the response energy of targeted edits at each horizon. On held-out trajectories, targeted edits yield mean response MSE of 0.023687 versus 0.065701 for random controls. The advantage persists when excluding extreme scales and poorly calibrated controls. Energy matching remains imperfect. In a separate comparison with equal physical supervision, paired PCA achieves lower mean error than the mean-difference direction in the original checkpoint cohort, but the ordering reverses in an independent training-seed cohort. The random-control comparison therefore does not establish optimality among supervised methods.

**Emergence during training.** We evaluate eight checkpoints in each of 45 training runs across three cohorts: two single-pendulum cohorts with distinct training seeds and one coupled-pendulum cohort. Between steps 200 and 500, prediction error decreases by 80.5%, 56.8% and 69.7%, respectively. Full-donor response error decreases by 77.8%, 53.8% and 66.7%, whereas mean-difference response error decreases by 4.0%, 2.9% and 15.4%, and paired PCA error by 6.9%, 4.2% and 23.7%. These are ratios of cohort mean errors, not estimates of a universal scaling rate. In the coupled environment, paired seed-level contrasts of absolute full-donor versus rank-one error reductions favor full-donor edits; exploratory 95% t intervals exclude zero for both rank-one methods. The independent single-pendulum replication remains statistically imprecise.

**Implications for the faithfulness ladder.** Predictive competence and the fidelity of restricted latent edits need not improve at comparable rates. The coupled environment exhibits continued rank-one improvement, so the evidence does not support a universal plateau. Full-donor edits provide a reference for the response information available to the model under the tested donor-assisted procedure. The results support measuring intervention fidelity alongside prediction error. The rank-one restriction, donor assistance, unmatched response energies in the training experiments, small seed cohorts, two synthetic environments and limited width range constrain generalization. Equal-step comparisons also confound width with compute. Establishing scaling laws for broader notions of faithfulness remains open.

## Supporting reports

- [Calibrated controls](CONSOLIDATED_RESULTS.md)
- [Width scaling](WIDTH_SCALING.md)
- [Supervised baselines](SUPERVISED_BASELINES.md)
- [Training emergence](TRAINING_EMERGENCE.md)
- [Independent replication](INDEPENDENT_SEED_REPLICATION.md)
- [Cross-environment validation](CROSS_ENVIRONMENT_VALIDATION.md)

The [reproducibility archive](https://drive.google.com/file/d/1E0XhLtGsUe95WiYyn1VjiIO5CjuI7lpv/view) contains source archives, analysis code and figures (access required).
