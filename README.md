# Competition among Demand Aggregators: A Two-Stage Game of Procurement and Market Share

Computational materials for the manuscript by Yana Smakhtina and Alexander Krylatov (Saint Petersburg State University).

The model combines procurement among heterogeneous producers with a competitive effort game. All producer parameters are generated synthetically; no external datasets are required.

## Setup

Python 3.13 was used for the recorded main experiments. Install the recorded dependencies:

```bash
python -m pip install -r requirements.txt
```

## Reproduction

Run the commands below from the repository root.

### Regenerate the figures and tables from the saved results

```bash
python -m experiments.figures_and_tables
```

This command uses `results/results.json` and `results/local_robustness.csv`, together with the procurement model, to generate six PDF figures in `figures/` and the CSV data for Tables 1 through 5 in `results/tables/`. It does not rerun the effort experiments.

### Recalculate the experiments from scratch

```bash
python -m experiments.main
python -m experiments.robustness
python -m experiments.figures_and_tables
```

The first two commands use four worker processes each and may take substantial time. They overwrite the saved experiment results in `results/`. Run them in a separate copy if you want to keep the original results for comparison.

## Files

- `src/model.py`, `src/effort.py`: procurement model, numerical equilibrium solvers, and deviation checks.
- `experiments/main.py`: 174 main experiment runs.
- `experiments/robustness.py`: three derivative comparisons, 60 producer-sample runs, and 12 cost-normalization runs.
- `experiments/figures_and_tables.py`: generation of the six figures and five table datasets.
- `results/results.json`, `results/results.csv`: recorded main experiment results, including convergence diagnostics.
- `results/local_derivatives.csv`, `results/local_robustness.csv`: recorded additional experiments.
- `results/tables/`: numerical data for Tables 1 through 5 before publication rounding. Table 5 summarizes the normalization runs, with profit changes multiplied by 100.
- `figures/`: the six figures included in the manuscript.
- `notebooks/`: examples for procurement, competitive effort, and heterogeneous aggregators.

## Numerical accuracy and limitations

The main recorded experiment contains 174 profiles, of which 172 satisfy the numerical unilateral-deviation tolerance of 10^-6. Two profiles are explicitly flagged `approximate_only`; neither is claimed to satisfy that tolerance. The 72 additional runs satisfy the numerical deviation tolerance in the recorded results. The deviation search is numerical and is not a certified upper bound on the maximum gain from deviation. It does not establish analytical existence or uniqueness of effort equilibria. Procurement demand balance is checked against an absolute tolerance of 10^-8.

The manuscript discusses both approximate outcomes and the limitations of synthetic parameter distributions. This repository contains the computational materials only. Reuse and licensing terms should be agreed by the authors before a public release.
