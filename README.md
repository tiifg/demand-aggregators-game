# Competition among Demand Aggregators: A Two-Stage Game of Procurement and Market Share

Computational materials for the manuscript by Yana Smakhtina and Alexander Krylatov (Saint Petersburg State University).

The model combines procurement among heterogeneous producers with a competitive effort game. All producer parameters are generated synthetically; no external datasets are required.

## Setup

Python 3.13 was used for the recorded main experiments. Install the recorded dependencies:

```bash
python -m pip install -r requirements.txt
```

## Reproduction

Run the following commands from the repository root:

```bash
python audit.py
python local_robustness.py
python figures_and_tables.py
```

The first two commands recalculate the numerical experiments without using saved results as input. They use four worker processes and may take substantial time. The last command generates six monochrome PDF figures and Tables 1–4 using `results.json` and the model. To regenerate the plots from the included numerical results without rerunning the effort experiments, execute only the last command. All generated files are written in this directory (figures in `figures/`). Table 5 is a summary of the normalization rows in `local_robustness.csv`, with profit changes multiplied by 100.

## Files

- `audit.py`: procurement model, numerical equilibrium solver, deviation diagnostic and 174 main experiment runs.
- `local_robustness.py`: three derivative comparisons, 60 producer-sample runs and 12 cost-normalization runs.
- `figures_and_tables.py`: monochrome figure generation and procurement/effort table export.
- `results.json`, `results.csv`: recorded main experiment results, including convergence diagnostics.
- `local_derivatives.csv`, `local_robustness.csv`: recorded additional experiments.
- `table1.csv`–`table5.csv`: numerical table data before publication rounding.
- `figures/`: six figures included in the manuscript.

## Numerical accuracy and limitations

The main recorded experiment contains 174 profiles, of which 172 satisfy the numerical unilateral-deviation tolerance of 10^-6. Two profiles are explicitly flagged `approximate_only`; neither is claimed to satisfy that tolerance. The 72 additional runs satisfy the numerical deviation tolerance in the recorded results. The deviation search is numerical and is not a certified upper bound on the maximum gain from deviation. It does not establish analytical existence or uniqueness of effort equilibria. Procurement demand balance is checked against an absolute tolerance of 10^-8.

The manuscript discusses both approximate outcomes and the limitations of synthetic parameter distributions. This repository contains the computational materials only. Reuse and licensing terms should be agreed by the authors before a public release.
