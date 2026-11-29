#!/usr/bin/env bash
# Reproduce every Part 3 result. Run from part3_machine_learning/ (requires Part 2 outputs; they are regenerated automatically if missing).
set -euo pipefail
rm -rf mlruns/* models/*                         # start the experiment store and registry clean so reruns do not duplicate runs
python -m src.train_supervised                   # Task 1 (+6.1, 6.2): 6 supervised models, metrics table, registry
python -m src.unsupervised                       # Task 2: K-means + association rules
python -m src.deep_learning                      # Task 3: neural network + Shapley explanations
python -m src.quantisation                       # Task 4: INT8 post-training quantisation of the neural net (advanced technique)
python -m src.fairness_analysis                  # Task 7 evidence
python -m src.recommender --examples             # Task 5: example recommendations
python -m src.monitoring                         # Tasks 6.4-6.5: drift + PASS/ALERT
python -m src.mlflow_summary                     # Task 4 / 6.1: run + model-version tables
python -m unittest discover -s tests             # explainability + API tests
