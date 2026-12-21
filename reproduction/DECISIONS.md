# Research Decision Journal

This document summarizes the principal methodological
choices made during the project.

Historical decisions are documented here on 2026-12-21.
Their exact original decision dates should be recovered
from experiment logs and Git history where possible.

## 1. Scale Down the Original Experiment

Decision:
Use Proposed Tiny rather than the original larger model,
and train for 75 epochs rather than 300.

Reason:
Limited GPU time and the requirement to run three seeds
per main comparison.

Tradeoff:
Results do not constitute a direct numerical reproduction
of the original full-scale result.

## 2. Correct the Evaluation Protocol

Decision:
Use a fixed stratified CIFAR-100 split:
45,000 train, 5,000 validation, 10,000 test.

Reason:
Avoid using the test set for checkpoint selection.

Consequence:
A clean distinction between validation experiments
and final test reporting.

## 3. Use Three Seeds

Decision:
Use seeds 42, 43 and 44 for each configuration.

Reason:
Quantify variability and avoid drawing conclusions
from a single training run.

## 4. Introduce a Matched ResNet Baseline

Decision:
Compare against a CIFAR-adapted ResNet-18 with
approximately the same number of parameters.

Reason:
Assess the contribution of the architectural design
rather than comparing models of very different capacities.

Limitation:
The hyperparameters were not separately tuned for ResNet.

## 5. Perform SACA and GRN Ablations

Decision:
Train configurations without SACA, without GRN,
and without both modules.

Reason:
Isolate the influence of the additional architectural
components and investigate interactions with the stem.

## 6. Separate Kernel Size from Stride

Decision:
Add a kernel 2×2, stride 1 stem control.

Reason:
The initial 1×1 / stride 1 versus 2×2 / stride 2 comparison
changed two factors simultaneously.

Finding:
At fixed stride 1, kernel size had a small observed effect.
At fixed kernel 2×2, stride had a much larger observed effect.

Limitation:
Asymmetric padding and computational cost also differ.

## 7. Investigate EMA Behavior

Decision:
Compare live model evaluation against EMA variants,
including a BatchNorm-statistics recalibration experiment.

Reason:
EMA validation accuracy was unexpectedly poor in the
scaled 75-epoch training setting.

Interpretation:
This indicates an EMA configuration or evaluation
issue in our setup, not necessarily in the original
full-scale experiment.

## 8. Maintain Reproducibility Artifacts

Decision:
Save the upstream commit, code changes, run configurations,
epoch logs, results and model checkpoints.

All 30 runs reference upstream commit:
0c57846d62c25ac548d7810d425f00b9299a8e54

The checkpoints remain on Google Drive rather than
being added directly to Git.

## 9. Experiment Tracking

Offline tracking was used when online experiment
tracking was unavailable.

Training logs and local tracking artifacts are retained.

## 10. Deviations from Pre-registration

TODO:
Compare this journal against the submitted
pre-registration and record each deviation, its
date, rationale and affected experiments.

## 11. LLM Assistance

LLM tools assisted with:
- Python implementation and compatibility fixes.
- Experiment planning and debugging.
- Statistical summarization and interpretation.
- Repository documentation and report preparation.

Experimental claims should be checked against
saved logs and source code before submission.
