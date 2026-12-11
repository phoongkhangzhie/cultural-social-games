"""Score how faithfully a model reproduces each game's human cross-cultural pattern.

Three stages, in order (`python -m scoring` runs them all):

  1. observables  per-model behaviour read out of the banked records
  2. metrics      each game's fidelity score, built from those observables and
                  anchored on the published human values
  3. analysis     everything else the paper reports: confidence intervals and
                  split-half reliability, the random-play baseline, the
                  mean/variance comparison, and the cultural-distance gradient

The scorers run the identical metric code over simulated and human data, so a
score is a like-for-like comparison rather than a model-side statistic.
"""
