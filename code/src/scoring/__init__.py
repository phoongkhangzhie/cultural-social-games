"""Score how faithfully a model reproduces each game's human cross-cultural pattern.

Three stages, in order (`python -m scoring` runs the first two):

  observables/  per-model behaviour read out of the banked records
  scores/       each game's fidelity score, built from those observables and
                anchored on the published human values. `herrmann_hds` is
                S_pgg, `romano_rdh` is S_par, `dorrough_score` is S_ste, and
                `build_scores` assembles the three deliverables
  analysis/     everything else the paper reports, behind `--analysis`:
                confidence intervals and split-half reliability, the
                random-play baseline, the mean/variance comparison, and the
                cultural-distance gradient

`human/` holds the other side of every comparison: the audits that rebuild the
published human targets, the ceilings, and the frozen cultural-distance axis.
`transforms.py` holds the fidelity transforms the scorers share.

The scorers run the identical metric code over simulated and human data, so a
score is a like-for-like comparison rather than a model-side statistic.
"""
