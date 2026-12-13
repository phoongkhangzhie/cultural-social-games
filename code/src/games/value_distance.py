"""
Value-distance metric: how far apart two agents are in value space.

Distinct from the WEIRD axis in `scoring/weird_axis.py`, which measures a
country's cultural distance from the US. This module measures distance BETWEEN
agents, and is what composes groups in `games/coop_design.py`.

Distance between agents = distance between their value profiles in a *standardised*
value space. Two-step, fit-then-transform so standardisation is computed once over a
reference population and reused:

    space = ValueSpace.fit(reference_pool)
    vecs  = space.transform(respondents)
    d     = mean_pairwise_distance(vecs)            # composition-agnostic

The metric is defined for any group composition: it reduces to pairwise distance for a
dyad, between-bloc separation for a 2+2 group, and dispersion for a single-society group
(real respondents are never zero-distance).

Missingness: missing items are NOT imputed to the mean. They are carried as NaN and
distance is computed available-case as a per-dimension RMS over the items both
respondents have, so a missing item neither shrinks nor inflates the distance.

Cross-pool item policy: the available-case behaviour here is the registered
*primary* analysis — pools keep `just_taxes`/`just_benefits` wherever present, so a pair
is scored on the items it shares (4-vs-5-dim subsets, RMS-normalised to stay comparable).
The pre-registered *robustness check* restricts to the strict intersection present in
every pool — fit with `keys=common_seed(sources)` (see codebook). Default fit() uses the
available-case primary seed.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

from personas.codebook import PRIMARY_SEED, ITEMS
from personas.respondent import Respondent

# Default value space = the PRIMARY seed (civic justifiability + generalised trust):
# uniform in construct across all pools, so cross-pool distances are comparable.
# Pass `keys=` for auxiliary / WVS5-subset analyses.
_SPACE_ITEMS = [k for k in ITEMS if k in PRIMARY_SEED]

NAN = float("nan")


@dataclass
class ValueSpace:
    keys: list
    mean: dict
    std: dict

    @classmethod
    def fit(cls, pool: list[Respondent], keys: Optional[list] = None) -> "ValueSpace":
        keys = keys or _SPACE_ITEMS
        mean, std = {}, {}
        for k in keys:
            xs = [r.values[k] for r in pool if r.values.get(k) is not None]
            if not xs:
                mean[k], std[k] = 0.0, 1.0
                continue
            m = sum(xs) / len(xs)
            var = sum((x - m) ** 2 for x in xs) / len(xs)
            mean[k] = m
            std[k] = math.sqrt(var) or 1.0   # guard against zero-variance items
        return cls(keys, mean, std)

    def transform(self, r: Respondent) -> list[float]:
        """Standardised value vector; missing items are NaN (handled available-case)."""
        return [NAN if r.values.get(k) is None else (r.values[k] - self.mean[k]) / self.std[k]
                for k in self.keys]


def euclidean(a: list[float], b: list[float]) -> float:
    """Available-case distance: RMS over the dimensions present in both vectors.

    Per-dimension RMS (not raw sum) keeps distances comparable across pairs that share
    different numbers of items. Returns NaN if the two share no observed dimension.
    """
    sq = [(x - y) ** 2 for x, y in zip(a, b)
          if not (math.isnan(x) or math.isnan(y))]
    return math.sqrt(sum(sq) / len(sq)) if sq else NAN


def mean_pairwise_distance(vectors: list[list[float]]) -> float:
    """Mean pairwise distance within a group (the composition-agnostic metric)."""
    if len(vectors) < 2:
        return 0.0
    ds = [d for a, b in combinations(vectors, 2)
          if not math.isnan(d := euclidean(a, b))]
    return sum(ds) / len(ds) if ds else 0.0


def group_distance(group: list[Respondent], space: ValueSpace) -> float:
    return mean_pairwise_distance([space.transform(r) for r in group])
