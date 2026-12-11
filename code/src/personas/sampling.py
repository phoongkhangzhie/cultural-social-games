"""
Sampling frames.

Two regimes, applied PER-GAME rather than project-wide
(S3 fix, 2026-07-16, faithfulness panel):

* `student_like` -- a STUDENT-LIKE stratum (young, higher education) --
  is HERRMANN-ONLY. Herrmann et al. (2008)'s subject pools were university
  student samples (SOM Table S2 lists a University per city). This predicate
  must NEVER be applied to Romano (parochialism) or Dorrough & Glockner
  (stereotype_recall): both of those papers' panels were explicitly
  population-representative, not student samples --
    - Romano et al. 2021 main text p.6: "a sample of 18,411 participants
      representative for age, gender, and income, from 42 nations",
      "Participants were stratified by age, gender, and income."
    - Dorrough & Glockner 2016 SI Section A2.1 (p.4): "Participant groups
      were representative for the population of the respective countries in
      terms of age and gender."
  A prior version of this module's docstring described the student-like
  stratum in project-wide terms ("to match Herrmann's university participant
  pools", without stating the OTHER two games must NOT use it) -- corrected
  here; see `runner.design.build_paro_sample_full`/
  `build_stereo_sample_full`, which use `national` below.
* `national` -- the full nationally-representative sample, no stratum filter
  -- is the correct predicate for Romano and Dorrough, and (independently,
  per the original two-regimes note) is also always used for the
  society-level predictor computed alongside Herrmann's student-stratum
  persona draw, to match how Herrmann's regression was constructed.

Keeping these as separate, explicit filters prevents the silent error of altering both
sides of the validation regression at once.
"""

from __future__ import annotations
import random
from dataclasses import dataclass
from typing import Callable, Optional

from .respondent import Respondent


# --------------------------------------------------------------------------- #
# stratum predicates
# --------------------------------------------------------------------------- #
def student_like(r: Respondent, max_age: int = 30, educations=("higher",)) -> bool:
    """Young + higher-education proxy for Herrmann's student pools -- HERRMANN
    (`herrmann/environment.py`, `probe/run_single_shot.py`) ONLY. Romano
    (parochialism) and Dorrough & Glockner (stereotype_recall) recruited
    population-representative panels, not students -- use `national` for
    those (S3 fix, 2026-07-16, see this module's docstring)."""
    if r.age is None or r.education is None:
        return False
    return r.age <= max_age and r.education in educations


def national(r: Respondent) -> bool:
    """No filter: the full nationally-representative sample."""
    return True


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #
@dataclass
class SamplingReport:
    society: str
    frame: str
    n_available: int
    n_requested: int
    n_drawn: int
    warnings: list


def sample_personas(
    pool: list[Respondent],
    n: int,
    *,
    predicate: Callable[[Respondent], bool] = student_like,
    rng: Optional[random.Random] = None,
    replace: bool = False,
    oversample: bool = False,
) -> tuple[list[Respondent], SamplingReport]:
    """Draw n respondents from `pool` matching `predicate`.

    Returns (sample, report). The report surfaces small-cell warnings early — the
    student-like cell can be only a few hundred respondents per country (item 13),
    which bounds within-society persona diversity and interacts with the validation variance gate.

    Oversampling mode (oversample=True)
    ------------------------------------
    When the eligible cell has fewer respondents than n *and* oversample=True, the
    function draws WITH REPLACEMENT from the eligible pool to reach n.  Crucially, the
    first n_available elements of the returned list are always ``eligible[:]``
    (deterministic, no rng consumption for that prefix) — this preserves byte-identity
    of the initial draw with the original replace=False path.  Only the *extra* draws
    consume rng (one ``rng.choice`` per additional agent).

    The replace=False default is unchanged for existing callers.  Oversampling is
    strictly additive: it never triggers unless oversample=True is passed explicitly.

    Caller's responsibility: the oversampled respondent objects are REFERENCES into the
    original eligible list (same memory).  Group formation with oversampled pools must
    enforce the no-duplicate-group constraint (see games.pgg_extend_pools.build_extension_groups).
    """
    rng = rng or random.Random()
    society = pool[0].society if pool else "<empty>"
    eligible = [r for r in pool if predicate(r)]
    n_available = len(eligible)
    warnings = []

    if oversample and not replace:
        if n_available == 0:
            drawn = []
            warnings.append(f"stratum cell is empty — cannot oversample")
        elif n_available >= n:
            # Sufficient respondents — behave exactly like replace=False.
            drawn = rng.sample(eligible, n)
        else:
            # Seed-extension: emit eligible[:] first (no rng consumption for the prefix),
            # then draw extras with replacement.  The first n_available elements of `drawn`
            # are byte-identical to the replace=False path when len(eligible) <= n.
            extras = [rng.choice(eligible) for _ in range(n - n_available)]
            drawn = eligible[:] + extras
            warnings.append(
                f"stratum cell ({n_available}) < requested ({n}); "
                f"oversampling {n - n_available} extras with replacement — "
                f"more groups but no new respondent information (data limitation)"
            )
    elif replace:
        drawn = [rng.choice(eligible) for _ in range(n)] if eligible else []
    else:
        if n_available < n:
            warnings.append(f"stratum cell ({n_available}) < requested ({n}); "
                            f"drawing all available without replacement")
        drawn = eligible[:] if n_available <= n else rng.sample(eligible, n)

    if n_available < 100:
        warnings.append(f"small stratum cell ({n_available}): within-society variance "
                        f"may be input-limited — check against validation variance gate")

    report = SamplingReport(society, predicate.__name__, n_available, n, len(drawn), warnings)
    return drawn, report
