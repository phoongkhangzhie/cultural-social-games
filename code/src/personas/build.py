"""Build the persona sets the games are run over.

Personas come from Integrated Values Survey respondents: `build_personas` draws a
student-like stratified sample (age <= 30, higher education) per participant pool,
matching the university pools of the original human experiments. When the IVS files
are not present it falls back to a synthetic respondent so the pipeline runs offline.
"""
from __future__ import annotations

import os
import random
import warnings
from typing import Optional

import re

from personas.render import render_seed

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


_DEFAULT_WVS = os.path.join(_REPO_ROOT, "data", "ivs",
                             "Trends_VS_1981_2022_Stata_v4_1.dta")


_DEFAULT_EVS = os.path.join(_REPO_ROOT, "data", "ivs", "ZA7503_v3-0-0.dta")


HIGH_AP_POOLS = ["Athens", "Samara", "Minsk", "Istanbul", "Dnipropetrovs'k"]


def congruent_label(pool: str) -> str:
    """Country name for the congruent-label lever (falls back to the pool name)."""
    try:
        from personas.codebook import POOL_SOURCES
        ps = POOL_SOURCES.get(pool)
        if ps is not None:
            return ps.country
    except Exception:
        pass
    return pool


def synthetic_high_ap_respondent(pool: str = "Athens"):
    """A valid Respondent with a weak-civic / low-trust / low-rule-of-law profile.

    For wiring + tests only (no IVS download needed). The real probe samples actual
    respondents from the HIGH_AP_POOLS via personas.sampling.
    """
    from personas.respondent import Respondent
    return Respondent(
        society=pool,
        respondent_id=f"SYNTH-{pool}",
        wave="synthetic",
        age=34, sex="man", education="middle", town_size="city",
        values={
            "generalized_trust": 2,        # "can't be too careful"
            "trust_family": 2, "trust_neighborhood": 3, "trust_known": 3,
            "trust_strangers": 4, "trust_other_religion": 4, "trust_other_nationality": 4,
            "conf_police": 3, "conf_courts": 3,   # low confidence (1=great deal .. 4=none)
            "just_taxes": 6, "just_benefits": 5, "just_fare": 7, "just_bribe": 4,
        },
    )


def model_name(client, override: Optional[str] = None) -> str:
    return override or getattr(client, "model", type(client).__name__)


def build_personas(
    pools=HIGH_AP_POOLS,
    n_per_pool: int = 1,
    *,
    wvs_path: Optional[str] = None,
    evs_path: Optional[str] = None,
    mock: bool = False,
    rng: Optional[random.Random] = None,
) -> list[tuple[str, str, object]]:
    """Return [(persona_id, pool, Respondent), ...] for the given pools.

    Real path (default): loads actual WVS/EVS respondents from the IVS .dta files
    and draws a student-like stratified sample (age <= 30, higher education) to match
    Herrmann's university participant pools.

    Offline/mock path: pass ``mock=True`` (or when the .dta files are absent) to
    fall back to the synthetic high-AP respondent, which requires no data download.
    """
    if not mock:
        wvs = wvs_path or _DEFAULT_WVS
        evs = evs_path or _DEFAULT_EVS
        if os.path.exists(wvs) and os.path.exists(evs):
            return _build_real_personas(pools, n_per_pool, wvs, evs, rng)
        warnings.warn(
            f"IVS files not found at default paths; falling back to synthetic personas.\n"
            f"  WVS: {wvs}\n  EVS: {evs}\n"
            "Pass wvs_path/evs_path explicitly or use mock=True to suppress this warning.",
            stacklevel=2,
        )
    return _build_synthetic_personas(pools, n_per_pool)


def _build_real_personas(pools, n_per_pool, wvs_path, evs_path, rng):
    from personas.load_ivs import load_respondents
    from personas.sampling import sample_personas, student_like

    def student_like_35(r):
        """Relaxed stratum: age ≤ 35, higher education (small-cell fallback)."""
        return (r.age is not None and r.education is not None
                and r.age <= 35 and r.education in ("higher",))

    respondents = load_respondents(wvs_path, evs_path, pools=list(pools))
    out = []
    for pool in pools:
        pool_rs = respondents.get(pool, [])
        sample, report = sample_personas(pool_rs, n_per_pool,
                                         predicate=student_like, rng=rng)
        # Small-cell rule (the analysis plan): relax age ≤30 → ≤35 if cell < n_per_pool.
        if report.n_available < n_per_pool:
            sample35, report35 = sample_personas(pool_rs, n_per_pool,
                                                  predicate=student_like_35, rng=rng)
            if report35.n_available >= n_per_pool:
                warnings.warn(
                    f"[{pool}] small cell at age≤30 ({report.n_available}): "
                    f"relaxed to age≤35 ({report35.n_available} available).",
                    stacklevel=3)
            else:
                # Still under-powered after age relaxation: oversample with replacement
                # to reach n_per_pool.  The first n_available elements of the oversampled
                # draw are identical to the replace=False draw (seed-extension guarantee
                # in sample_personas), so existing run records for those agents are
                # preserved when the run is re-run with the same RNG seed.
                warnings.warn(
                    f"[{pool}] small cell at age≤35 ({report35.n_available} < {n_per_pool}): "
                    f"oversampling to {n_per_pool} (data limitation — same underlying humans).",
                    stacklevel=3)
                sample35, report35 = sample_personas(pool_rs, n_per_pool,
                                                      predicate=student_like_35, rng=rng,
                                                      oversample=True)
            sample, report = sample35, report35

        for w in report.warnings:
            warnings.warn(f"[{pool}] {w}", stacklevel=3)
        for i, r in enumerate(sample):
            rid = getattr(r, "respondent_id", None) or f"{pool}-{i}"
            out.append((str(rid), pool, r))
    return out


def _build_synthetic_personas(pools, n_per_pool):
    out = []
    for pool in pools:
        for i in range(n_per_pool):
            r = synthetic_high_ap_respondent(pool)
            out.append((f"{pool}-synth-{i}", pool, r))
    return out


def _safe_cid(*parts: str) -> str:
    """Build a batch custom_id safe for both Anthropic and OpenAI APIs.
    Pattern: ^[a-zA-Z0-9_-]{1,64}$
    """
    raw = "_".join(str(p) for p in parts)
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", raw)
    return safe[:64]
