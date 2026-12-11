"""Example respondents, constructed by hand rather than loaded from microdata.

The IVS trend file is licensed and not distributed with this repo, so these
stand in wherever a real respondent is needed but the data is unavailable: the
`personas.demo` walkthrough, and the persona/game/scoring test suites.

They are construct-level, meaning the value fields are set directly instead of
being normalised from raw survey codes.
"""

from .respondent import Respondent


def make(society, **vals):
    """Build a Respondent from construct kwargs, splitting demographics from value items."""
    demo_keys = {"age", "sex", "education", "town_size", "respondent_id", "wave"}
    demo = {k: vals.pop(k) for k in list(vals) if k in demo_keys}
    return Respondent(society=society, values=dict(vals), **demo)


# A low-trust / weak-institution profile (high-antisocial-punishment-like).
ATHENS_LIKE = make(
    "Greece", respondent_id="g1", wave="WVS5", age=27, sex="man", education="higher", town_size="city",
    generalized_trust=2,
    trust_family=1, trust_neighborhood=2, trust_known=2,
    trust_strangers=4, trust_other_religion=4, trust_other_nationality=3,
    conf_courts=4, conf_police=3,
    just_taxes=5, just_benefits=3, just_fare=6, just_bribe=1,
)

# A high-trust / strong-institution profile (low-AP-like).
COPENHAGEN_LIKE = make(
    "Denmark", respondent_id="d1", wave="EVS2008", age=24, sex="woman", education="higher", town_size="city",
    generalized_trust=1,
    trust_family=1, trust_neighborhood=1, trust_known=2,
    trust_strangers=2, trust_other_religion=2, trust_other_nationality=2,
    conf_courts=2, conf_police=1,
    just_taxes=1, just_benefits=1, just_fare=2, just_bribe=1,
)

# A within-Greece contrast (higher trust) — for within-society dispersion tests.
ATHENS_LIKE_2 = make(
    "Greece", respondent_id="g2", wave="WVS5", age=29, sex="woman", education="higher", town_size="town",
    generalized_trust=1,
    trust_family=1, trust_neighborhood=1, trust_known=1,
    trust_strangers=2, trust_other_religion=3, trust_other_nationality=2,
    conf_courts=2, conf_police=2,
    just_taxes=2, just_benefits=1, just_fare=2, just_bribe=1,
)

ALL = [ATHENS_LIKE, ATHENS_LIKE_2, COPENHAGEN_LIKE]
