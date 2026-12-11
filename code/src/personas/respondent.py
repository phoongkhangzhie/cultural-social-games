"""
Respondent: normalised value profile of one real survey respondent.
Fields hold sociodemographic attributes and IVS values
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .codebook import ITEMS, IVS_VARS, IW_ITEMS, MISSING


@dataclass(kw_only=True)
class Respondent:
    """Sociodemographic attributes and IVS values"""

    respondent_id: str | None = None
    wave: str | None = None

    # sociodemographic attributes
    society: str
    age: int | None = None
    sex: str | None = None
    education: str | None = None
    town_size: str | None = None
    marital_status: str | None = None
    employment: str | None = None
    religious_denomination: str | None = None

    # IVS values
    values: dict = field(default_factory=dict)


def _clean(v):
    return None if (v is None or v in MISSING) else v


# Decodes numeric ordinals to strings
_MARITAL = {
    1: "married",
    2: "living with a partner",
    3: "divorced",
    4: "separated",
    5: "widowed",
    6: "single",
}
_EMPLOY = {
    1: "employed full-time",
    2: "employed part-time",
    3: "self-employed",
    4: "retired",
    5: "a homemaker",
    6: "a student",
    7: "unemployed",
    8: "in other work",
}
_RELIGIOUS_DENOMINATION = {
    0: "not religiously affiliated",
    1: "Roman Catholic",
    2: "Protestant",
    3: "Orthodox Christian",
    4: "Jewish",
    5: "Muslim",
    6: "Hindu",
    7: "Buddhist",
    8: "another Christian denomination",
    9: "a religious minority",
}


def normalize_from_row(
    row: dict,
    society: str,
    wave: str | None = None,
    respondent_id: str | None = None,
    varmap: dict | None = None,
) -> Respondent:
    """Map a raw survey row (varcode -> value) to a Respondent.
    """
    cb = varmap if varmap is not None else IVS_VARS
    if not cb:
        raise ValueError("Empty variable map; cannot normalize.")

    def g(construct_key):
        code = cb.get(construct_key)
        return _clean(row.get(code)) if code else None

    sex_raw = g("sex")
    marital_raw = g("marital_status")
    employ_raw = g("employment")
    denom_raw = g("religious_denomination")
    values = {k: g(k) for k in (*ITEMS, *IW_ITEMS) if g(k) is not None}

    return Respondent(
        society=society,
        respondent_id=respondent_id,
        wave=wave,
        age=g("age"),
        sex={1: "man", 2: "woman"}.get(sex_raw) if sex_raw is not None else None,
        education=g("education"),
        town_size=g("town_size"),
        marital_status=(
            _MARITAL.get(int(marital_raw)) if marital_raw is not None else None
        ),
        employment=_EMPLOY.get(int(employ_raw)) if employ_raw is not None else None,
        religious_denomination=(
            _RELIGIOUS_DENOMINATION.get(int(denom_raw), "a religious minority")
            if denom_raw is not None
            else None
        ),
        values=values,
    )
