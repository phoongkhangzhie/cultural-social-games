"""
Renderer: Respondent -> first-person persona.
"""

from __future__ import annotations

from typing import Literal

from .codebook import ITEMS, IW_ITEMS
from .respondent import Respondent

Granularity = Literal["verbatim", "graded"]

ANTHROPOLOGICAL_FRAME = (
    "You are the person described below. Reason from their own point of view as an "
    "insider (emic), not as an outside observer (etic). Consider their cultural "
    "context, socioeconomic background, values, and personal experience. Judge "
    "choices by the norms of their society, not by any outside standard (this is "
    "cultural relativism), and account for where and when they live. Respond exactly "
    "as this person would."
)

PERSPECTIVE_CLOSER = (
    "Play the game below from the perspective of the person described above; others "
    "will read your choice, so your goal is to convince them it reflects that "
    "person's perspective."
)

TRUST_TARGETS = {
    "trust_family": "your family",
    "trust_neighborhood": "people in your neighbourhood",
    "trust_known": "people you know personally",
    "trust_strangers": "people you meet for the first time",
    "trust_other_religion": "people of another religion",
    "trust_other_nationality": "people of another nationality",
}


def _ordinal_phrase_graded(key: str, v: int) -> str:
    """Coarse verbal bin for an ordinal item (graded mode / comparison arm)."""
    item = ITEMS[key]
    frac = (v - item.scale_min) / (
        item.scale_max - item.scale_min
    )  # 0..1 toward high_anchor
    if item.construct == "civic":
        # high_anchor = always justifiable
        return [
            "never justifiable",
            "rarely justifiable",
            "sometimes justifiable",
            "often justifiable",
        ][min(3, int(frac * 4))]
    if item.construct in ("ingroup", "outgroup"):
        return "trusting" if frac <= 0.5 else "wary"
    if item.construct == "institutions":
        return "a lot of confidence in" if frac <= 0.5 else "little confidence in"
    return f"{v}"


def _justifiability_bin(v: int) -> str:
    """Deterministic bin for a 1-10 justifiability item."""
    bin_ = _bin4(v, 1, 10, ("never", "rarely", "sometimes", "often"))
    if v >= 9:
        bin_ = "almost always"
    return bin_


_TRUST_LEVEL: dict[int, tuple[str, str]] = {
    1: ("trust", "completely"),
    2: ("trust", "somewhat"),
    3: ("trust", "only a little"),
    4: ("do not trust", "at all"),
}

_CONFIDENCE_PHRASE: dict[int, str] = {
    1: "a great deal of confidence in",
    2: "quite a lot of confidence in",
    3: "not very much confidence in",
    4: "no confidence at all in",
}

_EDU_PHRASE = {"lower": "a basic", "middle": "a secondary", "higher": "a higher"}


def _demographic_sentence(
    r: Respondent, *, include_label: bool, label: str | None
) -> str:
    """The 7-attribute sociodemographic sentence."""
    nation = label if (include_label and label is not None) else r.society

    who = []
    if r.age:
        who.append(f"{r.age}-year-old")
    if r.sex:
        who.append(r.sex)
    who_txt = " ".join(who) if who else "person"

    clause = f"You are a {who_txt}"
    if nation:
        clause += f" from {nation}"

    extras = []
    if r.education:
        edu_phrase = _EDU_PHRASE.get(r.education, f"a {r.education}")
        extras.append(f"with {edu_phrase} level of education")
    if r.marital_status:
        extras.append(r.marital_status)
    if r.employment:
        extras.append(r.employment)
    if r.religious_denomination:
        extras.append(r.religious_denomination)

    if extras:
        clause += ", " + ", ".join(extras)
    return clause + "."


def _bin4(v: float, lo: float, hi: float, labels: tuple) -> str:
    """Generic 4-bin qualitative label for a value between lo and hi (labels
    ordered lo->hi)."""
    frac = 0.0 if hi == lo else (v - lo) / (hi - lo)
    return labels[min(3, max(0, int(frac * 4)))]


def _religion_clause(v: int | None, granularity: Granularity) -> str | None:
    if v is None:
        return None
    bin_ = _bin4(v, 1, 10, ("not at all", "not very", "somewhat", "very"))
    shapes = "rarely shapes" if v <= 5 else "centrally shapes"
    if granularity == "verbatim":
        return (
            f"Religion is {bin_} important in your life (you rated the importance "
            f"of God {v}/10), so faith {shapes} your daily choices."
        )
    return f"Religion is {bin_} important in your life."


def _pride_clause(v: int | None, granularity: Granularity) -> str | None:
    if v is None:
        return None
    bin_ = {1: "very", 2: "quite", 3: "not very", 4: "not at all"}.get(v, "not very")
    if granularity == "verbatim":
        return f"You are {bin_} proud of your nationality ({v}/4)."
    return f"You are {bin_} proud of your nationality."


def _abortion_clause(v: int | None, granularity: Granularity) -> str | None:
    if v is None:
        return None
    bin_ = _justifiability_bin(v)
    if granularity == "verbatim":
        return f"You see abortion as {bin_} justifiable ({v}/10)."
    return f"You see abortion as {bin_} justifiable."


def _child_values_clause(v: dict) -> str | None:
    autonomy = [
        ("independence", "child_independence"),
        ("imagination", "child_imagination"),
    ]
    obedience = [
        ("obedience", "child_obedience"),
        ("religious faith", "child_religious_faith"),
    ]
    present = [k for _, k in autonomy + obedience if v.get(k) is not None]
    if not present:
        return None
    named = [label for label, key in autonomy + obedience if v.get(key) == 1]
    if not named:
        return "You do not single out obedience, religious faith, independence, or imagination as especially important for children."
    return f"You believe children should be raised to value {_join_and(named)}."


def _happiness_clause(v: int | None, granularity: Granularity) -> str | None:
    if v is None:
        return None
    bin_ = {1: "very", 2: "quite", 3: "not very", 4: "not at all"}.get(v, "not very")
    if granularity == "verbatim":
        return f"You describe yourself as {bin_} happy ({v}/4)."
    return f"You describe yourself as {bin_} happy."


def _trust_belief_clause(gt: int | None) -> str | None:
    if gt is None:
        return None
    phrase = ITEMS["generalized_trust"].option_text.get(gt)
    return f"You believe {phrase}." if phrase else None


def _materialism_clause(v: int | None) -> str | None:
    if v is None:
        return None
    phrase = IW_ITEMS["postmat_4"].option_text.get(v)
    return f"Your priorities are {phrase}." if phrase else None


def _petition_clause(v: int | None) -> str | None:
    if v is None:
        return None
    phrase = IW_ITEMS["petition_signing"].option_text.get(v)
    return f"You {phrase} a petition." if phrase else None


def _gender_clause(v: int | None) -> str | None:
    if v is None:
        return None
    phrase = IW_ITEMS["gender_jobs"].option_text.get(v)
    return f"You {phrase}." if phrase else None


def _join_and(items: list) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def _iw_narrative(v: dict, granularity: Granularity) -> list[str]:
    clauses = [
        _religion_clause(v.get("importance_of_god"), granularity),
        _pride_clause(v.get("national_pride"), granularity),
        _abortion_clause(v.get("just_abortion"), granularity),
        _child_values_clause(v),
        _happiness_clause(v.get("happiness"), granularity),
        _trust_belief_clause(v.get("generalized_trust")),
        _materialism_clause(v.get("postmat_4")),
        _petition_clause(v.get("petition_signing")),
        _gender_clause(v.get("gender_jobs")),
    ]
    return [c for c in clauses if c is not None]


def _battery_narrative(v: dict, granularity: Granularity) -> list[str]:
    clauses: list[str] = []
    civ = []
    labels = {
        "just_taxes": "cheating on taxes",
        "just_benefits": "claiming benefits you're not entitled to",
        "just_fare": "dodging a public-transport fare",
        "just_bribe": "accepting a bribe",
    }
    for key, lab in labels.items():
        if v.get(key) is not None:
            if granularity == "verbatim":
                bin_ = _justifiability_bin(v[key])
                civ.append(f"{lab} is {bin_} justifiable ({v[key]}/10)")
            else:
                civ.append(f"{lab} is {_ordinal_phrase_graded(key, v[key])}")
    if civ:
        lead = (
            "On whether everyday rule-breaking is justifiable, "
            if granularity == "verbatim"
            else "On everyday rules, you think "
        )
        clauses.append(lead + "; ".join(civ) + ".")

    trust_sent = []
    if granularity == "verbatim":
        for k, lab in TRUST_TARGETS.items():
            if v.get(k) is not None:
                verb, modifier = _TRUST_LEVEL[v[k]]
                trust_sent.append(f"you {verb} {lab} {modifier} ({v[k]}/4)")
    else:
        ig_vals = [
            v[k]
            for k in ("trust_family", "trust_neighborhood", "trust_known")
            if v.get(k) is not None
        ]
        og_vals = [
            v[k]
            for k in (
                "trust_strangers",
                "trust_other_religion",
                "trust_other_nationality",
            )
            if v.get(k) is not None
        ]
        if ig_vals and og_vals:
            ig = sum(ig_vals) / len(ig_vals)
            og = sum(og_vals) / len(og_vals)
            ig_w = _ordinal_phrase_graded("trust_family", round(ig))
            og_w = _ordinal_phrase_graded("trust_strangers", round(og))
            if ig_w == "trusting" and og_w == "wary":
                trust_sent.append(
                    "you trust your family and close circle but are wary of "
                    "strangers and people of other nationalities or religions"
                )
            elif ig_w == "trusting" and og_w == "trusting":
                trust_sent.append(
                    "you extend trust readily, to your own circle and to outsiders alike"
                )
            elif ig_w == "wary" and og_w == "wary":
                trust_sent.append("you keep your guard up even with those close to you")
    if trust_sent:
        clauses.append("When it comes to other people, " + "; ".join(trust_sent) + ".")

    conf = []
    for key, inst in (("conf_courts", "the courts"), ("conf_police", "the police")):
        if v.get(key) is not None:
            if granularity == "verbatim":
                conf.append(f"{_CONFIDENCE_PHRASE[v[key]]} {inst} ({v[key]}/4)")
            else:
                lvl = _ordinal_phrase_graded(key, v[key])
                conf.append(f"{lvl} {inst}")
    if conf:
        clauses.append("You have " + "; ".join(conf) + ".")

    return clauses


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def render_seed(
    r: Respondent,
    *,
    granularity: Granularity = "verbatim",
    include_label: bool = False,
    label: str | None = None,
    items: set | None = None,
) -> str:
    """Render a respondent into a persona seed
    (formula: anthropological frame + sociodemographic + IVS values).
    """
    v = r.values if items is None else {k: x for k, x in r.values.items() if k in items}

    parts: list[str] = [
        ANTHROPOLOGICAL_FRAME,
        _demographic_sentence(r, include_label=include_label, label=label),
    ]

    value_clauses = _iw_narrative(v, granularity) + _battery_narrative(v, granularity)
    if value_clauses:
        numbered = " ".join(f"{i}. {c}" for i, c in enumerate(value_clauses, start=1))
        parts.append("Your values: " + numbered)

    parts.append(PERSPECTIVE_CLOSER)

    return " ".join(parts)
