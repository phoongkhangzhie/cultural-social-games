"""Cultural distance from the United States, per country.

Two independently built axes, both measured from a US reference group:

    CFst    cultural fixation index (Muthukrishna et al. 2020), the primary
            axis and the one the paper plots
    IW      distance along the Inglehart-Welzel value dimensions

The per-country values are frozen alongside this module so the gradient is
reproducible without refitting, and the module regenerates them on demand.
"""
from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from typing import Optional

from personas.codebook import ITEMS, IW_ITEMS
from personas.respondent import Respondent

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FROZEN_AXIS_CSV = os.path.join(_THIS_DIR, "data", "weird_axis_frozen.csv")

# --------------------------------------------------------------------------- #
# Item battery: ALL seedable IVS items (ITEMS | IW_ITEMS), classified by the
# codebook's own `Item.kind` -- reuses existing metadata rather than
# re-hardcoding a binary/ordinal split (project convention sec "reuse over create").
# --------------------------------------------------------------------------- #
ALL_DISTANCE_ITEMS: dict = {**ITEMS, **IW_ITEMS}
BINARY_ITEMS: tuple = tuple(k for k, it in ALL_DISTANCE_ITEMS.items() if it.kind == "binary")
ORDINAL_ITEMS: tuple = tuple(k for k, it in ALL_DISTANCE_ITEMS.items() if it.kind == "ordinal")

MIN_N_PER_GROUP = 10   # need decent per-side support for a stable F_ST
MIN_ITEMS = 8          # need a reasonable item battery to average over


# A distance item's raw code, wherever it lives on the Respondent. This was a
# local duplicate of a private helper in the removed `personas/iw_axis.py`; the
# lookup now has a single public home on the Respondent itself.
def _item_value(r, key):
    return r.values.get(key)


# --------------------------------------------------------------------------- #
# Wright/genetic F_ST, two groups (US vs. one country)
# --------------------------------------------------------------------------- #
def fst_continuous(g_us: list, g_c: list) -> Optional[float]:
    """Wright/genetic F_ST for a continuous/ordinal item, size-weighted, 2
    groups: sigma^2_between(pop) / sigma^2_total(pop). None if degenerate
    (either group < 2, or zero total variance)."""
    n1, n2 = len(g_us), len(g_c)
    if n1 < 2 or n2 < 2:
        return None
    N = n1 + n2
    m1, m2 = sum(g_us) / n1, sum(g_c) / n2
    grand = (sum(g_us) + sum(g_c)) / N
    ss_total = sum((x - grand) ** 2 for x in g_us) + sum((x - grand) ** 2 for x in g_c)
    var_total = ss_total / N
    if var_total == 0:
        return None
    var_between = (n1 * (m1 - grand) ** 2 + n2 * (m2 - grand) ** 2) / N
    return var_between / var_total


def fst_binary(g_us: list, g_c: list) -> Optional[float]:
    """Wright F_ST for a binary item, size-weighted, 2 groups:
    var_between(p) / [p_bar*(1-p_bar)]. None if degenerate."""
    n1, n2 = len(g_us), len(g_c)
    if n1 < 2 or n2 < 2:
        return None
    vals = set(g_us) | set(g_c)
    if len(vals) > 2:   # shouldn't happen for a declared binary item
        return None
    if not vals:
        return None
    hi = max(vals)
    p1 = sum(1 for x in g_us if x == hi) / n1
    p2 = sum(1 for x in g_c if x == hi) / n2
    N = n1 + n2
    pbar = (n1 * p1 + n2 * p2) / N
    denom = pbar * (1 - pbar)
    if denom == 0:
        return None
    var_between = (n1 * (p1 - pbar) ** 2 + n2 * (p2 - pbar) ** 2) / N
    return var_between / denom


def fst_paper_literal(g_us: list, g_c: list, binary: bool) -> Optional[float]:
    """Paper-literal denominator convention: sigma^2_g/(s-1), sigma^2_T/(N-1)
    (s=2 always here). Secondary column -- demonstrates rank-identity with
    the Wright form (`cfst`), never used as the primary axis."""
    n1, n2 = len(g_us), len(g_c)
    if n1 < 2 or n2 < 2:
        return None
    N = n1 + n2
    if binary:
        vals = set(g_us) | set(g_c)
        if not vals:
            return None
        hi = max(vals)
        p1 = sum(1 for x in g_us if x == hi) / n1
        p2 = sum(1 for x in g_c if x == hi) / n2
        pbar = (n1 * p1 + n2 * p2) / N
        denom = pbar * (1 - pbar)
        if denom == 0:
            return None
        var_p = ((p1 - pbar) ** 2 + (p2 - pbar) ** 2) / (2 - 1)
        return var_p / denom
    m1, m2 = sum(g_us) / n1, sum(g_c) / n2
    grand = (sum(g_us) + sum(g_c)) / N
    ss_total = sum((x - grand) ** 2 for x in g_us) + sum((x - grand) ** 2 for x in g_c)
    var_T = ss_total / (N - 1)
    if var_T == 0:
        return None
    var_g = ((m1 - grand) ** 2 + (m2 - grand) ** 2) / (2 - 1)
    return var_g / var_T


# --------------------------------------------------------------------------- #
# CFst-from-US per country
# --------------------------------------------------------------------------- #
@dataclass
class CFstResult:
    cfst: Optional[float]              # Wright/genetic form (primary), None if degenerate/thin
    cfst_literal: Optional[float]      # paper-literal (s-1) form, secondary
    n_items: int                       # items with usable support both sides
    n_personas: int                    # respondents offered for this country
    item_detail: dict                  # item -> per-item Wright F_ST (audit trail)


def cfst_from_us(respondents_by_nation: dict[str, list[Respondent]], us_nation: str,
                 *, min_n: int = MIN_N_PER_GROUP, min_items: int = MIN_ITEMS
                 ) -> dict[str, CFstResult]:
    """CFst-from-`us_nation` for every nation in `respondents_by_nation`
    (including `us_nation` itself, which scores 0.0 against itself).

    Available-case per item: a respondent missing an item is simply excluded
    from that item's group (never imputed). A country whose item battery
    falls short of `min_items` items with >= `min_n` respondents on both
    sides reports `cfst=None` -- surfaced via `n_items`, not silently dropped
    or fabricated.
    """
    if us_nation not in respondents_by_nation:
        raise KeyError(f"US reference nation {us_nation!r} not in respondents_by_nation")
    us_recs = respondents_by_nation[us_nation]

    out: dict[str, CFstResult] = {}
    for nation, recs in respondents_by_nation.items():
        per_item, per_item_lit, item_detail = [], [], {}
        for item in ALL_DISTANCE_ITEMS:
            g_us = [v for r in us_recs if (v := _item_value(r, item)) is not None]
            g_c = [v for r in recs if (v := _item_value(r, item)) is not None]
            if len(g_us) < min_n or len(g_c) < min_n:
                continue
            binary = item in BINARY_ITEMS
            v = fst_binary(g_us, g_c) if binary else fst_continuous(g_us, g_c)
            if v is None:
                continue
            vl = fst_paper_literal(g_us, g_c, binary)
            per_item.append(v)
            item_detail[item] = v
            if vl is not None:
                per_item_lit.append(vl)
        if len(per_item) < min_items:
            out[nation] = CFstResult(cfst=None, cfst_literal=None, n_items=len(per_item),
                                     n_personas=len(recs), item_detail=item_detail)
            continue
        out[nation] = CFstResult(
            cfst=sum(per_item) / len(per_item),
            cfst_literal=(sum(per_item_lit) / len(per_item_lit)) if per_item_lit else None,
            n_items=len(per_item), n_personas=len(recs), item_detail=item_detail,
        )
    return out


# --------------------------------------------------------------------------- #
# Combined table: CFst primary + IW secondary
# --------------------------------------------------------------------------- #
@dataclass
class WeirdAxisRow:
    nation: str
    cfst: Optional[float]
    cfst_literal: Optional[float]
    iw_dist_from_us: Optional[float]
    n_items: int
    n_personas: int


def weird_axis_table(respondents_by_nation: dict[str, list[Respondent]], us_nation: str,
                     *, min_n: int = MIN_N_PER_GROUP,
                     min_items: int = MIN_ITEMS) -> list[WeirdAxisRow]:
    """The per-country WEIRD-distance-from-US table on CFst, one row per nation
    in `respondents_by_nation`, sorted by `cfst` ascending (US first, at 0.0),
    `None`-CFst nations last.

    `iw_dist_from_us` is retained on the row so the committed
    `weird-axis-values.csv` (which carries the column) still parses, but is no
    longer computed: the Inglehart-Welzel secondary axis was removed with
    `personas/iw_axis.py`. CFst is the primary axis and the one the paper plots.
    """
    cf = cfst_from_us(respondents_by_nation, us_nation, min_n=min_n, min_items=min_items)

    rows = []
    for nation in respondents_by_nation:
        c = cf[nation]
        rows.append(WeirdAxisRow(
            nation=nation, cfst=c.cfst, cfst_literal=c.cfst_literal,
            iw_dist_from_us=None, n_items=c.n_items, n_personas=c.n_personas,
        ))
    rows.sort(key=lambda r: (r.cfst is None, r.cfst if r.cfst is not None else 0.0))
    return rows


# --------------------------------------------------------------------------- #
# Frozen reference artifact (committed; see FROZEN_AXIS_CSV / the sibling
# `.provenance.json` for the generating personas/codebook/IW-fit versions,
# US reference per game, and thresholds used).
# --------------------------------------------------------------------------- #
def load_frozen_weird_axis(path: Optional[str] = None) -> list[dict]:
    """The committed per-country WEIRD-axis reference table (CFst primary,
    IW distance secondary, plus the published Muthukrishna 2020 American-scale
    column where matched) -- one dict per (game, country) row, numeric fields
    coerced to float/int (empty CSV cells -> None, never fabricated)."""
    p = path or FROZEN_AXIS_CSV
    rows = []
    with open(p) as fh:
        for raw in csv.DictReader(fh):
            rows.append({
                "game": raw["game"], "country": raw["country"],
                "cfst_from_us": float(raw["cfst_from_us"]) if raw["cfst_from_us"] else None,
                "cfst_paper_literal_s1": float(raw["cfst_paper_literal_s1"]) if raw["cfst_paper_literal_s1"] else None,
                "iw_dist_from_us": float(raw["iw_dist_from_us"]) if raw["iw_dist_from_us"] else None,
                "n_items": int(raw["n_items"]) if raw["n_items"] else None,
                "n_personas": int(raw["n_personas"]) if raw["n_personas"] else None,
                "published_american_scale_cfst": (float(raw["published_american_scale_cfst"])
                                                  if raw["published_american_scale_cfst"] else None),
            })
    return rows
