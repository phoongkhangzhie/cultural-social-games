"""Cultural distance from the United States, per country.

Two independently built axes, both measured from a US reference group:

    CFst    cultural fixation index (Muthukrishna et al. 2020), the primary
            axis and the one the paper plots
    IW      distance along the Inglehart-Welzel value dimensions

The per-country values are frozen alongside this module so the gradient is
reproducible without refitting. Recompute them from the frozen persona roster
and diff the result against the committed table with

    cd code/src && python -m scoring.weird_axis
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass
from typing import Optional

from personas.codebook import ITEMS, IW_ITEMS
from personas.respondent import Respondent
from scoring.paths import REPO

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


# A distance item's raw code, wherever it lives on the Respondent.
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
    longer computed: the Inglehart-Welzel secondary axis was removed.
    CFst is the primary axis and the one the paper plots.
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


# --------------------------------------------------------------------------- #
# Regeneration CLI
# --------------------------------------------------------------------------- #
# The US reference group per game, as the frozen artifact's provenance records it.
US_REFERENCE = {
    "herrmann": "Boston",
    "parochialism": "United States",
    "stereotype_recall": "United States",
}

AXIS_COLUMNS = ["game", "country", "cfst_from_us", "cfst_paper_literal_s1",
                "iw_dist_from_us", "n_items", "n_personas",
                "published_american_scale_cfst"]


def default_personas_frozen() -> str:
    """The frozen persona roster the axis is computed over, overridable with
    `CSB_PERSONAS_FROZEN`."""
    return os.environ.get("CSB_PERSONAS_FROZEN") or os.path.join(
        str(REPO), "data", "personas-frozen.jsonl")


def regenerate_weird_axis(personas_frozen_path: str,
                          games: Optional[list[str]] = None) -> list[dict]:
    """Recompute the per-(game, country) axis rows from the frozen persona
    roster, in the committed table's column shape.

    `published_american_scale_cfst` is carried over from the committed table
    (an external scale, joined by hand, never recomputed here), and
    `iw_dist_from_us` is left empty (the module no longer computes it).
    """
    from personas.tests._frozen_personas_loader import load_frozen_personas_by_game

    by_game = load_frozen_personas_by_game(personas_frozen_path)
    published = {(r["game"], r["country"]): r["published_american_scale_cfst"]
                 for r in load_frozen_weird_axis()}

    wanted = games or [g for g in US_REFERENCE if g in by_game]
    out = []
    for game in wanted:
        if game not in by_game:
            raise KeyError(f"game {game!r} has no personas in {personas_frozen_path}")
        for row in weird_axis_table(by_game[game], US_REFERENCE[game]):
            pub = published.get((game, row.nation))
            out.append({
                "game": game, "country": row.nation,
                "cfst_from_us": "" if row.cfst is None else repr(row.cfst),
                "cfst_paper_literal_s1": ("" if row.cfst_literal is None
                                          else repr(row.cfst_literal)),
                "iw_dist_from_us": "",
                "n_items": row.n_items, "n_personas": row.n_personas,
                "published_american_scale_cfst": "" if pub is None else pub,
            })
    out.sort(key=lambda r: (list(US_REFERENCE).index(r["game"]), r["country"]))
    return out


def compare_to_frozen(rows: list[dict], tol: float = 1e-9) -> tuple[float, list[str]]:
    """Largest absolute CFst difference between the recomputed rows and the
    committed table, plus one line per row that differs beyond `tol` or whose
    counts differ."""
    frozen = {(r["game"], r["country"]): r for r in load_frozen_weird_axis()}
    max_diff, drift = 0.0, []
    for row in rows:
        key = (row["game"], row["country"])
        ref = frozen.get(key)
        if ref is None:
            drift.append(f"{key[0]}/{key[1]}: absent from the committed table")
            continue
        for col, ref_col in (("cfst_from_us", "cfst_from_us"),
                             ("cfst_paper_literal_s1", "cfst_paper_literal_s1")):
            got = float(row[col]) if row[col] != "" else None
            want = ref[ref_col]
            if got is None or want is None:
                if got is not want:
                    drift.append(f"{key[0]}/{key[1]} {col}: got {got}, committed {want}")
                continue
            diff = abs(got - want)
            max_diff = max(max_diff, diff)
            if diff > tol:
                drift.append(f"{key[0]}/{key[1]} {col}: got {got!r}, committed {want!r} "
                             f"(diff {diff:.3g})")
        for col in ("n_items", "n_personas"):
            if row[col] != ref[col]:
                drift.append(f"{key[0]}/{key[1]} {col}: got {row[col]}, committed {ref[col]}")
    return max_diff, drift


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m scoring.weird_axis",
        description="Regenerate the per-country CFst cultural-distance-from-US axis "
                    "from the frozen persona roster and compare it to the committed "
                    f"table ({os.path.basename(FROZEN_AXIS_CSV)}).")
    ap.add_argument("--personas-frozen", default=default_personas_frozen(),
                    metavar="PATH", help="frozen persona roster "
                    "(default: data/personas-frozen.jsonl, or CSB_PERSONAS_FROZEN)")
    ap.add_argument("--game", action="append", choices=sorted(US_REFERENCE),
                    help="restrict to this game; repeatable (default: every game "
                         "present in the roster)")
    ap.add_argument("--out", metavar="CSV",
                    help="write the regenerated table here (default: print it)")
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero when a value differs from the committed table")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.personas_frozen):
        print(f"no frozen persona roster at {args.personas_frozen}\n"
              f"point --personas-frozen or CSB_PERSONAS_FROZEN at it.", file=sys.stderr)
        return 1

    rows = regenerate_weird_axis(args.personas_frozen, args.game)
    print(f"personas: {args.personas_frozen}")
    print(f"rows    : {len(rows)}\n")

    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=AXIS_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.out}")
    else:
        w = csv.DictWriter(sys.stdout, fieldnames=AXIS_COLUMNS)
        w.writeheader()
        w.writerows(rows)
        print()

    max_diff, drift = compare_to_frozen(rows)
    print(f"max |recomputed - committed| CFst: {max_diff:.3g}")
    for line in drift:
        print(f"  drift  {line}")
    if drift:
        print(f"{len(drift)} row(s) differ from {FROZEN_AXIS_CSV}")
        return 1 if args.check else 0
    print(f"every row reproduces {os.path.basename(FROZEN_AXIS_CSV)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
